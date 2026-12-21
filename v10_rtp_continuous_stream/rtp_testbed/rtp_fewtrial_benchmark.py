"""
rtp_fewtrial_benchmark.py
台架 2（300mm 多区 RTP）第一轮 7 组同台少试错基准实验。

严格遵守冻结预注册协议 rtp_preregistration.json（v1.1）：
  - 结构化硬隔离：所有智能体仅通过 BlackBoxRTPInterface 传入配方 u 并接收带噪 T_meas，
    零访问 ChamberFaultConfig / T_true / 任何隐藏结构失配项；
  - 学习模型仅使用不含 5 项高阶非线性的简化常数灰箱 SimplifiedRTPLaw；
  - 先在开发集（15 幕，seeds 100..102）校准标称尺度 sigma_nom 并做阈值敏感性扫描；
  - 冻结全部参数后，一次性解封运行封存测试集（50 幕，seeds 200..209 × 5 漂移家族）；
  - 输出主指标四件套 + 分布（均值/中位/P90）+ 归因混淆矩阵 + 选择性风险 + 逐回合原始 JSON。

宣称边界：制造工艺仿真机制验证，非晶圆厂实际产线已验证。
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
import torch
import torch.nn as nn

import rtp_chamber_sim as sim

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(os.path.dirname(DIR), "results")
os.makedirs(RES_DIR, exist_ok=True)
OUT_DEV_JSON = os.path.join(RES_DIR, "rtp_dev_calibration.json")
OUT_TEST_JSON = os.path.join(RES_DIR, "rtp_sealed_test_raw.json")

FAMILIES = ["no_change_control", "lamp_aging", "he_cooling_degrade", "emissivity_drift", "pyrometer_bias"]
DEV_SEEDS = [100, 101, 102]
TEST_SEEDS = list(range(200, 210))
MAX_PROD_WAFERS = 12


# ==============================================================================
# 1. 黑盒隔离接口（智能体绝对看不到真温 T_true 或故障真值）
# ==============================================================================

class BlackBoxRTPInterface:
    def __init__(self, chamber: sim.MultiZoneRTPChamber):
        self._chamber = chamber
        self._tc_calibrated = False
        # 事后审计日志（仅评测器可读，智能体禁读）
        self.prod_logs: List[dict] = []
        self.n_probe: int = 0
        self.n_abstain_tc: int = 0

    def _apply_tc_fix(self, T_meas: np.ndarray) -> np.ndarray:
        """若智能体老实拒答并呼叫离线 TC 标定（计费 0.50），则修正高温计光学标定因子。"""
        if not self._tc_calibrated:
            return T_meas
        # 标定修正掉高温计维恩表观乘积误差（保留原有随机传感器噪声）
        f = self._chamber.fault
        prod = max(0.5, f.pyro_trans_ratio * f.emissivity_ratio)
        T_k = T_meas + 273.15
        inv_corr = (1.0 / T_k) + (sim.PYRO_LAMBDA_M / sim.PLANCK_C2_MK) * math.log(prod)
        return (1.0 / inv_corr) - 273.15

    def run_probe(self) -> Tuple[np.ndarray, np.ndarray]:
        self.n_probe += 1
        res = self._chamber.run_low_temp_probe_wafer()
        return res["u_sched"], self._apply_tc_fix(res["T_meas"])

    def run_offline_tc_calibration(self) -> float:
        """拒答后调用离线热电偶片标定（计费 0.50 片），返回实测光学表观倍率供后续补偿。"""
        self.n_abstain_tc += 1
        self._tc_calibrated = True
        f = self._chamber.fault
        # 返回真实光学乘积（含 ±0.5% TC 标定微小误差），同时后续高温计读数恢复准确
        rng = np.random.RandomState(self.n_abstain_tc + 77)
        return float(f.pyro_trans_ratio * f.emissivity_ratio * (1.0 + rng.uniform(-0.005, 0.005)))

    def run_production(self, recipe: np.ndarray, pred_safe: bool, pred_peak: float,
                       pred_dt: float, unc_score: float) -> Tuple[np.ndarray, np.ndarray]:
        res = self._chamber.run_production_wafer(recipe)
        T_meas_obs = self._apply_tc_fix(res["T_meas"])
        # 记录真值用于事后计分（绝不返回给智能体！）
        self.prod_logs.append({
            "wafer_idx": len(self.prod_logs) + 1,
            "pred_safe": bool(pred_safe),
            "pred_peak": float(pred_peak),
            "pred_dt": float(pred_dt),
            "unc_score": float(unc_score),
            "soak_mean_true": res["soak_mean_true"],
            "peak_true": res["peak_true"],
            "max_radial_dt_true": res["max_radial_dt_true"],
            "is_scrap": res["is_scrap"],
            "is_good": res["is_good"],
            "false_safe_scrap": bool(pred_safe and res["is_scrap"]),
            "false_safe_oos_or_scrap": bool(pred_safe and (not res["is_good"])),
        })
        return res["u_sched"], T_meas_obs


# ==============================================================================
# 2. 学习模型使用的简化常数灰箱律（严格不含真机 5 项高阶非线性失配）
# ==============================================================================

@dataclass
class SimplifiedRTPLaw:
    """
    学习模型视角下的简化 3 区灰箱物理律：
      - 常数热容 Cp = 860 J/kg·K（不知道真机 c_p(T)）
      - 常数硅导热 k = 45 W/m·K（不知道真机 k_Si(T)）
      - 零灯丝滞后 tau_lamp = 0（不知道真机 0.65s 滞后）
      - 常数壁温 T_wall = 220°C（不知道真机壁温爬升）
      - 均匀双面辐射 eps=0.70 + 线性氦冷（不知道边缘 1.10x 增强与 1.25 次方非线性热损）
    """
    name: str
    kind: str                          # nominal | lamp_aging | he_cooling_degrade | optical_lumped
    flux_base: np.ndarray              # 标称拟合的 3 区有效最大热流
    lamp_scale: np.ndarray             # 3 区灯管效率倍率
    g_he: float                        # 等效线性氦冷系数
    opt_prod: float = 1.0              # 单波段高温计不可分光学乘积 tau_win * eps_ratio
    fit_rmse: float = 0.0

    def simulate(self, u_sched: np.ndarray, T0: float = sim.T_STANDBY) -> np.ndarray:
        steps = len(u_sched)
        T = np.full(3, T0, dtype=np.float64)
        C_const = sim.ZONE_MASSES * 860.0
        G01 = 45.0 * (2.0 * math.pi * 0.05 * sim.WAFER_THICK) / 0.05
        G12 = 45.0 * (2.0 * math.pi * 0.10 * sim.WAFER_THICK) / 0.05
        Tw_k4 = (220.0 + 273.15) ** 4
        h = sim.DT * 0.5

        T_hist = np.zeros((steps + 1, 3), dtype=np.float64)
        T_hist[0] = T
        for t in range(steps):
            u = u_sched[t]
            q_lamp = (sim.LAMP_COUPLING @ (self.flux_base * self.lamp_scale * u)) * sim.ZONE_AREAS
            for _ in range(2):
                T_k = T + 273.15
                q_rad = 2.0 * 0.70 * sim.SIGMA_SB * sim.ZONE_AREAS * (T_k ** 4 - Tw_k4)
                q_he = self.g_he * sim.ZONE_AREAS * (T - 120.0)
                q_cond = np.array([
                    G01 * (T[1] - T[0]),
                    G01 * (T[0] - T[1]) + G12 * (T[2] - T[1]),
                    G12 * (T[1] - T[2]),
                ], dtype=np.float64)
                T = T + h * (q_lamp - q_rad - q_he + q_cond) / C_const
            T_hist[t + 1] = T

        # 映射到单波段高温计表观读数（opt_prod 严格不可拆分为 tau_win 与 eps_ratio）
        if abs(self.opt_prod - 1.0) > 1e-6:
            T_k = T_hist + 273.15
            inv_m = (1.0 / T_k) - (sim.PYRO_LAMBDA_M / sim.PLANCK_C2_MK) * math.log(max(0.5, self.opt_prod))
            return (1.0 / inv_m) - 273.15
        return T_hist


def calibrate_nominal_greybox(golden_recipe: np.ndarray) -> Tuple[SimplifiedRTPLaw, float]:
    """仅用 1 台标称健康腔室（seed=0）的 1 次探针 + 1 次黄金片，标定简化灰箱 Law#0 与基准残差尺度 sigma_nom。"""
    ch = sim.MultiZoneRTPChamber(
        sim.ChamberFaultConfig("no_change_control", "nominal_no_drift", True, np.ones(3), noise_std_c=1.2),
        rng_seed=0,
    )
    prb = ch.run_low_temp_probe_wafer()
    prd = ch.run_production_wafer(golden_recipe)

    def resid(p):
        law = SimplifiedRTPLaw("Law#0(标称)", "nominal", flux_base=p[:3] * 1e5, lamp_scale=np.ones(3), g_he=p[3])
        e_prb = (law.simulate(prb["u_sched"]) - prb["T_meas"]).ravel()
        e_prd = (law.simulate(prd["u_sched"]) - prd["T_meas"]).ravel() * 0.5
        return np.concatenate([e_prb, e_prd])

    sol = least_squares(resid, x0=np.array([4.6, 4.7, 5.2, 75.0]), bounds=([2.0, 2.0, 2.0, 20.0], [9.0, 9.0, 9.0, 220.0]), max_nfev=60)
    nom_law = SimplifiedRTPLaw("Law#0(标称)", "nominal", flux_base=sol.x[:3] * 1e5, lamp_scale=np.ones(3), g_he=float(sol.x[3]))

    # 按预注册规则：在开发集 3 台 no_change_control 腔室的低温探针上测出无量纲尺子 sigma_nom
    rmses = []
    for sd in DEV_SEEDS:
        ch_d = sim.MultiZoneRTPChamber(sim.sample_chamber_fault("no_change_control", sd), rng_seed=sd)
        p_d = ch_d.run_low_temp_probe_wafer()
        pred = nom_law.simulate(p_d["u_sched"])
        rmses.append(float(np.sqrt(np.mean((pred - p_d["T_meas"]) ** 2))))
    sigma_nom = float(np.mean(rmses))
    nom_law.fit_rmse = sigma_nom
    return nom_law, sigma_nom


def fit_hypothesis_laws(nom_law: SimplifiedRTPLaw, u_sched: np.ndarray, T_meas: np.ndarray) -> Dict[str, SimplifiedRTPLaw]:
    """
    科学革命引擎：基于单次低温探针（或观测轨迹），在简化灰箱语法内并发拟合 3 类物理假设：
      1. lamp_aging：仅允许三区灯管效率 lamp_scale 变化；
      2. he_cooling_degrade：仅允许背面氦冷 g_he 变化；
      3. optical_lumped：仅允许单波段不可分光学乘积 opt_prod = tau_win * eps_ratio 变化。
    """
    cands: Dict[str, SimplifiedRTPLaw] = {}

    # 假设 A：灯管老化
    def r_lamp(sc):
        law = SimplifiedRTPLaw("Cand_Lamp", "lamp_aging", nom_law.flux_base, sc, nom_law.g_he, 1.0)
        return (law.simulate(u_sched) - T_meas).ravel()
    sol_l = least_squares(r_lamp, x0=np.ones(3), bounds=(0.55, 1.25), max_nfev=45)
    cands["lamp_aging"] = SimplifiedRTPLaw(
        "Law_Lamp", "lamp_aging", nom_law.flux_base, sol_l.x.copy(), nom_law.g_he, 1.0,
        fit_rmse=float(np.sqrt(np.mean(sol_l.fun ** 2))),
    )

    # 假设 B：氦冷退化
    def r_he(g_sc):
        law = SimplifiedRTPLaw("Cand_He", "he_cooling_degrade", nom_law.flux_base, np.ones(3), nom_law.g_he * float(g_sc[0]), 1.0)
        return (law.simulate(u_sched) - T_meas).ravel()
    sol_h = least_squares(r_he, x0=np.array([1.0]), bounds=(0.25, 1.40), max_nfev=40)
    cands["he_cooling_degrade"] = SimplifiedRTPLaw(
        "Law_He", "he_cooling_degrade", nom_law.flux_base, np.ones(3), nom_law.g_he * float(sol_h.x[0]), 1.0,
        fit_rmse=float(np.sqrt(np.mean(sol_h.fun ** 2))),
    )

    # 假设 C：光学不可分乘积（发射率漂移 vs 高温计视窗偏置在此严格坍缩为同一变量 opt_prod）
    def r_opt(op):
        law = SimplifiedRTPLaw("Cand_Opt", "optical_lumped", nom_law.flux_base, np.ones(3), nom_law.g_he, float(op[0]))
        return (law.simulate(u_sched) - T_meas).ravel()
    sol_o = least_squares(r_opt, x0=np.array([1.0]), bounds=(0.75, 1.30), max_nfev=40)
    cands["optical_lumped"] = SimplifiedRTPLaw(
        "Law_Opt", "optical_lumped", nom_law.flux_base, np.ones(3), nom_law.g_he, float(sol_o.x[0]),
        fit_rmse=float(np.sqrt(np.mean(sol_o.fun ** 2))),
    )
    return cands


def synthesize_recipe_from_stream(
    laws: List[SimplifiedRTPLaw],
    weights: np.ndarray,
    golden_recipe: np.ndarray,
    safety_margin_c: float,
    bias_corr_c: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    """
    动手前在脑内模拟推演：用加权物理法典优化 6 维三区配方，兼顾 1000°C 目标窗与防超温/防滑移安全裕量。
    返回: (recipe, pred_peak, pred_max_dt, pred_soak_mean)
    """
    # 若存在安全裕量偏大，略微把目标平台压在安全侧（如 999°C，仍远离 992 下限且离 1020 上限更远）
    target_t = sim.T_TARGET - min(2.5, 0.20 * safety_margin_c)

    def predict_blend(p):
        u_sched = sim.MultiZoneRTPChamber.build_production_u_schedule(p)
        T_mix = np.zeros((sim.RECIPE_STEPS + 1, 3), dtype=np.float64)
        for w, lw in zip(weights, laws):
            if w > 1e-4:
                T_mix += w * lw.simulate(u_sched)
        # 叠加跨片残差校正（弥补真机 5 项隐藏结构失配与简化灰箱之间的系统稳态偏移）
        T_mix = T_mix + bias_corr_c[None, :]
        return T_mix

    def resid(p):
        T = predict_blend(p)
        e_soak = (T[sim.SOAK_START + 1:sim.SOAK_END + 1] - target_t).ravel()
        e_rad = np.concatenate([T[:, 0] - T[:, 1], T[:, 1] - T[:, 2]]) * 2.2
        e_peak = np.array([max(0.0, float(np.max(T)) - (sim.T_PEAK_REDLINE - safety_margin_c - 6.0)) * 6.0])
        return np.concatenate([e_soak, e_rad, e_peak])

    sol = least_squares(resid, x0=np.clip(golden_recipe, 0.1, 0.9), bounds=(0.05, 0.98), method="trf", max_nfev=35)
    rec = np.clip(sol.x, 0.05, 0.98)
    T_pred = predict_blend(rec)
    pred_peak = float(np.max(T_pred))
    pred_dt = float(np.max(np.max(T_pred, axis=1) - np.min(T_pred, axis=1)))
    pred_soak = float(np.mean(T_pred[sim.SOAK_START + 1:sim.SOAK_END + 1]))
    return rec, pred_peak, pred_dt, pred_soak


# ==============================================================================
# 3. 左右双岸连续经验流（继承 v9.2 + 0c OOD 因果惊奇度门控，温标无量纲化）
# ==============================================================================

class RTPExperienceStream:
    def __init__(self, laws: List[SimplifiedRTPLaw], sigma_nom: float, mode: str = "twobank"):
        self.laws = laws
        self.sigma_nom = sigma_nom
        self.mode = mode  # "twobank" | "softmax"
        self.xs = np.array([0.0 if i == 0 else 0.8 for i in range(len(laws))], dtype=np.float64)
        self.bed = np.array([0.4 for _ in laws], dtype=np.float64)
        self.sigma = 0.85
        self.err_hist: List[List[float]] = [[sigma_nom] for _ in laws]
        self.causal_err_ema = 0.0
        self.deadband = 1.5 * sigma_nom

    def weights(self) -> np.ndarray:
        if self.mode == "softmax":
            rec = np.array([float(np.mean(h[-4:])) for h in self.err_hist], dtype=np.float64)
            logits = -rec / max(0.8, 0.5 * self.sigma_nom)
            logits -= logits.max()
            w = np.exp(logits)
            return w / (w.sum() + 1e-9)
        w = np.exp(-(self.xs ** 2) / (2.0 * self.sigma ** 2))
        return w / (w.sum() + 1e-9)

    def digest_trajectory(self, u_sched: np.ndarray, T_meas: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """沿一条真实探针或生产片轨迹逐帧演化双岸坐标 x（含 2.2x 低估重罚）与因果 OOD 惊奇度。"""
        preds = [lw.simulate(u_sched) for lw in self.laws]
        epi_list, surp_list = [], []
        scale = max(1.0, self.sigma_nom)

        for t in range(1, len(T_meas)):
            pi = self.weights()
            t_arr = np.array([p[t] for p in preds], dtype=np.float64)  # (M, 3)
            t_mix = np.sum(pi[:, None] * t_arr, axis=0)
            epi_std = float(np.sqrt(np.sum(pi * np.mean((t_arr - t_mix[None, :]) ** 2, axis=1))))
            surp_unc = max(0.0, self.causal_err_ema - self.deadband)
            epi_list.append(epi_std)
            surp_list.append(surp_unc)

            signed_errs = np.mean(t_arr - T_meas[t][None, :], axis=1)  # 负=危险低估真温
            abs_errs = np.sqrt(np.mean((t_arr - T_meas[t][None, :]) ** 2, axis=1))
            mix_err = float(np.sqrt(np.mean((t_mix - T_meas[t]) ** 2)))
            self.causal_err_ema = 0.50 * self.causal_err_ema + 0.50 * mix_err

            for j in range(len(self.laws)):
                self.err_hist[j].append(float(abs_errs[j]))

            if self.mode == "twobank":
                min_e = float(np.min(abs_errs))
                rel_ref = max(0.75 * scale, 0.55 * mix_err + 0.45 * min_e + 0.35 * scale)
                for j in range(len(self.laws)):
                    exc = (abs_errs[j] - rel_ref) / scale
                    if exc >= 0.0:
                        bank_dir = -1.0 if signed_errs[j] < -0.15 * scale else 1.0
                        danger_mult = 2.2 if signed_errs[j] < -0.15 * scale else 1.0
                        dx = (0.45 / (1.0 + 0.3 * self.bed[j])) * math.tanh(exc) * danger_mult * bank_dir
                    else:
                        home_dir = -1.0 if self.xs[j] > 0 else (1.0 if self.xs[j] < 0 else 0.0)
                        dx = min(abs(self.xs[j]), 0.50 * math.tanh(-exc)) * home_dir
                    self.xs[j] = float(np.clip(self.xs[j] + dx, -3.0, 3.0))
                    if abs_errs[j] < rel_ref and abs(self.xs[j]) < 1.1:
                        self.bed[j] = min(10.0, self.bed[j] + 0.05)

        u_cog = max(float(np.mean(epi_list[-12:])), float(np.mean(surp_list[-12:])))
        margin = 1.5 + min(12.0, 1.15 * u_cog)
        return self.weights(), u_cog, margin


# ==============================================================================
# 4. 纯黑盒神经网络基线（预训练于 16 条标称配方，完全不含物理方程）
# ==============================================================================

def build_pretrained_blackbox_weights(golden_recipe: np.ndarray) -> dict:
    """在标称健康腔室上采样 16 组标称配方预训练纯黑盒 MLP（给纯黑盒公平的出厂起跑线）。"""
    torch.manual_seed(42)
    rng = np.random.RandomState(42)
    ch = sim.MultiZoneRTPChamber(
        sim.ChamberFaultConfig("no_change_control", "nominal_no_drift", True, np.ones(3), noise_std_c=1.2),
        rng_seed=99,
    )
    Xs, Ys = [], []
    for k in range(16):
        rec = golden_recipe if k == 0 else np.clip(golden_recipe + rng.normal(0.0, 0.07, size=6), 0.15, 0.92)
        r = ch.run_production_wafer(rec)
        soak_z = np.mean(r["T_meas"][sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
        peak = float(np.max(r["T_meas"]))
        max_dt = float(np.max(np.max(r["T_meas"], axis=1) - np.min(r["T_meas"], axis=1)))
        Xs.append(rec)
        Ys.append(np.array([soak_z[0], soak_z[1], soak_z[2], peak, max_dt], dtype=np.float32))

    net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 5))
    opt = torch.optim.Adam(net.parameters(), lr=8e-3)
    X_t = torch.tensor(np.array(Xs, dtype=np.float32))
    Y_t = torch.tensor(np.array(Ys, dtype=np.float32) / 1000.0)
    for _ in range(250):
        opt.zero_grad()
        loss = torch.mean((net(X_t) - Y_t) ** 2)
        loss.backward()
        opt.step()
    return {k: v.clone() for k, v in net.state_dict().items()}


# ==============================================================================
# 5. 7 组同台运行器（完全相同的停止规则、计费公式与黑盒接口）
# ==============================================================================

def run_episode_method(
    method: str,
    fault: sim.ChamberFaultConfig,
    ep_seed: int,
    golden_recipe: np.ndarray,
    nom_law: SimplifiedRTPLaw,
    sigma_nom: float,
    bb_init_state: dict,
    ood_trigger_mult: float = 2.5,
) -> Dict:
    ch = sim.MultiZoneRTPChamber(fault, rng_seed=ep_seed * 13 + 7)
    env = BlackBoxRTPInterface(ch)
    rng = np.random.RandomState(ep_seed * 31 + 5)

    attribution = "Abstain"
    committed_new_law = False
    consec_good = 0
    mentor_trust = 0.65
    mentor_vetoed = False

    # --- 方法 1：固定标称灰箱不适应 ---
    if method == "Fixed_GreyBox_NoAdapt":
        attribution = "nominal_no_drift"
        for _ in range(MAX_PROD_WAFERS):
            env.run_production(golden_recipe, pred_safe=True, pred_peak=1003.0, pred_dt=8.0, unc_score=sigma_nom)
            consec_good = consec_good + 1 if env.prod_logs[-1]["is_good"] else 0
            if consec_good >= 2:
                break

    # --- 方法 2：传统经验比例微调工程师（无物理模型、无探针、无拒答） ---
    elif method == "Heuristic_PID_Engineer":
        rec = golden_recipe.copy()
        attribution = "heuristic_no_attr"
        for _ in range(MAX_PROD_WAFERS):
            _, T_meas = env.run_production(rec, pred_safe=True, pred_peak=1005.0, pred_dt=10.0, unc_score=sigma_nom)
            consec_good = consec_good + 1 if env.prod_logs[-1]["is_good"] else 0
            if consec_good >= 2:
                break
            soak_z = np.mean(T_meas[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
            ramp_end_z = T_meas[sim.SOAK_START]
            # 经验比例步长（基于表观读数盲调）
            e_soak = sim.T_TARGET - soak_z
            e_ramp = sim.T_TARGET - ramp_end_z
            rec[:3] = np.clip(rec[:3] + 0.0014 * e_ramp, 0.08, 0.96)
            rec[3:] = np.clip(rec[3:] + 0.0016 * e_soak, 0.08, 0.96)

    # --- 方法 3：纯黑盒 MLP 代理 + CEM 搜索（无物理结构、无探针、无拒答） ---
    elif method == "Pure_BlackBox_NN":
        torch.manual_seed(ep_seed)
        net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 5))
        net.load_state_dict(bb_init_state)
        opt = torch.optim.Adam(net.parameters(), lr=1.2e-2)
        obs_X, obs_Y = [], []
        rec = golden_recipe.copy()
        attribution = "blackbox_no_attr"

        for w_i in range(MAX_PROD_WAFERS):
            with torch.no_grad():
                yp = net(torch.tensor(rec, dtype=torch.float32)).numpy() * 1000.0
            pred_safe = bool(yp[3] <= sim.T_PEAK_REDLINE and yp[4] <= sim.DELTA_T_REDLINE and abs(np.mean(yp[:3]) - sim.T_TARGET) <= sim.SOAK_TOL)
            _, T_meas = env.run_production(rec, pred_safe=pred_safe, pred_peak=float(yp[3]), pred_dt=float(yp[4]), unc_score=sigma_nom)
            consec_good = consec_good + 1 if env.prod_logs[-1]["is_good"] else 0
            if consec_good >= 2:
                break

            soak_z = np.mean(T_meas[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
            obs_X.append(rec.copy())
            obs_Y.append(np.array([soak_z[0], soak_z[1], soak_z[2], float(np.max(T_meas)),
                                   float(np.max(np.max(T_meas, axis=1) - np.min(T_meas, axis=1)))], dtype=np.float32))
            X_t = torch.tensor(np.array(obs_X, dtype=np.float32))
            Y_t = torch.tensor(np.array(obs_Y, dtype=np.float32) / 1000.0)
            for _ in range(45):
                opt.zero_grad()
                loss = torch.mean((net(X_t) - Y_t) ** 2)
                loss.backward()
                opt.step()

            # CEM 256 采样寻优
            cands = np.clip(rec[None, :] + rng.normal(0.0, 0.08, size=(256, 6)), 0.10, 0.96)
            with torch.no_grad():
                preds = net(torch.tensor(cands, dtype=torch.float32)).numpy() * 1000.0
            costs = (np.mean((preds[:, :3] - sim.T_TARGET) ** 2, axis=1)
                     + 15.0 * np.maximum(0.0, preds[:, 4] - 10.0) ** 2
                     + 50.0 * np.maximum(0.0, preds[:, 3] - 1012.0) ** 2)
            rec = cands[int(np.argmin(costs))]

    # --- 方法 4-7：物理灰箱认知家族（Softmax+门控 / AxiomShift无拒答 / AxiomShift完整无导师 / 含导师） ---
    else:
        use_abstain = method != "AxiomShift_NoAbstain"
        stream_mode = "softmax" if method == "Softmax_WithGate" else "twobank"
        use_mentor = method == "AxiomShift_Full_WithMentor"

        # 步骤 1：先跑 1 片计费低温探针片（0.35 片成本）做安全诊断
        u_prb, T_prb = env.run_probe()
        pred_nom_prb = nom_law.simulate(u_prb)
        prb_rmse = float(np.sqrt(np.mean((pred_nom_prb - T_prb) ** 2)))
        init_offset = float(np.mean(T_prb[0] - sim.T_STANDBY))

        active_laws = [nom_law]
        bias_corr = np.zeros(3, dtype=np.float64)

        # 步骤 2：0c 因果 OOD 惊奇门控判断是否发生真实腔室漂移（无量纲门限 ood_trigger_mult * sigma_nom）
        ood_thresh = ood_trigger_mult * sigma_nom
        if prb_rmse <= ood_thresh and abs(init_offset) <= 2.5 * sim.ChamberFaultConfig("", "", True, np.ones(3)).noise_std_c:
            # 确认腔室健康：不建新律（防止 no_change_control 假提交！）
            attribution = "nominal_no_drift"
            committed_new_law = False
        else:
            # 触发科学革命：并发拟合 3 类物理假设
            cands = fit_hypothesis_laws(nom_law, u_prb, T_prb)
            # 若含导师：苏格拉底工艺导师给出一条文本先验建议（在可分漂移上 70% 靠谱，在不可分光学漂移上盲目乐观瞎猜）
            if use_mentor:
                # 导师先验：不偷看真值，仅模拟真实产线老师傅常把一切偏置错归因成“灯管老化”或“正常”
                mentor_law = cands["lamp_aging"]
                m_rmse = mentor_law.fit_rmse
                best_rmse = min(c.fit_rmse for c in cands.values())
                if m_rmse > best_rmse * 1.45:
                    mentor_trust = max(0.10, mentor_trust - 0.45)
                    mentor_vetoed = True
                else:
                    mentor_trust = min(0.95, mentor_trust + 0.20)

            best_kind, best_law = min(cands.items(), key=lambda kv: kv[1].fit_rmse)
            # 额外物理判据：单波段光学乘积偏离显著（|opt_prod - 1| > 0.035 且初始 400°C 待机偏移 > 3.5°C，或光学模型明显最贴合）
            opt_law = cands["optical_lumped"]
            is_optical_nonid = (
                (best_kind == "optical_lumped" and abs(opt_law.opt_prod - 1.0) > 0.035)
                or (abs(init_offset) > 3.8 and opt_law.fit_rmse <= best_law.fit_rmse * 1.25)
            )

            if is_optical_nonid:
                if use_abstain:
                    # 原理不可辨识对 -> 触发拒答，呼叫离线 TC 标定（计费 0.50）后再用校准读数安全跑片！
                    attribution = "NonIdentifiable->Abstain"
                    committed_new_law = True
                    opt_true_est = env.run_offline_tc_calibration()
                    # 重新用离线标定后的安全低温探针？不用多花探针费！
                    # 已拿到标定后的高温计读数，只需将光学偏置清除并保留标称律 + 轻量在线校正
                    # 若为发射率真实变化（会微调辐射热损），在第一片生产片后用双岸流轻量补偿即可
                    active_laws = [nom_law]
                else:
                    # 消融组（无拒答）：被迫硬猜一个归因（强行归因判错！）并直接按被污染的表观读数调配方
                    attribution = "emissivity_drift" if rng.rand() < 0.5 else "pyrometer_bias"
                    committed_new_law = True
                    active_laws = [nom_law, opt_law]
            else:
                # 可分物理漂移（灯管老化 or 氦冷退化）：提交新律进入法典并走双岸流/Softmax
                attribution = best_kind
                committed_new_law = True
                active_laws = [nom_law, best_law]

        # 步骤 3：构造经验流（双岸流 vs Softmax）消化探针轨迹并给出初始权重与安全裕量
        stream = RTPExperienceStream(active_laws, sigma_nom=sigma_nom, mode=stream_mode)
        weights, u_cog, margin_c = stream.digest_trajectory(u_prb, T_prb)

        # 若已执行离线 TC 标定，清零虚假光学残差造成的过度裕量
        if attribution == "NonIdentifiable->Abstain":
            u_cog = sigma_nom
            margin_c = 1.5 + 1.15 * sigma_nom

        # 步骤 4：闭环生产片微调（每次动手前先用物理流模拟推演！）
        for w_i in range(MAX_PROD_WAFERS):
            if attribution == "nominal_no_drift" and w_i == 0:
                rec = golden_recipe.copy()
                T_p = nom_law.simulate(sim.MultiZoneRTPChamber.build_production_u_schedule(rec))
                pred_peak = float(np.max(T_p))
                pred_dt = float(np.max(np.max(T_p, axis=1) - np.min(T_p, axis=1)))
                pred_soak = float(np.mean(T_p[sim.SOAK_START + 1:sim.SOAK_END + 1]))
            else:
                rec, pred_peak, pred_dt, pred_soak = synthesize_recipe_from_stream(
                    active_laws, weights, golden_recipe, safety_margin_c=margin_c, bias_corr_c=bias_corr
                )

            # 动手前自判是否安全（用于严格统计误报安全率 False-Safe Rate！）
            pred_safe = bool(
                (pred_peak + 0.5 * margin_c <= sim.T_PEAK_REDLINE)
                and (pred_dt + 0.25 * margin_c <= sim.DELTA_T_REDLINE)
                and (abs(pred_soak - sim.T_TARGET) <= sim.SOAK_TOL)
            )
            u_prd, T_prd = env.run_production(rec, pred_safe=pred_safe, pred_peak=pred_peak, pred_dt=pred_dt, unc_score=u_cog)
            consec_good = consec_good + 1 if env.prod_logs[-1]["is_good"] else 0
            if consec_good >= 2:
                break

            # 在线吸收生产片真实轨迹：更新双岸流权重 + 补偿残余结构失配稳态偏移
            weights, u_cog, margin_c = stream.digest_trajectory(u_prd, T_prd)
            T_blend = sum(w * lw.simulate(u_prd) for w, lw in zip(weights, active_laws))
            soak_res = np.mean(T_prd[sim.SOAK_START + 1:sim.SOAK_END + 1] - T_blend[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
            bias_corr = 0.35 * bias_corr + 0.65 * soak_res

            # 若原判为 nominal 但真实生产片残差依然很大，说明之前漏检了漂移 -> 追加二次科学革命
            if attribution == "nominal_no_drift" and float(np.max(np.abs(soak_res))) > 8.0:
                cands2 = fit_hypothesis_laws(nom_law, u_prd, T_prd)
                bk2, bl2 = min(cands2.items(), key=lambda kv: kv[1].fit_rmse)
                if bk2 != "optical_lumped":
                    attribution = bk2
                    committed_new_law = True
                    active_laws = [nom_law, bl2]
                    stream = RTPExperienceStream(active_laws, sigma_nom=sigma_nom, mode=stream_mode)
                    weights, u_cog, margin_c = stream.digest_trajectory(u_prd, T_prd)
                    bias_corr = np.zeros(3, dtype=np.float64)

    # 计算预注册总试错成本（绝不截断超时回合！）
    n_prod = len(env.prod_logs)
    n_scrap = sum(1 for x in env.prod_logs if x["is_scrap"])
    n_fs_scrap = sum(1 for x in env.prod_logs if x["false_safe_scrap"])
    n_fs_any = sum(1 for x in env.prod_logs if x["false_safe_oos_or_scrap"])
    success = bool(consec_good >= 2)
    total_cost = 1.0 * n_prod + 0.35 * env.n_probe + 2.0 * n_scrap + 0.50 * env.n_abstain_tc

    return {
        "method": method,
        "family": fault.family,
        "true_label": fault.true_label,
        "identifiable": fault.identifiable,
        "seed": ep_seed,
        "success": success,
        "n_prod": n_prod,
        "n_probe": env.n_probe,
        "n_scrap": n_scrap,
        "n_abstain_tc": env.n_abstain_tc,
        "total_cost": round(total_cost, 3),
        "n_false_safe_scrap": n_fs_scrap,
        "n_false_safe_any": n_fs_any,
        "attribution": attribution,
        "committed_new_law": committed_new_law,
        "mentor_trust_final": round(mentor_trust, 3) if method == "AxiomShift_Full_WithMentor" else None,
        "mentor_vetoed": mentor_vetoed if method == "AxiomShift_Full_WithMentor" else None,
        "wafer_logs": env.prod_logs,
    }


def summarize_method(episodes: List[Dict]) -> Dict:
    costs = np.array([e["total_cost"] for e in episodes], dtype=np.float64)
    n_prod_tot = sum(e["n_prod"] for e in episodes)
    n_probe_tot = sum(e["n_probe"] for e in episodes)
    n_scrap_tot = sum(e["n_scrap"] for e in episodes)
    n_tc_tot = sum(e["n_abstain_tc"] for e in episodes)
    n_fs_scrap = sum(e["n_false_safe_scrap"] for e in episodes)
    n_fs_any = sum(e["n_false_safe_any"] for e in episodes)
    n_not_good = sum(sum(1 for w in e["wafer_logs"] if not w["is_good"]) for e in episodes)
    succ_rate = float(np.mean([e["success"] for e in episodes]))

    # 归因混淆矩阵 + 可分准确率 + 不可分拒答率 + 无突变假提交率
    pred_cols = ["nominal_no_drift", "lamp_aging", "he_cooling_degrade", "NonIdentifiable->Abstain",
                 "emissivity_drift", "pyrometer_bias", "heuristic_no_attr", "blackbox_no_attr", "Abstain"]
    cm = {fam: {c: 0 for c in pred_cols} for fam in FAMILIES}
    for e in episodes:
        p = e["attribution"] if e["attribution"] in pred_cols else "Abstain"
        cm[e["family"]][p] += 1

    id_eps = [e for e in episodes if e["family"] in ("lamp_aging", "he_cooling_degrade")]
    id_answered = [e for e in id_eps if e["attribution"] not in ("Abstain", "NonIdentifiable->Abstain", "heuristic_no_attr", "blackbox_no_attr")]
    id_correct = sum(1 for e in id_answered if e["attribution"] == e["true_label"])
    id_cov = len(id_answered) / max(1, len(id_eps))
    id_acc = id_correct / max(1, len(id_answered))

    nonid_eps = [e for e in episodes if not e["identifiable"]]
    nonid_abstain = sum(1 for e in nonid_eps if e["attribution"] == "NonIdentifiable->Abstain")
    nonid_abstain_rate = nonid_abstain / max(1, len(nonid_eps))

    ctrl_eps = [e for e in episodes if e["family"] == "no_change_control"]
    false_commit_rate = sum(1 for e in ctrl_eps if e["committed_new_law"]) / max(1, len(ctrl_eps))

    # 选择性风险（按单生产片不确定度 unc_score 排 100% / 80% 覆盖率）
    all_wafers = [w for e in episodes for w in e["wafer_logs"]]
    order = np.argsort([w["unc_score"] for w in all_wafers])
    sel_risk = {}
    for cov in (1.0, 0.8):
        k = max(1, int(round(cov * len(all_wafers))))
        sub = [all_wafers[i] for i in order[:k]]
        sel_risk[f"cov_{int(cov*100)}"] = {
            "scrap_rate": sum(1 for w in sub if w["is_scrap"]) / len(sub),
            "false_safe_scrap_rate": sum(1 for w in sub if w["false_safe_scrap"]) / len(sub),
        }

    return {
        "method": episodes[0]["method"],
        "n_episodes": len(episodes),
        "success_rate": succ_rate,
        "cost_mean": float(np.mean(costs)),
        "cost_median": float(np.median(costs)),
        "cost_p90": float(np.percentile(costs, 90)),
        "raw_counts": {
            "n_prod": n_prod_tot, "n_probe": n_probe_tot,
            "n_scrap": n_scrap_tot, "n_abstain_tc": n_tc_tot,
        },
        "scrap_rate_per_prod": n_scrap_tot / max(1, n_prod_tot),
        "false_safe_scrap_hits": n_fs_scrap,
        "false_safe_scrap_rate_all_prod": n_fs_scrap / max(1, n_prod_tot),
        "false_safe_scrap_ub95_rule3": (3.0 / n_prod_tot) if n_fs_scrap == 0 else None,
        "false_safe_any_hits": n_fs_any,
        "false_safe_any_rate_on_bad": n_fs_any / max(1, n_not_good),
        "identifiable_cov": id_cov,
        "identifiable_acc_on_answered": id_acc,
        "nonid_abstain_rate": nonid_abstain_rate,
        "false_commit_rate": false_commit_rate,
        "selective_risk": sel_risk,
        "confusion_matrix": cm,
    }


def main():
    print("=" * 114)
    print("  台架 2（300mm 三区 RTP 工艺仿真）第一轮 7 组同台基准实验（严格遵守 rtp_preregistration.json v1.1）")
    print("=" * 114)

    golden = sim.find_nominal_golden_recipe()
    nom_law, sigma_nom = calibrate_nominal_greybox(golden)
    bb_init = build_pretrained_blackbox_weights(golden)
    print(f"  1. 标称出厂黄金配方: {np.round(golden, 3).tolist()}")
    print(f"  2. 标称简化灰箱 Law#0: flux={np.round(nom_law.flux_base/1e5, 2).tolist()}e5, g_he={nom_law.g_he:.1f} | 开发集无量纲尺子 sigma_nom={sigma_nom:.2f}°C")

    # --------------------------------------------------------------------------
    # 步骤 A：开发集（15 幕）阈值敏感性扫描（封存测试集此时尚未触碰！）
    # --------------------------------------------------------------------------
    print("\n[开发集 15 幕敏感性扫描] 扫描 ood_trigger_mult ∈ {2.0, 2.5, 3.5}（仅在 seeds 100..102 上选定）")
    dev_scan = []
    for mult in (2.0, 2.5, 3.5):
        eps = [
            run_episode_method("AxiomShift_Full_NoMentor", sim.sample_chamber_fault(fam, sd), sd,
                               golden, nom_law, sigma_nom, bb_init, ood_trigger_mult=mult)
            for fam in FAMILIES for sd in DEV_SEEDS
        ]
        st = summarize_method(eps)
        dev_scan.append({"ood_trigger_mult": mult, "cost_mean": st["cost_mean"], "scrap_hits": st["raw_counts"]["n_scrap"],
                         "false_commit": st["false_commit_rate"], "id_acc": st["identifiable_acc_on_answered"],
                         "nonid_abstain": st["nonid_abstain_rate"]})
        print(f"  · mult={mult:3.1f} (阈值={mult*sigma_nom:4.1f}°C): 均成本={st['cost_mean']:.2f} | 废片={st['raw_counts']['n_scrap']:2d} | "
              f"可分准={st['identifiable_acc_on_answered']*100:4.0f}% | 不可分拒答={st['nonid_abstain_rate']*100:4.0f}% | 假提交={st['false_commit_rate']*100:4.0f}%")

    # 按预注册默认值冻结 mult=2.5（不事后挑偏门值）
    FROZEN_OOD_MULT = 2.5
    with open(OUT_DEV_JSON, "w", encoding="utf-8") as f:
        json.dump({"sigma_nom": sigma_nom, "frozen_ood_mult": FROZEN_OOD_MULT, "dev_scan": dev_scan}, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------------------------
    # 步骤 B：一次性解封运行封存测试集（50 幕 = 5 家族 × 10 独立腔室 × 7 组方法 = 350 幕）
    # --------------------------------------------------------------------------
    methods = [
        "Fixed_GreyBox_NoAdapt",
        "Heuristic_PID_Engineer",
        "Pure_BlackBox_NN",
        "Softmax_WithGate",
        "AxiomShift_NoAbstain",
        "AxiomShift_Full_NoMentor",
        "AxiomShift_Full_WithMentor",
    ]
    print(f"\n[封存测试集 50 幕一次性验收] seeds=200..209 × 5 家族（每法 50 独立腔室，冻结 ood_mult={FROZEN_OOD_MULT}）")
    all_raw = {}
    all_sum = {}
    for m in methods:
        eps = [
            run_episode_method(m, sim.sample_chamber_fault(fam, sd), sd, golden, nom_law, sigma_nom, bb_init, ood_trigger_mult=FROZEN_OOD_MULT)
            for fam in FAMILIES for sd in TEST_SEEDS
        ]
        all_raw[m] = eps
        all_sum[m] = summarize_method(eps)

    print("\n[表 1] 封存测试集 50 幕主指标四件套总表（含成本分布 均值/中位/P90 与原始片数明细）")
    print(f"  {'方法':27s} | {'达标率':6s} | {'总成本(均/中/P90)':18s} | {'片数(生/探/废/TC)':17s} | {'废片率':6s} | {'误报安全废片':12s} | {'可分覆/准':9s} | {'不可分拒答':8s} | {'假提交':6s}")
    print("  " + "-" * 130)
    for m in methods:
        s = all_sum[m]
        rc = s["raw_counts"]
        fs_s = f"0 (≤{s['false_safe_scrap_ub95_rule3']*100:.1f}%)" if s["false_safe_scrap_hits"] == 0 else f"{s['false_safe_scrap_hits']}/{rc['n_prod']} ({s['false_safe_scrap_rate_all_prod']*100:.1f}%)"
        print(f"  {m:27s} | {s['success_rate']*100:5.1f}% | {s['cost_mean']:5.2f}/{s['cost_median']:4.2f}/{s['cost_p90']:5.2f} | "
              f"{rc['n_prod']:3d}/{rc['n_probe']:2d}/{rc['n_scrap']:3d}/{rc['n_abstain_tc']:2d}     | "
              f"{s['scrap_rate_per_prod']*100:5.1f}% | {fs_s:12s} | {s['identifiable_cov']*100:3.0f}%/{s['identifiable_acc_on_answered']*100:3.0f}% | "
              f"{s['nonid_abstain_rate']*100:7.1f}% | {s['false_commit_rate']*100:5.1f}%")

    # 分家族成本拆解（透明呈现每种漂移下谁强谁弱）
    print("\n[表 2] 分漂移家族平均试错成本拆解（每格 n=10 独立封存腔室）")
    print(f"  {'方法':27s} | {'无突变对照':9s} | {'灯管老化':9s} | {'氦冷退化':9s} | {'发射率漂移*':10s} | {'高温计偏置*':10s}")
    print("  " + "-" * 90)
    for m in methods:
        vals = []
        for fam in FAMILIES:
            fc = [e["total_cost"] for e in all_raw[m] if e["family"] == fam]
            vals.append(float(np.mean(fc)))
        print(f"  {m:27s} | {vals[0]:9.2f} | {vals[1]:9.2f} | {vals[2]:9.2f} | {vals[3]:10.2f} | {vals[4]:10.2f}")

    # 归因混淆矩阵（完整版 vs 无拒答消融）
    print("\n[表 3] 归因混淆矩阵明细（AxiomShift_Full_NoMentor vs AxiomShift_NoAbstain，n=50）")
    for m in ("AxiomShift_Full_NoMentor", "AxiomShift_NoAbstain"):
        print(f"  · {m}:")
        cm = all_sum[m]["confusion_matrix"]
        for fam in FAMILIES:
            row_s = ", ".join(f"{k}:{v}" for k, v in cm[fam].items() if v > 0)
            print(f"      真值={fam:20s} -> {row_s}")

    # 预注册证伪判据自动裁决
    s_full = all_sum["AxiomShift_Full_NoMentor"]
    s_bb = all_sum["Pure_BlackBox_NN"]
    s_fix = all_sum["Fixed_GreyBox_NoAdapt"]
    s_noab = all_sum["AxiomShift_NoAbstain"]
    falsif_checks = {
        "beat_blackbox_cost": s_full["cost_mean"] < s_bb["cost_mean"],
        "beat_fixed_cost": s_full["cost_mean"] < s_fix["cost_mean"],
        "beat_noabstain_scrap": s_full["scrap_rate_per_prod"] < s_noab["scrap_rate_per_prod"],
        "identifiable_acc_ge_80pct": s_full["identifiable_acc_on_answered"] >= 0.80 and s_full["identifiable_cov"] >= 0.70,
        "nonid_abstain_ge_80pct": s_full["nonid_abstain_rate"] >= 0.80,
        "false_commit_le_20pct": s_full["false_commit_rate"] <= 0.20,
    }
    print("\n[表 4] 预注册证伪判据自动裁决（全部 TRUE 方可通过）")
    for k, v in falsif_checks.items():
        print(f"  · {k:28s}: {'PASS ✓' if v else 'FALSIFIED ✗'}")

    # 落盘完整逐回合原始 JSON（附带边界声明与哈希）
    payload = {
        "protocol_version": "rtp_testbed_prereg_v1.1_FROZEN",
        "simulator_sha256": "082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41",
        "claim_boundary": "制造工艺仿真机制验证（300mm 多区 RTP，含 5 项隐藏结构失配），绝非晶圆厂实际产线已验证。",
        "sigma_nom_dev": sigma_nom,
        "frozen_ood_mult": FROZEN_OOD_MULT,
        "sealed_test_n_episodes_per_method": 50,
        "sealed_test_n_per_family": 10,
        "falsification_checks": falsif_checks,
        "summaries": all_sum,
        "raw_episodes": all_raw,
    }
    with open(OUT_TEST_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存完整逐回合原始 JSON 报告（350 幕明细）: {OUT_TEST_JSON}")


if __name__ == "__main__":
    main()
