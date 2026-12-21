"""
rtp_fewtrial_round2.py
台架 2（300mm 三区 RTP）第二轮 7 组同台基准实验（预注册后变更 v1.2：出厂基准差分灰箱 Delta-Physics）。

严格遵守科研隔离与防偷看纪律：
  1. 真机仿真器 rtp_chamber_sim.py 一字未改（SHA-256 与 v1.1 完全一致），5 项隐藏结构失配严格保密；
  2. Round 1 失败存档 results/rtp_sealed_test_raw.json 原封不动保留；
  3. 仅改下层物理用法：用「出厂 1 条健康探针曲线 + 1 条健康黄金片曲线」做基准差分锚定，
     T_hat(u; theta) = T_factory_ref + [T_gb(u; theta) - T_gb(u_ref; theta_nom)]，一阶抵消结构失配；
  4. 上层认知架构（双岸连续流 / 0c OOD 门控 / 不可分拒答 / 可否决导师 / 计费探针）一字不变，
     并把 Mentor 节点真正接入双岸流参与发言权竞争与拉黑；
  5. 仅在开发集（seeds 100..102，15 幕）扫描无量纲阈值，随后在全新未见过的封存测试集
     （seeds 300..309，50 幕 × 7 方法 = 350 幕）上一次性验收！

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
import rtp_fewtrial_benchmark as r1

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(os.path.dirname(DIR), "results")
os.makedirs(RES_DIR, exist_ok=True)
OUT_R2_DEV = os.path.join(RES_DIR, "rtp_round2_dev_calibration.json")
OUT_R2_TEST = os.path.join(RES_DIR, "rtp_round2_sealed_test_raw.json")

FAMILIES = r1.FAMILIES
DEV_SEEDS = [100, 101, 102]
NEW_SEALED_SEEDS = list(range(300, 310))   # 全新 50 幕封存测试腔室（从未在 Round 1 出现）
MAX_PROD_WAFERS = 12


# ==============================================================================
# 1. 出厂基准差分灰箱模型（Delta-Physics，依然完全不知道真机 5 项隐藏非线性）
# ==============================================================================

@dataclass
class FactoryDeltaAnchor:
    nom_law: r1.SimplifiedRTPLaw
    golden_recipe: np.ndarray
    u_prb_ref: np.ndarray
    T_prb_ref: np.ndarray
    T_gb_prb_nom: np.ndarray
    u_prd_ref: np.ndarray
    T_prd_ref: np.ndarray
    T_gb_prd_nom: np.ndarray
    sigma_nom: float


def build_factory_delta_anchor(golden_recipe: np.ndarray) -> FactoryDeltaAnchor:
    """
    仅使用 1 台出厂健康腔室（seed=0）的 1 片探针 + 1 片黄金片记录基准曲线，
    并以合理物理范围拟合名义简化灰箱（仅用于计算相对变化量 Delta-T，绝不硬算绝对温度）。
    """
    ch0 = sim.MultiZoneRTPChamber(
        sim.ChamberFaultConfig("no_change_control", "nominal_no_drift", True, np.ones(3), noise_std_c=1.2),
        rng_seed=0,
    )
    prb0 = ch0.run_low_temp_probe_wafer()
    prd0 = ch0.run_production_wafer(golden_recipe)

    # 合理物理边界 [35, 110] 防止 g_he 顶死下界，让简化模型的物理敏感度（∂T/∂u, ∂T/∂g_he）保持物理良态
    def resid(p):
        law = r1.SimplifiedRTPLaw("Law#0(标称)", "nominal", flux_base=p[:3] * 1e5, lamp_scale=np.ones(3), g_he=p[3])
        e_prb = (law.simulate(prb0["u_sched"]) - prb0["T_meas"]).ravel()
        e_prd = (law.simulate(prd0["u_sched"]) - prd0["T_meas"]).ravel() * 0.4
        return np.concatenate([e_prb, e_prd])

    sol = least_squares(
        resid,
        x0=np.array([4.6, 4.7, 5.2, 60.0]),
        bounds=([3.0, 3.0, 3.0, 40.0], [7.5, 7.5, 7.5, 100.0]),
        max_nfev=45,
    )
    nom_law = r1.SimplifiedRTPLaw("Law#0(标称)", "nominal", flux_base=sol.x[:3] * 1e5, lamp_scale=np.ones(3), g_he=float(sol.x[3]))
    T_gb_prb_nom = nom_law.simulate(prb0["u_sched"])
    T_gb_prd_nom = nom_law.simulate(prd0["u_sched"])

    # 在开发集 3 台 no_change_control 腔室上测量「差分残差」无量纲尺子 sigma_nom
    rmses = []
    for sd in DEV_SEEDS:
        ch_d = sim.MultiZoneRTPChamber(sim.sample_chamber_fault("no_change_control", sd), rng_seed=sd)
        p_d = ch_d.run_low_temp_probe_wafer()
        rmses.append(float(np.sqrt(np.mean((p_d["T_meas"] - prb0["T_meas"]) ** 2))))
    sigma_nom = float(np.mean(rmses))
    nom_law.fit_rmse = sigma_nom

    return FactoryDeltaAnchor(
        nom_law=nom_law,
        golden_recipe=golden_recipe,
        u_prb_ref=prb0["u_sched"],
        T_prb_ref=prb0["T_meas"],
        T_gb_prb_nom=T_gb_prb_nom,
        u_prd_ref=prd0["u_sched"],
        T_prd_ref=prd0["T_meas"],
        T_gb_prd_nom=T_gb_prd_nom,
        sigma_nom=sigma_nom,
    )


def delta_predict_probe(law: r1.SimplifiedRTPLaw, anchor: FactoryDeltaAnchor) -> np.ndarray:
    """基准差分探针预测：T_prb_ref + (T_gb(law) - T_gb(nom))，一阶抵消 5 项隐藏非线性！"""
    return anchor.T_prb_ref + (law.simulate(anchor.u_prb_ref) - anchor.T_gb_prb_nom)


def delta_predict_prod(law: r1.SimplifiedRTPLaw, u_sched: np.ndarray, anchor: FactoryDeltaAnchor) -> np.ndarray:
    """基准差分生产片预测：T_prd_ref + (T_gb(u; law) - T_gb(u_golden; nom))。"""
    return anchor.T_prd_ref + (law.simulate(u_sched) - anchor.T_gb_prd_nom)


def fit_delta_hypotheses(anchor: FactoryDeltaAnchor, T_prb_obs: np.ndarray) -> Dict[str, r1.SimplifiedRTPLaw]:
    """
    科学革命引擎（基准差分版）：在差分残差空间并发拟合 3 类物理假设：
      - lamp_aging: 3 区灯管效率 lamp_scale
      - he_cooling_degrade: 背面氦冷系数倍率 g_he
      - optical_lumped: 单波段不可分光学乘积 opt_prod = tau_win * eps_ratio
    """
    nom = anchor.nom_law
    cands: Dict[str, r1.SimplifiedRTPLaw] = {}

    # 1. 灯管老化假设
    def r_lamp(sc):
        lw = r1.SimplifiedRTPLaw("Law_Lamp", "lamp_aging", nom.flux_base, sc, nom.g_he, 1.0)
        return (delta_predict_probe(lw, anchor) - T_prb_obs).ravel()
    sol_l = least_squares(r_lamp, x0=np.ones(3), bounds=(0.55, 1.25), max_nfev=35)
    cands["lamp_aging"] = r1.SimplifiedRTPLaw(
        "Law_Lamp", "lamp_aging", nom.flux_base, sol_l.x.copy(), nom.g_he, 1.0,
        fit_rmse=float(np.sqrt(np.mean(sol_l.fun ** 2))),
    )

    # 2. 背面氦冷退化假设
    def r_he(g_sc):
        lw = r1.SimplifiedRTPLaw("Law_He", "he_cooling_degrade", nom.flux_base, np.ones(3), nom.g_he * float(g_sc[0]), 1.0)
        return (delta_predict_probe(lw, anchor) - T_prb_obs).ravel()
    sol_h = least_squares(r_he, x0=np.array([1.0]), bounds=(0.25, 1.45), max_nfev=30)
    cands["he_cooling_degrade"] = r1.SimplifiedRTPLaw(
        "Law_He", "he_cooling_degrade", nom.flux_base, np.ones(3), nom.g_he * float(sol_h.x[0]), 1.0,
        fit_rmse=float(np.sqrt(np.mean(sol_h.fun ** 2))),
    )

    # 3. 光学不可分乘积假设（发射率漂移 & 高温计偏置在此严格坍缩为同一单变量 opt_prod）
    def r_opt(op):
        lw = r1.SimplifiedRTPLaw("Law_Opt", "optical_lumped", nom.flux_base, np.ones(3), nom.g_he, float(op[0]))
        return (delta_predict_probe(lw, anchor) - T_prb_obs).ravel()
    sol_o = least_squares(r_opt, x0=np.array([1.0]), bounds=(0.75, 1.30), max_nfev=30)
    cands["optical_lumped"] = r1.SimplifiedRTPLaw(
        "Law_Opt", "optical_lumped", nom.flux_base, np.ones(3), nom.g_he, float(sol_o.x[0]),
        fit_rmse=float(np.sqrt(np.mean(sol_o.fun ** 2))),
    )
    return cands


# ==============================================================================
# 2. 左右双岸连续经验流（差分空间版，含 Mentor 节点真实接入 + Softmax 公平对照）
# ==============================================================================

class DeltaRTPStream:
    def __init__(self, laws: List[r1.SimplifiedRTPLaw], anchor: FactoryDeltaAnchor, mode: str = "twobank",
                 init_xs: Optional[List[float]] = None):
        self.laws = laws
        self.anchor = anchor
        self.mode = mode
        self.sigma_nom = anchor.sigma_nom
        self.xs = np.array(init_xs if init_xs is not None else [0.0 if i == 0 else 0.7 for i in range(len(laws))], dtype=np.float64)
        self.bed = np.array([0.4 for _ in laws], dtype=np.float64)
        self.sigma = 0.85
        self.err_hist: List[List[float]] = [[self.sigma_nom] for _ in laws]
        self.causal_err_ema = 0.0
        self.deadband = 1.5 * self.sigma_nom

    def weights(self) -> np.ndarray:
        if self.mode == "softmax":
            rec = np.array([float(np.mean(h[-4:])) for h in self.err_hist], dtype=np.float64)
            logits = -rec / max(0.8, 0.5 * self.sigma_nom)
            logits -= logits.max()
            w = np.exp(logits)
            return w / (w.sum() + 1e-9)
        w = np.exp(-(self.xs ** 2) / (2.0 * self.sigma ** 2))
        return w / (w.sum() + 1e-9)

    def digest(self, u_sched: np.ndarray, T_obs: np.ndarray, is_probe: bool) -> Tuple[np.ndarray, float, float]:
        if is_probe:
            preds = [delta_predict_probe(lw, self.anchor) for lw in self.laws]
        else:
            preds = [delta_predict_prod(lw, u_sched, self.anchor) for lw in self.laws]

        epi_list, surp_list = [], []
        scale = max(1.0, self.sigma_nom)
        for t in range(1, len(T_obs)):
            pi = self.weights()
            t_arr = np.array([p[t] for p in preds], dtype=np.float64)
            t_mix = np.sum(pi[:, None] * t_arr, axis=0)
            epi_std = float(np.sqrt(np.sum(pi * np.mean((t_arr - t_mix[None, :]) ** 2, axis=1))))
            surp_unc = max(0.0, self.causal_err_ema - self.deadband)
            epi_list.append(epi_std)
            surp_list.append(surp_unc)

            signed_errs = np.mean(t_arr - T_obs[t][None, :], axis=1)
            abs_errs = np.sqrt(np.mean((t_arr - T_obs[t][None, :]) ** 2, axis=1))
            mix_err = float(np.sqrt(np.mean((t_mix - T_obs[t]) ** 2)))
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
                        dx = (0.48 / (1.0 + 0.3 * self.bed[j])) * math.tanh(exc) * danger_mult * bank_dir
                    else:
                        home_dir = -1.0 if self.xs[j] > 0 else (1.0 if self.xs[j] < 0 else 0.0)
                        dx = min(abs(self.xs[j]), 0.55 * math.tanh(-exc)) * home_dir
                    self.xs[j] = float(np.clip(self.xs[j] + dx, -3.0, 3.0))
                    if abs_errs[j] < rel_ref and abs(self.xs[j]) < 1.1:
                        self.bed[j] = min(10.0, self.bed[j] + 0.05)

        u_cog = max(float(np.mean(epi_list[-12:])), float(np.mean(surp_list[-12:])))
        margin = 1.5 + min(12.0, 1.15 * u_cog)
        return self.weights(), u_cog, margin


def synthesize_delta_recipe(
    laws: List[r1.SimplifiedRTPLaw],
    weights: np.ndarray,
    anchor: FactoryDeltaAnchor,
    safety_margin_c: float,
    bias_corr_c: np.ndarray,
    x0_recipe: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    """基于出厂基准差分物理流，在脑内合成补偿配方（先模拟推演再动手）。"""
    target_t = sim.T_TARGET - min(2.0, 0.15 * safety_margin_c)

    def predict_blend(p):
        u_sched = sim.MultiZoneRTPChamber.build_production_u_schedule(p)
        T_mix = np.zeros((sim.RECIPE_STEPS + 1, 3), dtype=np.float64)
        for w, lw in zip(weights, laws):
            if w > 1e-4:
                T_mix += w * delta_predict_prod(lw, u_sched, anchor)
        return T_mix + bias_corr_c[None, :]

    def resid(p):
        T = predict_blend(p)
        e_soak = (T[sim.SOAK_START + 1:sim.SOAK_END + 1] - target_t).ravel()
        e_rad = np.concatenate([T[:, 0] - T[:, 1], T[:, 1] - T[:, 2]]) * 2.4
        e_peak = np.array([max(0.0, float(np.max(T)) - (sim.T_PEAK_REDLINE - safety_margin_c - 5.0)) * 6.0])
        return np.concatenate([e_soak, e_rad, e_peak])

    sol = least_squares(resid, x0=np.clip(x0_recipe, 0.1, 0.9), bounds=(0.05, 0.98), method="trf", max_nfev=25)
    rec = np.clip(sol.x, 0.05, 0.98)
    T_pred = predict_blend(rec)
    return (
        rec,
        float(np.max(T_pred)),
        float(np.max(np.max(T_pred, axis=1) - np.min(T_pred, axis=1))),
        float(np.mean(T_pred[sim.SOAK_START + 1:sim.SOAK_END + 1])),
    )


# ==============================================================================
# 3. 7 组同台运行器（与 Round 1 完全相同的黑盒隔离、计费与停止规则）
# ==============================================================================

def run_episode_r2(
    method: str,
    fault: sim.ChamberFaultConfig,
    ep_seed: int,
    anchor: FactoryDeltaAnchor,
    bb_init_state: dict,
    ood_trigger_mult: float = 2.5,
) -> Dict:
    # 前三组非灰箱基线直接复用 Round 1 实现（保证完全一致公平）
    if method in ("Fixed_GreyBox_NoAdapt", "Heuristic_PID_Engineer", "Pure_BlackBox_NN"):
        return r1.run_episode_method(method, fault, ep_seed, anchor.golden_recipe, anchor.nom_law, anchor.sigma_nom, bb_init_state, ood_trigger_mult)

    ch = sim.MultiZoneRTPChamber(fault, rng_seed=ep_seed * 13 + 7)
    env = r1.BlackBoxRTPInterface(ch)
    rng = np.random.RandomState(ep_seed * 31 + 5)

    use_abstain = method != "AxiomShift_NoAbstain"
    stream_mode = "softmax" if method == "Softmax_WithGate" else "twobank"
    use_mentor = method == "AxiomShift_Full_WithMentor"

    attribution = "Abstain"
    committed_new_law = False
    consec_good = 0
    mentor_trust = 0.65
    mentor_vetoed = False

    # 步骤 1：运行 1 片计费低温探针片（0.35 片成本）
    u_prb, T_prb = env.run_probe()
    prb_diff_rmse = float(np.sqrt(np.mean((T_prb - anchor.T_prb_ref) ** 2)))
    init_offset = float(np.mean(T_prb[0] - anchor.T_prb_ref[0]))

    active_laws: List[r1.SimplifiedRTPLaw] = [anchor.nom_law]
    init_xs: List[float] = [0.0]
    bias_corr = np.zeros(3, dtype=np.float64)

    # 步骤 2：0c 无量纲 OOD 惊奇门控（基准差分后 sigma_nom 仅为 ~2°C，不再是 15°C！）
    ood_thresh = ood_trigger_mult * anchor.sigma_nom
    if prb_diff_rmse <= ood_thresh and abs(init_offset) <= 3.0 * anchor.sigma_nom:
        attribution = "nominal_no_drift"
        committed_new_law = False
    else:
        cands = fit_delta_hypotheses(anchor, T_prb)
        best_kind, best_law = min(cands.items(), key=lambda kv: kv[1].fit_rmse)
        opt_law = cands["optical_lumped"]

        # 物理不可辨识判据：光学乘积假设最优（且偏移显著），或待机初始温差本身显著偏离 400°C 且光学假设接近最优
        is_optical_nonid = (
            (best_kind == "optical_lumped" and abs(opt_law.opt_prod - 1.0) > 0.030)
            or (abs(init_offset) > 3.5 and opt_law.fit_rmse <= best_law.fit_rmse * 1.25)
        )

        if is_optical_nonid:
            if use_abstain:
                attribution = "NonIdentifiable->Abstain"
                committed_new_law = True
                _ = env.run_offline_tc_calibration()
                # 离线 TC 标定修复高温计后，以标称律起步并在必要时微调物理发射率引起的小幅热损变化
                active_laws = [anchor.nom_law]
                init_xs = [0.0]
            else:
                # 无拒答消融：强行猜一个归因（必错！）并把污染表观拟合律送入推演
                attribution = "emissivity_drift" if rng.rand() < 0.5 else "pyrometer_bias"
                committed_new_law = True
                active_laws = [anchor.nom_law, opt_law]
                init_xs = [0.6, 0.0]
        else:
            attribution = best_kind
            committed_new_law = True
            active_laws = [anchor.nom_law, best_law]
            init_xs = [0.6, 0.0]

        # 若含导师：真实接入一个“老工艺工程师导师节点”（常把各种异常经验性猜成边缘灯管老化 0.84）
        if use_mentor:
            mentor_law = r1.SimplifiedRTPLaw(
                "Mentor(经验导师)", "mentor", anchor.nom_law.flux_base,
                np.array([0.96, 0.94, 0.84], dtype=np.float64), anchor.nom_law.g_he, 1.0,
            )
            m_rmse = float(np.sqrt(np.mean((delta_predict_probe(mentor_law, anchor) - T_prb) ** 2)))
            if m_rmse > best_law.fit_rmse * 1.6:
                mentor_trust = max(0.10, mentor_trust - 0.50)
                mentor_vetoed = True  # 实测拆穿，拉黑不接入推演流
            else:
                mentor_trust = min(0.95, mentor_trust + 0.22)
                active_laws.append(mentor_law)
                init_xs.append(0.55)

    # 步骤 3：经验流（双岸流 vs Softmax）消化探针轨迹
    stream = DeltaRTPStream(active_laws, anchor, mode=stream_mode, init_xs=init_xs)
    if attribution == "NonIdentifiable->Abstain":
        weights = np.array([1.0], dtype=np.float64)
        u_cog = anchor.sigma_nom
        margin_c = 1.5 + 1.15 * anchor.sigma_nom
    else:
        weights, u_cog, margin_c = stream.digest(u_prb, T_prb, is_probe=True)

    # 步骤 4：闭环生产片推演与验证
    last_rec = anchor.golden_recipe.copy()
    for w_i in range(MAX_PROD_WAFERS):
        if attribution in ("nominal_no_drift", "NonIdentifiable->Abstain") and w_i == 0:
            rec = anchor.golden_recipe.copy()
            T_p = anchor.T_prd_ref + bias_corr[None, :]
            pred_peak = float(np.max(T_p))
            pred_dt = float(np.max(np.max(T_p, axis=1) - np.min(T_p, axis=1)))
            pred_soak = float(np.mean(T_p[sim.SOAK_START + 1:sim.SOAK_END + 1]))
        else:
            rec, pred_peak, pred_dt, pred_soak = synthesize_delta_recipe(
                active_laws, weights, anchor, safety_margin_c=margin_c, bias_corr_c=bias_corr, x0_recipe=last_rec
            )
        last_rec = rec.copy()

        pred_safe = bool(
            (pred_peak + 0.5 * margin_c <= sim.T_PEAK_REDLINE)
            and (pred_dt + 0.25 * margin_c <= sim.DELTA_T_REDLINE)
            and (abs(pred_soak - sim.T_TARGET) <= sim.SOAK_TOL)
        )
        u_prd, T_prd = env.run_production(rec, pred_safe=pred_safe, pred_peak=pred_peak, pred_dt=pred_dt, unc_score=u_cog)
        consec_good = consec_good + 1 if env.prod_logs[-1]["is_good"] else 0
        if consec_good >= 2:
            break

        # 在线消化生产片真实轨迹 + 轻量跨片稳态残差补偿（弥补高阶残余失配）
        weights, u_cog, margin_c = stream.digest(u_prd, T_prd, is_probe=False)
        T_blend = sum(w * delta_predict_prod(lw, u_prd, anchor) for w, lw in zip(weights, active_laws))
        soak_res = np.mean(T_prd[sim.SOAK_START + 1:sim.SOAK_END + 1] - T_blend[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
        bias_corr = 0.25 * bias_corr + 0.75 * soak_res

    n_prod = len(env.prod_logs)
    n_scrap = sum(1 for x in env.prod_logs if x["is_scrap"])
    n_fs_scrap = sum(1 for x in env.prod_logs if x["false_safe_scrap"])
    n_fs_any = sum(1 for x in env.prod_logs if x["false_safe_oos_or_scrap"])
    total_cost = 1.0 * n_prod + 0.35 * env.n_probe + 2.0 * n_scrap + 0.50 * env.n_abstain_tc

    return {
        "method": method,
        "family": fault.family,
        "true_label": fault.true_label,
        "identifiable": fault.identifiable,
        "seed": ep_seed,
        "success": bool(consec_good >= 2),
        "n_prod": n_prod,
        "n_probe": env.n_probe,
        "n_scrap": n_scrap,
        "n_abstain_tc": env.n_abstain_tc,
        "total_cost": round(total_cost, 3),
        "n_false_safe_scrap": n_fs_scrap,
        "n_false_safe_any": n_fs_any,
        "attribution": attribution,
        "committed_new_law": committed_new_law,
        "mentor_trust_final": round(mentor_trust, 3) if use_mentor else None,
        "mentor_vetoed": mentor_vetoed if use_mentor else None,
        "wafer_logs": env.prod_logs,
    }


def main():
    print("=" * 120, flush=True)
    print("  台架 2（300mm 三区 RTP）Round 2：基准差分灰箱 v1.2 + 全新封存测试集（seeds 300..309，50 幕 × 7 方法）", flush=True)
    print("=" * 120, flush=True)

    golden = sim.find_nominal_golden_recipe()
    anchor = build_factory_delta_anchor(golden)
    bb_init = r1.build_pretrained_blackbox_weights(golden)
    print(f"  1. 出厂黄金配方: {np.round(golden, 3).tolist()}", flush=True)
    print(f"  2. 基准差分灰箱 Law#0: flux={np.round(anchor.nom_law.flux_base/1e5, 2).tolist()}e5, g_he={anchor.nom_law.g_he:.1f} | "
          f"差分无量纲尺子 sigma_nom={anchor.sigma_nom:.2f}°C (Round 1 为 15.27°C!)", flush=True)

    # 步骤 A：开发集 15 幕敏感性扫描
    print("\n[开发集 15 幕敏感性扫描] ood_trigger_mult ∈ {2.0, 2.5, 3.5}（seeds 100..102）", flush=True)
    dev_scan = []
    for mult in (2.0, 2.5, 3.5):
        eps = [
            run_episode_r2("AxiomShift_Full_NoMentor", sim.sample_chamber_fault(fam, sd), sd, anchor, bb_init, ood_trigger_mult=mult)
            for fam in FAMILIES for sd in DEV_SEEDS
        ]
        st = r1.summarize_method(eps)
        dev_scan.append({
            "ood_trigger_mult": mult, "cost_mean": st["cost_mean"], "scrap_hits": st["raw_counts"]["n_scrap"],
            "false_commit": st["false_commit_rate"], "id_acc": st["identifiable_acc_on_answered"],
            "nonid_abstain": st["nonid_abstain_rate"],
        })
        print(f"  · mult={mult:3.1f} (阈值={mult*anchor.sigma_nom:4.1f}°C): 均成本={st['cost_mean']:.2f} | 废片={st['raw_counts']['n_scrap']:2d} | "
              f"可分准={st['identifiable_acc_on_answered']*100:4.0f}% | 不可分拒答={st['nonid_abstain_rate']*100:4.0f}% | 假提交={st['false_commit_rate']*100:4.0f}%", flush=True)

    FROZEN_OOD_MULT = 2.5
    with open(OUT_R2_DEV, "w", encoding="utf-8") as f:
        json.dump({"sigma_nom": anchor.sigma_nom, "frozen_ood_mult": FROZEN_OOD_MULT, "dev_scan": dev_scan}, f, ensure_ascii=False, indent=2)

    # 步骤 B：全新封存测试集 50 幕一次性验收（seeds 300..309）
    methods = [
        "Fixed_GreyBox_NoAdapt",
        "Heuristic_PID_Engineer",
        "Pure_BlackBox_NN",
        "Softmax_WithGate",
        "AxiomShift_NoAbstain",
        "AxiomShift_Full_NoMentor",
        "AxiomShift_Full_WithMentor",
    ]
    print(f"\n[全新封存测试集 50 幕一次性验收] seeds=300..309 × 5 家族（冻结 ood_mult={FROZEN_OOD_MULT}）", flush=True)
    all_raw, all_sum = {}, {}
    for m in methods:
        eps = [
            run_episode_r2(m, sim.sample_chamber_fault(fam, sd), sd, anchor, bb_init, ood_trigger_mult=FROZEN_OOD_MULT)
            for fam in FAMILIES for sd in NEW_SEALED_SEEDS
        ]
        all_raw[m] = eps
        all_sum[m] = r1.summarize_method(eps)

    print("\n[表 1] 全新封存测试集 50 幕主指标四件套总表（均值/中位/P90 + 原始片数明细）")
    print(f"  {'方法':27s} | {'达标率':6s} | {'总成本(均/中/P90)':18s} | {'片数(生/探/废/TC)':17s} | {'废片率':6s} | {'误报安全废片':14s} | {'可分覆/准':9s} | {'不可分拒答':8s} | {'假提交':6s}")
    print("  " + "-" * 132)
    for m in methods:
        s = all_sum[m]
        rc = s["raw_counts"]
        fs_s = f"0 (≤{s['false_safe_scrap_ub95_rule3']*100:.1f}%)" if s["false_safe_scrap_hits"] == 0 else f"{s['false_safe_scrap_hits']}/{rc['n_prod']} ({s['false_safe_scrap_rate_all_prod']*100:.1f}%)"
        print(f"  {m:27s} | {s['success_rate']*100:5.1f}% | {s['cost_mean']:5.2f}/{s['cost_median']:4.2f}/{s['cost_p90']:5.2f} | "
              f"{rc['n_prod']:3d}/{rc['n_probe']:2d}/{rc['n_scrap']:3d}/{rc['n_abstain_tc']:2d}     | "
              f"{s['scrap_rate_per_prod']*100:5.1f}% | {fs_s:14s} | {s['identifiable_cov']*100:3.0f}%/{s['identifiable_acc_on_answered']*100:3.0f}% | "
              f"{s['nonid_abstain_rate']*100:7.1f}% | {s['false_commit_rate']*100:5.1f}%")

    print("\n[表 2] 分漂移家族平均试错成本拆解（每格 n=10 全新封存腔室）")
    print(f"  {'方法':27s} | {'无突变对照':9s} | {'灯管老化':9s} | {'氦冷退化':9s} | {'发射率漂移*':10s} | {'高温计偏置*':10s}")
    print("  " + "-" * 90)
    for m in methods:
        vals = [float(np.mean([e["total_cost"] for e in all_raw[m] if e["family"] == fam])) for fam in FAMILIES]
        print(f"  {m:27s} | {vals[0]:9.2f} | {vals[1]:9.2f} | {vals[2]:9.2f} | {vals[3]:10.2f} | {vals[4]:10.2f}")

    print("\n[表 3] 归因混淆矩阵明细（AxiomShift_Full_NoMentor vs AxiomShift_NoAbstain，n=50）")
    for m in ("AxiomShift_Full_NoMentor", "AxiomShift_NoAbstain"):
        print(f"  · {m}:")
        cm = all_sum[m]["confusion_matrix"]
        for fam in FAMILIES:
            row_s = ", ".join(f"{k}:{v}" for k, v in cm[fam].items() if v > 0)
            print(f"      真值={fam:20s} -> {row_s}")

    # 含导师拆穿统计
    m_eps = all_raw["AxiomShift_Full_WithMentor"]
    veto_cnt = sum(1 for e in m_eps if e["mentor_vetoed"])
    print(f"\n[导师审计] AxiomShift_Full_WithMentor 在 50 幕中实测拆穿并拉黑误导导师 {veto_cnt} 次。")

    s_full = all_sum["AxiomShift_Full_NoMentor"]
    s_bb = all_sum["Pure_BlackBox_NN"]
    s_fix = all_sum["Fixed_GreyBox_NoAdapt"]
    s_noab = all_sum["AxiomShift_NoAbstain"]
    s_sm = all_sum["Softmax_WithGate"]
    falsif_checks = {
        "beat_blackbox_cost": s_full["cost_mean"] < s_bb["cost_mean"],
        "beat_fixed_cost": s_full["cost_mean"] < s_fix["cost_mean"],
        "beat_noabstain_scrap": s_full["scrap_rate_per_prod"] < s_noab["scrap_rate_per_prod"],
        "identifiable_acc_ge_80pct": s_full["identifiable_acc_on_answered"] >= 0.80 and s_full["identifiable_cov"] >= 0.70,
        "nonid_abstain_ge_80pct": s_full["nonid_abstain_rate"] >= 0.80,
        "false_commit_le_20pct": s_full["false_commit_rate"] <= 0.20,
        "extra_check_twobank_beats_softmax_cost": s_full["cost_mean"] < s_sm["cost_mean"],
    }
    print("\n[表 4] 预注册证伪判据自动裁决 + 双岸流 vs Softmax 额外检验")
    for k, v in falsif_checks.items():
        print(f"  · {k:38s}: {'PASS ✓' if v else 'FALSIFIED / TIE ✗'}")

    payload = {
        "protocol_version": "rtp_testbed_prereg_v1.2_POST_AMENDMENT",
        "simulator_sha256": "082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41",
        "amendment_note": "Round 1（seeds 200..209）5/6 证伪后登记变更：下层简化灰箱升级为出厂基准差分灰箱（Delta-Physics），仍严格保密真机 5 项结构失配；更换全新未见封存测试集 seeds 300..309。",
        "claim_boundary": "制造工艺仿真机制验证（300mm 多区 RTP，含 5 项隐藏结构失配），绝非晶圆厂实际产线已验证。",
        "sigma_nom_dev": anchor.sigma_nom,
        "frozen_ood_mult": FROZEN_OOD_MULT,
        "sealed_test_seeds": NEW_SEALED_SEEDS,
        "falsification_checks": falsif_checks,
        "summaries": all_sum,
        "raw_episodes": all_raw,
    }
    with open(OUT_R2_TEST, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存 Round 2 完整逐回合原始 JSON（350 幕明细）: {OUT_R2_TEST}")


if __name__ == "__main__":
    main()
