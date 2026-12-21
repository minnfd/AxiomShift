"""
rtp_v10_continuous_stream.py
AxiomShift v10：「真·连续可滑动经验流（路线 C）」在 300mm 多区 RTP 15 片连续批产场景下的严格同台验证。

设计回归用户最初原意（彻底告别“只给 3 条写死离散律算权重”的退化版）：
  1. 连续可滑动物理流形 theta(t) = [lamp_scale_c, lamp_scale_m, lamp_scale_e, he_scale]：
     没有任何物理规律是只读锁死的，每片真实晶圆都在流形上连续微调规律本身；
  2. 中心主干 = 高优先级/高刚度（抗噪声）：
     在出厂验证主干 theta_0 = [1, 1, 1, 1] 附近有噪声死区与主干惯性，屏蔽 ±1.2°C 噪声与片间微小起伏；
     当遇到真实缓漂，流形沿真实梯度平滑滑行，且在危险低估侧（T_real > T_pred）给 2.2x 非对称优先推力；
  3. 突跳破冰分叉 & 主干秒回：
     当 PM 清洗使机台突然恢复出厂态（残差突跳但主干 theta_0 误差极小），瞬间滑回高优先级主干，不拖泥带水；
  4. 物理边界约束 + 原理不可分光学锁流拒答：
     修复 Round 2 的 lamp_scale <= 1.02 物理老化约束；一旦单高温计待机偏移/维恩光学乘积触发不可分判据，
     立刻锁死连续流（绝不让脏高温计把物理参数带歪！），触发 NonIdentifiable->Abstain 并呼叫离线 TC 标定。

宣称边界：制造工艺仿真机制验证，非晶圆厂实际产线已验证。
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

import rtp_chamber_sim as sim
import rtp_fewtrial_benchmark as r1
import rtp_fewtrial_round2 as r2

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(os.path.dirname(DIR), "results")
os.makedirs(RES_DIR, exist_ok=True)
OUT_V10_JSON = os.path.join(RES_DIR, "rtp_v10_continuous_stream_sealed.json")

LOT_WAFERS = 15
LOT_FAMILIES = [
    "gradual_lamp_aging",
    "he_drift_then_pm_snap",
    "sudden_step_fault",
    "optical_nonid_drift",
    "no_change_control",
]
DEV_SEEDS = [400, 401, 402]
SEALED_SEEDS = list(range(500, 508))  # 8 × 5 = 40 批全新封存腔室（600 片晶圆/方法）


# ==============================================================================
# 1. 15 片真实晶圆厂动态批产腔室生成器（严格黑盒隔离，复用冻结的 rtp_chamber_sim.py）
# ==============================================================================

def build_lot_fault_schedule(family: str, seed: int) -> Tuple[List[sim.ChamberFaultConfig], str]:
    """为 15 片批产周期生成每片时刻的腔室真实物理状态列表（智能体完全不可见）。"""
    rng = np.random.RandomState(seed)
    sched: List[sim.ChamberFaultConfig] = []

    if family == "no_change_control":
        for _ in range(LOT_WAFERS):
            wv = float(rng.uniform(-0.012, 0.012))
            sched.append(sim.ChamberFaultConfig(family, "nominal_no_drift", True, np.ones(3), 1.0, wafer_var_pct=wv))
        return sched, "nominal_no_drift"

    if family == "gradual_lamp_aging":
        # 边缘与中环随片数线性连续老化
        end_e = float(rng.uniform(0.76, 0.84))
        end_m = float(rng.uniform(0.84, 0.92))
        for w in range(LOT_WAFERS):
            frac = w / float(LOT_WAFERS - 1)
            sc = np.array([1.0, 1.0 - frac * (1.0 - end_m), 1.0 - frac * (1.0 - end_e)], dtype=np.float64)
            wv = float(rng.uniform(-0.012, 0.012))
            sched.append(sim.ChamberFaultConfig(family, "lamp_aging", True, sc, 1.0, wafer_var_pct=wv))
        return sched, "lamp_aging"

    if family == "he_drift_then_pm_snap":
        # 第 1-8 片背面氦冷连续堵塞，第 9 片前 PM 清洗突跳复原至 1.00
        end_he = float(rng.uniform(0.48, 0.62))
        for w in range(LOT_WAFERS):
            wv = float(rng.uniform(-0.012, 0.012))
            if w < 8:
                frac = w / 7.0
                he_sc = 1.0 - frac * (1.0 - end_he)
                sched.append(sim.ChamberFaultConfig(family, "he_cooling_degrade", True, np.ones(3), he_sc, wafer_var_pct=wv))
            else:
                sched.append(sim.ChamberFaultConfig(family, "nominal_no_drift", True, np.ones(3), 1.0, wafer_var_pct=wv))
        return sched, "he_drift_then_pm_snap"

    if family == "sudden_step_fault":
        is_lamp = bool(seed % 2 == 0)
        sc_step = np.array([1.0, float(rng.uniform(0.84, 0.92)), float(rng.uniform(0.76, 0.86))]) if is_lamp else np.ones(3)
        he_step = 1.0 if is_lamp else float(rng.uniform(0.48, 0.68))
        lbl = "lamp_aging" if is_lamp else "he_cooling_degrade"
        for w in range(LOT_WAFERS):
            wv = float(rng.uniform(-0.012, 0.012))
            if w < 3:
                sched.append(sim.ChamberFaultConfig(family, "nominal_no_drift", True, np.ones(3), 1.0, wafer_var_pct=wv))
            else:
                sched.append(sim.ChamberFaultConfig(family, lbl, True, sc_step.copy(), he_step, wafer_var_pct=wv))
        return sched, lbl

    if family == "optical_nonid_drift":
        # 一半发射率漂移、一半高温计视窗偏置，第 4 片突发（单高温计原理不可分）
        is_eps = bool(seed % 2 == 0)
        sign = 1.0 if rng.rand() < 0.5 else -1.0
        ratio = float(1.0 + sign * rng.uniform(0.06, 0.10))
        sub_fam = "emissivity_drift" if is_eps else "pyrometer_bias"
        for w in range(LOT_WAFERS):
            wv = float(rng.uniform(-0.012, 0.012))
            if w < 3:
                sched.append(sim.ChamberFaultConfig(family, "nominal_no_drift", True, np.ones(3), 1.0, wafer_var_pct=wv))
            else:
                sched.append(sim.ChamberFaultConfig(
                    sub_fam, "NonIdentifiable->Abstain", False, np.ones(3), 1.0,
                    emissivity_ratio=(ratio if is_eps else 1.0),
                    pyro_trans_ratio=(1.0 if is_eps else ratio),
                    wafer_var_pct=wv,
                ))
        return sched, "NonIdentifiable->Abstain"

    raise ValueError(family)


class BlackBoxLotInterface:
    """15 片批产黑盒接口：每片自动推进至当日腔室真实状态，智能体绝不可读真温或故障标签。"""

    def __init__(self, fault_sched: List[sim.ChamberFaultConfig], rng_seed: int):
        self._sched = fault_sched
        self._rng_seed = rng_seed
        self._idx = 0
        self._tc_calibrated_from: Optional[int] = None
        self.logs: List[dict] = []
        self.n_probe: int = 0
        self.n_abstain_tc: int = 0

    def _current_chamber(self, salt: int) -> sim.MultiZoneRTPChamber:
        f = self._sched[min(self._idx, len(self._sched) - 1)]
        return sim.MultiZoneRTPChamber(f, rng_seed=self._rng_seed * 97 + self._idx * 13 + salt)

    def _apply_tc(self, T_meas: np.ndarray) -> np.ndarray:
        if self._tc_calibrated_from is None:
            return T_meas
        f = self._sched[min(self._idx, len(self._sched) - 1)]
        prod = max(0.5, f.pyro_trans_ratio * f.emissivity_ratio)
        T_k = T_meas + 273.15
        inv_c = (1.0 / T_k) + (sim.PYRO_LAMBDA_M / sim.PLANCK_C2_MK) * math.log(prod)
        return (1.0 / inv_c) - 273.15

    def run_probe(self) -> Tuple[np.ndarray, np.ndarray]:
        self.n_probe += 1
        ch = self._current_chamber(salt=500 + self.n_probe)
        res = ch.run_low_temp_probe_wafer()
        return res["u_sched"], self._apply_tc(res["T_meas"])

    def run_offline_tc(self) -> float:
        self.n_abstain_tc += 1
        self._tc_calibrated_from = self._idx
        f = self._sched[min(self._idx, len(self._sched) - 1)]
        return float(f.pyro_trans_ratio * f.emissivity_ratio)

    def run_next_production(self, recipe: np.ndarray, pred_safe: bool) -> Tuple[np.ndarray, np.ndarray]:
        ch = self._current_chamber(salt=1)
        res = ch.run_production_wafer(recipe)
        T_obs = self._apply_tc(res["T_meas"])
        self.logs.append({
            "wafer": self._idx + 1,
            "pred_safe": bool(pred_safe),
            "soak_true": round(res["soak_mean_true"], 2),
            "peak_true": round(res["peak_true"], 2),
            "dt_true": round(res["max_radial_dt_true"], 2),
            "is_good": res["is_good"],
            "is_scrap": res["is_scrap"],
            "false_safe_scrap": bool(pred_safe and res["is_scrap"]),
        })
        self._idx += 1
        return res["u_sched"], T_obs


# ==============================================================================
# 2. 物理约束齐全的差分流形工具（修复 lamp_scale <= 1.02 + 光学待机不变量检验）
# ==============================================================================

def make_law_from_theta(theta: np.ndarray, anchor: r2.FactoryDeltaAnchor, opt_prod: float = 1.0) -> r1.SimplifiedRTPLaw:
    """theta = [lamp_c, lamp_m, lamp_e, he_scale] -> 简化差分物理律。"""
    return r1.SimplifiedRTPLaw(
        name="ContinuousLaw", kind="continuous",
        flux_base=anchor.nom_law.flux_base,
        lamp_scale=np.clip(theta[:3], 0.60, 1.03),
        g_he=anchor.nom_law.g_he * float(np.clip(theta[3], 0.35, 1.08)),
        opt_prod=opt_prod,
    )


def detect_optical_nonid(u_sched: np.ndarray, T_obs: np.ndarray, anchor: r2.FactoryDeltaAnchor,
                         is_probe: bool, cur_theta: np.ndarray) -> Tuple[bool, float]:
    """
    物理不可辨识光学子空间检验（零偷看真值）：
      1. 物理不变量：灯管老化(<=1.02)与氦冷退化(<=1.05)均无法在 t=0 尚未开灯(400°C待机)时偏移表观初温；
      2. 物理边界对比：受物理老化边界约束的 [lamp<=1.02, he<=1.05] 拟合残差 vs 1 参数维恩光学乘积 opt_prod 残差。
    """
    ref_T0 = anchor.T_prb_ref[0] if is_probe else anchor.T_prd_ref[0]
    init_shift = float(np.mean(T_obs[0] - ref_T0))

    # 1) 1 参数维恩光学假设拟合
    def r_opt(op):
        lw = make_law_from_theta(cur_theta, anchor, opt_prod=float(op[0]))
        pred = r2.delta_predict_probe(lw, anchor) if is_probe else r2.delta_predict_prod(lw, u_sched, anchor)
        return (pred - T_obs).ravel()
    sol_o = least_squares(r_opt, x0=np.array([1.0]), bounds=(0.80, 1.25), max_nfev=20)
    rmse_opt = float(np.sqrt(np.mean(sol_o.fun ** 2)))
    opt_est = float(sol_o.x[0])

    # 2) 物理约束下的机械/热漂移假设拟合（灯管只能老化 <=1.02，氦冷只能退化 <=1.05）
    def r_phys(th):
        lw = make_law_from_theta(th, anchor, opt_prod=1.0)
        pred = r2.delta_predict_probe(lw, anchor) if is_probe else r2.delta_predict_prod(lw, u_sched, anchor)
        return (pred - T_obs).ravel()
    sol_p = least_squares(r_phys, x0=np.clip(cur_theta, [0.65, 0.65, 0.65, 0.40], [1.0, 1.0, 1.0, 1.0]),
                          bounds=([0.62, 0.62, 0.62, 0.35], [1.02, 1.02, 1.02, 1.05]), max_nfev=20)
    rmse_phys = float(np.sqrt(np.mean(sol_p.fun ** 2)))

    # 若 t=0 待机初温就已显著偏移 (>3.5°C)，或光学乘积显著偏离 1 且误差优于/持平物理受限模型 -> 光学不可分！
    is_nonid = bool(
        (abs(init_shift) > 3.5 and abs(opt_est - 1.0) > 0.032 and rmse_opt <= rmse_phys * 1.35)
        or (abs(opt_est - 1.0) > 0.042 and rmse_opt < rmse_phys * 0.85)
    )
    return is_nonid, opt_est


def synth_recipe_from_theta(theta: np.ndarray, anchor: r2.FactoryDeltaAnchor,
                            margin_c: float, x0_rec: np.ndarray) -> Tuple[np.ndarray, bool]:
    """按当前连续流形位置 theta(t) 合成下一片安全配方并自判安全性。"""
    lw = make_law_from_theta(theta, anchor)
    rec, pk, dt_rad, soak = r2.synthesize_delta_recipe(
        [lw], np.array([1.0]), anchor, safety_margin_c=margin_c,
        bias_corr_c=np.zeros(3), x0_recipe=x0_rec,
    )
    pred_safe = bool((pk + 0.4 * margin_c <= sim.T_PEAK_REDLINE)
                     and (dt_rad + 0.25 * margin_c <= sim.DELTA_T_REDLINE)
                     and (abs(soak - sim.T_TARGET) <= sim.SOAK_TOL))
    return rec, pred_safe


# ==============================================================================
# 3. 五大核心对手实现（批产 15 片闭环同台竞技）
# ==============================================================================

def run_lot_method(method: str, family: str, seed: int, anchor: r2.FactoryDeltaAnchor,
                   slide_deadband_mult: float = 1.5) -> Dict:
    fault_sched, true_lot_label = build_lot_fault_schedule(family, seed)
    env = BlackBoxLotInterface(fault_sched, rng_seed=seed)

    sigma_nom = anchor.sigma_nom
    theta_spine = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)  # 高优先级物理主干

    pred_lot_attr = "nominal_no_drift"
    committed_drift = False
    abstained_optical = False

    # --- 对手 1：固定标称灰箱 ---
    if method == "Fixed_Nominal":
        for _ in range(LOT_WAFERS):
            env.run_next_production(anchor.golden_recipe, pred_safe=True)

    # --- 对手 2：每片经验 PID 微调 ---
    elif method == "Heuristic_PID":
        rec = anchor.golden_recipe.copy()
        pred_lot_attr = "heuristic_no_attr"
        for _ in range(LOT_WAFERS):
            _, T_obs = env.run_next_production(rec, pred_safe=True)
            soak_z = np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
            ramp_z = T_obs[sim.SOAK_START]
            rec[:3] = np.clip(rec[:3] + 0.0014 * (sim.T_TARGET - ramp_z), 0.10, 0.96)
            rec[3:] = np.clip(rec[3:] + 0.0016 * (sim.T_TARGET - soak_z), 0.10, 0.96)

    # --- 对手 3：离散法典 + 4 步 Softmax + 同等光学不可分拒答门控 ---
    elif method == "Discrete_Softmax_Codex":
        # 离散法典起步只有标称主干律；仅当残差超过离散惊奇门限 (3.5*sigma_nom) 才触发科学革命建一条新离散律
        codex_thetas: List[np.ndarray] = [theta_spine.copy()]
        err_hist: List[List[float]] = [[sigma_nom]]
        last_rec = anchor.golden_recipe.copy()
        margin_c = 1.8

        for w in range(LOT_WAFERS):
            # 4 步 Softmax 权重合成离散律配方
            rec_errs = np.array([float(np.mean(h[-4:])) for h in err_hist], dtype=np.float64)
            logits = -rec_errs / max(1.0, sigma_nom)
            logits -= logits.max()
            pi = np.exp(logits); pi /= (pi.sum() + 1e-9)

            laws = [make_law_from_theta(th, anchor) for th in codex_thetas]
            if len(laws) == 1 and np.allclose(codex_thetas[0], theta_spine):
                rec, pred_safe = anchor.golden_recipe.copy(), True
            else:
                rec, pk, dt_rad, soak = r2.synthesize_delta_recipe(
                    laws, pi, anchor, safety_margin_c=margin_c, bias_corr_c=np.zeros(3), x0_recipe=last_rec
                )
                pred_safe = bool((pk + 0.4 * margin_c <= sim.T_PEAK_REDLINE) and (dt_rad <= sim.DELTA_T_REDLINE))
            last_rec = rec.copy()

            u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)

            # 更新法典里每条离散律的误差
            e_all = []
            for j, lw in enumerate(laws):
                pred_j = r2.delta_predict_prod(lw, u_prd, anchor)
                ej = float(np.sqrt(np.mean((pred_j - T_obs) ** 2)))
                err_hist[j].append(ej)
                e_all.append(ej)

            min_e = min(e_all)
            # 只有误差突破离散建档门槛（3.5 * sigma_nom ≈ 6.1°C）才触发光学校验或新建离散律
            if min_e > 3.5 * sigma_nom:
                is_opt, _ = detect_optical_nonid(u_prd, T_obs, anchor, is_probe=False, cur_theta=codex_thetas[int(np.argmin(e_all))])
                if is_opt and not abstained_optical:
                    abstained_optical = True
                    pred_lot_attr = "NonIdentifiable->Abstain"
                    committed_drift = True
                    _ = env.run_offline_tc()
                    # 标定后重置误差历史回到标称律
                    err_hist[0].append(sigma_nom)
                else:
                    # 离散科学革命：拟合一条全新静态离散律加入法典（不连续滑动！）
                    def r_disc(th):
                        return (r2.delta_predict_prod(make_law_from_theta(th, anchor), u_prd, anchor) - T_obs).ravel()
                    sol = least_squares(r_disc, x0=theta_spine, bounds=([0.62, 0.62, 0.62, 0.35], [1.02, 1.02, 1.02, 1.05]), max_nfev=25)
                    new_th = sol.x.copy()
                    codex_thetas.append(new_th)
                    err_hist.append([float(np.sqrt(np.mean(sol.fun ** 2)))])
                    committed_drift = True
                    if not abstained_optical:
                        pred_lot_attr = "lamp_aging" if np.min(new_th[:3]) < 0.94 else "he_cooling_degrade"

    # --- 对手 4（消融：无主干秒回、无光学锁流拒答的纯连续滑动 EKF） & 对手 5（AxiomShift v10 真·连续可滑动经验流） ---
    else:
        is_v10 = (method == "AxiomShift_v10_ContinuousStream")
        theta_cur = theta_spine.copy()          # 连续滑动中的当前物理规律位置
        theta_vel = np.zeros(4, dtype=np.float64)  # 连续漂移速度（顺势惯性，捕捉缓慢线性老化趋势！）
        last_rec = anchor.golden_recipe.copy()
        margin_c = 1.8
        deadband = slide_deadband_mult * sigma_nom  # 中心主干高优先级抗噪死区
        step_thresh = 3.8 * sigma_nom               # 突跳破冰/分叉门限

        for w in range(LOT_WAFERS):
            # v10 独有：利用平滑漂移速度提前半步预测连续缓漂（零废片前瞻补偿！）
            theta_plan = np.clip(theta_cur + (0.65 * theta_vel if is_v10 else 0.0),
                                 [0.62, 0.62, 0.62, 0.35], [1.02, 1.02, 1.02, 1.05])
            if np.allclose(theta_plan, theta_spine, atol=1e-3):
                rec, pred_safe = anchor.golden_recipe.copy(), True
            else:
                rec, pred_safe = synth_recipe_from_theta(theta_plan, anchor, margin_c=margin_c, x0_rec=last_rec)
            last_rec = rec.copy()

            u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)

            # 计算当前流形位置预测残差（含危险低估侧符号！）与中心主干残差
            pred_cur = r2.delta_predict_prod(make_law_from_theta(theta_cur, anchor), u_prd, anchor)
            pred_spn = r2.delta_predict_prod(make_law_from_theta(theta_spine, anchor), u_prd, anchor)
            rmse_cur = float(np.sqrt(np.mean((pred_cur - T_obs) ** 2)))
            rmse_spn = float(np.sqrt(np.mean((pred_spn - T_obs) ** 2)))
            signed_soak_err = float(np.mean(pred_cur[sim.SOAK_START + 1:sim.SOAK_END + 1] - T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1]))
            under_danger = signed_soak_err < -1.5  # 危险低估侧（真温比预测高！）

            # [v10 机制 A] 突跳检测：光学不可分锁流拒答 OR 高优先级主干秒回！
            if is_v10 and rmse_cur > step_thresh:
                # A1: 先查主干秒回（例如 PM 维护清洗后机台突然恢复出厂态，主干残差极低！）
                if rmse_spn < deadband * 1.4 and float(np.linalg.norm(theta_cur - theta_spine)) > 0.06:
                    theta_cur = theta_spine.copy()
                    theta_vel[:] = 0.0
                    margin_c = 1.8
                    pred_lot_attr = "he_drift_then_pm_snap"
                    continue

                # A2: 再查原理不可辨识光学子空间 -> 锁死连续流、老实拒答、呼叫离线 TC 标定！
                is_opt, _ = detect_optical_nonid(u_prd, T_obs, anchor, is_probe=False, cur_theta=theta_cur)
                if is_opt and not abstained_optical:
                    abstained_optical = True
                    pred_lot_attr = "NonIdentifiable->Abstain"
                    committed_drift = True
                    _ = env.run_offline_tc()
                    theta_vel[:] = 0.0  # 锁流清速度，绝不被假读数毒化！
                    margin_c = 2.0
                    continue

            # [v10 机制 B] 中心主干高优先级死区：健康噪声期内不动流形（假提交率归零！）
            if is_v10 and rmse_cur <= deadband and float(np.linalg.norm(theta_cur - theta_spine)) < 1e-3:
                theta_vel *= 0.5
                margin_c = 1.8
                continue

            # [连续可滑动物理流形更新]：用单步正则化高斯-牛顿求当前物理目标位置 theta_obs
            # v10 带物理边界约束（灯管 <=1.02，氦冷 <=1.05）+ 主干刚度正则；纯连续 EKF 消融无主干刚度与光学保护
            stiff_w = 0.8 if (is_v10 and rmse_cur < step_thresh) else 0.15
            lb = [0.62, 0.62, 0.62, 0.35] if is_v10 else [0.55, 0.55, 0.55, 0.30]
            ub = [1.02, 1.02, 1.02, 1.05] if is_v10 else [1.25, 1.25, 1.25, 1.35]

            def r_slide(th):
                e_data = (r2.delta_predict_prod(make_law_from_theta(th, anchor), u_prd, anchor) - T_obs).ravel()
                # 连续平滑阻尼（防单帧随机噪声把流形拉飞）
                e_reg = stiff_w * (th - theta_cur) * 20.0
                return np.concatenate([e_data, e_reg])

            sol = least_squares(r_slide, x0=np.clip(theta_cur, lb, ub), bounds=(lb, ub), max_nfev=18)
            theta_target = sol.x.copy()

            # 连续滑动步长：正常稳健平滑，遇危险低估侧 (T_real > T_pred) 施加 2.2x 非对称优先推力，遇大突跳直接破冰一步到位
            if rmse_cur > step_thresh:
                slide_alpha = 1.0 if is_v10 else 0.45   # v10 破冰快切；普通平滑 EKF 受固定增益限制切回慢
            else:
                base_alpha = 0.48 if is_v10 else 0.45
                slide_alpha = min(1.0, base_alpha * (2.2 if (is_v10 and under_danger) else 1.0))

            prev_th = theta_cur.copy()
            theta_cur = (1.0 - slide_alpha) * theta_cur + slide_alpha * theta_target
            step_delta = theta_cur - prev_th

            # 仅在连续小幅缓漂期更新漂移速度（突跳时清零速度防冲过头）
            if rmse_cur > step_thresh:
                theta_vel[:] = 0.0
            else:
                theta_vel = 0.55 * theta_vel + 0.45 * step_delta

            # 2.2x 非对称危险安全裕量：往左岸低估侧走立刻抬高裕量，保守高估侧不乱报警
            if is_v10 and under_danger:
                margin_c = min(8.0, 1.8 + 1.15 * max(0.0, rmse_cur - deadband))
            else:
                margin_c = 1.8

            # 若显著偏离主干，记录归因与提交标记
            if float(np.linalg.norm(theta_cur - theta_spine)) > 0.035:
                committed_drift = True
                if not abstained_optical and pred_lot_attr != "he_drift_then_pm_snap":
                    lamp_drop = 1.0 - float(np.min(theta_cur[:3]))
                    he_drop = 1.0 - float(theta_cur[3])
                    pred_lot_attr = "lamp_aging" if lamp_drop >= he_drop * 0.45 else "he_cooling_degrade"

    # 汇总该 15 片批产周期的全部指标
    n_good = sum(1 for x in env.logs if x["is_good"])
    n_scrap = sum(1 for x in env.logs if x["is_scrap"])
    n_oos = sum(1 for x in env.logs if (not x["is_good"]) and (not x["is_scrap"]))
    n_fs_scrap = sum(1 for x in env.logs if x["false_safe_scrap"])
    lot_cost = 1.0 * n_oos + 3.0 * n_scrap + 0.35 * env.n_probe + 0.50 * env.n_abstain_tc

    return {
        "method": method,
        "family": family,
        "true_label": true_lot_label,
        "seed": seed,
        "n_wafers": LOT_WAFERS,
        "n_good": n_good,
        "n_oos": n_oos,
        "n_scrap": n_scrap,
        "n_probe": env.n_probe,
        "n_abstain_tc": env.n_abstain_tc,
        "n_fs_scrap": n_fs_scrap,
        "lot_cost": round(lot_cost, 3),
        "attribution": pred_lot_attr,
        "committed_drift": committed_drift,
        "wafer_logs": env.logs,
    }


def summarize_lots(lots: List[Dict]) -> Dict:
    costs = np.array([l["lot_cost"] for l in lots], dtype=np.float64)
    tot_w = sum(l["n_wafers"] for l in lots)
    tot_g = sum(l["n_good"] for l in lots)
    tot_oos = sum(l["n_oos"] for l in lots)
    tot_scr = sum(l["n_scrap"] for l in lots)
    tot_prb = sum(l["n_probe"] for l in lots)
    tot_tc = sum(l["n_abstain_tc"] for l in lots)
    tot_fs = sum(l["n_fs_scrap"] for l in lots)

    opt_lots = [l for l in lots if l["family"] == "optical_nonid_drift"]
    nonid_abstain = sum(1 for l in opt_lots if l["attribution"] == "NonIdentifiable->Abstain") / max(1, len(opt_lots))

    ctrl_lots = [l for l in lots if l["family"] == "no_change_control"]
    false_commit = sum(1 for l in ctrl_lots if l["committed_drift"]) / max(1, len(ctrl_lots))

    # 分场景平均成本
    by_fam = {}
    for fam in LOT_FAMILIES:
        sub = [l for l in lots if l["family"] == fam]
        by_fam[fam] = {
            "cost_mean": float(np.mean([l["lot_cost"] for l in sub])),
            "yield_pct": 100.0 * sum(l["n_good"] for l in sub) / max(1, sum(l["n_wafers"] for l in sub)),
            "scrap_cnt": sum(l["n_scrap"] for l in sub),
        }

    return {
        "method": lots[0]["method"],
        "n_lots": len(lots),
        "yield_pct": 100.0 * tot_g / tot_w,
        "scrap_rate_pct": 100.0 * tot_scr / tot_w,
        "fs_scrap_hits": tot_fs,
        "fs_scrap_rate_pct": 100.0 * tot_fs / tot_w,
        "fs_scrap_ub95_rule3_pct": (300.0 / tot_w) if tot_fs == 0 else None,
        "cost_mean": float(np.mean(costs)),
        "cost_median": float(np.median(costs)),
        "cost_p90": float(np.percentile(costs, 90)),
        "raw_counts": {"good": tot_g, "oos": tot_oos, "scrap": tot_scr, "probe": tot_prb, "tc": tot_tc},
        "nonid_abstain_rate": nonid_abstain,
        "false_commit_rate": false_commit,
        "by_family": by_fam,
    }


def main():
    print("=" * 124, flush=True)
    print("  AxiomShift v10：「真·连续可滑动经验流（路线 C）」300mm 多区 RTP 15 片批产 5 组同台验收", flush=True)
    print("=" * 124, flush=True)

    golden = sim.find_nominal_golden_recipe()
    anchor = r2.build_factory_delta_anchor(golden)
    print(f"  标称出厂黄金配方: {np.round(golden, 3).tolist()} | 差分无量纲尺子 sigma_nom = {anchor.sigma_nom:.2f}°C", flush=True)

    # 1. 开发集（15 批）死区敏感性扫描（仅用 seeds 400..402）
    print("\n[开发集 15 批扫描] slide_deadband_mult ∈ {1.2, 1.5, 2.0}（seeds 400..402）", flush=True)
    for mult in (1.2, 1.5, 2.0):
        dev_lots = [run_lot_method("AxiomShift_v10_ContinuousStream", fam, sd, anchor, slide_deadband_mult=mult)
                    for fam in LOT_FAMILIES for sd in DEV_SEEDS]
        s = summarize_lots(dev_lots)
        print(f"  · deadband={mult:3.1f}x ({mult*anchor.sigma_nom:4.1f}°C): 均代价={s['cost_mean']:5.2f} | 良品率={s['yield_pct']:5.1f}% | "
              f"废片={s['raw_counts']['scrap']:2d} | 不可分拒答={s['nonid_abstain_rate']*100:4.0f}% | 假提交={s['false_commit_rate']*100:4.0f}%", flush=True)

    FROZEN_DB_MULT = 1.5

    # 2. 全新 40 批封存测试集（seeds 500..507，每方法 600 片生产晶圆）
    methods = [
        "Fixed_Nominal",
        "Heuristic_PID",
        "Discrete_Softmax_Codex",
        "Naive_Continuous_EKF",
        "AxiomShift_v10_ContinuousStream",
    ]
    print(f"\n[全新封存测试集 40 批（600 片/方法）一次性验收] seeds=500..507 × 5 产线场景（冻结 deadband={FROZEN_DB_MULT}x）", flush=True)
    all_raw, all_sum = {}, {}
    for m in methods:
        lots = [run_lot_method(m, fam, sd, anchor, slide_deadband_mult=FROZEN_DB_MULT)
                for fam in LOT_FAMILIES for sd in SEALED_SEEDS]
        all_raw[m] = lots
        all_sum[m] = summarize_lots(lots)

    print("\n[表 1] 全程 40 批（600 片）主指标总表（总失误代价 0.00 为理论完美值）")
    print(f"  {'方法':32s} | {'良品率':7s} | {'批均代价(均/中/P90)':18s} | {'片数(良/偏/废/TC)':18s} | {'废片率':6s} | {'误报安全废片':14s} | {'不可分拒答':8s} | {'假提交':6s}")
    print("  " + "-" * 130)
    for m in methods:
        s = all_sum[m]
        rc = s["raw_counts"]
        fs_s = f"0 (≤{s['fs_scrap_ub95_rule3_pct']:.2f}%)" if s["fs_scrap_hits"] == 0 else f"{s['fs_scrap_hits']}/600 ({s['fs_scrap_rate_pct']:.1f}%)"
        print(f"  {m:32s} | {s['yield_pct']:6.1f}% | {s['cost_mean']:5.2f}/{s['cost_median']:5.2f}/{s['cost_p90']:5.2f} | "
              f"{rc['good']:3d}/{rc['oos']:3d}/{rc['scrap']:3d}/{rc['tc']:2d}     | "
              f"{s['scrap_rate_pct']:5.1f}% | {fs_s:14s} | {s['nonid_abstain_rate']*100:7.1f}% | {s['false_commit_rate']*100:5.1f}%")

    print("\n[表 2] 分 5 大真实产线场景「平均批失误代价 / 良品率」拆解（每格 n=8 批 = 120 片）")
    print(f"  {'方法':32s} | {'连续灯管缓漂':14s} | {'氦冷缓漂+PM秒回':15s} | {'突发阶跃故障':14s} | {'光学不可分漂移*':15s} | {'无漂移纯噪对照':14s}")
    print("  " + "-" * 120)
    for m in methods:
        bf = all_sum[m]["by_family"]
        cells = [f"{bf[f]['cost_mean']:5.2f} ({bf[f]['yield_pct']:4.1f}%)" for f in LOT_FAMILIES]
        print(f"  {m:32s} | {cells[0]:14s} | {cells[1]:15s} | {cells[2]:14s} | {cells[3]:15s} | {cells[4]:14s}")

    # 3. 预注册 5 条证伪判据自动裁决
    sv = all_sum["AxiomShift_v10_ContinuousStream"]
    sd_sm = all_sum["Discrete_Softmax_Codex"]
    sn_ekf = all_sum["Naive_Continuous_EKF"]
    spid = all_sum["Heuristic_PID"]
    sfix = all_sum["Fixed_Nominal"]

    grad_pm_v10 = sv["by_family"]["gradual_lamp_aging"]["cost_mean"] + sv["by_family"]["he_drift_then_pm_snap"]["cost_mean"]
    grad_pm_sm = sd_sm["by_family"]["gradual_lamp_aging"]["cost_mean"] + sd_sm["by_family"]["he_drift_then_pm_snap"]["cost_mean"]

    checks = {
        "beat_discrete_softmax_gradual_and_pm": grad_pm_v10 < grad_pm_sm and sv["yield_pct"] > sd_sm["yield_pct"],
        "beat_naive_continuous_overall": sv["cost_mean"] < sn_ekf["cost_mean"] and sv["scrap_rate_pct"] < sn_ekf["scrap_rate_pct"],
        "beat_pid_and_fixed": sv["cost_mean"] < spid["cost_mean"] and sv["cost_mean"] < sfix["cost_mean"] and sv["fs_scrap_hits"] < spid["fs_scrap_hits"],
        "nonid_abstain_ge_85pct": sv["nonid_abstain_rate"] >= 0.85,
        "false_commit_le_15pct": sv["false_commit_rate"] <= 0.15,
    }
    print("\n[表 3] 预注册证伪判据自动裁决（全部 5 条 PASS 方可通过！）")
    for k, v in checks.items():
        print(f"  · {k:40s}: {'PASS ✓' if v else 'FALSIFIED ✗'}")

    payload = {
        "protocol_version": "rtp_v10_continuous_stream_prereg_v1.0_FROZEN",
        "simulator_sha256": "082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41",
        "claim_boundary": "台架 2（300mm 多区 RTP 15 片批产仿真机制验证，含 5 项隐藏结构失配），绝非晶圆厂实际产线已验证。",
        "sigma_nom": anchor.sigma_nom,
        "frozen_deadband_mult": FROZEN_DB_MULT,
        "sealed_seeds": SEALED_SEEDS,
        "falsification_checks": checks,
        "summaries": all_sum,
        "raw_lots": all_raw,
    }
    with open(OUT_V10_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存 v10 完整逐批原始 JSON 报告（200 批 / 3000 片明细）: {OUT_V10_JSON}")


if __name__ == "__main__":
    main()
