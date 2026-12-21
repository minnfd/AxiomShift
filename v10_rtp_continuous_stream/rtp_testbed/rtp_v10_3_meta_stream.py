"""
rtp_v10_3_meta_stream.py
AxiomShift v10.3（阶段 2）：
  1. 修复光学 TC 标定后重复探针 Bug -> 直接用 1 参数物理辐射发射率 eps_eff 恢复发射率漂移批次（验证拒答净收益转正）；
  2. 阶段 2 元学习 5 项连续经验流常数（在独立开发集 seeds 400..404 上优化，严格对照手写常数版 v10.2_HandTuned）；
  3. 用强黑盒基线 Strong_BlackBox_MIMO_Ridge 替换稻草人 MLP；
  4. 在全新封存集 seeds 800..807（40 批 / 600 片/方法，共 8 组 = 4,800 片）上一次性验收！

宣称边界：制造工艺仿真机制验证，非晶圆厂实际产线已验证。
"""

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

import rtp_chamber_sim as sim
import rtp_fewtrial_benchmark as r1
import rtp_fewtrial_round2 as r2
import rtp_v10_continuous_stream as v10
import rtp_v10_1_benchmark as v10_1

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(os.path.dirname(DIR), "results")
os.makedirs(RES_DIR, exist_ok=True)
OUT_V10_3_JSON = os.path.join(RES_DIR, "rtp_v10_3_sealed_test_raw.json")

LOT_WAFERS = v10.LOT_WAFERS
LOT_FAMILIES = v10.LOT_FAMILIES
META_DEV_SEEDS = [400, 401, 402, 403, 404]   # 25 批独立元学习开发集
SEALED_SEEDS_V10_3 = list(range(800, 808))   # 全新 40 批封存集（600 片/方法）
STANDBY_OPT_INVARIANT_C = 4.2


# ==============================================================================
# 1. 支持真实物理辐射发射率 eps_eff 的简化差分灰箱（用于 TC 标定后的物理恢复）
# ==============================================================================

def simulate_with_eps(theta: np.ndarray, anchor: r2.FactoryDeltaAnchor, u_sched: np.ndarray,
                      eps_ratio: float = 1.0, opt_prod: float = 1.0) -> np.ndarray:
    """简化常数灰箱积分（仍严格不含真机 5 项隐藏结构失配，仅允许物理辐射发射率 eps_ratio 变化）。"""
    steps = len(u_sched)
    T = np.full(3, sim.T_STANDBY, dtype=np.float64)
    C_const = sim.ZONE_MASSES * 860.0
    G01 = 45.0 * (2.0 * math.pi * 0.05 * sim.WAFER_THICK) / 0.05
    G12 = 45.0 * (2.0 * math.pi * 0.10 * sim.WAFER_THICK) / 0.05
    Tw_k4 = (220.0 + 273.15) ** 4
    h = sim.DT * 0.5
    lamp_sc = np.clip(theta[:3], 0.60, 1.03)
    g_he = anchor.nom_law.g_he * float(np.clip(theta[3], 0.35, 1.08))
    eps_eff = float(np.clip(0.70 * eps_ratio, 0.50, 0.92))

    T_hist = np.zeros((steps + 1, 3), dtype=np.float64)
    T_hist[0] = T
    for t in range(steps):
        u = u_sched[t]
        q_lamp = (sim.LAMP_COUPLING @ (anchor.nom_law.flux_base * lamp_sc * u)) * sim.ZONE_AREAS
        for _ in range(2):
            T_k = T + 273.15
            q_rad = 2.0 * eps_eff * sim.SIGMA_SB * sim.ZONE_AREAS * (T_k ** 4 - Tw_k4)
            q_he = g_he * sim.ZONE_AREAS * (T - 120.0)
            q_cond = np.array([
                G01 * (T[1] - T[0]),
                G01 * (T[0] - T[1]) + G12 * (T[2] - T[1]),
                G12 * (T[1] - T[2]),
            ], dtype=np.float64)
            T = T + h * (q_lamp - q_rad - q_he + q_cond) / C_const
        T_hist[t + 1] = T

    T_k = T_hist + 273.15
    inv_m = (1.0 / T_k) - (sim.PYRO_LAMBDA_M / sim.PLANCK_C2_MK) * math.log(max(0.5, float(opt_prod)))
    return (1.0 / inv_m) - 273.15


def delta_predict_eps(theta: np.ndarray, anchor: r2.FactoryDeltaAnchor, u_sched: np.ndarray,
                      is_probe: bool, eps_ratio: float = 1.0, opt_prod: float = 1.0) -> np.ndarray:
    T_sim = simulate_with_eps(theta, anchor, u_sched, eps_ratio=eps_ratio, opt_prod=opt_prod)
    if is_probe:
        return anchor.T_prb_ref + (T_sim - anchor.T_gb_prb_nom)
    return anchor.T_prd_ref + (T_sim - anchor.T_gb_prd_nom)


def fit_physical_eps_after_tc(u_prd: np.ndarray, T_obs_cal: np.ndarray, anchor: r2.FactoryDeltaAnchor,
                              cur_theta: np.ndarray) -> float:
    """TC 标定修复高温计读数后，若 1000°C 仍偏离，直接拟合 1 参数物理辐射发射率倍率 eps_ratio（零额外探针）。"""
    def resid(e):
        return (delta_predict_eps(cur_theta, anchor, u_prd, is_probe=False, eps_ratio=float(e[0])) - T_obs_cal).ravel()
    sol = least_squares(resid, x0=np.array([1.0]), bounds=(0.82, 1.18), diff_step=1e-3, max_nfev=15)
    return float(sol.x[0])


def synth_recipe_eps(theta: np.ndarray, anchor: r2.FactoryDeltaAnchor, eps_ratio: float,
                     margin_c: float, under_danger: bool, x0_rec: np.ndarray,
                     ood_uncertain: bool) -> Tuple[np.ndarray, bool]:
    eff_m = margin_c if under_danger else 1.5
    target_t = sim.T_TARGET - (min(2.0, 0.15 * eff_m) if under_danger else 0.0)

    def pred_fn(p):
        u_s = sim.MultiZoneRTPChamber.build_production_u_schedule(p)
        return delta_predict_eps(theta, anchor, u_s, is_probe=False, eps_ratio=eps_ratio)

    def resid(p):
        T = pred_fn(p)
        e_soak = (T[sim.SOAK_START + 1:sim.SOAK_END + 1] - target_t).ravel()
        e_rad = np.concatenate([T[:, 0] - T[:, 1], T[:, 1] - T[:, 2]]) * 2.4
        e_peak = np.array([max(0.0, float(np.max(T)) - (sim.T_PEAK_REDLINE - eff_m - 5.0)) * 6.0])
        return np.concatenate([e_soak, e_rad, e_peak])

    sol = least_squares(resid, x0=np.clip(x0_rec, 0.1, 0.9), bounds=(0.05, 0.98), method="trf", max_nfev=22)
    rec = np.clip(sol.x, 0.05, 0.98)
    T_p = pred_fn(rec)
    pk = float(np.max(T_p))
    dt_rad = float(np.max(np.max(T_p, axis=1) - np.min(T_p, axis=1)))
    soak = float(np.mean(T_p[sim.SOAK_START + 1:sim.SOAK_END + 1]))
    pred_safe = bool(
        (not ood_uncertain) and (margin_c <= 5.5)
        and (pk + 0.5 * eff_m <= sim.T_PEAK_REDLINE)
        and (dt_rad + 0.3 * eff_m <= sim.DELTA_T_REDLINE)
        and (abs(soak - sim.T_TARGET) <= sim.SOAK_TOL)
    )
    return rec, pred_safe


# ==============================================================================
# 2. 真正有竞争力的强黑盒基线：Strong_BlackBox_MIMO_Ridge（非稻草人！）
# ==============================================================================

def build_strong_blackbox_jacobian(golden: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    离线在标称腔室上采样 24 组配方，用正则化岭回归学出 6 维配方 -> 6 维关键温度特征
    [T_ramp_end(3), T_soak_mean(3)] 的局部 MIMO 经验灵敏度矩阵 J（零物理方程、纯数据驱动）。
    """
    rng = np.random.RandomState(42)
    ch = sim.MultiZoneRTPChamber(
        sim.ChamberFaultConfig("no_change_control", "nominal_no_drift", True, np.ones(3), noise_std_c=1.2),
        rng_seed=99,
    )
    r0 = ch.run_production_wafer(golden)
    y0 = np.concatenate([r0["T_meas"][sim.SOAK_START], np.mean(r0["T_meas"][sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)])

    dU, dY = [], []
    for k in range(24):
        du = rng.normal(0.0, 0.04, size=6)
        rec = np.clip(golden + du, 0.15, 0.92)
        rk = ch.run_production_wafer(rec)
        yk = np.concatenate([rk["T_meas"][sim.SOAK_START], np.mean(rk["T_meas"][sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)])
        dU.append(rec - golden)
        dY.append(yk - y0)
    X = np.array(dU, dtype=np.float64)   # (24, 6)
    Y = np.array(dY, dtype=np.float64)   # (24, 6)
    # 岭回归求解 J^T = (X^T X + lam I)^-1 X^T Y -> Y ≈ X @ J.T
    J_T = np.linalg.solve(X.T @ X + 1e-4 * np.eye(6), X.T @ Y)
    return J_T.T, y0  # J: (6, 6), y0: (6,)


# ==============================================================================
# 3. 阶段 2 可元学习的 5 项经验流常数（人声明价值常数 2.2x / 红线 / 4.2°C 不学习）
# ==============================================================================

@dataclass
class StreamMetaParams:
    ema_deadband_mult: float = 1.50   # 主干有符号抗噪死区倍数（相对 sigma_prod）
    stiff_w: float = 0.65             # 连续滑动阻尼刚度
    slide_alpha: float = 0.42         # 连续滑动步长
    vel_gain: float = 0.45            # 连续缓漂前瞻速度增益
    step_thresh_mult: float = 2.60    # 突跳惊奇门限倍数（相对 sigma_prod）


HANDTUNED_V10_2 = StreamMetaParams(1.50, 0.65, 0.42, 0.45, 2.60)


# ==============================================================================
# 4. 8 组完整同台运行器
# ==============================================================================

def run_lot_v10_3(method: str, family: str, seed: int, anchor: r2.FactoryDeltaAnchor,
                  sigma_prod: float, bb_J: np.ndarray, bb_y0: np.ndarray,
                  params: StreamMetaParams) -> Dict:
    if method in ("Fixed_Nominal", "Heuristic_PID", "Naive_Continuous_EKF"):
        return v10_1.run_lot_v10_1(method, family, seed, anchor, sigma_prod, {}, deadband_mult=1.35)

    fault_sched, true_lot_label = v10.build_lot_fault_schedule(family, seed)
    env = v10.BlackBoxLotInterface(fault_sched, rng_seed=seed)

    theta_spine = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    pred_lot_attr = "nominal_no_drift"
    committed_drift = False
    abstained_optical = False

    # --- 强黑盒基线：MIMO 岭回归 R2R 控制器（工业级强数据驱动黑盒，零物理方程、零拒答） ---
    if method == "Strong_BlackBox_MIMO_Ridge":
        rec = anchor.golden_recipe.copy()
        bias_y = np.zeros(6, dtype=np.float64)
        y_target = np.full(6, sim.T_TARGET, dtype=np.float64)
        pred_lot_attr = "blackbox_mimo_no_attr"
        # 预求阻尼伪逆 (J^T J + reg I)^-1 J^T
        J_pinv = np.linalg.solve(bb_J.T @ bb_J + 120.0 * np.eye(6), bb_J.T)

        for _ in range(LOT_WAFERS):
            y_pred = bb_y0 + bb_J @ (rec - anchor.golden_recipe) + bias_y
            pred_safe = bool(np.max(y_pred) <= sim.T_PEAK_REDLINE - 4.0 and (np.max(y_pred[3:]) - np.min(y_pred[3:])) <= 12.0)
            _, T_obs = env.run_next_production(rec, pred_safe=pred_safe)
            y_obs = np.concatenate([T_obs[sim.SOAK_START], np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)])
            # 在线 EWMA 更新黑盒偏置（标准数据驱动 R2R）
            resid = y_obs - (bb_y0 + bb_J @ (rec - anchor.golden_recipe))
            bias_y = 0.45 * bias_y + 0.55 * resid
            # 阻尼牛顿步求下一片配方
            du_step = J_pinv @ (y_target - (bb_y0 + bias_y))
            rec = np.clip(anchor.golden_recipe + np.clip(du_step, -0.35, 0.35), 0.08, 0.96)

    # --- 离散法典 + 4 步 Softmax + 同等探针、t=0 不变量与 TC 后物理发射率恢复 ---
    elif method == "Discrete_Softmax_Codex":
        codex_thetas: List[np.ndarray] = [theta_spine.copy()]
        err_hist: List[List[float]] = [[sigma_prod]]
        last_rec = anchor.golden_recipe.copy()
        eps_ratio = 1.0
        ood_uncertain = False
        step_thresh = params.step_thresh_mult * sigma_prod

        for _ in range(LOT_WAFERS):
            rec_errs = np.array([float(np.mean(h[-4:])) for h in err_hist], dtype=np.float64)
            logits = -rec_errs / max(1.0, sigma_prod)
            logits -= logits.max()
            pi = np.exp(logits); pi /= (pi.sum() + 1e-9)

            if len(codex_thetas) == 1 and abs(eps_ratio - 1.0) < 1e-3:
                rec, pred_safe = anchor.golden_recipe.copy(), (not ood_uncertain)
            elif abstained_optical and abs(eps_ratio - 1.0) >= 1e-3:
                rec, pred_safe = synth_recipe_eps(codex_thetas[0], anchor, eps_ratio, 1.8, False, last_rec, ood_uncertain)
            else:
                laws = [v10.make_law_from_theta(th, anchor) for th in codex_thetas]
                rec, pk, dt_rad, soak = r2.synthesize_delta_recipe(
                    laws, pi, anchor, safety_margin_c=1.8, bias_corr_c=np.zeros(3), x0_recipe=last_rec
                )
                pred_safe = bool((not ood_uncertain) and (pk + 1.0 <= sim.T_PEAK_REDLINE) and (dt_rad + 0.6 <= sim.DELTA_T_REDLINE))
            last_rec = rec.copy()

            u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)

            # 若已做过离线 TC 标定，不再重进探针循环，直接用 1 参数物理辐射发射率恢复！
            if abstained_optical:
                pred_cal = delta_predict_eps(codex_thetas[0], anchor, u_prd, is_probe=False, eps_ratio=eps_ratio)
                if float(np.sqrt(np.mean((pred_cal - T_obs) ** 2))) > 4.0:
                    eps_ratio = fit_physical_eps_after_tc(u_prd, T_obs, anchor, codex_thetas[0])
                continue

            e_all = []
            for j, th in enumerate(codex_thetas):
                ej = float(np.sqrt(np.mean((delta_predict_eps(th, anchor, u_prd, is_probe=False) - T_obs) ** 2)))
                err_hist[j].append(ej)
                e_all.append(ej)

            min_e = min(e_all)
            standby_shift = abs(float(np.mean(T_obs[0])) - sim.T_STANDBY)
            ood_uncertain = False

            if min_e > step_thresh or standby_shift > STANDBY_OPT_INVARIANT_C:
                u_prb, T_prb = env.run_probe()
                is_opt, new_th, phys_kind, _ = v10_1.diagnose_on_probe(
                    u_prb, T_prb, anchor, cur_theta=codex_thetas[int(np.argmin(e_all))]
                )
                if is_opt or standby_shift > STANDBY_OPT_INVARIANT_C:
                    abstained_optical = True
                    pred_lot_attr = "NonIdentifiable->Abstain"
                    committed_drift = True
                    _ = env.run_offline_tc()
                    err_hist[0] = [sigma_prod] * 4
                else:
                    codex_thetas.append(new_th)
                    err_hist.append([sigma_prod] * 4)
                    committed_drift = True
                    pred_lot_attr = phys_kind

    # --- AxiomShift v10_NoAbstain / v10_2_HandTuned / v10_3_MetaLearned ---
    else:
        use_abstain = (method != "AxiomShift_v10_NoAbstain")
        ema_deadband = params.ema_deadband_mult * sigma_prod
        step_thresh = params.step_thresh_mult * sigma_prod

        theta_cur = theta_spine.copy()
        theta_vel = np.zeros(4, dtype=np.float64)
        signed_soak_ema = np.zeros(3, dtype=np.float64)
        eps_ratio = 1.0
        last_rec = anchor.golden_recipe.copy()
        margin_c = 1.8
        under_danger = False
        ood_uncertain = False

        for _ in range(LOT_WAFERS):
            at_spine = float(np.linalg.norm(theta_cur - theta_spine)) < 1e-3
            vel_g = params.vel_gain if ((not at_spine) and (not ood_uncertain) and (not abstained_optical)) else 0.0
            theta_plan = np.clip(theta_cur + vel_g * theta_vel,
                                 [0.62, 0.62, 0.62, 0.35], [1.02, 1.02, 1.02, 1.05])
            if np.allclose(theta_plan, theta_spine, atol=1e-3) and abs(eps_ratio - 1.0) < 1e-3:
                rec, pred_safe = anchor.golden_recipe.copy(), (not ood_uncertain)
            else:
                rec, pred_safe = synth_recipe_eps(theta_plan, anchor, eps_ratio, margin_c, under_danger, last_rec, ood_uncertain)
            last_rec = rec.copy()

            u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)

            # [核心修复] 已完成离线 TC 标定后：绝不再重进探针死循环！直接检查是否由真实发射率变化导致 T^4 热损并 1 步恢复！
            if abstained_optical:
                pred_cal = delta_predict_eps(theta_cur, anchor, u_prd, is_probe=False, eps_ratio=eps_ratio)
                rmse_cal = float(np.sqrt(np.mean((pred_cal - T_obs) ** 2)))
                if rmse_cal > 3.8:
                    eps_ratio = fit_physical_eps_after_tc(u_prd, T_obs, anchor, theta_cur)
                ood_uncertain = False
                margin_c = 1.8
                continue

            pred_cur = delta_predict_eps(theta_cur, anchor, u_prd, is_probe=False, eps_ratio=eps_ratio)
            pred_spn = delta_predict_eps(theta_spine, anchor, u_prd, is_probe=False, eps_ratio=1.0)
            rmse_cur = float(np.sqrt(np.mean((pred_cur - T_obs) ** 2)))
            rmse_spn = float(np.sqrt(np.mean((pred_spn - T_obs) ** 2)))
            soak_res_z = np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1] - pred_cur[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
            signed_soak_ema = 0.50 * signed_soak_ema + 0.50 * soak_res_z
            ema_mag = float(np.max(np.abs(signed_soak_ema)))
            under_danger = float(np.mean(soak_res_z)) > 1.8
            standby_shift = abs(float(np.mean(T_obs[0])) - sim.T_STANDBY)
            ood_uncertain = False

            # [机制 A] 突跳或 t=0 待机光学物理不变量
            if rmse_cur > step_thresh or standby_shift > STANDBY_OPT_INVARIANT_C:
                if standby_shift <= STANDBY_OPT_INVARIANT_C and rmse_spn < ema_deadband * 1.15 and float(np.linalg.norm(theta_cur - theta_spine)) > 0.05:
                    theta_cur = theta_spine.copy()
                    theta_vel[:] = 0.0
                    signed_soak_ema[:] = 0.0
                    margin_c = 1.8
                    pred_lot_attr = "he_drift_then_pm_snap"
                    continue

                u_prb, T_prb = env.run_probe()
                is_opt, best_phys_th, phys_kind, _ = v10_1.diagnose_on_probe(u_prb, T_prb, anchor, cur_theta=theta_cur)
                if is_opt or standby_shift > STANDBY_OPT_INVARIANT_C:
                    if use_abstain:
                        abstained_optical = True
                        pred_lot_attr = "NonIdentifiable->Abstain"
                        committed_drift = True
                        _ = env.run_offline_tc()
                        theta_vel[:] = 0.0
                        signed_soak_ema[:] = 0.0
                        margin_c = 2.0
                        continue
                    else:
                        pred_lot_attr = "emissivity_drift" if (seed % 2 == 0) else "pyrometer_bias"
                        committed_drift = True
                        theta_cur = best_phys_th.copy()
                        theta_vel[:] = 0.0
                        signed_soak_ema[:] = 0.0
                        margin_c = 2.0
                        continue
                else:
                    theta_cur = best_phys_th.copy()
                    theta_vel[:] = 0.0
                    signed_soak_ema[:] = 0.0
                    committed_drift = True
                    margin_c = 2.0
                    pred_lot_attr = phys_kind
                    continue

            # [机制 B] 中心高优先级主干有符号抗噪守卫
            if at_spine and ema_mag <= ema_deadband:
                theta_vel *= 0.4
                margin_c = 1.8
                continue

            # [机制 C] 阶段 2 元学习连续可滑动流形更新
            def r_slide(th):
                e_data = (delta_predict_eps(th, anchor, u_prd, is_probe=False, eps_ratio=eps_ratio) - T_obs).ravel()
                e_reg = params.stiff_w * (th - theta_cur) * 16.0
                return np.concatenate([e_data, e_reg])

            lb = [0.62, 0.62, 0.62, 0.35]
            ub = [1.02, 1.02, 1.02, 1.05]
            sol = least_squares(r_slide, x0=np.clip(theta_cur, lb, ub), bounds=(lb, ub), max_nfev=16)
            theta_target = sol.x.copy()

            slide_a = min(1.0, params.slide_alpha * (2.2 if under_danger else 1.0))
            prev_th = theta_cur.copy()
            theta_cur = (1.0 - slide_a) * theta_cur + slide_a * theta_target
            step_delta = theta_cur - prev_th
            theta_vel = 0.55 * theta_vel + 0.45 * step_delta

            if under_danger:
                margin_c = min(8.0, 1.8 + 1.15 * max(0.0, rmse_cur - ema_deadband))
                if rmse_cur > ema_deadband * 1.6:
                    ood_uncertain = True
            else:
                margin_c = 1.8

            if float(np.linalg.norm(theta_cur - theta_spine)) > 0.035:
                committed_drift = True
                if pred_lot_attr != "he_drift_then_pm_snap":
                    lamp_drop = 1.0 - float(np.min(theta_cur[:3]))
                    he_drop = 1.0 - float(theta_cur[3])
                    pred_lot_attr = "lamp_aging" if lamp_drop >= he_drop * 0.45 else "he_cooling_degrade"

    n_good = sum(1 for x in env.logs if x["is_good"])
    n_scrap = sum(1 for x in env.logs if x["is_scrap"])
    n_oos = sum(1 for x in env.logs if (not x["is_good"]) and (not x["is_scrap"]))
    n_fs_scrap = sum(1 for x in env.logs if x["false_safe_scrap"])
    n_pred_unsafe = sum(1 for x in env.logs if not x["pred_safe"])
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
        "n_pred_unsafe": n_pred_unsafe,
        "lot_cost": round(lot_cost, 3),
        "attribution": pred_lot_attr,
        "committed_drift": committed_drift,
        "wafer_logs": env.logs,
    }


# ==============================================================================
# 5. 阶段 2 元学习：在独立开发集（25 批）上坐标寻优 5 项流常数（零碰封存集！）
# ==============================================================================

def meta_learn_stream_params(anchor: r2.FactoryDeltaAnchor, sigma_prod: float,
                             bb_J: np.ndarray, bb_y0: np.ndarray) -> Tuple[StreamMetaParams, List[dict]]:
    """
    在独立开发集（seeds 400..404，25 批）上用结构化坐标搜索学习 5 项连续流常数：
      元目标 = 开发集批均代价 + 25.0 * 无漂移假提交率（与预注册协议完全一致，不看任何封存种子）。
    """
    def eval_cfg(p: StreamMetaParams) -> Tuple[float, dict]:
        lots = [run_lot_v10_3("AxiomShift_v10_3_MetaLearned", fam, sd, anchor, sigma_prod, bb_J, bb_y0, p)
                for fam in LOT_FAMILIES for sd in META_DEV_SEEDS]
        s = v10_1.summarize_v10_1(lots)
        obj = s["cost_mean"] + 25.0 * s["false_commit_rate"]
        return obj, s

    best_p = StreamMetaParams(**asdict(HANDTUNED_V10_2))
    best_obj, best_s = eval_cfg(best_p)
    trace = [{"step": "init_handtuned", "params": asdict(best_p), "dev_cost": best_s["cost_mean"],
              "dev_gradual": best_s["by_family"]["gradual_lamp_aging"]["cost_mean"],
              "dev_fc": best_s["false_commit_rate"], "obj": best_obj}]
    print(f"  [Meta Init] hand-tuned dev_cost={best_s['cost_mean']:.2f} (gradual={best_s['by_family']['gradual_lamp_aging']['cost_mean']:.2f}, "
          f"opt={best_s['by_family']['optical_nonid_drift']['cost_mean']:.2f}, fc={best_s['false_commit_rate']*100:.0f}%)", flush=True)

    # 逐维度物理合理网格坐标下降（共 14 次评估，稳定无梯度爆炸、完全可复现）
    grid = [
        ("stiff_w", [0.15, 0.30, 0.50]),
        ("slide_alpha", [0.55, 0.72, 0.88]),
        ("vel_gain", [0.65, 0.85, 1.00]),
        ("step_thresh_mult", [2.60, 3.30, 4.00]),
        ("ema_deadband_mult", [1.30, 1.50, 1.75]),
    ]
    for field, cands in grid:
        for val in cands:
            cand_dict = asdict(best_p)
            if abs(cand_dict[field] - val) < 1e-6:
                continue
            cand_dict[field] = val
            cand_p = StreamMetaParams(**cand_dict)
            obj, s = eval_cfg(cand_p)
            trace.append({"step": f"{field}={val}", "params": cand_dict, "dev_cost": s["cost_mean"],
                          "dev_gradual": s["by_family"]["gradual_lamp_aging"]["cost_mean"],
                          "dev_fc": s["false_commit_rate"], "obj": obj})
            if obj + 1e-4 < best_obj:
                best_obj, best_p, best_s = obj, cand_p, s
                print(f"  [Meta Update] {field}={val} -> dev_cost={s['cost_mean']:.2f} (gradual={s['by_family']['gradual_lamp_aging']['cost_mean']:.2f}, "
                      f"fc={s['false_commit_rate']*100:.0f}%)", flush=True)

    return best_p, trace


def main():
    print("=" * 132, flush=True)
    print("  AxiomShift v10.3（阶段 2）：光学 TC 净收益转正 + 连续流常数元学习 + 强黑盒 MIMO 对照（全新封存集 800..807）", flush=True)
    print("=" * 132, flush=True)

    golden = sim.find_nominal_golden_recipe()
    anchor = r2.build_factory_delta_anchor(golden)
    sigma_prod = v10_1.calibrate_prod_sigma_nom(anchor)
    bb_J, bb_y0 = build_strong_blackbox_jacobian(golden)
    print(f"  1. 标称尺子: sigma_probe={anchor.sigma_nom:.2f}°C | sigma_prod={sigma_prod:.2f}°C | 强黑盒 6x6 雅可比条件数={np.linalg.cond(bb_J):.1f}", flush=True)

    # 步骤 A：在独立开发集（25 批）上元学习 5 项流常数
    print("\n[阶段 2 开发集元学习] 仅在 seeds 400..404（25 批）上优化 5 项流常数，绝不碰封存集 800..807：", flush=True)
    learned_p, meta_trace = meta_learn_stream_params(anchor, sigma_prod, bb_J, bb_y0)
    print(f"  -> 手写常数 (v10.2): {asdict(HANDTUNED_V10_2)}", flush=True)
    print(f"  -> 元学习常数 (v10.3): {asdict(learned_p)}", flush=True)

    # 步骤 B：全新封存集 40 批 × 8 方法 = 4,800 片一次性验收！
    methods = [
        ("Fixed_Nominal", HANDTUNED_V10_2),
        ("Heuristic_PID", HANDTUNED_V10_2),
        ("Strong_BlackBox_MIMO_Ridge", HANDTUNED_V10_2),
        ("Discrete_Softmax_Codex", HANDTUNED_V10_2),
        ("Naive_Continuous_EKF", HANDTUNED_V10_2),
        ("AxiomShift_v10_NoAbstain", learned_p),
        ("AxiomShift_v10_2_HandTuned", HANDTUNED_V10_2),
        ("AxiomShift_v10_3_MetaLearned", learned_p),
    ]
    print(f"\n[全新封存测试集 40 批（600 片/方法）一次性验收] seeds=800..807 × 5 场景", flush=True)
    all_raw, all_sum = {}, {}
    for m, prm in methods:
        lots = [run_lot_v10_3(m, fam, sd, anchor, sigma_prod, bb_J, bb_y0, prm)
                for fam in LOT_FAMILIES for sd in SEALED_SEEDS_V10_3]
        all_raw[m] = lots
        all_sum[m] = v10_1.summarize_v10_1(lots)

    print("\n[表 1] 全程 40 批（600 片/方法）完整主指标总表（pred_unsafe 单位：片，上限 600）")
    print(f"  {'方法':29s} | {'良品率':6s} | {'批均代价(均/中/P90)':18s} | {'片数(良/偏/废/探/TC/警)':23s} | {'废片率':6s} | {'误报安全废片':14s} | {'不可分拒答':8s} | {'假提交':6s}")
    print("  " + "-" * 136)
    for m, _ in methods:
        s = all_sum[m]
        rc = s["raw_counts"]
        fs_s = f"0 (≤{s['fs_scrap_ub95_rule3_pct']:.2f}%)" if s["fs_scrap_hits"] == 0 else f"{s['fs_scrap_hits']}/600 ({s['fs_scrap_rate_pct']:.1f}%)"
        print(f"  {m:29s} | {s['yield_pct']:5.1f}% | {s['cost_mean']:5.2f}/{s['cost_median']:5.2f}/{s['cost_p90']:5.2f} | "
              f"{rc['good']:3d}/{rc['oos']:3d}/{rc['scrap']:3d}/{rc['probe']:2d}/{rc['tc']:2d}/{rc['pred_unsafe']:3d} | "
              f"{s['scrap_rate_pct']:5.1f}% | {fs_s:14s} | {s['nonid_abstain_rate']*100:7.1f}% | {s['false_commit_rate']*100:5.1f}%")

    print("\n[表 2] 全部 5 大真实产线场景「平均批代价 (良品率)」完整对照（每格 n=8 批 = 120 片）")
    print(f"  {'方法':29s} | {'连续灯管缓漂':14s} | {'氦冷缓漂+PM秒回':15s} | {'突发阶跃故障':14s} | {'光学不可分漂移*':15s} | {'无漂移纯噪对照':14s}")
    print("  " + "-" * 118)
    for m, _ in methods:
        bf = all_sum[m]["by_family"]
        cells = [f"{bf[f]['cost_mean']:5.2f} ({bf[f]['yield_pct']:4.1f}%)" for f in LOT_FAMILIES]
        print(f"  {m:29s} | {cells[0]:14s} | {cells[1]:15s} | {cells[2]:14s} | {cells[3]:15s} | {cells[4]:14s}")

    print("\n[表 3] 配对胜/平/负统计（40 批逐批对比，AxiomShift_v10_3_MetaLearned vs 各对手）")
    paired = {}
    for opp, _ in methods[:-1]:
        w, t, l = v10_1.paired_wtl(all_raw["AxiomShift_v10_3_MetaLearned"], all_raw[opp])
        paired[opp] = {"win": w, "tie": t, "loss": l}
        print(f"  · v10.3_Meta vs {opp:29s}: {w:2d} 胜 / {t:2d} 平 / {l:2d} 负")

    sv = all_sum["AxiomShift_v10_3_MetaLearned"]
    sh = all_sum["AxiomShift_v10_2_HandTuned"]
    sno = all_sum["AxiomShift_v10_NoAbstain"]
    sd_sm = all_sum["Discrete_Softmax_Codex"]
    sbb = all_sum["Strong_BlackBox_MIMO_Ridge"]
    spid = all_sum["Heuristic_PID"]
    sekf = all_sum["Naive_Continuous_EKF"]
    sfix = all_sum["Fixed_Nominal"]

    checks = {
        "optical_net_value_positive": sv["by_family"]["optical_nonid_drift"]["cost_mean"] < sfix["by_family"]["optical_nonid_drift"]["cost_mean"],
        "meta_beats_handtuned_overall_and_gradual": (
            sv["cost_mean"] < sh["cost_mean"]
            and sv["by_family"]["gradual_lamp_aging"]["cost_mean"] < sh["by_family"]["gradual_lamp_aging"]["cost_mean"]
        ),
        "beat_softmax_strongbb_pid_ekf": (
            sv["cost_mean"] < sd_sm["cost_mean"]
            and sv["cost_mean"] < sbb["cost_mean"]
            and sv["cost_mean"] < spid["cost_mean"]
            and sv["cost_mean"] < sekf["cost_mean"]
            and sv["scrap_rate_pct"] < sd_sm["scrap_rate_pct"]
            and sv["scrap_rate_pct"] < sbb["scrap_rate_pct"]
            and sv["scrap_rate_pct"] < spid["scrap_rate_pct"]
        ),
        "beat_noabstain_on_scrap_and_cost": sv["cost_mean"] < sno["cost_mean"] and sv["scrap_rate_pct"] < sno["scrap_rate_pct"],
        "nonid_abstain_ge_85pct_and_fc_le_15pct": sv["nonid_abstain_rate"] >= 0.85 and sv["false_commit_rate"] <= 0.15,
    }
    print("\n[表 4] v10.3 预注册 5 条证伪判据自动裁决（注：单场景 n=8，8/8 对应 95% 下界约 63%）")
    for k, v in checks.items():
        print(f"  · {k:44s}: {'PASS ✓' if v else 'FALSIFIED ✗'}")

    payload = {
        "protocol_version": "rtp_v10_3_stage2_meta_prereg_FROZEN",
        "simulator_sha256": "082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41",
        "claim_boundary": "台架 2（300mm 多区 RTP 15 片批产仿真机制验证，含 5 项隐藏结构失配），绝非晶圆厂实际产线已验证。",
        "sigma_probe": anchor.sigma_nom,
        "sigma_prod": sigma_prod,
        "handtuned_params": asdict(HANDTUNED_V10_2),
        "meta_learned_params": asdict(learned_p),
        "meta_dev_seeds": META_DEV_SEEDS,
        "meta_dev_trace": meta_trace,
        "sealed_seeds": SEALED_SEEDS_V10_3,
        "paired_wtl_v10_3_meta": paired,
        "falsification_checks_v10_3": checks,
        "summaries": all_sum,
        "raw_lots": all_raw,
    }
    with open(OUT_V10_3_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存 v10.3 完整逐批原始 JSON 报告（320 批 / 4800 片明细）: {OUT_V10_3_JSON}")


if __name__ == "__main__":
    main()
