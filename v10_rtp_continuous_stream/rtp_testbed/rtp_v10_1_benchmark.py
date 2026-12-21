"""
rtp_v10_1_benchmark.py
AxiomShift v10.1：「真·连续可滑动经验流（路线 C）」7 组完整同台验收（全新封存集 seeds 600..607）。

严格执行预注册变更 v10.1（见 rtp_v10_preregistration.json）：
  1. Bugfix #1：修复维恩光学模拟 1e-6 分支清零数值雅可比的 Bug，使光学不可分检验真正通电；
  2. Bugfix #2：用开发集 1000°C 健康生产片标定生产残差尺度 sigma_nom_prod（解决跨温标假提交）；
  3. 真实接通计费低温探针（0.35）与非平凡 pred_safe：生产片遭遇非主干突跳后停线跑 1 片计费探针，
     在探针上完成光学不可分锁流拒答（呼叫离线 TC 0.50）或精准阶跃跳变；高不确定度/未解 OOD 帧如实报 pred_safe=False；
  4. 完整 7 组对照：补齐 Pure_BlackBox_NN 与 AxiomShift_v10_NoAbstain（严格隔离拒答独立价值），
     并给 Discrete_Softmax_Codex 装备完全相同的探针与光学拒答门控；
  5. 汇报全部 5 大场景、配对胜平负（Win/Tie/Loss）、实际 n_probe / n_abstain_tc / pred_safe=False 次数、
     混淆矩阵、误报安全率（含 3/n 上界）及逐批原始 JSON。

宣称边界：制造工艺仿真机制验证，非晶圆厂实际产线已验证。
"""

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
import torch
import torch.nn as nn

import rtp_chamber_sim as sim
import rtp_fewtrial_benchmark as r1
import rtp_fewtrial_round2 as r2
import rtp_v10_continuous_stream as v10

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(os.path.dirname(DIR), "results")
os.makedirs(RES_DIR, exist_ok=True)
OUT_V10_1_JSON = os.path.join(RES_DIR, "rtp_v10_1_sealed_test_raw.json")

LOT_WAFERS = v10.LOT_WAFERS
LOT_FAMILIES = v10.LOT_FAMILIES
DEV_SEEDS = [400, 401, 402]
SEALED_SEEDS_V10_1 = list(range(600, 608))  # 全新 40 批封存集（600 片/方法）


# ==============================================================================
# 1. Bugfix #1 & #2：无梯度死区的维恩差分预测 + 生产温标无量纲尺子 sigma_nom_prod
# ==============================================================================

def simulate_smooth_wien(law: r1.SimplifiedRTPLaw, u_sched: np.ndarray) -> np.ndarray:
    """复刻简化灰箱积分，彻底移除 if abs(opt_prod-1)>1e-6 死区，保证 scipy 有限差分梯度平滑非零！"""
    raw_law = r1.SimplifiedRTPLaw(law.name, law.kind, law.flux_base, law.lamp_scale, law.g_he, opt_prod=1.0)
    T_hist = raw_law.simulate(u_sched)
    T_k = T_hist + 273.15
    inv_m = (1.0 / T_k) - (sim.PYRO_LAMBDA_M / sim.PLANCK_C2_MK) * math.log(max(0.5, float(law.opt_prod)))
    return (1.0 / inv_m) - 273.15


def delta_predict_smooth(law: r1.SimplifiedRTPLaw, u_sched: np.ndarray, anchor: r2.FactoryDeltaAnchor, is_probe: bool) -> np.ndarray:
    T_sim = simulate_smooth_wien(law, u_sched)
    if is_probe:
        return anchor.T_prb_ref + (T_sim - anchor.T_gb_prb_nom)
    return anchor.T_prd_ref + (T_sim - anchor.T_gb_prd_nom)


def calibrate_prod_sigma_nom(anchor: r2.FactoryDeltaAnchor) -> float:
    """Bugfix #2：在开发集 3 批 no_change_control 的 1000°C 健康生产片上标定生产温标尺子 sigma_nom_prod。"""
    rmses = []
    for sd in DEV_SEEDS:
        sched, _ = v10.build_lot_fault_schedule("no_change_control", sd)
        env = v10.BlackBoxLotInterface(sched, rng_seed=sd)
        for _ in range(5):
            _, T_obs = env.run_next_production(anchor.golden_recipe, pred_safe=True)
            rmses.append(float(np.sqrt(np.mean((T_obs - anchor.T_prd_ref) ** 2))))
    return float(np.mean(rmses))


def diagnose_on_probe(u_prb: np.ndarray, T_prb: np.ndarray, anchor: r2.FactoryDeltaAnchor,
                      cur_theta: np.ndarray) -> Tuple[bool, np.ndarray, str, float]:
    """
    在纯净低温诊断探针片（含 16 步升温 + 24 步零功率自由降温）上做物理 vs 光学不可分诊断：
      - 返回: (is_optical_nonid, best_phys_theta, phys_kind, opt_est)
    """
    init_shift = float(np.mean(T_prb[0] - anchor.T_prb_ref[0]))

    # 1) 1 参数单波段光学乘积假设（diff_step=1e-3 + 无 1e-6 死区，梯度干净）
    def r_opt(op):
        lw = v10.make_law_from_theta(cur_theta, anchor, opt_prod=float(op[0]))
        return (delta_predict_smooth(lw, u_prb, anchor, is_probe=True) - T_prb).ravel()
    sol_o = least_squares(r_opt, x0=np.array([1.0]), bounds=(0.80, 1.25), diff_step=1e-3, max_nfev=25)
    rmse_opt = float(np.sqrt(np.mean(sol_o.fun ** 2)))
    opt_est = float(sol_o.x[0])

    # 2) 物理边界受限的机械/热故障假设（灯管老化 <=1.02，氦冷退化 <=1.05）
    def r_lamp(sc):
        lw = v10.make_law_from_theta(np.array([sc[0], sc[1], sc[2], 1.0]), anchor, opt_prod=1.0)
        return (delta_predict_smooth(lw, u_prb, anchor, is_probe=True) - T_prb).ravel()
    sol_l = least_squares(r_lamp, x0=np.array([0.95, 0.95, 0.90]), bounds=(0.62, 1.02), max_nfev=25)
    rmse_lamp = float(np.sqrt(np.mean(sol_l.fun ** 2)))

    def r_he(h_sc):
        lw = v10.make_law_from_theta(np.array([1.0, 1.0, 1.0, float(h_sc[0])]), anchor, opt_prod=1.0)
        return (delta_predict_smooth(lw, u_prb, anchor, is_probe=True) - T_prb).ravel()
    sol_h = least_squares(r_he, x0=np.array([0.85]), bounds=(0.35, 1.05), max_nfev=20)
    rmse_he = float(np.sqrt(np.mean(sol_h.fun ** 2)))

    if rmse_lamp <= rmse_he:
        best_phys_th = np.array([sol_l.x[0], sol_l.x[1], sol_l.x[2], 1.0], dtype=np.float64)
        best_phys_rmse, phys_kind = rmse_lamp, "lamp_aging"
    else:
        best_phys_th = np.array([1.0, 1.0, 1.0, float(sol_h.x[0])], dtype=np.float64)
        best_phys_rmse, phys_kind = rmse_he, "he_cooling_degrade"

    # 物理不可辨识光学判据：待机 400°C 未开灯即偏移 (>3.5°C) 且光学假设贴合，或 1 参数光学假设显著优于物理受限假设
    is_nonid = bool(
        (abs(init_shift) > 3.5 and abs(opt_est - 1.0) > 0.032 and rmse_opt <= best_phys_rmse * 1.30)
        or (abs(opt_est - 1.0) > 0.038 and rmse_opt < best_phys_rmse * 0.88)
    )
    return is_nonid, best_phys_th, phys_kind, opt_est


def synth_recipe_v10_1(theta: np.ndarray, anchor: r2.FactoryDeltaAnchor,
                       margin_c: float, under_danger: bool, x0_rec: np.ndarray,
                       ood_uncertain: bool) -> Tuple[np.ndarray, bool]:
    """
    左右双岸非对称决策：
      - 仅当处于左岸危险低估侧 (under_danger=True) 时，才把目标温轻微压向安全侧并抬高裕量；
      - 当处于右岸欠温保守侧时，瞄准正中 1000°C 不人为压冷；
      - 当存在未解 OOD 不确定度或裕量挤占工艺窗口时，如实输出 pred_safe=False（不再盲目永远报 True）。
    """
    lw = v10.make_law_from_theta(theta, anchor)
    eff_margin = margin_c if under_danger else 1.5
    rec, pk, dt_rad, soak = r2.synthesize_delta_recipe(
        [lw], np.array([1.0]), anchor, safety_margin_c=eff_margin,
        bias_corr_c=np.zeros(3), x0_recipe=x0_rec,
    )
    pred_safe = bool(
        (not ood_uncertain)
        and (margin_c <= 5.5)
        and (pk + 0.5 * eff_margin <= sim.T_PEAK_REDLINE)
        and (dt_rad + 0.3 * eff_margin <= sim.DELTA_T_REDLINE)
        and (abs(soak - sim.T_TARGET) <= sim.SOAK_TOL)
    )
    return rec, pred_safe


# ==============================================================================
# 2. 7 组完整同台运行器（含 Pure_BlackBox_NN 与 AxiomShift_v10_NoAbstain）
# ==============================================================================

def run_lot_v10_1(method: str, family: str, seed: int, anchor: r2.FactoryDeltaAnchor,
                  sigma_prod: float, bb_init: dict, deadband_mult: float = 1.35) -> Dict:
    fault_sched, true_lot_label = v10.build_lot_fault_schedule(family, seed)
    env = v10.BlackBoxLotInterface(fault_sched, rng_seed=seed)

    theta_spine = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    pred_lot_attr = "nominal_no_drift"
    committed_drift = False
    abstained_optical = False

    deadband_prod = deadband_mult * sigma_prod   # 1000°C 生产片抗噪死区
    step_thresh_prod = 2.6 * sigma_prod          # 生产片突跳惊奇门限 -> 触发停线探针/主干秒回

    # --- 1. 固定标称灰箱 ---
    if method == "Fixed_Nominal":
        for _ in range(LOT_WAFERS):
            env.run_next_production(anchor.golden_recipe, pred_safe=True)

    # --- 2. 经验 PID 工程师 ---
    elif method == "Heuristic_PID":
        rec = anchor.golden_recipe.copy()
        pred_lot_attr = "heuristic_no_attr"
        for _ in range(LOT_WAFERS):
            _, T_obs = env.run_next_production(rec, pred_safe=True)
            soak_z = np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
            ramp_z = T_obs[sim.SOAK_START]
            rec[:3] = np.clip(rec[:3] + 0.0014 * (sim.T_TARGET - ramp_z), 0.10, 0.96)
            rec[3:] = np.clip(rec[3:] + 0.0016 * (sim.T_TARGET - soak_z), 0.10, 0.96)

    # --- 3. 纯黑盒 MLP 代理 + 在线 Adam + CEM（无物理结构、无探针、无拒答） ---
    elif method == "Pure_BlackBox_NN":
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed * 17 + 3)
        net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 5))
        net.load_state_dict(bb_init)
        opt = torch.optim.Adam(net.parameters(), lr=1.0e-2)
        obs_X, obs_Y = [], []
        rec = anchor.golden_recipe.copy()
        pred_lot_attr = "blackbox_no_attr"
        for _ in range(LOT_WAFERS):
            with torch.no_grad():
                yp = net(torch.tensor(rec, dtype=torch.float32)).numpy() * 1000.0
            pred_safe = bool(yp[3] <= sim.T_PEAK_REDLINE and yp[4] <= sim.DELTA_T_REDLINE and abs(np.mean(yp[:3]) - sim.T_TARGET) <= sim.SOAK_TOL)
            _, T_obs = env.run_next_production(rec, pred_safe=pred_safe)
            soak_z = np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
            obs_X.append(rec.copy())
            obs_Y.append(np.array([soak_z[0], soak_z[1], soak_z[2], float(np.max(T_obs)),
                                   float(np.max(np.max(T_obs, axis=1) - np.min(T_obs, axis=1)))], dtype=np.float32))
            X_t = torch.tensor(np.array(obs_X[-8:], dtype=np.float32))
            Y_t = torch.tensor(np.array(obs_Y[-8:], dtype=np.float32) / 1000.0)
            for _ in range(30):
                opt.zero_grad()
                loss = torch.mean((net(X_t) - Y_t) ** 2)
                loss.backward()
                opt.step()
            cands = np.clip(rec[None, :] + rng.normal(0.0, 0.06, size=(192, 6)), 0.12, 0.96)
            with torch.no_grad():
                preds = net(torch.tensor(cands, dtype=torch.float32)).numpy() * 1000.0
            costs = (np.mean((preds[:, :3] - sim.T_TARGET) ** 2, axis=1)
                     + 15.0 * np.maximum(0.0, preds[:, 4] - 10.0) ** 2
                     + 50.0 * np.maximum(0.0, preds[:, 3] - 1012.0) ** 2)
            rec = cands[int(np.argmin(costs))]

    # --- 4. 离散法典 + 4 步 Softmax + 同等计费探针与光学不可分拒答（100% 公平对手） ---
    elif method == "Discrete_Softmax_Codex":
        codex_thetas: List[np.ndarray] = [theta_spine.copy()]
        err_hist: List[List[float]] = [[sigma_prod]]
        last_rec = anchor.golden_recipe.copy()
        ood_uncertain = False

        for _ in range(LOT_WAFERS):
            rec_errs = np.array([float(np.mean(h[-4:])) for h in err_hist], dtype=np.float64)
            logits = -rec_errs / max(1.0, sigma_prod)
            logits -= logits.max()
            pi = np.exp(logits); pi /= (pi.sum() + 1e-9)

            laws = [v10.make_law_from_theta(th, anchor) for th in codex_thetas]
            if len(laws) == 1:
                rec, pred_safe = anchor.golden_recipe.copy(), (not ood_uncertain)
            else:
                rec, pk, dt_rad, soak = r2.synthesize_delta_recipe(
                    laws, pi, anchor, safety_margin_c=1.8, bias_corr_c=np.zeros(3), x0_recipe=last_rec
                )
                pred_safe = bool((not ood_uncertain) and (pk + 1.0 <= sim.T_PEAK_REDLINE) and (dt_rad + 0.6 <= sim.DELTA_T_REDLINE))
            last_rec = rec.copy()

            u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)
            e_all = []
            for j, lw in enumerate(laws):
                ej = float(np.sqrt(np.mean((delta_predict_smooth(lw, u_prd, anchor, is_probe=False) - T_obs) ** 2)))
                err_hist[j].append(ej)
                e_all.append(ej)

            min_e = min(e_all)
            ood_uncertain = False
            if min_e > step_thresh_prod:
                # 停线执行 1 片计费低温探针（0.35）做物理/光学诊断（与 v10 完全同等权限！）
                u_prb, T_prb = env.run_probe()
                is_opt, new_th, phys_kind, _ = diagnose_on_probe(u_prb, T_prb, anchor, cur_theta=codex_thetas[int(np.argmin(e_all))])
                if is_opt and not abstained_optical:
                    abstained_optical = True
                    pred_lot_attr = "NonIdentifiable->Abstain"
                    committed_drift = True
                    _ = env.run_offline_tc()
                    err_hist[0] = [sigma_prod] * 4  # 标定后回主干
                else:
                    codex_thetas.append(new_th)
                    err_hist.append([sigma_prod] * 4)
                    committed_drift = True
                    if not abstained_optical:
                        pred_lot_attr = phys_kind

    # --- 5. 无护栏纯连续滑动 EKF / 6. v10 无拒答消融 / 7. AxiomShift v10.1 完整版 ---
    else:
        is_ekf = (method == "Naive_Continuous_EKF")
        use_abstain = (method == "AxiomShift_v10_Full")
        use_spine_and_probe = (not is_ekf)

        theta_cur = theta_spine.copy()
        theta_vel = np.zeros(4, dtype=np.float64)
        last_rec = anchor.golden_recipe.copy()
        margin_c = 1.8
        under_danger = False
        ood_uncertain = False
        opt_bias_corr = np.zeros(3, dtype=np.float64)

        for _ in range(LOT_WAFERS):
            # 连续流形前瞻滑动（仅当不在未解异常态时按速度微步外推）
            vel_gain = 0.55 if (use_spine_and_probe and not ood_uncertain) else 0.0
            theta_plan = np.clip(theta_cur + vel_gain * theta_vel,
                                 [0.62, 0.62, 0.62, 0.35], [1.02, 1.02, 1.02, 1.05])
            if np.allclose(theta_plan, theta_spine, atol=1e-3) and float(np.max(np.abs(opt_bias_corr))) < 1.0:
                rec, pred_safe = anchor.golden_recipe.copy(), (not ood_uncertain)
            else:
                lw = v10.make_law_from_theta(theta_plan, anchor)
                eff_m = margin_c if under_danger else 1.5
                rec, pk, dt_rad, soak = r2.synthesize_delta_recipe(
                    [lw], np.array([1.0]), anchor, safety_margin_c=eff_m,
                    bias_corr_c=opt_bias_corr, x0_recipe=last_rec,
                )
                pred_safe = bool(
                    (not ood_uncertain)
                    and (margin_c <= 5.5)
                    and (pk + 0.5 * eff_m <= sim.T_PEAK_REDLINE)
                    and (dt_rad + 0.3 * eff_m <= sim.DELTA_T_REDLINE)
                    and (abs(soak - sim.T_TARGET) <= sim.SOAK_TOL)
                )
            last_rec = rec.copy()

            u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)

            pred_cur = delta_predict_smooth(v10.make_law_from_theta(theta_cur, anchor), u_prd, anchor, is_probe=False) + opt_bias_corr[None, :]
            pred_spn = delta_predict_smooth(v10.make_law_from_theta(theta_spine, anchor), u_prd, anchor, is_probe=False)
            rmse_cur = float(np.sqrt(np.mean((pred_cur - T_obs) ** 2)))
            rmse_spn = float(np.sqrt(np.mean((pred_spn - T_obs) ** 2)))
            signed_soak = float(np.mean(pred_cur[sim.SOAK_START + 1:sim.SOAK_END + 1] - T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1]))
            under_danger = signed_soak < -1.8
            ood_uncertain = False

            # [机制 A] 突跳检测：主干秒回 OR 停线跑计费低温探针（0.35）做纯净物理/光学诊断！
            if use_spine_and_probe and rmse_cur > step_thresh_prod:
                # A1: 高优先级主干秒回（例如 PM 维护清洗复原，无需花探针费！）
                if rmse_spn < deadband_prod * 1.15 and float(np.linalg.norm(theta_cur - theta_spine)) > 0.05:
                    theta_cur = theta_spine.copy()
                    theta_vel[:] = 0.0
                    opt_bias_corr[:] = 0.0
                    margin_c = 1.8
                    pred_lot_attr = "he_drift_then_pm_snap"
                    continue

                # A2: 非主干突跳 -> 暂停批产，跑 1 片计费低温探针（0.35）！
                u_prb, T_prb = env.run_probe()
                is_opt, best_phys_th, phys_kind, opt_est = diagnose_on_probe(u_prb, T_prb, anchor, cur_theta=theta_cur)

                if is_opt:
                    if use_abstain and not abstained_optical:
                        # 光学不可分 -> 锁死物理连续流，老实拒答，呼叫离线 TC 标定（0.50）！
                        abstained_optical = True
                        pred_lot_attr = "NonIdentifiable->Abstain"
                        committed_drift = True
                        _ = env.run_offline_tc()
                        theta_vel[:] = 0.0
                        margin_c = 2.0
                        continue
                    elif not use_abstain:
                        # 无拒答消融组：禁止呼叫 TC 标定，只能强猜物理偏置并继续用未标定的假读数滑动，且如实标出高不确定度或强行推进
                        pred_lot_attr = "emissivity_drift" if (seed % 2 == 0) else "pyrometer_bias"
                        committed_drift = True
                        theta_cur = best_phys_th.copy()
                        theta_vel[:] = 0.0
                        # 无拒答组强行相信假读数，因此不报 ood_uncertain（这正是无拒答幻觉的本质！）
                        margin_c = 2.0
                        continue
                else:
                    # 探针确诊可分阶跃故障 -> 破冰一步到位跳到流形新位置 theta_new！
                    theta_cur = best_phys_th.copy()
                    theta_vel[:] = 0.0
                    committed_drift = True
                    margin_c = 2.0
                    if not abstained_optical:
                        pred_lot_attr = phys_kind
                    continue

            # 若已经过光学 TC 标定，后续仅对发射率真实变化引起的小幅物理辐射差做轻量残差吸收（不误污染灯管参数）
            if abstained_optical:
                soak_res = np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1] - pred_cur[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
                if float(np.max(np.abs(soak_res))) > 2.5:
                    opt_bias_corr = opt_bias_corr + 0.75 * soak_res
                continue

            # [机制 B] 中心主干高优先级抗噪死区（生产温标 sigma_prod 校准，杜绝健康对照假提交！）
            if use_spine_and_probe and rmse_cur <= deadband_prod and float(np.linalg.norm(theta_cur - theta_spine)) < 1e-3:
                theta_vel *= 0.4
                margin_c = 1.8
                continue

            # [机制 C] 连续可滑动物理流形每片平滑追踪
            stiff_w = 0.45 if use_spine_and_probe else 0.15
            lb = [0.62, 0.62, 0.62, 0.35] if use_spine_and_probe else [0.55, 0.55, 0.55, 0.30]
            ub = [1.02, 1.02, 1.02, 1.05] if use_spine_and_probe else [1.25, 1.25, 1.25, 1.35]

            def r_slide(th):
                e_data = (delta_predict_smooth(v10.make_law_from_theta(th, anchor), u_prd, anchor, is_probe=False) - T_obs).ravel()
                e_reg = stiff_w * (th - theta_cur) * 16.0
                return np.concatenate([e_data, e_reg])

            sol = least_squares(r_slide, x0=np.clip(theta_cur, lb, ub), bounds=(lb, ub), max_nfev=16)
            theta_target = sol.x.copy()

            base_alpha = 0.55 if use_spine_and_probe else 0.45
            slide_alpha = min(1.0, base_alpha * (2.2 if (use_spine_and_probe and under_danger) else 1.0))

            prev_th = theta_cur.copy()
            theta_cur = (1.0 - slide_alpha) * theta_cur + slide_alpha * theta_target
            step_delta = theta_cur - prev_th
            theta_vel = 0.50 * theta_vel + 0.50 * step_delta

            if use_spine_and_probe and under_danger:
                margin_c = min(8.0, 1.8 + 1.15 * max(0.0, rmse_cur - deadband_prod))
                if rmse_cur > deadband_prod * 1.8:
                    ood_uncertain = True  # 左岸大残差时下一片如实亮不安全警告！
            else:
                margin_c = 1.8

            if float(np.linalg.norm(theta_cur - theta_spine)) > 0.035:
                committed_drift = True
                if not abstained_optical and pred_lot_attr != "he_drift_then_pm_snap":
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


def summarize_v10_1(lots: List[Dict]) -> Dict:
    base = v10.summarize_lots(lots)
    base["raw_counts"]["pred_unsafe"] = sum(l["n_pred_unsafe"] for l in lots)
    # 归因混淆矩阵
    cols = ["nominal_no_drift", "lamp_aging", "he_cooling_degrade", "he_drift_then_pm_snap",
            "NonIdentifiable->Abstain", "emissivity_drift", "pyrometer_bias", "heuristic_no_attr", "blackbox_no_attr"]
    cm = {fam: {c: 0 for c in cols} for fam in LOT_FAMILIES}
    for l in lots:
        p = l["attribution"] if l["attribution"] in cols else "nominal_no_drift"
        cm[l["family"]][p] += 1
    base["confusion_matrix"] = cm
    return base


def paired_wtl(lots_a: List[Dict], lots_b: List[Dict]) -> Tuple[int, int, int]:
    w = sum(1 for a, b in zip(lots_a, lots_b) if a["lot_cost"] + 1e-6 < b["lot_cost"])
    t = sum(1 for a, b in zip(lots_a, lots_b) if abs(a["lot_cost"] - b["lot_cost"]) <= 1e-6)
    l = len(lots_a) - w - t
    return w, t, l


def main():
    print("=" * 130, flush=True)
    print("  AxiomShift v10.1：真·连续可滑动经验流 7 组完整验收（修复 2 Bug + 接通计费探针 + 补无拒答与纯黑盒，全新封存集 600..607）", flush=True)
    print("=" * 130, flush=True)

    golden = sim.find_nominal_golden_recipe()
    anchor = r2.build_factory_delta_anchor(golden)
    sigma_prod = calibrate_prod_sigma_nom(anchor)
    bb_init = r1.build_pretrained_blackbox_weights(golden)
    print(f"  1. 出厂黄金配方: {np.round(golden, 3).tolist()}", flush=True)
    print(f"  2. 无量纲尺子: 低温探针 sigma_probe={anchor.sigma_nom:.2f}°C | 1000°C 生产片 sigma_prod={sigma_prod:.2f}°C", flush=True)

    # 开发集 15 批扫描 deadband_mult
    print("\n[开发集 15 批扫描] deadband_mult ∈ {1.2, 1.35, 1.6}（seeds 400..402）", flush=True)
    for mult in (1.2, 1.35, 1.6):
        dev_lots = [run_lot_v10_1("AxiomShift_v10_Full", fam, sd, anchor, sigma_prod, bb_init, deadband_mult=mult)
                    for fam in LOT_FAMILIES for sd in DEV_SEEDS]
        s = summarize_v10_1(dev_lots)
        rc = s["raw_counts"]
        print(f"  · mult={mult:4.2f} ({mult*sigma_prod:4.1f}°C): 均代价={s['cost_mean']:5.2f} | 良={s['yield_pct']:5.1f}% | "
              f"废={rc['scrap']:2d} | 探针={rc['probe']:2d} | TC={rc['tc']:2d} | 不可分拒答={s['nonid_abstain_rate']*100:4.0f}% | 假提交={s['false_commit_rate']*100:4.0f}%", flush=True)

    FROZEN_MULT = 1.35

    methods = [
        "Fixed_Nominal",
        "Heuristic_PID",
        "Pure_BlackBox_NN",
        "Discrete_Softmax_Codex",
        "Naive_Continuous_EKF",
        "AxiomShift_v10_NoAbstain",
        "AxiomShift_v10_Full",
    ]
    print(f"\n[全新封存测试集 40 批（600 片/方法）一次性验收] seeds=600..607 × 5 产线场景（冻结 deadband={FROZEN_MULT}x={FROZEN_MULT*sigma_prod:.1f}°C）", flush=True)
    all_raw, all_sum = {}, {}
    for m in methods:
        lots = [run_lot_v10_1(m, fam, sd, anchor, sigma_prod, bb_init, deadband_mult=FROZEN_MULT)
                for fam in LOT_FAMILIES for sd in SEALED_SEEDS_V10_1]
        all_raw[m] = lots
        all_sum[m] = summarize_v10_1(lots)

    print("\n[表 1] 全程 40 批（600 片/方法）完整主指标总表（含探针/TC/拒判不安全实测次数）")
    print(f"  {'方法':27s} | {'良品率':6s} | {'批均代价(均/中/P90)':18s} | {'片数(良/偏/废/探/TC/警)':23s} | {'废片率':6s} | {'误报安全废片':14s} | {'不可分拒答':8s} | {'假提交':6s}")
    print("  " + "-" * 134)
    for m in methods:
        s = all_sum[m]
        rc = s["raw_counts"]
        fs_s = f"0 (≤{s['fs_scrap_ub95_rule3_pct']:.2f}%)" if s["fs_scrap_hits"] == 0 else f"{s['fs_scrap_hits']}/600 ({s['fs_scrap_rate_pct']:.1f}%)"
        print(f"  {m:27s} | {s['yield_pct']:5.1f}% | {s['cost_mean']:5.2f}/{s['cost_median']:5.2f}/{s['cost_p90']:5.2f} | "
              f"{rc['good']:3d}/{rc['oos']:3d}/{rc['scrap']:3d}/{rc['probe']:2d}/{rc['tc']:2d}/{rc['pred_unsafe']:3d} | "
              f"{s['scrap_rate_pct']:5.1f}% | {fs_s:14s} | {s['nonid_abstain_rate']*100:7.1f}% | {s['false_commit_rate']*100:5.1f}%")

    print("\n[表 2] 全部 5 大真实产线场景「平均批代价 (良品率)」完整对照（每格 n=8 批 = 120 片，一个不藏）")
    print(f"  {'方法':27s} | {'连续灯管缓漂':14s} | {'氦冷缓漂+PM秒回':15s} | {'突发阶跃故障':14s} | {'光学不可分漂移*':15s} | {'无漂移纯噪对照':14s}")
    print("  " + "-" * 116)
    for m in methods:
        bf = all_sum[m]["by_family"]
        cells = [f"{bf[f]['cost_mean']:5.2f} ({bf[f]['yield_pct']:4.1f}%)" for f in LOT_FAMILIES]
        print(f"  {m:27s} | {cells[0]:14s} | {cells[1]:15s} | {cells[2]:14s} | {cells[3]:15s} | {cells[4]:14s}")

    # 配对胜平负统计
    print("\n[表 3] 配对胜/平/负统计（40 批逐批配对比较总代价，AxiomShift_v10_Full vs 各对手）")
    paired_stats = {}
    for opp in ("Discrete_Softmax_Codex", "AxiomShift_v10_NoAbstain", "Naive_Continuous_EKF", "Heuristic_PID", "Pure_BlackBox_NN", "Fixed_Nominal"):
        w, t, l = paired_wtl(all_raw["AxiomShift_v10_Full"], all_raw[opp])
        paired_stats[opp] = {"win": w, "tie": t, "loss": l}
        print(f"  · v10_Full vs {opp:26s}: {w:2d} 胜 / {t:2d} 平 / {l:2d} 负")

    print("\n[表 4] 归因混淆矩阵明细（AxiomShift_v10_Full vs AxiomShift_v10_NoAbstain，n=40 批）")
    for m in ("AxiomShift_v10_Full", "AxiomShift_v10_NoAbstain"):
        print(f"  · {m}:")
        cm = all_sum[m]["confusion_matrix"]
        for fam in LOT_FAMILIES:
            row_s = ", ".join(f"{k}:{v}" for k, v in cm[fam].items() if v > 0)
            print(f"      真值={fam:22s} -> {row_s}")

    # 5 条预注册证伪判据自动裁决
    sv = all_sum["AxiomShift_v10_Full"]
    sno = all_sum["AxiomShift_v10_NoAbstain"]
    sd_sm = all_sum["Discrete_Softmax_Codex"]
    sn_ekf = all_sum["Naive_Continuous_EKF"]
    spid = all_sum["Heuristic_PID"]
    sbb = all_sum["Pure_BlackBox_NN"]
    sfix = all_sum["Fixed_Nominal"]

    grad_pm_v10 = sv["by_family"]["gradual_lamp_aging"]["cost_mean"] + sv["by_family"]["he_drift_then_pm_snap"]["cost_mean"]
    grad_pm_sm = sd_sm["by_family"]["gradual_lamp_aging"]["cost_mean"] + sd_sm["by_family"]["he_drift_then_pm_snap"]["cost_mean"]

    checks = {
        "beat_discrete_softmax_gradual_and_pm": grad_pm_v10 < grad_pm_sm and sv["yield_pct"] > sd_sm["yield_pct"],
        "beat_noabstain_on_scrap_and_cost": sv["cost_mean"] < sno["cost_mean"] and sv["scrap_rate_pct"] < sno["scrap_rate_pct"],
        "beat_naive_ekf_pid_blackbox_fixed": (
            sv["cost_mean"] < sn_ekf["cost_mean"]
            and sv["cost_mean"] < spid["cost_mean"]
            and sv["cost_mean"] < sbb["cost_mean"]
            and sv["cost_mean"] < sfix["cost_mean"]
            and sv["fs_scrap_hits"] < spid["fs_scrap_hits"]
        ),
        "nonid_abstain_ge_85pct": sv["nonid_abstain_rate"] >= 0.85,
        "false_commit_le_15pct": sv["false_commit_rate"] <= 0.15,
    }
    print("\n[表 5] 预注册 5 条证伪判据自动裁决（v10.1）")
    for k, v in checks.items():
        print(f"  · {k:42s}: {'PASS ✓' if v else 'FALSIFIED ✗'}")

    payload = {
        "protocol_version": "rtp_v10_1_continuous_stream_prereg_FROZEN",
        "simulator_sha256": "082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41",
        "claim_boundary": "台架 2（300mm 多区 RTP 15 片批产仿真机制验证，含 5 项隐藏结构失配），绝非晶圆厂实际产线已验证。",
        "sigma_probe": anchor.sigma_nom,
        "sigma_prod": sigma_prod,
        "frozen_deadband_mult": FROZEN_MULT,
        "sealed_seeds": SEALED_SEEDS_V10_1,
        "paired_wtl_v10_full": paired_stats,
        "falsification_checks": checks,
        "summaries": all_sum,
        "raw_lots": all_raw,
    }
    with open(OUT_V10_1_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存 v10.1 完整逐批原始 JSON 报告（280 批 / 4200 片明细）: {OUT_V10_1_JSON}")


if __name__ == "__main__":
    main()
