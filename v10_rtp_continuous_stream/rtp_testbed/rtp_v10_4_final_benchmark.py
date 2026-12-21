"""
rtp_v10_4_final_benchmark.py
AxiomShift v10.4（台架 2 封箱验收版）：彻底清零 Muse 对 v10.3 提出的全部 4 处收紧 + 2 处提醒！

六项精准修补（见 rtp_v10_4_preregistration.json）：
  1. 删除闲置参数 stiff_w（固定数值小阻尼 0.10），扩宽 4 项有效流常数网格做独立开发集坐标网格优化；
  2. 真实消费 TC 返回值 opt_prod_tc 作为校准后物理发射率 eps_eff 拟合的先验初值；
  3. 修复 Strong_BlackBox_MIMO_R2R 目标向量 Bug（瞄准真实健康目标轨迹 bb_y0 + 抗噪死区），打造真正强劲的工业黑盒对手；
  4. 原始 JSON 逐批保存 true_subfamily（emissivity_drift / pyrometer_bias），输出 6 行子类型混淆矩阵；删除 NoAbstain 的 seed%2 硬编码；
  5. 引入外推距离感知径向安全裕度，提升 pred_unsafe 预警与真实废片的对齐度；
  6. 全新封存集 seeds 900..907（40 批 × 8 方法 = 4,800 片）一次性验收。

宣称边界：台架 2（300mm 多区 RTP）制造工艺仿真机制验证，绝非产线已验证。
"""

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

import rtp_chamber_sim as sim
import rtp_fewtrial_round2 as r2
import rtp_v10_continuous_stream as v10
import rtp_v10_1_benchmark as v10_1
import rtp_v10_3_meta_stream as v10_3

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(os.path.dirname(DIR), "results")
os.makedirs(RES_DIR, exist_ok=True)
OUT_V10_4_JSON = os.path.join(RES_DIR, "rtp_v10_4_sealed_test_raw.json")

LOT_WAFERS = v10.LOT_WAFERS
LOT_FAMILIES = v10.LOT_FAMILIES
SUBFAMILIES = [
    "gradual_lamp_aging",
    "he_drift_then_pm_snap",
    "sudden_step_fault",
    "emissivity_drift",
    "pyrometer_bias",
    "no_change_control",
]
DEV_SEEDS = [400, 401, 402, 403, 404]        # 25 批独立开发集
SEALED_SEEDS_V10_4 = list(range(900, 908))   # 全新 40 批封存集
STANDBY_OPT_INVARIANT_C = 4.2
NUMERICAL_REG_FIXED = 0.10                   # 删除闲置 stiff_w，仅留极小固定数值阻尼


@dataclass
class ActiveStreamParams:
    """仅保留 4 项真实起作用的流常数（删去闲置的 stiff_w，精准命名：坐标网格优化）。"""
    ema_deadband_mult: float = 1.50
    slide_alpha: float = 0.42
    vel_gain: float = 0.45
    step_thresh_mult: float = 2.60


HANDTUNED_REF = ActiveStreamParams(1.50, 0.42, 0.45, 2.60)


def fit_physical_eps_with_tc_prior(u_prd: np.ndarray, T_obs_cal: np.ndarray,
                                   anchor: r2.FactoryDeltaAnchor, cur_theta: np.ndarray,
                                   opt_prod_tc: float) -> float:
    """消费 TC 标定返回的实测光学倍率 opt_prod_tc 作为发射率物理初值，1 步拟合真实辐射热损。"""
    x0_eps = float(np.clip(opt_prod_tc, 0.85, 1.15))

    def resid(e):
        return (v10_3.delta_predict_eps(cur_theta, anchor, u_prd, is_probe=False, eps_ratio=float(e[0])) - T_obs_cal).ravel()

    sol = least_squares(resid, x0=np.array([x0_eps]), bounds=(0.82, 1.18), diff_step=1e-3, max_nfev=15)
    return float(sol.x[0])


def synth_recipe_v10_4(theta: np.ndarray, anchor: r2.FactoryDeltaAnchor, eps_ratio: float,
                       margin_c: float, under_danger: bool, x0_rec: np.ndarray,
                       ood_uncertain: bool) -> Tuple[np.ndarray, bool]:
    """引入外推距离感知的径向温差安全裕度，对齐 pred_unsafe 与真实高滑移风险。"""
    eff_m = margin_c if under_danger else 1.5
    target_t = sim.T_TARGET - (min(2.0, 0.15 * eff_m) if under_danger else 0.0)

    def pred_fn(p):
        u_s = sim.MultiZoneRTPChamber.build_production_u_schedule(p)
        return v10_3.delta_predict_eps(theta, anchor, u_s, is_probe=False, eps_ratio=eps_ratio)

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

    # 外推不确定度裕度：偏离出厂主干越远，径向结构失配风险越高，安全自判越谨慎
    dist_from_spine = float(np.linalg.norm(theta - np.ones(4)))
    dt_margin = 1.8 + 10.0 * dist_from_spine + 0.25 * eff_m
    pk_margin = 1.5 + 8.0 * dist_from_spine + 0.50 * eff_m

    pred_safe = bool(
        (not ood_uncertain)
        and (margin_c <= 5.5)
        and (pk + pk_margin <= sim.T_PEAK_REDLINE)
        and (dt_rad + dt_margin <= sim.DELTA_T_REDLINE)
        and (abs(soak - sim.T_TARGET) <= sim.SOAK_TOL)
    )
    return rec, pred_safe


def run_lot_v10_4(method: str, family: str, seed: int, anchor: r2.FactoryDeltaAnchor,
                  sigma_prod: float, bb_J: np.ndarray, bb_y0: np.ndarray,
                  params: ActiveStreamParams) -> Dict:
    fault_sched, true_lot_label = v10.build_lot_fault_schedule(family, seed)
    # 明确记录光学真子类型（emissivity_drift / pyrometer_bias），供 6 行混淆矩阵审计！
    true_subfamily = fault_sched[-1].family if family == "optical_nonid_drift" else family

    if method in ("Fixed_Nominal", "Heuristic_PID", "Naive_Continuous_EKF"):
        res = v10_1.run_lot_v10_1(method, family, seed, anchor, sigma_prod, {}, deadband_mult=1.35)
        res["true_subfamily"] = true_subfamily
        return res

    env = v10.BlackBoxLotInterface(fault_sched, rng_seed=seed)
    theta_spine = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    pred_lot_attr = "nominal_no_drift"
    committed_drift = False
    abstained_optical = False

    # --- 真正的强黑盒基线：工业级数据驱动 MIMO R2R（修复目标向量为 bb_y0 + 合理正则 + 抗噪死区） ---
    if method == "Strong_BlackBox_MIMO_R2R":
        rec = anchor.golden_recipe.copy()
        bias_y = np.zeros(6, dtype=np.float64)
        pred_lot_attr = "blackbox_mimo_no_attr"
        # 标称 J 尺度 ~500°C/u，J^T J ~ 2.5e5，正则取 2.5e3（约 1% 阻尼）极其良态！
        J_pinv = np.linalg.solve(bb_J.T @ bb_J + 2.5e3 * np.eye(6), bb_J.T)

        for _ in range(LOT_WAFERS):
            y_pred = bb_y0 + bb_J @ (rec - anchor.golden_recipe) + bias_y
            pred_safe = bool(np.max(y_pred) <= sim.T_PEAK_REDLINE - 4.0 and (np.max(y_pred[3:]) - np.min(y_pred[3:])) <= 12.0)
            _, T_obs = env.run_next_production(rec, pred_safe=pred_safe)
            y_obs = np.concatenate([T_obs[sim.SOAK_START], np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)])
            resid = y_obs - (bb_y0 + bb_J @ (rec - anchor.golden_recipe))
            # 抗噪死区（公平给强黑盒同样防追噪保护）
            if float(np.max(np.abs(resid - bias_y))) > 3.5:
                bias_y = 0.45 * bias_y + 0.55 * resid
            if float(np.max(np.abs(bias_y))) > 3.5:
                du_step = J_pinv @ (-bias_y)
                rec = np.clip(anchor.golden_recipe + np.clip(du_step, -0.30, 0.30), 0.10, 0.96)

    # --- 离散法典 + 4 步 Softmax + 同等探针、t=0 不变量与 TC 消费 ---
    elif method == "Discrete_Softmax_Codex":
        codex_thetas: List[np.ndarray] = [theta_spine.copy()]
        err_hist: List[List[float]] = [[sigma_prod]]
        last_rec = anchor.golden_recipe.copy()
        eps_ratio = 1.0
        opt_prod_tc = 1.0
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
                rec, pred_safe = synth_recipe_v10_4(codex_thetas[0], anchor, eps_ratio, 1.8, False, last_rec, ood_uncertain)
            else:
                laws = [v10.make_law_from_theta(th, anchor) for th in codex_thetas]
                rec, pk, dt_rad, soak = r2.synthesize_delta_recipe(
                    laws, pi, anchor, safety_margin_c=1.8, bias_corr_c=np.zeros(3), x0_recipe=last_rec
                )
                pred_safe = bool((not ood_uncertain) and (pk + 1.5 <= sim.T_PEAK_REDLINE) and (dt_rad + 1.8 <= sim.DELTA_T_REDLINE))
            last_rec = rec.copy()

            u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)

            if abstained_optical:
                pred_cal = v10_3.delta_predict_eps(codex_thetas[0], anchor, u_prd, is_probe=False, eps_ratio=eps_ratio)
                if float(np.sqrt(np.mean((pred_cal - T_obs) ** 2))) > 3.8:
                    eps_ratio = fit_physical_eps_with_tc_prior(u_prd, T_obs, anchor, codex_thetas[0], opt_prod_tc)
                continue

            e_all = []
            for j, th in enumerate(codex_thetas):
                ej = float(np.sqrt(np.mean((v10_3.delta_predict_eps(th, anchor, u_prd, is_probe=False) - T_obs) ** 2)))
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
                    opt_prod_tc = env.run_offline_tc()
                    err_hist[0] = [sigma_prod] * 4
                else:
                    codex_thetas.append(new_th)
                    err_hist.append([sigma_prod] * 4)
                    committed_drift = True
                    pred_lot_attr = phys_kind

    # --- AxiomShift v10_NoAbstain / v10_2_HandTuned / v10_4_CoordOpt ---
    else:
        use_abstain = (method != "AxiomShift_v10_NoAbstain")
        ema_deadband = params.ema_deadband_mult * sigma_prod
        step_thresh = params.step_thresh_mult * sigma_prod

        theta_cur = theta_spine.copy()
        theta_vel = np.zeros(4, dtype=np.float64)
        signed_soak_ema = np.zeros(3, dtype=np.float64)
        eps_ratio = 1.0
        opt_prod_tc = 1.0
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
                rec, pred_safe = synth_recipe_v10_4(theta_plan, anchor, eps_ratio, margin_c, under_danger, last_rec, ood_uncertain)
            last_rec = rec.copy()

            u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)

            if abstained_optical:
                pred_cal = v10_3.delta_predict_eps(theta_cur, anchor, u_prd, is_probe=False, eps_ratio=eps_ratio)
                if float(np.sqrt(np.mean((pred_cal - T_obs) ** 2))) > 3.8:
                    eps_ratio = fit_physical_eps_with_tc_prior(u_prd, T_obs, anchor, theta_cur, opt_prod_tc)
                ood_uncertain = False
                margin_c = 1.8
                continue

            pred_cur = v10_3.delta_predict_eps(theta_cur, anchor, u_prd, is_probe=False, eps_ratio=eps_ratio)
            pred_spn = v10_3.delta_predict_eps(theta_spine, anchor, u_prd, is_probe=False, eps_ratio=1.0)
            rmse_cur = float(np.sqrt(np.mean((pred_cur - T_obs) ** 2)))
            rmse_spn = float(np.sqrt(np.mean((pred_spn - T_obs) ** 2)))
            soak_res_z = np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1] - pred_cur[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
            signed_soak_ema = 0.50 * signed_soak_ema + 0.50 * soak_res_z
            ema_mag = float(np.max(np.abs(signed_soak_ema)))
            under_danger = float(np.mean(soak_res_z)) > 1.8
            standby_shift = abs(float(np.mean(T_obs[0])) - sim.T_STANDBY)
            ood_uncertain = False

            if rmse_cur > step_thresh or standby_shift > STANDBY_OPT_INVARIANT_C:
                if standby_shift <= STANDBY_OPT_INVARIANT_C and rmse_spn < ema_deadband * 1.15 and float(np.linalg.norm(theta_cur - theta_spine)) > 0.05:
                    theta_cur = theta_spine.copy()
                    theta_vel[:] = 0.0
                    signed_soak_ema[:] = 0.0
                    margin_c = 1.8
                    pred_lot_attr = "he_drift_then_pm_snap"
                    continue

                u_prb, T_prb = env.run_probe()
                is_opt, best_phys_th, phys_kind, opt_est = v10_1.diagnose_on_probe(u_prb, T_prb, anchor, cur_theta=theta_cur)
                if is_opt or standby_shift > STANDBY_OPT_INVARIANT_C:
                    if use_abstain:
                        abstained_optical = True
                        pred_lot_attr = "NonIdentifiable->Abstain"
                        committed_drift = True
                        opt_prod_tc = env.run_offline_tc()  # 真实消费返回值 opt_prod_tc！
                        theta_vel[:] = 0.0
                        signed_soak_ema[:] = 0.0
                        margin_c = 2.0
                        continue
                    else:
                        # 彻底删除 seed%2 硬编码：基于纯表观降温残差硬猜（物理上不可分，必然约 50% 错猜！）
                        cool_diff = float(np.mean(T_prb[-1] - anchor.T_prb_ref[-1]))
                        pred_lot_attr = "emissivity_drift" if (cool_diff * (opt_est - 1.0) < 0) else "pyrometer_bias"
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

            if at_spine and ema_mag <= ema_deadband:
                theta_vel *= 0.4
                margin_c = 1.8
                continue

            def r_slide(th):
                e_data = (v10_3.delta_predict_eps(th, anchor, u_prd, is_probe=False, eps_ratio=eps_ratio) - T_obs).ravel()
                e_reg = NUMERICAL_REG_FIXED * (th - theta_cur) * 16.0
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
                if rmse_cur > ema_deadband * 1.4:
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
        "true_subfamily": true_subfamily,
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


def summarize_v10_4(lots: List[Dict]) -> Dict:
    base = v10_1.summarize_v10_1(lots)
    # 额外构建 6 行真子类型混淆矩阵（清晰拆开 emissivity_drift 与 pyrometer_bias）
    cols = ["nominal_no_drift", "lamp_aging", "he_cooling_degrade", "he_drift_then_pm_snap",
            "NonIdentifiable->Abstain", "emissivity_drift", "pyrometer_bias", "heuristic_no_attr", "blackbox_mimo_no_attr"]
    sub_cm = {sf: {c: 0 for c in cols} for sf in SUBFAMILIES}
    for l in lots:
        p = l["attribution"] if l["attribution"] in cols else "nominal_no_drift"
        sub_cm[l["true_subfamily"]][p] += 1
    base["subfamily_confusion_matrix"] = sub_cm
    # 统计预警命中率（在全部废片中，有多少提前亮过 pred_unsafe）
    tot_scr = base["raw_counts"]["scrap"]
    tot_fs = base["fs_scrap_hits"]
    base["scrap_caught_by_warning"] = tot_scr - tot_fs
    return base


def coord_grid_opt_4params(anchor: r2.FactoryDeltaAnchor, sigma_prod: float,
                           bb_J: np.ndarray, bb_y0: np.ndarray) -> Tuple[ActiveStreamParams, List[dict]]:
    """在独立开发集（25 批）上扩宽网格坐标优化 4 项有效流常数（准确命名，不虚标可微元学习）。"""
    def eval_cfg(p: ActiveStreamParams):
        lots = [run_lot_v10_4("AxiomShift_v10_4_CoordOpt", fam, sd, anchor, sigma_prod, bb_J, bb_y0, p)
                for fam in LOT_FAMILIES for sd in DEV_SEEDS]
        s = summarize_v10_4(lots)
        return s["cost_mean"] + 25.0 * s["false_commit_rate"], s

    best_p = ActiveStreamParams(**asdict(HANDTUNED_REF))
    best_obj, best_s = eval_cfg(best_p)
    trace = [{"step": "init_handtuned", "params": asdict(best_p), "dev_cost": best_s["cost_mean"],
              "dev_gradual": best_s["by_family"]["gradual_lamp_aging"]["cost_mean"], "fc": best_s["false_commit_rate"]}]
    print(f"  [Init] dev_cost={best_s['cost_mean']:.2f} (gradual={best_s['by_family']['gradual_lamp_aging']['cost_mean']:.2f}, fc={best_s['false_commit_rate']*100:.0f}%)", flush=True)

    # 扩宽上界：避免 slide_alpha 与 step_thresh_mult 顶死网格边界
    grid = [
        ("slide_alpha", [0.55, 0.75, 0.90, 0.98]),
        ("step_thresh_mult", [3.2, 4.0, 4.8, 5.6]),
        ("vel_gain", [0.25, 0.45, 0.70, 0.95]),
        ("ema_deadband_mult", [1.15, 1.35, 1.55, 1.80]),
    ]
    for field, cands in grid:
        for val in cands:
            d = asdict(best_p)
            if abs(d[field] - val) < 1e-6:
                continue
            d[field] = val
            cp = ActiveStreamParams(**d)
            obj, s = eval_cfg(cp)
            trace.append({"step": f"{field}={val}", "params": d, "dev_cost": s["cost_mean"],
                          "dev_gradual": s["by_family"]["gradual_lamp_aging"]["cost_mean"], "fc": s["false_commit_rate"]})
            if obj + 1e-4 < best_obj:
                best_obj, best_p, best_s = obj, cp, s
                print(f"  [Update] {field}={val} -> dev_cost={s['cost_mean']:.2f} (gradual={s['by_family']['gradual_lamp_aging']['cost_mean']:.2f}, fc={s['false_commit_rate']*100:.0f}%)", flush=True)

    return best_p, trace


def main():
    print("=" * 134, flush=True)
    print("  AxiomShift v10.4（台架 2 封箱版）：清零全部 4 处审计收紧 + 真正强黑盒 MIMO R2R（全新封存集 seeds 900..907）", flush=True)
    print("=" * 134, flush=True)

    golden = sim.find_nominal_golden_recipe()
    anchor = r2.build_factory_delta_anchor(golden)
    sigma_prod = v10_1.calibrate_prod_sigma_nom(anchor)
    bb_J, bb_y0 = v10_3.build_strong_blackbox_jacobian(golden)
    print(f"  1. 标称尺子: sigma_probe={anchor.sigma_nom:.2f}°C | sigma_prod={sigma_prod:.2f}°C | 固定数值阻尼={NUMERICAL_REG_FIXED}", flush=True)

    # 先快速验一下强黑盒在开发集 15 批上是否彻底告别稻草人
    bb_dev = [run_lot_v10_4("Strong_BlackBox_MIMO_R2R", fam, sd, anchor, sigma_prod, bb_J, bb_y0, HANDTUNED_REF)
              for fam in LOT_FAMILIES for sd in DEV_SEEDS[:3]]
    s_bb_dev = summarize_v10_4(bb_dev)
    print(f"  2. 强黑盒开发集自检: 均代价={s_bb_dev['cost_mean']:.2f}, 良品率={s_bb_dev['yield_pct']:.1f}%, "
          f"无漂移={s_bb_dev['by_family']['no_change_control']['cost_mean']:.2f}, 缓漂={s_bb_dev['by_family']['gradual_lamp_aging']['cost_mean']:.2f}", flush=True)

    print("\n[开发集坐标网格优化] 仅在 seeds 400..404（25 批）上优化 4 项有效流常数：", flush=True)
    opt_p, opt_trace = coord_grid_opt_4params(anchor, sigma_prod, bb_J, bb_y0)
    print(f"  -> 手写常数 (v10.2): {asdict(HANDTUNED_REF)}", flush=True)
    print(f"  -> 坐标优化 (v10.4): {asdict(opt_p)}", flush=True)

    methods = [
        ("Fixed_Nominal", HANDTUNED_REF),
        ("Heuristic_PID", HANDTUNED_REF),
        ("Strong_BlackBox_MIMO_R2R", HANDTUNED_REF),
        ("Discrete_Softmax_Codex", HANDTUNED_REF),
        ("Naive_Continuous_EKF", HANDTUNED_REF),
        ("AxiomShift_v10_NoAbstain", opt_p),
        ("AxiomShift_v10_2_HandTuned", HANDTUNED_REF),
        ("AxiomShift_v10_4_CoordOpt", opt_p),
    ]
    print(f"\n[全新封存测试集 40 批（600 片/方法）一次性验收] seeds=900..907 × 5 场景", flush=True)
    all_raw, all_sum = {}, {}
    for m, prm in methods:
        lots = [run_lot_v10_4(m, fam, sd, anchor, sigma_prod, bb_J, bb_y0, prm)
                for fam in LOT_FAMILIES for sd in SEALED_SEEDS_V10_4]
        all_raw[m] = lots
        all_sum[m] = summarize_v10_4(lots)

    print("\n[表 1] 全程 40 批（600 片/方法）完整主指标总表（pred_unsafe 单位：片，上限 600）")
    print(f"  {'方法':28s} | {'良品率':6s} | {'批均代价(均/中/P90)':18s} | {'良/偏/废/探/TC/警(片)':22s} | {'废片率':6s} | {'误报安全废片':14s} | {'不可分拒答':8s} | {'假提交':6s}")
    print("  " + "-" * 134)
    for m, _ in methods:
        s = all_sum[m]
        rc = s["raw_counts"]
        fs_s = f"0 (≤{s['fs_scrap_ub95_rule3_pct']:.2f}%)" if s["fs_scrap_hits"] == 0 else f"{s['fs_scrap_hits']}/600 ({s['fs_scrap_rate_pct']:.1f}%)"
        print(f"  {m:28s} | {s['yield_pct']:5.1f}% | {s['cost_mean']:5.2f}/{s['cost_median']:5.2f}/{s['cost_p90']:5.2f} | "
              f"{rc['good']:3d}/{rc['oos']:3d}/{rc['scrap']:3d}/{rc['probe']:2d}/{rc['tc']:2d}/{rc['pred_unsafe']:3d} | "
              f"{s['scrap_rate_pct']:5.1f}% | {fs_s:14s} | {s['nonid_abstain_rate']*100:7.1f}% | {s['false_commit_rate']*100:5.1f}%")

    print("\n[表 2] 全部 5 大真实产线场景「平均批代价 (良品率)」完整对照（每格 n=8 批 = 120 片）")
    print(f"  {'方法':28s} | {'连续灯管缓漂':14s} | {'氦冷缓漂+PM秒回':15s} | {'突发阶跃故障':14s} | {'光学不可分漂移*':15s} | {'无漂移纯噪对照':14s}")
    print("  " + "-" * 116)
    for m, _ in methods:
        bf = all_sum[m]["by_family"]
        cells = [f"{bf[f]['cost_mean']:5.2f} ({bf[f]['yield_pct']:4.1f}%)" for f in LOT_FAMILIES]
        print(f"  {m:28s} | {cells[0]:14s} | {cells[1]:15s} | {cells[2]:14s} | {cells[3]:15s} | {cells[4]:14s}")

    print("\n[表 3] 配对胜/平/负统计（40 批逐批对比，AxiomShift_v10_4_CoordOpt vs 各对手）")
    paired = {}
    for opp, _ in methods[:-1]:
        w, t, l = v10_1.paired_wtl(all_raw["AxiomShift_v10_4_CoordOpt"], all_raw[opp])
        paired[opp] = {"win": w, "tie": t, "loss": l}
        print(f"  · v10.4_Opt vs {opp:28s}: {w:2d} 胜 / {t:2d} 平 / {l:2d} 负")

    print("\n[表 4] 6 行真子类型归因混淆矩阵（显式拆开 emissivity_drift 与 pyrometer_bias）")
    for m in ("AxiomShift_v10_4_CoordOpt", "AxiomShift_v10_NoAbstain"):
        print(f"  · {m}:")
        scm = all_sum[m]["subfamily_confusion_matrix"]
        for sf in SUBFAMILIES:
            row_s = ", ".join(f"{k}:{v}" for k, v in scm[sf].items() if v > 0)
            print(f"      真子类型={sf:22s} -> {row_s}")

    sv = all_sum["AxiomShift_v10_4_CoordOpt"]
    sh = all_sum["AxiomShift_v10_2_HandTuned"]
    sno = all_sum["AxiomShift_v10_NoAbstain"]
    sd_sm = all_sum["Discrete_Softmax_Codex"]
    sbb = all_sum["Strong_BlackBox_MIMO_R2R"]
    spid = all_sum["Heuristic_PID"]
    sekf = all_sum["Naive_Continuous_EKF"]
    sfix = all_sum["Fixed_Nominal"]

    checks = {
        "strong_blackbox_is_non_strawman": (
            sbb["cost_mean"] < sfix["cost_mean"]
            and sbb["by_family"]["no_change_control"]["cost_mean"] < 2.0
        ),
        "optical_net_value_positive": sv["by_family"]["optical_nonid_drift"]["cost_mean"] < sfix["by_family"]["optical_nonid_drift"]["cost_mean"],
        "opt_beats_handtuned_overall_and_gradual": (
            sv["cost_mean"] < sh["cost_mean"]
            and sv["by_family"]["gradual_lamp_aging"]["cost_mean"] < sh["by_family"]["gradual_lamp_aging"]["cost_mean"]
        ),
        "beat_softmax_strongbb_pid_ekf_noabstain": (
            sv["cost_mean"] < sd_sm["cost_mean"]
            and sv["cost_mean"] < sbb["cost_mean"]
            and sv["cost_mean"] < spid["cost_mean"]
            and sv["cost_mean"] < sekf["cost_mean"]
            and sv["cost_mean"] < sno["cost_mean"]
            and sv["scrap_rate_pct"] < sd_sm["scrap_rate_pct"]
            and sv["scrap_rate_pct"] < sbb["scrap_rate_pct"]
            and sv["scrap_rate_pct"] < spid["scrap_rate_pct"]
            and sv["scrap_rate_pct"] < sno["scrap_rate_pct"]
        ),
        "nonid_abstain_ge_85pct_and_fc_le_15pct": sv["nonid_abstain_rate"] >= 0.85 and sv["false_commit_rate"] <= 0.15,
    }
    print("\n[表 5] v10.4 预注册 5 条证伪判据自动裁决（单场景 n=8，8/8 对应 95% 下界约 63%）")
    for k, v in checks.items():
        print(f"  · {k:44s}: {'PASS ✓' if v else 'FALSIFIED ✗'}")
    print(f"  · 废片预警对齐: v10.4_Opt 总废片={sv['raw_counts']['scrap']}，其中提前预警命中={sv['scrap_caught_by_warning']}，误报安全废片={sv['fs_scrap_hits']}/600 ({sv['fs_scrap_rate_pct']:.2f}%)")

    payload = {
        "protocol_version": "rtp_v10_4_final_stage2_prereg_FROZEN",
        "simulator_sha256": "082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41",
        "claim_boundary": "台架 2（300mm 多区 RTP 15 片批产仿真机制验证，含 5 项隐藏结构失配），绝非晶圆厂实际产线已验证。",
        "optimization_disclosure": "在 25 批独立开发集上对 4 项有效流常数执行坐标网格优化（删除闲置 stiff_w，固定微小数值阻尼 0.10），非端到端可微元学习。",
        "tc_calibration_disclosure": "离线 TC 标定付费 0.50 修复高温计读数并返回实测光学倍率 opt_prod_tc，作为后续 1 参数物理辐射发射率 eps_eff 恢复的物理初值。",
        "sigma_probe": anchor.sigma_nom,
        "sigma_prod": sigma_prod,
        "handtuned_params": asdict(HANDTUNED_REF),
        "coord_opt_params": asdict(opt_p),
        "dev_seeds": DEV_SEEDS,
        "dev_opt_trace": opt_trace,
        "sealed_seeds": SEALED_SEEDS_V10_4,
        "paired_wtl_v10_4": paired,
        "falsification_checks_v10_4": checks,
        "summaries": all_sum,
        "raw_lots": all_raw,
    }
    with open(OUT_V10_4_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存 v10.4 完整逐批原始 JSON 报告（320 批 / 4800 片明细）: {OUT_V10_4_JSON}")


if __name__ == "__main__":
    main()
