# -*- coding: utf-8 -*-
"""
台架 2 适配器：300mm 三区 RTP 预注册 v10.4 AxiomShift 本体（零基线）。

仅抽取 AxiomShift v10.4 的以下部件并接入 core_manifold：
  - 标称锚定 delta-physics（出厂基准差分灰箱）；
  - 连续可滑动灯管/腔室/发射率流形（机制 A/B/C）；
  - Wien 2.7um 光学不可分锁（接入 NonIdentifiableAbstainFSM）；
  - 计费低温探针 + 离线 TC 标定决策引擎（TC 后调用 fsm.acknowledge_offline_recalibration()）；
  - 三区配方优化器（外推距离感知裕度）。
运行时强制校验冻结真机 rtp_chamber_sim.py 的 SHA-256。
"""

import hashlib
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

DIR = os.path.dirname(os.path.abspath(__file__))
_RTP_CANDIDATES = (
    os.path.normpath(os.path.join(DIR, "..", "rtp_testbed")),
    os.path.normpath(os.path.join(DIR, "..", "v10_rtp_continuous_stream", "rtp_testbed")),
)
TESTBED_DIR = next(
    (d for d in _RTP_CANDIDATES if os.path.isfile(os.path.join(d, "rtp_chamber_sim.py"))),
    _RTP_CANDIDATES[0],
)
FROZEN_SIM_SHA256 = "082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41"


def verify_frozen_simulator():
    """运行时校验冻结真机 SHA-256，并把 rtp_testbed 加入模块搜索路径。"""
    sim_path = os.path.join(TESTBED_DIR, "rtp_chamber_sim.py")
    with open(sim_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest().upper()
    if sha != FROZEN_SIM_SHA256:
        raise RuntimeError(f"冻结真机 SHA-256 校验失败: {sha} != {FROZEN_SIM_SHA256}")
    if TESTBED_DIR not in sys.path:
        sys.path.insert(0, TESTBED_DIR)


verify_frozen_simulator()
import rtp_chamber_sim as sim                 # noqa: E402  冻结真机
import rtp_fewtrial_round2 as r2              # noqa: E402  出厂差分锚
import rtp_v10_continuous_stream as v10       # noqa: E402  批次调度与黑盒接口
import rtp_v10_1_benchmark as v10_1           # noqa: E402  探针诊断
import rtp_v10_3_meta_stream as v10_3         # noqa: E402  发射率差分预测

from core_manifold import (                   # noqa: E402
    ContinuousManifoldState,
    DualLayerSafetyShield,
    NonIdentifiableAbstainFSM,
)

LOT_WAFERS = v10.LOT_WAFERS
LOT_FAMILIES = v10.LOT_FAMILIES
SEALED_SEEDS = list(range(900, 908))          # 40 批 = 5 场景 × 8 种子 = 600 片
STANDBY_OPT_INVARIANT_C = 4.2
NUMERICAL_REG_FIXED = 0.10
SLIDE_REG_SCALE = 16.0
MARGIN_BASE = 1.8
MARGIN_SURP_MULT = 1.15
MARGIN_CAP = 8.0
UNDER_DANGER_RESID_C = 1.8
OOD_UNCERTAIN_MULT = 1.4
OPTICAL_EPS_FIT_RMSE_C = 3.8
PROBE_COST = 0.35
TC_COST = 0.50
OOS_COST = 1.0
SCRAP_COST = 3.0

# 预注册 v10.4 在独立开发集 seeds 400..404（25 批）坐标网格优化学出的 4 项流常数
FROZEN_RTP_COORD_OPT_PARAMS = {
    "ema_deadband_mult": 1.35,
    "slide_alpha": 0.75,
    "vel_gain": 0.70,
    "step_thresh_mult": 5.6,
}
FROZEN_RTP_DEV_SEEDS = [400, 401, 402, 403, 404]


@dataclass
class RTPAxiomShiftParams:
    """4 项开发集数据学习流常数 + 人声明结构常数。"""
    ema_deadband_mult: float = 1.35
    slide_alpha: float = 0.75
    vel_gain: float = 0.70
    step_thresh_mult: float = 5.6


@dataclass
class RTPContext:
    golden: np.ndarray
    anchor: r2.FactoryDeltaAnchor
    sigma_prod: float
    params: RTPAxiomShiftParams
    shield: DualLayerSafetyShield


def build_rtp_context() -> RTPContext:
    """构建标称出厂黄金配方、差分锚、生产噪声尺子与共享安全护盾。"""
    golden = sim.find_nominal_golden_recipe()
    anchor = r2.build_factory_delta_anchor(golden)
    sigma_prod = v10_1.calibrate_prod_sigma_nom(anchor)
    params = RTPAxiomShiftParams(**FROZEN_RTP_COORD_OPT_PARAMS)
    shield = DualLayerSafetyShield(
        margin_base=MARGIN_BASE,
        margin_surp_mult=MARGIN_SURP_MULT,
        margin_cap=MARGIN_CAP,
        deadzone=params.ema_deadband_mult * sigma_prod,
        validation_status="PREREGISTERED_V10_4_SEALED",
    )
    return RTPContext(golden, anchor, sigma_prod, params, shield)


# ==============================================================================
# 1. 离线 TC 先验消费 + 三区配方优化器（v10.4 AxiomShift 本体）
# ==============================================================================

def fit_physical_eps_with_tc_prior(u_prd: np.ndarray, T_obs_cal: np.ndarray,
                                   anchor: r2.FactoryDeltaAnchor, cur_theta: np.ndarray,
                                   opt_prod_tc: float) -> float:
    """真实消费离线 TC 返回的光学倍率 opt_prod_tc 作为物理发射率拟合初值。"""
    x0_eps = float(np.clip(opt_prod_tc, 0.85, 1.15))

    def resid(e):
        return (v10_3.delta_predict_eps(cur_theta, anchor, u_prd, is_probe=False,
                                        eps_ratio=float(e[0])) - T_obs_cal).ravel()

    sol = least_squares(resid, x0=np.array([x0_eps]), bounds=(0.82, 1.18),
                        diff_step=1e-3, max_nfev=15)
    return float(sol.x[0])


def synth_recipe_3zone(theta: np.ndarray, anchor: r2.FactoryDeltaAnchor, eps_ratio: float,
                       margin_c: float, under_danger: bool, x0_rec: np.ndarray,
                       ood_uncertain: bool) -> Tuple[np.ndarray, bool]:
    """外推距离感知径向安全裕度的三区配方优化器（v10.4）。"""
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

    sol = least_squares(resid, x0=np.clip(x0_rec, 0.1, 0.9), bounds=(0.05, 0.98),
                        method="trf", max_nfev=22)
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


# ==============================================================================
# 2. 单批 15 片闭环 AxiomShift（连续流形 + Wien 光学锁 + 计费探针/TC）
# ==============================================================================

def run_lot_axiomshift(family: str, seed: int, ctx: RTPContext) -> Dict:
    fault_sched, true_lot_label = v10.build_lot_fault_schedule(family, seed)
    true_subfamily = fault_sched[-1].family if family == "optical_nonid_drift" else family
    env = v10.BlackBoxLotInterface(fault_sched, rng_seed=seed)
    p = ctx.params
    anchor = ctx.anchor

    theta_spine = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    bounds_lo = np.array([0.62, 0.62, 0.62, 0.35], dtype=np.float64)
    bounds_hi = np.array([1.02, 1.02, 1.02, 1.05], dtype=np.float64)
    manifold = ContinuousManifoldState(spine=theta_spine, bounds_lo=bounds_lo, bounds_hi=bounds_hi)
    fsm = NonIdentifiableAbstainFSM()

    ema_deadband = p.ema_deadband_mult * ctx.sigma_prod
    step_thresh = p.step_thresh_mult * ctx.sigma_prod
    eps_ratio = 1.0
    opt_prod_tc = 1.0
    last_rec = ctx.golden.copy()
    margin_c = MARGIN_BASE
    under_danger = False
    ood_uncertain = False
    pred_lot_attr = "nominal_no_drift"
    committed_drift = False
    optical_abstain_entered = False

    for _ in range(LOT_WAFERS):
        at_spine = manifold.is_at_spine()
        vel_g = p.vel_gain if ((not at_spine) and (not ood_uncertain) and (fsm.state == fsm.NORMAL)) else 0.0
        theta_plan = manifold.plan_step(vel_gain=vel_g)
        if np.allclose(theta_plan, theta_spine, atol=1e-3) and abs(eps_ratio - 1.0) < 1e-3:
            rec, pred_safe = ctx.golden.copy(), (not ood_uncertain)
        else:
            rec, pred_safe = synth_recipe_3zone(theta_plan, anchor, eps_ratio, margin_c,
                                                under_danger, last_rec, ood_uncertain)
        last_rec = rec.copy()
        u_prd, T_obs = env.run_next_production(rec, pred_safe=pred_safe)

        # 维恩光学锁：LOCKED_ABSTAIN 或显式 TC 确认后的 RECALIBRATED 均不再重进探针循环
        if fsm.state in (fsm.LOCKED_ABSTAIN, fsm.RECALIBRATED):
            pred_cal = v10_3.delta_predict_eps(manifold.theta, anchor, u_prd,
                                               is_probe=False, eps_ratio=eps_ratio)
            if float(np.sqrt(np.mean((pred_cal - T_obs) ** 2))) > OPTICAL_EPS_FIT_RMSE_C:
                eps_ratio = fit_physical_eps_with_tc_prior(u_prd, T_obs, anchor,
                                                           manifold.theta, opt_prod_tc)
            ood_uncertain = False
            margin_c = MARGIN_BASE
            continue

        pred_cur = v10_3.delta_predict_eps(manifold.theta, anchor, u_prd, is_probe=False, eps_ratio=eps_ratio)
        pred_spn = v10_3.delta_predict_eps(theta_spine, anchor, u_prd, is_probe=False, eps_ratio=1.0)
        rmse_cur = float(np.sqrt(np.mean((pred_cur - T_obs) ** 2)))
        rmse_spn = float(np.sqrt(np.mean((pred_spn - T_obs) ** 2)))
        soak_res_z = np.mean(T_obs[sim.SOAK_START + 1:sim.SOAK_END + 1]
                             - pred_cur[sim.SOAK_START + 1:sim.SOAK_END + 1], axis=0)
        # 机制 B：有符号残差 EMA（高惯性主干抗噪死区）
        manifold.signed_deadband_update(soak_res_z, ema_deadband, vel_decay=0.4)
        manifold.surprise_ema = rmse_cur
        ema_mag = float(np.max(np.abs(manifold.signed_ema)))
        under_danger = float(np.mean(soak_res_z)) > UNDER_DANGER_RESID_C
        standby_shift = abs(float(np.mean(T_obs[0])) - sim.T_STANDBY)
        ood_uncertain = False

        if rmse_cur > step_thresh or standby_shift > STANDBY_OPT_INVARIANT_C:
            # 机制 A：PM 清洗突跳后主干秒回
            if (standby_shift <= STANDBY_OPT_INVARIANT_C
                    and rmse_spn < ema_deadband * 1.15
                    and float(np.linalg.norm(manifold.theta - theta_spine)) > 0.05):
                manifold.snap_back()
                margin_c = MARGIN_BASE
                pred_lot_attr = "he_drift_then_pm_snap"
                continue

            # 计费低温诊断探针片 -> 物理 vs Wien 2.7um 光学不可分诊断
            u_prb, T_prb = env.run_probe()
            is_opt, best_phys_th, phys_kind, _ = v10_1.diagnose_on_probe(
                u_prb, T_prb, anchor, cur_theta=manifold.theta
            )
            if is_opt or standby_shift > STANDBY_OPT_INVARIANT_C:
                # Wien 2.7um 单波段 eps_ratio * tau_win 原理不可分 -> 锁流拒答
                fsm.lock_optical_abstain("Wien 2.7um: eps_ratio*tau_win 原理不可分")
                optical_abstain_entered = True
                pred_lot_attr = "NonIdentifiable->Abstain"
                committed_drift = True
                opt_prod_tc = env.run_offline_tc()
                fsm.acknowledge_offline_recalibration()  # TC 完成后显式解锁至 RECALIBRATED
                manifold.update_velocity(np.zeros(4), decay=0.0, gain=0.0)
                margin_c = 2.0
                continue
            else:
                manifold.theta[:] = best_phys_th
                manifold.update_velocity(np.zeros(4), decay=0.0, gain=0.0)
                manifold.signed_ema[:] = 0.0
                committed_drift = True
                margin_c = 2.0
                pred_lot_attr = phys_kind
                continue

        # 机制 B：健康噪声期死区拦截，不滑动流形
        if at_spine and ema_mag <= ema_deadband:
            manifold.vel *= 0.4
            margin_c = MARGIN_BASE
            continue

        # 机制 C：连续可滑动物理流形，危险低估侧非对称加速
        def r_slide(th):
            e_data = (v10_3.delta_predict_eps(th, anchor, u_prd, is_probe=False, eps_ratio=eps_ratio) - T_obs).ravel()
            e_reg = NUMERICAL_REG_FIXED * (th - manifold.theta) * SLIDE_REG_SCALE
            return np.concatenate([e_data, e_reg])

        theta_target = manifold.fit_slide_target(r_slide, reg_weight=NUMERICAL_REG_FIXED,
                                                 reg_scale=SLIDE_REG_SCALE, max_nfev=16)
        step_delta = manifold.slide(theta_target, p.slide_alpha,
                                    danger_side=under_danger, danger_accel=2.2)
        manifold.update_velocity(step_delta, decay=0.55, gain=0.45)

        if under_danger:
            margin_c = ctx.shield.compute_margin(rmse_cur)
            if rmse_cur > ema_deadband * OOD_UNCERTAIN_MULT:
                ood_uncertain = True
        else:
            margin_c = MARGIN_BASE

        if float(np.linalg.norm(manifold.theta - theta_spine)) > 0.035:
            committed_drift = True
            if pred_lot_attr != "he_drift_then_pm_snap":
                lamp_drop = 1.0 - float(np.min(manifold.theta[:3]))
                he_drop = 1.0 - float(manifold.theta[3])
                pred_lot_attr = "lamp_aging" if lamp_drop >= he_drop * 0.45 else "he_cooling_degrade"

    n_good = sum(1 for x in env.logs if x["is_good"])
    n_scrap = sum(1 for x in env.logs if x["is_scrap"])
    n_oos = sum(1 for x in env.logs if (not x["is_good"]) and (not x["is_scrap"]))
    n_fs_scrap = sum(1 for x in env.logs if x["false_safe_scrap"])
    n_pred_unsafe = sum(1 for x in env.logs if not x["pred_safe"])
    lot_cost = OOS_COST * n_oos + SCRAP_COST * n_scrap + PROBE_COST * env.n_probe + TC_COST * env.n_abstain_tc
    return {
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
        "optical_abstain_entered": optical_abstain_entered,
        "fsm_final_state": fsm.state,
    }


# ==============================================================================
# 3. 精确 40 批封存集（seeds 900..907 × 5 场景 = 600 片）汇总
# ==============================================================================

def summarize_40_lots(lots: List[Dict]) -> Dict:
    costs = np.array([l["lot_cost"] for l in lots], dtype=np.float64)
    tot_w = sum(l["n_wafers"] for l in lots)
    tot_g = sum(l["n_good"] for l in lots)
    tot_oos = sum(l["n_oos"] for l in lots)
    tot_scr = sum(l["n_scrap"] for l in lots)
    tot_prb = sum(l["n_probe"] for l in lots)
    tot_tc = sum(l["n_abstain_tc"] for l in lots)
    opt_lots = [l for l in lots if l["family"] == "optical_nonid_drift"]
    ctrl_lots = [l for l in lots if l["family"] == "no_change_control"]
    by_family = {}
    for fam in LOT_FAMILIES:
        sub = [l for l in lots if l["family"] == fam]
        by_family[fam] = {
            "n_lots": len(sub),
            "cost_mean": float(np.mean([l["lot_cost"] for l in sub])),
            "yield_pct": 100.0 * sum(l["n_good"] for l in sub) / max(1, sum(l["n_wafers"] for l in sub)),
            "scrap": sum(l["n_scrap"] for l in sub),
            "probe": sum(l["n_probe"] for l in sub),
            "tc": sum(l["n_abstain_tc"] for l in sub),
        }
    return {
        "n_lots": len(lots),
        "n_wafers": tot_w,
        "yield_pct": 100.0 * tot_g / tot_w,
        "scrap_pct": 100.0 * tot_scr / tot_w,
        "cost_mean": float(np.mean(costs)),
        "cost_median": float(np.median(costs)),
        "cost_p90": float(np.percentile(costs, 90)),
        "n_good": tot_g,
        "n_oos": tot_oos,
        "n_scrap": tot_scr,
        "n_probe": tot_prb,
        "n_tc": tot_tc,
        "n_pred_unsafe": sum(l["n_pred_unsafe"] for l in lots),
        "fs_scrap_hits": sum(l["n_fs_scrap"] for l in lots),
        "optical_abstain_rate": sum(1 for l in opt_lots if l["optical_abstain_entered"]) / max(1, len(opt_lots)),
        "optical_tc_ack_rate": sum(1 for l in opt_lots if l["fsm_final_state"] == "RECALIBRATED") / max(1, len(opt_lots)),
        "false_commit_rate": sum(1 for l in ctrl_lots if l["committed_drift"]) / max(1, len(ctrl_lots)),
        "by_family": by_family,
    }


def run_sealed_40_lots(ctx: Optional[RTPContext] = None) -> Dict:
    """精确 40 批封存验收：5 场景 × 8 种子（900..907）= 600 片。"""
    if ctx is None:
        ctx = build_rtp_context()
    lots = [run_lot_axiomshift(fam, sd, ctx) for fam in LOT_FAMILIES for sd in SEALED_SEEDS]
    return {"lots": lots, "summary": summarize_40_lots(lots), "context": ctx}
