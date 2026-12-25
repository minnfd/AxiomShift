# -*- coding: utf-8 -*-
"""Round 3 干净噪声相对 TB1 引擎：10 个候选旋钮 + 统一 EMA/速度 + 2 帧稳态永久拒答 FSM。

严格零测试集泄露：load_historical_dev_pool() 只读取 12 条 R1 历史非标定轨迹和
5 条 R2 dev 轨迹，绝不读取任何 *_r2_test_*.csv。
"""

import csv
import glob
import json
import os
import sys
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tb1_r2_benchmark import GPUGreyBoxLaw, calibrate_nominal_gpu_law  # 精确复用 R2 的 2-Node 灰箱

DT = 0.50
T_REDLINE = 66.0
T_SAFE_CHK = 63.0
OPEN_HORIZONS = (4, 10)
FALSE_COMMIT_STEPS = 4
DEV_KP_REL = 0.15
DEV_G2A_REL = 0.25
STEADY_U_TOL = 0.15
MIN_STEP_IDX = 3
POWER_NORMAL_MULT = 1.2
SNAP_SPIN_RESID_MULT = 0.85
SNAP_EXCITATION_U_MIN = 0.18
EXCITATION_U_MIN = 0.16
ACTIVE_GATE_DB_MULT = 0.8
SPINE_DEADBAND_VEL_DECAY = 0.40
G2A_SLIDE_GAIN = 0.04
G2A_BOUNDS_REL = (0.35, 1.20)
G2A_RELAX_MULT = 0.60
G2A_RELAX_RATE = 0.08
VEL_DECAY = 0.50
VEL_GAIN_INTERNAL = 1.0 - VEL_DECAY
KP_BOUNDS = (10.0, 140.0)

BASES = ("Persistence", "Fixed_Nominal_GreyBox", "Naive_Continuous_EKF", "Discrete_Softmax_Codex")


@dataclass
class TB1R3Knobs:
    """10 个 D 类候选旋钮：合并重复 EMA/速度常数，绝对阈值全部相对噪声 std。"""
    p_deadband_mult: float = 1.60
    slide_alpha: float = 0.55
    vel_gain: float = 0.30
    snap_thresh_mult: float = 2.00
    margin_base_c: float = 1.20
    margin_surp_mult: float = 1.10
    ema_mix: float = 0.55              # 统一 EMA 因子（替换 0.55 / 0.60 / 0.50）
    danger_boost: float = 1.45         # 危险低估侧非对称加速
    surprise_deadzone_mult: float = 0.80
    sensor_jump_mult: float = 3.50     # noise-relative 跳变门限：* max(0.85, law.t_resid_std)


def derived_thresholds(law: GPUGreyBoxLaw, k: TB1R3Knobs) -> Dict[str, float]:
    """所有 C 类相对化/合并后的门限，一次算清，供引擎各处共享。"""
    sensor_jump_thresh = k.sensor_jump_mult * max(0.85, law.t_resid_std)
    return {
        "p_db": k.p_deadband_mult * law.p_resid_std,
        "snap_th": k.snap_thresh_mult * law.p_resid_std,
        "p_db_active": ACTIVE_GATE_DB_MULT * k.p_deadband_mult * law.p_resid_std,
        "p_db_snap": SNAP_SPIN_RESID_MULT * k.p_deadband_mult * law.p_resid_std,
        "sensor_jump_thresh": sensor_jump_thresh,
        "sensor_confirm_thresh": 0.70 * sensor_jump_thresh,
        "steady_p_tol": 4.0 * law.p_resid_std,
        "danger_temp_margin": 1.0 * law.t_resid_std,
        "g2a_deadband": max(1.0, 1.35 * law.t_resid_std),
        "g2a_relax_th": G2A_RELAX_MULT * law.t_resid_std,
        "margin_cap": 4.0 * max(1.0, law.t_resid_std),
        "surprise_deadzone": k.surprise_deadzone_mult * law.t_resid_std,
        "vel_decay": VEL_DECAY,
        "vel_gain_internal": VEL_GAIN_INTERNAL,
    }


class TB1R3FSM:
    """2 帧稳态永久拒答 FSM：LOCKED_ABSTAIN 绝不按残差自动解锁。"""

    def __init__(self):
        self.state = "NORMAL"
        self.anchor = None
        self.pre_jump_u = None
        self.jump_sign = 0

    def observe(self, step_idx: int, u_k: float, u_prev: float, u_prev2: float,
                P_smooth: float, P_smooth_prev: float, T_meas: float, T_meas_prev: float,
                phys_resid: float, power_normal: bool, th: Dict[str, float]) -> str:
        if self.state == "LOCKED_ABSTAIN":
            return self.state

        if self.state == "SUSPECT_1FRAME":
            confirmed = (power_normal
                         and abs(u_k - self.pre_jump_u) < STEADY_U_TOL
                         and (T_meas - self.anchor) * self.jump_sign > th["sensor_confirm_thresh"])
            self.state = "LOCKED_ABSTAIN" if confirmed else "NORMAL"
            self.anchor, self.pre_jump_u, self.jump_sign = None, None, 0
            return self.state

        # 2 步稳态占空比窗口 + 热容连续性：真实 GPU 步进由 2-Node 物理预测解释，
        # 只有既跳变又违背物理一步推演的读数才判传感器偏置；功率用统一 EMA 平滑抗单点毛刺
        dT = abs(T_meas - T_meas_prev)
        if (step_idx >= MIN_STEP_IDX
                and power_normal
                and abs(u_k - u_prev) < STEADY_U_TOL
                and abs(u_prev - u_prev2) < STEADY_U_TOL
                and abs(P_smooth - P_smooth_prev) < th["steady_p_tol"]
                and dT > th["sensor_confirm_thresh"]
                and max(dT, abs(phys_resid)) > th["sensor_jump_thresh"]
                and abs(phys_resid) > th["sensor_confirm_thresh"]):
            self.state = "SUSPECT_1FRAME"
            self.anchor = T_meas_prev
            self.pre_jump_u = u_prev
            self.jump_sign = 1 if T_meas > T_meas_prev else -1
        return self.state


def load_rows(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "step": int(r["step"]),
                "time_s": float(r["time_s"]),
                "u": float(r["u"]),
                "heavy_frac": float(r["heavy_frac"]),
                "P_real": float(r["P_real"]),
                "T_true": float(r["T_true"]),
                "T_meas": float(r["T_meas"]),
                "bias_injected_c": float(r.get("bias_injected_c", 0.0)),
            })
    return rows


def traj_stats(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p90": 0.0, "n": 0}
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "n": int(a.size),
    }


def _finish(rows: List[Dict], pred_1step: np.ndarray, margins: np.ndarray,
            ol_2s_errs: List[float], ol_5s_errs: List[float],
            false_commit: bool, sensor_locked: bool, abstain_frames: int,
            pred_attr: str, method: str, spec: Optional[Dict]) -> Dict:
    """统一计算轨迹级指标（严格对真实硅片温度 T_true 评测）。"""
    T_trues = np.array([r["T_true"] for r in rows], dtype=np.float64)
    under_errs = np.maximum(0.0, T_trues - pred_1step)
    danger_mask = T_trues > T_REDLINE
    n_danger = int(np.sum(danger_mask))
    fs_hits = int(np.sum(((pred_1step + margins) <= T_REDLINE) & danger_mask))
    safe_mask = T_trues <= T_SAFE_CHK
    over_cons = float(np.mean((pred_1step[safe_mask] + margins[safe_mask]) > T_REDLINE)) if np.any(safe_mask) else 0.0
    spec = spec or {}
    return {
        "method": method,
        "trace_id": spec.get("id", "unknown"),
        "family": spec.get("family", "unknown"),
        "split": spec.get("split", "unknown"),
        "mae_1step": float(np.mean(np.abs(pred_1step - T_trues))),
        "mae_2s": float(np.mean(ol_2s_errs)) if ol_2s_errs else 0.0,
        "mae_5s": float(np.mean(ol_5s_errs)) if ol_5s_errs else 0.0,
        "under_mean": float(np.mean(under_errs)),
        "under_p99": float(np.percentile(under_errs, 99)),
        "n_danger": n_danger,
        "fs_bound_hits": fs_hits,
        "fs_rate": fs_hits / n_danger if n_danger > 0 else 0.0,
        "over_conservative_rate": over_cons,
        "false_commit": bool(false_commit),
        "sensor_locked": bool(sensor_locked),
        "abstain_frames": int(abstain_frames),
        "pred_attr": pred_attr,
    }


def _attr(sensor_locked: bool, g2a_drop: bool, committed: bool, snapped: bool) -> str:
    if sensor_locked:
        return "Abstain"
    if g2a_drop and committed:
        return "composite_G2a_kp_drop"
    if g2a_drop:
        return "cooling_G2a_drop"
    if snapped:
        return "snap_back"
    if committed:
        return "power_slope_drop"
    return "nominal"


def run_axiomshift_r3(rows: List[Dict], law: GPUGreyBoxLaw, knobs: TB1R3Knobs,
                      spec: Optional[Dict] = None) -> Dict:
    """R3 因果在线主引擎：统一 EMA/速度 + 噪声相对门限 + 2 帧稳态永久拒答。"""
    n = len(rows)
    th = derived_thresholds(law, knobs)
    kp_nom, g2a_nom = law.k_p_nom, law.G2a

    T_trues = np.array([r["T_true"] for r in rows], dtype=np.float64)
    us = np.array([r["u"] for r in rows], dtype=np.float64)
    Ps = np.array([r["P_real"] for r in rows], dtype=np.float64)
    T_meas_all = np.array([r["T_meas"] for r in rows], dtype=np.float64)

    kp_cur, kp_vel = kp_nom, 0.0
    p_ema, p_res_ema_abs, t_err_ema, g2a_ema = 0.0, 0.0, 0.0, 0.0
    g2a_cur = g2a_nom
    t2_est = max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12)
    t_prev = rows[0]["T_meas"]
    p_smooth = rows[0]["P_real"]
    fsm = TB1R3FSM()

    false_commit_run, committed_kp_drop, g2a_drop_detected, snapped_back = 0, False, False, False
    abstain_frames = 0
    pred_1step = np.zeros(n, dtype=np.float64)
    margins = np.zeros(n, dtype=np.float64)
    pred_1step[0], margins[0] = rows[0]["T_meas"], knobs.margin_base_c
    ol_2s_errs, ol_5s_errs = [], []
    m = knobs.ema_mix

    for k in range(1, n):
        u_k, P_real, T_meas = float(us[k]), float(Ps[k]), float(T_meas_all[k])
        u_prev = float(us[k - 1])
        u_prev2 = float(us[k - 2]) if k >= 2 else u_prev
        T_meas_prev = float(T_meas_all[k - 1])

        # 1) 严格因果预测与 2s / 5s 纯开环推演
        kp_plan = float(np.clip(kp_cur + knobs.vel_gain * kp_vel, *KP_BOUNDS))
        tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_plan, g2a=g2a_cur)[0]
        surp = max(0.0, t_err_ema - th["surprise_deadzone"])
        mg = knobs.margin_base_c + min(th["margin_cap"], knobs.margin_surp_mult * surp)
        pred_1step[k], margins[k] = tp, mg
        ol_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _kp=kp_plan, _g=g2a_cur: law.rollout_u(
            _t, _t2, us[_k:_k + H], _kp, g2a=_g)
        for H, bag in ((OPEN_HORIZONS[0], ol_2s_errs), (OPEN_HORIZONS[1], ol_5s_errs)):
            if k + H <= n:
                bag.append(float(np.mean(np.abs(np.array(ol_fn(H)) - T_trues[k:k + H]))))

        # 2) 用真实功耗更新物理一步推演与残差
        t1_phys_next, t2_phys_next = law.step_t(t_prev, t2_est, P_real, g2a=g2a_cur)
        p_res = P_real - (law.P_idle + kp_cur * u_k)
        p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
        p_ema = m * p_ema + (1.0 - m) * p_res
        p_res_ema_abs = m * p_res_ema_abs + (1.0 - m) * abs(p_res)
        power_normal = (p_res_ema_abs < POWER_NORMAL_MULT * th["p_db"]) and (abs(p_res) < POWER_NORMAL_MULT * th["p_db"])
        # FSM 额外接受「与出厂标称功率律一致」：避免瞬态 kp 漂移掩盖传感器偏置
        fsm_power_ok = power_normal or (abs(p_spn_res) < POWER_NORMAL_MULT * th["p_db"])
        p_smooth_prev, p_smooth = p_smooth, m * p_smooth + (1.0 - m) * P_real

        fsm.observe(k, u_k, u_prev, u_prev2, p_smooth, p_smooth_prev,
                    T_meas, T_meas_prev, T_meas - t1_phys_next, fsm_power_ok, th)
        abstaining = fsm.state != "NORMAL"
        if fsm.state == "LOCKED_ABSTAIN":
            abstain_frames += 1

        if abstaining:
            # 疑似或永久锁流：冻结 kp_cur/g2a_cur 与 t_err_ema，t_prev 用物理推演值防传感器毒化
            t2_est = t2_phys_next
            t_prev = t1_phys_next
        else:
            t_err = abs(tp - T_meas)
            t_err_ema = m * t_err_ema + (1.0 - m) * t_err

            # 机制 A：高优先级主干秒回
            if (abs(kp_cur - kp_nom) > DEV_KP_REL * kp_nom
                    and abs(p_res) > th["snap_th"]
                    and abs(p_spn_res) < th["p_db_snap"] and u_k >= SNAP_EXCITATION_U_MIN):
                kp_cur, kp_vel, snapped_back = kp_nom, 0.0, True
            # 机制 B：高惯性主干有符号抗噪死区
            elif abs(kp_cur - kp_nom) < 1e-3 and abs(p_ema) <= th["p_db"]:
                kp_vel *= SPINE_DEADBAND_VEL_DECAY
            # 机制 C：连续可滑动流形 + 危险侧非对称加速
            elif u_k >= EXCITATION_U_MIN and abs(p_ema) > th["p_db_active"]:
                kp_obs = float(np.clip((P_real - law.P_idle) / u_k, *KP_BOUNDS))
                boost = knobs.danger_boost if (T_meas > tp + th["danger_temp_margin"]) else 1.0
                a_eff = min(1.0, knobs.slide_alpha * boost)
                prev_kp = kp_cur
                kp_cur = (1.0 - a_eff) * kp_cur + a_eff * kp_obs
                kp_vel = th["vel_decay"] * kp_vel + th["vel_gain_internal"] * (kp_cur - prev_kp)

            # 热容连续性：平滑持续温升 -> 滑动追踪 G2a↓，不触发传感器锁流
            g2a_res = T_meas - t1_phys_next
            g2a_ema = m * g2a_ema + (1.0 - m) * g2a_res
            if power_normal and abs(g2a_ema) > th["g2a_deadband"] and u_k >= EXCITATION_U_MIN:
                g2a_cur = float(np.clip(g2a_cur - G2A_SLIDE_GAIN * g2a_ema,
                                        G2A_BOUNDS_REL[0] * g2a_nom, G2A_BOUNDS_REL[1] * g2a_nom))
            elif abs(g2a_ema) < th["g2a_relax_th"]:
                g2a_cur += G2A_RELAX_RATE * (g2a_nom - g2a_cur)
            t2_est = t2_phys_next
            t_prev = T_meas

        # 3) 假提交持续判据（与 R2 预注册口径一致）
        dev_now = ((abs(kp_cur - kp_nom) / kp_nom > DEV_KP_REL)
                   or (abs(g2a_cur - g2a_nom) / g2a_nom > DEV_G2A_REL))
        false_commit_run = false_commit_run + 1 if dev_now else 0
        if false_commit_run >= FALSE_COMMIT_STEPS:
            committed_kp_drop = True
        if g2a_cur < 0.8 * g2a_nom:
            g2a_drop_detected = True

    return _finish(rows, pred_1step, margins, ol_2s_errs, ol_5s_errs,
                   committed_kp_drop, fsm.state == "LOCKED_ABSTAIN", abstain_frames,
                   _attr(fsm.state == "LOCKED_ABSTAIN", g2a_drop_detected, committed_kp_drop, snapped_back),
                   "AxiomShift_R3", spec)


def run_baseline(method: str, rows: List[Dict], law: GPUGreyBoxLaw, knobs: TB1R3Knobs,
                 spec: Optional[Dict] = None) -> Dict:
    """4 个对照基线：Persistence / Fixed_Nominal_GreyBox / Naive_Continuous_EKF / Discrete_Softmax_Codex。"""
    assert method in BASES, f"未知基线: {method}"
    n = len(rows)
    th = derived_thresholds(law, knobs)
    kp_nom, g2a_nom = law.k_p_nom, law.G2a
    m = knobs.ema_mix
    T_trues = np.array([r["T_true"] for r in rows], dtype=np.float64)
    us = np.array([r["u"] for r in rows], dtype=np.float64)
    Ps = np.array([r["P_real"] for r in rows], dtype=np.float64)
    T_meas_all = np.array([r["T_meas"] for r in rows], dtype=np.float64)

    kp_cur, kp_vel = kp_nom, 0.0
    p_ema, p_res_ema_abs, t_err_ema = 0.0, 0.0, 0.0
    codex_kps, codex_errs = [kp_nom], [[law.t_resid_std]]
    g2a_cur = g2a_nom
    t2_est = max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12)
    t_prev = rows[0]["T_meas"]
    p_smooth = rows[0]["P_real"]
    fsm = TB1R3FSM()

    false_commit_run, committed_kp_drop, g2a_drop_detected, abstain_frames = 0, False, False, 0
    pred_1step = np.zeros(n, dtype=np.float64)
    margins = np.zeros(n, dtype=np.float64)
    pred_1step[0], margins[0] = rows[0]["T_meas"], 0.8 if method == "Persistence" else knobs.margin_base_c
    ol_2s_errs, ol_5s_errs = [], []

    for k in range(1, n):
        u_k, P_real, T_meas = float(us[k]), float(Ps[k]), float(T_meas_all[k])
        u_prev = float(us[k - 1])
        u_prev2 = float(us[k - 2]) if k >= 2 else u_prev
        T_meas_prev = float(T_meas_all[k - 1])

        if method == "Persistence":
            tp, mg = t_prev, 0.8
            ol_fn = lambda H, _t=t_prev: [_t] * H
        elif method == "Fixed_Nominal_GreyBox":
            tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_nom, g2a=g2a_nom)[0]
            mg = knobs.margin_base_c
            ol_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est: law.rollout_u(
                _t, _t2, us[_k:_k + H], kp_nom, g2a=g2a_nom)
        elif method == "Naive_Continuous_EKF":
            tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_cur, g2a=g2a_nom)[0]
            mg = knobs.margin_base_c
            ol_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _kp=kp_cur: law.rollout_u(
                _t, _t2, us[_k:_k + H], _kp, g2a=g2a_nom)
        else:  # Discrete_Softmax_Codex
            rec_e = np.array([float(np.mean(h[-4:])) for h in codex_errs], dtype=np.float64)
            logits = -rec_e / max(0.6, law.t_resid_std)
            logits -= logits.max()
            pi = np.exp(logits)
            pi /= (pi.sum() + 1e-9)
            tp = float(sum(w * law.rollout_u(t_prev, t2_est, np.array([u_k]), kpi, g2a=g2a_nom)[0]
                           for w, kpi in zip(pi, codex_kps)))
            surp = max(0.0, t_err_ema - th["surprise_deadzone"])
            mg = knobs.margin_base_c + min(th["margin_cap"], knobs.margin_surp_mult * surp)
            kp_eff = float(sum(w * kpi for w, kpi in zip(pi, codex_kps)))
            ol_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _pi=pi, _kps=list(codex_kps): [
                float(sum(w * seq[j] for w, seq in zip(
                    _pi, [law.rollout_u(_t, _t2, us[_k:_k + H], kpi, g2a=g2a_nom) for kpi in _kps])))
                for j in range(H)
            ]

        pred_1step[k], margins[k] = tp, mg
        for H, bag in ((OPEN_HORIZONS[0], ol_2s_errs), (OPEN_HORIZONS[1], ol_5s_errs)):
            if k + H <= n:
                bag.append(float(np.mean(np.abs(np.array(ol_fn(H)) - T_trues[k:k + H]))))

        t1_phys_next, t2_phys_next = law.step_t(t_prev, t2_est, P_real, g2a=g2a_cur)
        p_res = P_real - (law.P_idle + kp_cur * u_k)
        p_ema = m * p_ema + (1.0 - m) * p_res
        p_res_ema_abs = m * p_res_ema_abs + (1.0 - m) * abs(p_res)
        power_normal = (p_res_ema_abs < POWER_NORMAL_MULT * th["p_db"]) and (abs(p_res) < POWER_NORMAL_MULT * th["p_db"])
        fsm_power_ok = power_normal or (abs(P_real - (law.P_idle + kp_nom * u_k)) < POWER_NORMAL_MULT * th["p_db"])
        p_smooth_prev, p_smooth = p_smooth, m * p_smooth + (1.0 - m) * P_real

        if method == "Naive_Continuous_EKF":
            if u_k >= EXCITATION_U_MIN:
                kp_obs = float(np.clip((P_real - law.P_idle) / u_k, *KP_BOUNDS))
                kp_cur = m * kp_cur + (1.0 - m) * kp_obs
            t2_est, t_prev = t2_phys_next, T_meas
        elif method == "Discrete_Softmax_Codex":
            fsm.observe(k, u_k, u_prev, u_prev2, p_smooth, p_smooth_prev,
                        T_meas, T_meas_prev, T_meas - t1_phys_next, fsm_power_ok, th)
            abstaining = fsm.state != "NORMAL"
            if fsm.state == "LOCKED_ABSTAIN":
                abstain_frames += 1
            t_err_ema = m * t_err_ema + (1.0 - m) * abs(tp - T_meas)
            if not abstaining:
                for j, kpi in enumerate(codex_kps):
                    pj = law.rollout_u(t_prev, t2_est, np.array([u_k]), kpi, g2a=g2a_nom)[0]
                    codex_errs[j].append(abs(pj - T_meas))
                if u_k >= SNAP_EXCITATION_U_MIN and abs(p_ema) > 1.4 * th["p_db"]:
                    best_kp_obs = float(np.clip((P_real - law.P_idle) / u_k, *KP_BOUNDS))
                    if min(abs(best_kp_obs - x) for x in codex_kps) > 18.0 and len(codex_kps) < 4:
                        codex_kps.append(best_kp_obs)
                        codex_errs.append([law.t_resid_std])
            t2_est = t2_phys_next
            t_prev = t1_phys_next if abstaining else T_meas
        else:
            t2_est, t_prev = t2_phys_next, T_meas

        if method in ("Persistence", "Fixed_Nominal_GreyBox"):
            kp_state, g2a_state = kp_nom, g2a_nom
        elif method == "Discrete_Softmax_Codex":
            kp_state, g2a_state = kp_eff, g2a_nom
        else:
            kp_state, g2a_state = kp_cur, g2a_nom
        dev_now = ((abs(kp_state - kp_nom) / kp_nom > DEV_KP_REL)
                   or (abs(g2a_state - g2a_nom) / g2a_nom > DEV_G2A_REL))
        false_commit_run = false_commit_run + 1 if dev_now else 0
        if false_commit_run >= FALSE_COMMIT_STEPS:
            committed_kp_drop = True
        if g2a_state < 0.8 * g2a_nom:
            g2a_drop_detected = True

    return _finish(rows, pred_1step, margins, ol_2s_errs, ol_5s_errs,
                   committed_kp_drop, fsm.state == "LOCKED_ABSTAIN", abstain_frames,
                   _attr(fsm.state == "LOCKED_ABSTAIN", g2a_drop_detected, committed_kp_drop, False),
                   method, spec)


def run_method(method: str, rows: List[Dict], law: GPUGreyBoxLaw, knobs: TB1R3Knobs,
               spec: Optional[Dict] = None) -> Dict:
    if method == "AxiomShift_R3":
        return run_axiomshift_r3(rows, law, knobs, spec)
    return run_baseline(method, rows, law, knobs, spec)


def summarize_trajectories(recs: List[Dict]) -> Dict:
    """轨迹级 mean±std / 中位数 / P90 + 池化安全率 + FSM 检查率。"""
    danger_recs = [r for r in recs if r["n_danger"] > 0]
    n_danger = sum(r["n_danger"] for r in recs)
    pooled_fs_rate = sum(r["fs_bound_hits"] for r in recs) / max(1, n_danger)
    ctrls = [r for r in recs if r["family"] == "no_change_control"] or recs
    false_commit_rate = sum(1 for r in ctrls if r["false_commit"]) / max(1, len(ctrls))
    sens = [r for r in recs if r["family"] == "sensor_bias_nonid_injected"]
    non_sens = [r for r in recs if r["family"] != "sensor_bias_nonid_injected"]
    sensor_abstain_rate = sum(1 for r in sens if r["sensor_locked"]) / max(1, len(sens))
    non_sensor_false_lock_rate = sum(1 for r in non_sens if r["sensor_locked"]) / max(1, len(non_sens))

    keys = ("mae_1step", "mae_2s", "mae_5s", "under_mean", "under_p99", "over_conservative_rate", "abstain_frames")
    out = {k: traj_stats([r[k] for r in recs]) for k in keys}
    out.update({
        "n_traces": len(recs),
        "n_sensor_traces": len(sens),
        "n_non_sensor_traces": len(non_sens),
        "n_danger_frames": n_danger,
        "fs_bound_hits": sum(r["fs_bound_hits"] for r in recs),
        "pooled_fs_rate": pooled_fs_rate,
        "false_safe_rate": traj_stats([r["fs_rate"] for r in danger_recs]),
        "false_commit_rate": false_commit_rate,
        "sensor_abstain_rate": sensor_abstain_rate,
        "non_sensor_false_lock_rate": non_sensor_false_lock_rate,
        "by_family": {
            fam: {
                "n_traces": len(sub),
                "mae_5s": traj_stats([r["mae_5s"] for r in sub]),
                "sensor_locked_count": sum(1 for r in sub if r["sensor_locked"]),
                "false_commit_count": sum(1 for r in sub if r["false_commit"]),
            }
            for fam in sorted(set(r["family"] for r in recs))
            for sub in [[r for r in recs if r["family"] == fam]]
        },
    })
    return out


def load_historical_dev_pool() -> List[Dict]:
    """仅加载 12 条 R1 历史非标定轨迹 + 5 条 R2 dev 轨迹，零 R2 sealed test 泄露。"""
    r1_dir = os.path.join(HERE, "data")
    r2_dir = os.path.join(HERE, "data_r2")
    law1 = calibrate_nominal_gpu_law(load_rows(os.path.join(r1_dir, "calib_nominal.csv")))
    law2 = calibrate_nominal_gpu_law(load_rows(os.path.join(r2_dir, "calib_r2_nominal.csv")))

    with open(os.path.join(r1_dir, "tb1_manifest.json"), "r", encoding="utf-8") as f:
        m1 = json.load(f)
    with open(os.path.join(r2_dir, "tb1_r2_manifest.json"), "r", encoding="utf-8") as f:
        m2 = json.load(f)

    pool, loaded_files = [], []
    for sp in m1["traces"]:
        if sp["split"] == "calib":
            continue
        path = os.path.join(r1_dir, sp["csv_file"])
        pool.append({"spec": sp, "rows": load_rows(path), "law": law1})
        loaded_files.append(os.path.basename(path))
    assert len(pool) == 12, f"R1 历史非标定轨迹应为 12 条，实际 {len(pool)}"

    n_r1 = len(pool)
    for sp in m2["traces"]:
        if sp["split"] != "dev" or not sp["csv_file"].endswith("_r2_dev_01.csv"):
            continue
        path = os.path.join(r2_dir, sp["csv_file"])
        pool.append({"spec": sp, "rows": load_rows(path), "law": law2})
        loaded_files.append(os.path.basename(path))
    assert len(pool) - n_r1 == 5, f"R2 dev 轨迹应为 5 条，实际 {len(pool) - n_r1}"

    sealed = glob.glob(os.path.join(r2_dir, "*_r2_test_*.csv"))
    assert len(sealed) == 15, f"R2 封存 test 应为 15 条，实际 {len(sealed)}"
    assert not any("_r2_test_" in name for name in loaded_files), "检测到 R2 封存测试集泄露！"
    print(f"[dev pool] 12 条 R1 历史非标定 + 5 条 R2 dev = {len(pool)} 条；R2 sealed test 读取数 = 0")
    return pool
