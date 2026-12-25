# -*- coding: utf-8 -*-
"""Round 3 稀疏零标签元学习：只学 4 个重要旋钮，冻结其余 6 个，先于 Round 3 采集冻结参数。

严格零标签：传给 SparseCoordOpt 与 SparseDiffMeta 的只有 (law, pure_physical_rows)，
纯物理列仅含 step / time_s / u / P_real / T_meas / T_true；绝不读任何 *_r2_test_*.csv。
"""

import json
import math
import os
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from tb1_r3_engine import (
    DEV_KP_REL, DT, EXCITATION_U_MIN, G2A_BOUNDS_REL, G2A_RELAX_RATE,
    G2A_SLIDE_GAIN, KP_BOUNDS, MIN_STEP_IDX,
    POWER_NORMAL_MULT, SNAP_EXCITATION_U_MIN, SNAP_SPIN_RESID_MULT,
    SPINE_DEADBAND_VEL_DECAY, STEADY_U_TOL, TB1R3FSM, TB1R3Knobs,
    VEL_DECAY, VEL_GAIN_INTERNAL, derived_thresholds, load_historical_dev_pool,
    run_axiomshift_r3, summarize_trajectories,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "results", "tb1_r3_frozen_params.json")

PURE_KEYS = ("step", "time_s", "u", "P_real", "T_meas", "T_true")
SELECTED_4_KNOBS = ("p_deadband_mult", "snap_thresh_mult", "ema_mix", "slide_alpha")
DEFAULT_KNOBS = TB1R3Knobs()

# 其余 6 个旋钮在 Part A / Part B 中严格固定不变
FIXED_6_KNOBS = {
    name: getattr(DEFAULT_KNOBS, name)
    for name in (
        "vel_gain", "margin_base_c", "margin_surp_mult",
        "danger_boost", "surprise_deadzone_mult", "sensor_jump_mult",
    )
}
GRID = {
    "p_deadband_mult": [1.3, 1.6, 1.9, 2.2, 2.5],
    "snap_thresh_mult": [1.4, 1.8, 2.0, 2.4],
    "ema_mix": [0.40, 0.55, 0.65, 0.75],
    "slide_alpha": [0.35, 0.45, 0.55, 0.70],
}
VEL_GAIN_FIXED = FIXED_6_KNOBS["vel_gain"]
DANGER_BOOST_FIXED = FIXED_6_KNOBS["danger_boost"]

ROLLOUT_H = 10           # 5s = 10 步 * 0.50s
ROLLOUT_STRIDE = 4
ROLLOUT_W = 1.5
UNDER_WEIGHT = 2.2
SPINE_W = 0.30
PRIOR_W = 0.08
PRIOR_SCALES = {"p_deadband_mult": 0.50, "snap_thresh_mult": 0.50,
                "ema_mix": 0.15, "slide_alpha": 0.18}


# ==============================================================================
# 1. 零标签数据入口
# ==============================================================================

def strip_to_pure_physical(rows):
    """只保留 6 个纯物理列，剥离 family/split/bias 等一切标签或注入元信息。"""
    pure = [{k: r[k] for k in PURE_KEYS} for r in rows]
    assert all(set(r.keys()) == set(PURE_KEYS) for r in pure), "纯物理列剥离失败！"
    return pure


def zero_label_dev_pool():
    """返回 [(law, pure_physical_rows), ...]，彻底剥离 spec/family/split。"""
    return [(p["law"], strip_to_pure_physical(p["rows"]))
            for p in load_historical_dev_pool()]


# ==============================================================================
# 2. 纯物理 calm-spine 诊断（零标签，不依赖 is_ctrl）
# ==============================================================================

def calm_dev_frac(law, rows, knobs):
    """平静功率且平静温升的步数里，主干 |kp_cur-kp_nom|/kp_nom > 0.15 的占比。"""
    th = derived_thresholds(law, knobs)
    kp_nom, g2a_nom = law.k_p_nom, law.G2a
    m = knobs.ema_mix
    kp_cur, kp_vel = kp_nom, 0.0
    p_ema, p_res_ema_abs, t_err_ema, g2a_ema = 0.0, 0.0, 0.0, 0.0
    g2a_cur = g2a_nom
    t2_est = max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12)
    t_prev, p_smooth = rows[0]["T_meas"], rows[0]["P_real"]
    fsm = TB1R3FSM()
    calm_n, dev_n = 0, 0

    for k in range(1, len(rows)):
        u_k, P_real, T_meas = rows[k]["u"], rows[k]["P_real"], rows[k]["T_meas"]
        u_prev = rows[k - 1]["u"]
        u_prev2 = rows[k - 2]["u"] if k >= 2 else u_prev
        T_meas_prev = rows[k - 1]["T_meas"]
        kp_plan = float(np.clip(kp_cur + knobs.vel_gain * kp_vel, *KP_BOUNDS))
        tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_plan, g2a=g2a_cur)[0]
        t1_phys_next, t2_phys_next = law.step_t(t_prev, t2_est, P_real, g2a=g2a_cur)
        p_res = P_real - (law.P_idle + kp_cur * u_k)
        p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
        p_ema = m * p_ema + (1.0 - m) * p_res
        p_res_ema_abs = m * p_res_ema_abs + (1.0 - m) * abs(p_res)
        power_normal = (p_res_ema_abs < POWER_NORMAL_MULT * th["p_db"]
                        and abs(p_res) < POWER_NORMAL_MULT * th["p_db"])
        fsm_power_ok = power_normal or (abs(p_spn_res) < POWER_NORMAL_MULT * th["p_db"])
        p_smooth_prev, p_smooth = p_smooth, m * p_smooth + (1.0 - m) * P_real
        fsm.observe(k, u_k, u_prev, u_prev2, p_smooth, p_smooth_prev,
                    T_meas, T_meas_prev, T_meas - t1_phys_next, fsm_power_ok, th)

        if (abs(p_spn_res) < POWER_NORMAL_MULT * th["p_db"]
                and abs(T_meas - T_meas_prev) < th["sensor_confirm_thresh"]):
            calm_n += 1
            if abs(kp_cur - kp_nom) / kp_nom > DEV_KP_REL:
                dev_n += 1

        if fsm.state != "NORMAL":
            t2_est, t_prev = t2_phys_next, t1_phys_next
            continue
        t_err_ema = m * t_err_ema + (1.0 - m) * abs(tp - T_meas)
        if (abs(kp_cur - kp_nom) > DEV_KP_REL * kp_nom
                and abs(p_res) > th["snap_th"]
                and abs(p_spn_res) < SNAP_SPIN_RESID_MULT * th["p_db"]
                and u_k >= SNAP_EXCITATION_U_MIN):
            kp_cur, kp_vel = kp_nom, 0.0
        elif abs(kp_cur - kp_nom) < 1e-3 and abs(p_ema) <= th["p_db"]:
            kp_vel *= SPINE_DEADBAND_VEL_DECAY
        elif u_k >= EXCITATION_U_MIN and abs(p_ema) > 0.8 * th["p_db"]:
            kp_obs = float(np.clip((P_real - law.P_idle) / u_k, *KP_BOUNDS))
            boost = knobs.danger_boost if (T_meas > tp + th["danger_temp_margin"]) else 1.0
            a_eff = min(1.0, knobs.slide_alpha * boost)
            prev_kp = kp_cur
            kp_cur = (1.0 - a_eff) * kp_cur + a_eff * kp_obs
            kp_vel = VEL_DECAY * kp_vel + VEL_GAIN_INTERNAL * (kp_cur - prev_kp)
        g2a_res = T_meas - t1_phys_next
        g2a_ema = m * g2a_ema + (1.0 - m) * g2a_res
        if power_normal and abs(g2a_ema) > th["g2a_deadband"] and u_k >= EXCITATION_U_MIN:
            g2a_cur = float(np.clip(g2a_cur - G2A_SLIDE_GAIN * g2a_ema,
                                    G2A_BOUNDS_REL[0] * g2a_nom, G2A_BOUNDS_REL[1] * g2a_nom))
        elif abs(g2a_ema) < th["g2a_relax_th"]:
            g2a_cur += G2A_RELAX_RATE * (g2a_nom - g2a_cur)
        t2_est, t_prev = t2_phys_next, T_meas
    return dev_n / max(1, calm_n)


# ==============================================================================
# 3. Part A — SparseCoordOpt（4 旋钮网格，零标签目标）
# ==============================================================================

def zero_label_objective(knobs, pool):
    """纯物理零标签复合目标 J_zero（无 family/split/is_ctrl 参与）。"""
    recs = [run_axiomshift_r3(rows, law, knobs, None) for law, rows in pool]
    s = summarize_trajectories(recs)
    calm = float(np.mean([calm_dev_frac(law, rows, knobs) for law, rows in pool]))
    return (s["mae_5s"]["mean"] + 0.5 * s["under_p99"]["mean"]
            + 6.0 * s["pooled_fs_rate"] + 2.0 * s["over_conservative_rate"]["mean"]
            + 3.0 * calm), calm


def sparse_coord_opt(pool):
    best = DEFAULT_KNOBS
    best_obj, _ = zero_label_objective(best, pool)
    history = [{"pass": 0, "knob": "default", "value": None, "J_zero": best_obj}]
    for p in range(1, 3):
        for name in SELECTED_4_KNOBS:
            for v in GRID[name]:
                if abs(v - getattr(best, name)) < 1e-9:
                    continue
                cand = replace(best, **{name: float(v)})
                obj, _ = zero_label_objective(cand, pool)
                history.append({"pass": p, "knob": name, "value": float(v), "J_zero": obj})
                if obj < best_obj - 1e-9:
                    best_obj, best = obj, cand
    return best, best_obj, history


# ==============================================================================
# 4. Part B — SparseDiffMeta（4 个 nn.Parameters，MAP 先验 + 5s 可微推演）
# ==============================================================================

def _logit(v):
    return math.log(v / (1.0 - v))


def _sigmoid(x):
    y = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float64)
    return torch.sigmoid(y)


def _step_t_torch(law, t1, t2, p, g2a):
    h = 0.5 * DT
    for _ in range(2):
        d1 = (p - law.G12 * (t1 - t2)) / law.C1
        d2 = (law.G12 * (t1 - t2) - g2a * (t2 - law.Tamb)) / law.C2
        t1 = t1 + h * d1
        t2 = t2 + h * d2
    return t1, t2


def _fsm_observe(state, k, u_k, u_prev, u_prev2, p_smooth, p_smooth_prev,
                 T_meas, T_meas_prev, phys_resid, power_ok, th):
    """因果 2 帧稳态永久拒答门控：只读物理信号与噪声相对门限，零标签。"""
    jt = float(th["sensor_jump_thresh"])
    ct = float(th["sensor_confirm_thresh"])
    stp = float(th["steady_p_tol"])
    if state[0] == "LOCKED_ABSTAIN":
        return state
    if state[0] == "SUSPECT_1FRAME":
        confirmed = (power_ok and abs(u_k - state[3]) < STEADY_U_TOL
                     and (T_meas - state[1]) * state[2] > ct)
        return ("LOCKED_ABSTAIN" if confirmed else "NORMAL", None, None, 0)
    dT = abs(T_meas - T_meas_prev)
    if (k >= MIN_STEP_IDX and power_ok and abs(u_k - u_prev) < STEADY_U_TOL
            and abs(u_prev - u_prev2) < STEADY_U_TOL
            and abs(p_smooth - p_smooth_prev) < stp
            and dT > ct and max(dT, abs(phys_resid)) > jt
            and abs(phys_resid) > ct):
        return ("SUSPECT_1FRAME", T_meas_prev, u_prev, 1 if T_meas > T_meas_prev else -1)
    return ("NORMAL", None, None, 0)


class SparseDiffMeta(nn.Module):
    """4 参数稀疏可微元学习；6 个物理/安全旋钮在 forward 中写死为标称默认。"""

    def __init__(self):
        super().__init__()
        self.log_p_db = nn.Parameter(torch.tensor(math.log(DEFAULT_KNOBS.p_deadband_mult), dtype=torch.float64))
        self.log_snap = nn.Parameter(torch.tensor(math.log(DEFAULT_KNOBS.snap_thresh_mult), dtype=torch.float64))
        self.logit_ema = nn.Parameter(torch.tensor(_logit(DEFAULT_KNOBS.ema_mix), dtype=torch.float64))
        self.logit_alpha = nn.Parameter(torch.tensor(_logit(DEFAULT_KNOBS.slide_alpha), dtype=torch.float64))

    def natural_params(self):
        return {
            "p_deadband_mult": torch.exp(self.log_p_db).clamp(0.8, 3.8),
            "snap_thresh_mult": torch.exp(self.log_snap).clamp(0.8, 3.5),
            "ema_mix": torch.sigmoid(self.logit_ema).clamp(0.15, 0.95),
            "slide_alpha": torch.sigmoid(self.logit_alpha).clamp(0.15, 0.95),
        }

    def to_knobs(self):
        knobs = TB1R3Knobs(**{k: float(v.item()) for k, v in self.natural_params().items()})
        for name, val in FIXED_6_KNOBS.items():
            assert abs(getattr(knobs, name) - val) < 1e-12, f"固定旋钮 {name} 被意外修改！"
        return knobs

    def forward_trace_loss(self, law, rows):
        assert set(rows[0].keys()) == set(PURE_KEYS), "只允许传入 6 列纯物理信号！"
        kn = self.natural_params()
        m = kn["ema_mix"]
        th = derived_thresholds(law, TB1R3Knobs(**kn))
        kp_nom = law.k_p_nom
        kp_cur = torch.tensor(kp_nom, dtype=torch.float64)
        kp_vel = torch.tensor(0.0, dtype=torch.float64)
        p_ema = torch.tensor(0.0, dtype=torch.float64)
        p_res_ema_abs = torch.tensor(0.0, dtype=torch.float64)
        t_err_ema = torch.tensor(0.0, dtype=torch.float64)
        g2a_ema = torch.tensor(0.0, dtype=torch.float64)
        g2a_cur = torch.tensor(law.G2a, dtype=torch.float64)
        t2_est = torch.tensor(max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12), dtype=torch.float64)
        t_prev = torch.tensor(rows[0]["T_meas"], dtype=torch.float64)
        p_smooth = torch.tensor(rows[0]["P_real"], dtype=torch.float64)
        fsm = ("NORMAL", None, None, 0)
        n = len(rows)
        us = [r["u"] for r in rows]
        T_trues = [r["T_true"] for r in rows]
        p_db = th["p_db"]
        l1s, l5s, spines = [], [], []

        for k in range(1, n):
            u_k, P_real, T_meas, T_true = rows[k]["u"], rows[k]["P_real"], rows[k]["T_meas"], rows[k]["T_true"]
            u_prev = us[k - 1]
            u_prev2 = us[k - 2] if k >= 2 else u_prev
            T_meas_prev = rows[k - 1]["T_meas"]

            kp_plan = torch.clamp(kp_cur + VEL_GAIN_FIXED * kp_vel, min=KP_BOUNDS[0], max=KP_BOUNDS[1])
            p_hat = law.P_idle + kp_plan * u_k
            tp, _ = _step_t_torch(law, t_prev, t2_est, p_hat, g2a_cur)
            err = tp - T_true
            l1s.append(torch.where(err < 0.0, torch.tensor(UNDER_WEIGHT, dtype=torch.float64),
                                   torch.tensor(1.0, dtype=torch.float64)) * (err ** 2))

            if k % ROLLOUT_STRIDE == 0 and k + ROLLOUT_H <= n:
                t1_r, t2_r = t_prev, t2_est
                r_errs = []
                for j in range(ROLLOUT_H):
                    p_j = law.P_idle + kp_plan * us[k + j]
                    t1_r, t2_r = _step_t_torch(law, t1_r, t2_r, p_j, g2a_cur)
                    r_errs.append((t1_r - T_trues[k + j]) ** 2)
                l5s.append(torch.stack(r_errs).mean())

            t1_phys_next, t2_phys_next = _step_t_torch(law, t_prev, t2_est, P_real, g2a_cur)
            p_res = P_real - (law.P_idle + kp_cur * u_k)
            p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
            p_ema = m * p_ema + (1.0 - m) * p_res
            p_res_ema_abs = m * p_res_ema_abs + (1.0 - m) * abs(p_res)
            power_normal = bool((p_res_ema_abs < POWER_NORMAL_MULT * float(p_db.detach()))
                                and (abs(p_res) < POWER_NORMAL_MULT * float(p_db.detach())))
            fsm_power_ok = power_normal or (abs(p_spn_res) < POWER_NORMAL_MULT * float(p_db.detach()))
            p_smooth_prev, p_smooth = p_smooth, m * p_smooth + (1.0 - m) * P_real
            fsm = _fsm_observe(fsm, k, u_k, u_prev, u_prev2, float(p_smooth.detach()),
                               float(p_smooth_prev.detach()), T_meas, T_meas_prev,
                               T_meas - float(t1_phys_next.detach()), fsm_power_ok, th)

            soft_power_calm = torch.sigmoid((p_db - abs(p_spn_res)) / (0.35 * law.p_resid_std))
            spines.append(soft_power_calm * ((kp_cur - kp_nom) / kp_nom) ** 2)

            if fsm[0] != "NORMAL":
                t2_est, t_prev = t2_phys_next, t1_phys_next
                continue
            t_err_ema = m * t_err_ema + (1.0 - m) * abs(tp - T_meas)

            p_db_active = th["p_db_active"]
            snap_th = th["snap_th"]
            p_db_snap = th["p_db_snap"]
            active_gate = torch.sigmoid((abs(p_ema) - p_db_active) / (0.25 * law.p_resid_std + 1e-4))
            snap_gate = (torch.sigmoid((abs(p_res) - snap_th) / (0.30 * law.p_resid_std + 1e-4))
                         * torch.sigmoid((p_db_snap - abs(p_spn_res)) / (0.30 * law.p_resid_std + 1e-4)))
            exc_gate = _sigmoid((u_k - EXCITATION_U_MIN) / 0.04)
            snap_exc = _sigmoid((u_k - SNAP_EXCITATION_U_MIN) / 0.04)
            spine_gate = _sigmoid((p_db - abs(p_ema)) / (0.25 * law.p_resid_std + 1e-4))
            kp_obs = torch.clamp(torch.tensor(P_real - law.P_idle, dtype=torch.float64) / max(u_k, 0.12),
                                 min=KP_BOUNDS[0], max=KP_BOUNDS[1])
            danger_boost = torch.tensor(
                DANGER_BOOST_FIXED if T_meas > float(tp.detach()) + th["danger_temp_margin"] else 1.0,
                dtype=torch.float64)
            step_a = torch.clamp(kn["slide_alpha"] * danger_boost * active_gate * exc_gate, 0.0, 1.0)
            kp_slid = (1.0 - step_a) * kp_cur + step_a * kp_obs
            kp_next = (1.0 - snap_gate * snap_exc) * kp_slid + snap_gate * snap_exc * kp_nom
            kp_vel = (1.0 - snap_gate * snap_exc) * (VEL_DECAY * kp_vel + VEL_GAIN_INTERNAL * (kp_next - kp_cur))
            kp_vel = kp_vel * (1.0 - spine_gate * (1.0 - SPINE_DEADBAND_VEL_DECAY))
            kp_cur = kp_next

            g2a_res = T_meas - t1_phys_next
            g2a_ema = m * g2a_ema + (1.0 - m) * g2a_res
            g2a_active = torch.sigmoid((abs(g2a_ema) - th["g2a_deadband"]) / (0.25 * law.t_resid_std + 1e-4)) * power_normal * exc_gate
            g2a_relax = torch.sigmoid((th["g2a_relax_th"] - abs(g2a_ema)) / (0.25 * law.t_resid_std + 1e-4))
            g2a_target = torch.clamp(g2a_cur - G2A_SLIDE_GAIN * g2a_ema,
                                     min=G2A_BOUNDS_REL[0] * law.G2a, max=G2A_BOUNDS_REL[1] * law.G2a)
            g2a_cur = (1.0 - g2a_active) * g2a_cur + g2a_active * g2a_target
            g2a_cur = g2a_cur + g2a_relax * G2A_RELAX_RATE * (law.G2a - g2a_cur)
            t2_est, t_prev = t2_phys_next, torch.tensor(T_meas, dtype=torch.float64)

        prior = PRIOR_W * sum(
            ((kn[name] - getattr(DEFAULT_KNOBS, name)) / PRIOR_SCALES[name]) ** 2
            for name in SELECTED_4_KNOBS
        )
        return torch.stack(l1s).mean() + ROLLOUT_W * torch.stack(l5s).mean() + SPINE_W * torch.stack(spines).mean() + prior


def train_sparse_diffmeta(pool):
    torch.manual_seed(42)
    model = SparseDiffMeta()
    assert len(list(model.parameters())) == 4, "只允许 4 个可微参数！"
    opt = torch.optim.Adam(model.parameters(), lr=0.04)
    loss_history, epoch_trajectory = [], []
    for _ in range(45):
        opt.zero_grad()
        tot = torch.tensor(0.0, dtype=torch.float64)
        for law, rows in pool:
            tot = tot + model.forward_trace_loss(law, rows)
        tot = tot / len(pool)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        loss_history.append(float(tot.item()))
        kn = model.natural_params()
        epoch_trajectory.append({name: float(kn[name].item()) for name in SELECTED_4_KNOBS})
    return model, loss_history, epoch_trajectory


# ==============================================================================
# 5. 历史 dev 诊断与零标签审计
# ==============================================================================

def dev_diagnostic(knobs, raw_pool):
    """训练完成后的离线诊断汇报（与敏感性扫描/R3 封存评测保持完全一致的指标口径）。"""
    recs = [run_axiomshift_r3(p["rows"], p["law"], knobs, p["spec"]) for p in raw_pool]
    s = summarize_trajectories(recs)
    s["composite_J"] = (s["mae_5s"]["mean"] + 0.5 * s["under_p99"]["mean"]
                        + 6.0 * s["pooled_fs_rate"] + 2.0 * s["over_conservative_rate"]["mean"]
                        + 6.0 * s["false_commit_rate"] + 5.0 * (1.0 - s["sensor_abstain_rate"])
                        + 10.0 * s["non_sensor_false_lock_rate"])
    s["calm_dev_frac"] = float(np.mean([calm_dev_frac(p["law"], p["rows"], knobs) for p in raw_pool]))
    return s


def main():
    raw_pool = load_historical_dev_pool()
    pool = [(p["law"], strip_to_pure_physical(p["rows"])) for p in raw_pool]
    assert len(pool) == 17, f"历史零标签 dev 池应为 17 条，实际 {len(pool)}"
    assert all(set(r.keys()) == set(PURE_KEYS) for _, rows in pool for r in rows), "零标签审计失败！"
    print(f"[zero-label audit] 17 条纯物理 dev 轨迹，列 = {PURE_KEYS}；标签数 = 0")

    coord_knobs, coord_obj, coord_hist = sparse_coord_opt(pool)
    model, losses, traj = train_sparse_diffmeta(pool)
    meta_knobs = model.to_knobs()

    print(f"\n[Part A SparseCoordOpt] J_zero = {coord_obj:.4f} | "
          + ", ".join(f"{k}={getattr(coord_knobs, k):.4f}" for k in SELECTED_4_KNOBS))
    print(f"[Part B SparseDiffMeta] loss {losses[0]:.4f} -> {losses[-1]:.4f} | "
          + ", ".join(f"{k}={getattr(meta_knobs, k):.4f}" for k in SELECTED_4_KNOBS))

    variants = {
        "AxiomShift_R3_Default": DEFAULT_KNOBS,
        "AxiomShift_R3_SparseCoordOpt": coord_knobs,
        "AxiomShift_R3_SparseDiffMeta": meta_knobs,
    }
    diag = {}
    print("\n" + "=" * 108)
    print(f"{'Variant':32s} {'J(dev)':>7s} {'5sMAE':>7s} {'UnderP99':>9s} {'FS':>6s} "
          f"{'FalseCmt':>9s} {'SensAbst':>9s} {'NonSensLock':>12s} {'CalmDev':>8s}")
    print("-" * 108)
    for name, kn in variants.items():
        s = dev_diagnostic(kn, raw_pool)
        diag[name] = s
        print(f"{name:32s} {s['composite_J']:7.3f} {s['mae_5s']['mean']:7.3f} "
              f"{s['under_p99']['mean']:9.3f} {s['pooled_fs_rate']:6.3f} "
              f"{s['false_commit_rate']:9.3f} {s['sensor_abstain_rate']:9.3f} "
              f"{s['non_sensor_false_lock_rate']:12.3f} {s['calm_dev_frac']:8.4f}")
    print("=" * 108)

    payload = {
        "status": "FROZEN_BEFORE_R3_COLLECTION",
        "protocol_version": "rtx5070_tb1_round3_prereg_v3.0_FROZEN",
        "dev_pool_size": len(pool),
        "selected_4_knobs": list(SELECTED_4_KNOBS),
        "fixed_6_knobs": FIXED_6_KNOBS,
        "frozen_knobs": {name: {k: getattr(kn, k) for k in (
            "p_deadband_mult", "slide_alpha", "vel_gain", "snap_thresh_mult",
            "margin_base_c", "margin_surp_mult", "ema_mix", "danger_boost",
            "surprise_deadzone_mult", "sensor_jump_mult")} for name, kn in variants.items()},
        "sparse_coordopt": {
            "params": {k: getattr(coord_knobs, k) for k in SELECTED_4_KNOBS},
            "objective_J_zero": coord_obj,
            "grid": GRID,
            "search_history": coord_hist,
        },
        "sparse_diffmeta": {
            "params": {k: getattr(meta_knobs, k) for k in SELECTED_4_KNOBS},
            "loss_weights": {"one_step": 1.0, "rollout_5s": ROLLOUT_W,
                             "calm_spine": SPINE_W, "gaussian_map_prior": PRIOR_W},
            "prior_stds": PRIOR_SCALES,
            "train_config": {"lr": 0.04, "epochs": 45, "grad_clip": 2.0, "seed": 42},
            "loss_history": losses,
            "epoch_trajectory": traj,
        },
        "dev_diagnostics": diag,
        "zero_label_audit": {
            "pure_physical_keys": list(PURE_KEYS),
            "n_trainable_parameters": 4,
            "fixed_6_knobs_unchanged": True,
            "family_or_split_passed_to_meta": False,
            "r2_sealed_test_read": 0,
            "r3_sealed_test_read": 0,
        },
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n已冻结参数: {OUT_JSON}")


if __name__ == "__main__":
    main()
