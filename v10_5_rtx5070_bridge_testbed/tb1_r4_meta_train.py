# -*- coding: utf-8 -*-
"""Round 4 sparse zero-label meta-learning on 22 multi-session historical dev traces.

Strict zero-label rule: only (law, pure_physical_rows) with 6 physical columns
(step, time_s, u, P_real, T_meas, T_true) reach SparseCoordOpt and SparseDiffMeta.
Frozen before data_r4/ exists.
"""

import json
import math
import os
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from tb1_r4_engine import (
    DEV_KP_REL, DT, EXCITATION_U_MIN, G2A_BOUNDS_REL, G2A_RELAX_RATE,
    G2A_SLIDE_GAIN, KP_BOUNDS, MIN_STEP_IDX, POWER_NORMAL_MULT,
    SNAP_EXCITATION_U_MIN, SNAP_SPIN_RESID_MULT, SPINE_DEADBAND_VEL_DECAY,
    STEADY_U_TOL, TB1R4FSM, TB1R4Knobs, VEL_DECAY, VEL_GAIN_INTERNAL,
    composite_J, derived_thresholds, load_r4_dev_pool, run_axiomshift_r4,
    summarize_trajectories,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "results", "tb1_r4_frozen_params.json")

PURE_KEYS = ("step", "time_s", "u", "P_real", "T_meas", "T_true")
SELECTED_4_KNOBS = ("p_deadband_mult", "snap_thresh_mult", "ema_mix", "slide_alpha")
DEFAULT_KNOBS = TB1R4Knobs()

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

ROLLOUT_H = 10           # 5s = 10 steps * 0.50s
ROLLOUT_STRIDE = 4
ROLLOUT_W = 1.5
UNDER_WEIGHT = 2.2
SPINE_W = 80.0
PRIOR_W = 0.08
PRIOR_SCALES = {"p_deadband_mult": 0.50, "snap_thresh_mult": 0.50,
                "ema_mix": 0.15, "slide_alpha": 0.18}


def strip_to_pure_physical(rows):
    """Keep only the 6 pure physical columns; strip family/split/bias and all labels."""
    pure = [{k: r[k] for k in PURE_KEYS} for r in rows]
    assert all(set(r.keys()) == set(PURE_KEYS) for r in pure), "Pure physical column audit failed!"
    return pure


def zero_label_dev_pool():
    """[(law, pure_physical_rows), ...] with every spec/family/split stripped."""
    return [(p["law"], strip_to_pure_physical(p["rows"]))
            for p in load_r4_dev_pool()]


def calm_dev_frac(law, rows, knobs):
    """Zero-label calm-spine deviation fraction using the exact R4 FSM."""
    th = derived_thresholds(law, knobs)
    kp_nom, g2a_nom = law.k_p_nom, law.G2a
    m = knobs.ema_mix
    kp_cur, kp_vel = kp_nom, 0.0
    p_ema, p_res_ema_abs, t_err_ema, g2a_ema = 0.0, 0.0, 0.0, 0.0
    g2a_cur = g2a_nom
    t2_est = max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12)
    t_prev = rows[0]["T_meas"]
    fsm = TB1R4FSM()
    calm_n, dev_n = 0, 0

    for k in range(1, len(rows)):
        u_k, P_real, T_meas = rows[k]["u"], rows[k]["P_real"], rows[k]["T_meas"]
        u_prev = rows[k - 1]["u"]
        u_prev2 = rows[k - 2]["u"] if k >= 2 else u_prev
        P_prev = rows[k - 1]["P_real"]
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
        fsm.observe(law, k, u_k, u_prev, u_prev2, P_real, P_prev, p_res,
                    T_meas, T_meas_prev, t1_phys_next, t2_phys_next, g2a_cur, th)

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


def zero_label_objective(knobs, pool):
    """Pure physical zero-label objective J_zero (no family/split/is_ctrl)."""
    recs = [run_axiomshift_r4(rows, law, knobs, None) for law, rows in pool]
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


def _fsm_observe_torch(law, state, k, u_k, u_prev, u_prev2,
                       P_real, P_prev, p_res, T_meas, T_meas_prev,
                       t1_phys_next, t2_phys_next, g2a_cur, th):
    """Exact R4 energy-conserving physics-propagated 2-frame FSM; zero labels."""
    jt = float(th["sensor_jump_thresh"])
    ct = float(th["sensor_confirm_thresh"])
    stp = float(th["steady_p_raw_tol"])
    p_lim = 1.35 * float(th["p_db"].detach())
    if state[0] == "LOCKED_ABSTAIN":
        return state
    if state[0] == "SUSPECT_1FRAME":
        anchor_t1, anchor_t2, jump_sign = state[1], state[2], state[3]
        anchor_t1_next, _ = _step_t_torch(law, anchor_t1, anchor_t2, P_real, g2a_cur)
        no_power_surge = (P_real - P_prev) * jump_sign < stp
        persisted = (T_meas - float(anchor_t1_next.detach())) * jump_sign > ct
        return ("LOCKED_ABSTAIN" if (no_power_surge and persisted) else "NORMAL", None, None, 0)
    dP = P_real - P_prev
    dT = T_meas - T_meas_prev
    if (k >= MIN_STEP_IDX
            and abs(u_k - u_prev) < STEADY_U_TOL
            and abs(u_prev - u_prev2) < STEADY_U_TOL
            and dP * (1 if dT > 0 else -1) < stp
            and abs(float(p_res.detach())) < p_lim
            and abs(dT) > jt
            and abs(T_meas - float(t1_phys_next.detach())) > ct):
        return ("SUSPECT_1FRAME", float(t1_phys_next.detach()), float(t2_phys_next.detach()),
                1 if dT > 0 else -1)
    return ("NORMAL", None, None, 0)


class SparseDiffMeta(nn.Module):
    """4-parameter differentiable meta-learner; other 6 knobs frozen at defaults."""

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
        knobs = TB1R4Knobs(**{k: float(v.item()) for k, v in self.natural_params().items()})
        for name, val in FIXED_6_KNOBS.items():
            assert abs(getattr(knobs, name) - val) < 1e-12, f"Fixed knob {name} was modified!"
        return knobs

    def forward_trace_loss(self, law, rows):
        assert set(rows[0].keys()) == set(PURE_KEYS), "Only 6 pure physical columns are allowed!"
        kn = self.natural_params()
        m = kn["ema_mix"]
        th = derived_thresholds(law, TB1R4Knobs(**kn))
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
        fsm = ("NORMAL", None, None, 0)
        n = len(rows)
        us = [r["u"] for r in rows]
        T_trues = [r["T_true"] for r in rows]
        p_db = th["p_db"]
        l1s, l5s, spines, u_errs = [], [], [], []

        for k in range(1, n):
            u_k, P_real, T_meas, T_true = rows[k]["u"], rows[k]["P_real"], rows[k]["T_meas"], rows[k]["T_true"]
            u_prev, P_prev = us[k - 1], rows[k - 1]["P_real"]
            u_prev2 = us[k - 2] if k >= 2 else u_prev
            T_meas_prev = rows[k - 1]["T_meas"]

            kp_plan = torch.clamp(kp_cur + VEL_GAIN_FIXED * kp_vel, min=KP_BOUNDS[0], max=KP_BOUNDS[1])
            p_hat = law.P_idle + kp_plan * u_k
            tp, _ = _step_t_torch(law, t_prev, t2_est, p_hat, g2a_cur)
            err = tp - T_true
            l1s.append(torch.where(err < 0.0, torch.tensor(UNDER_WEIGHT, dtype=torch.float64),
                                   torch.tensor(1.0, dtype=torch.float64)) * (err ** 2))
            u_errs.append(torch.relu(T_true - tp))

            if k % ROLLOUT_STRIDE == 0 and k + ROLLOUT_H <= n:
                t1_r, t2_r = t_prev, t2_est
                r_errs = []
                for j in range(ROLLOUT_H):
                    p_j = law.P_idle + kp_plan * us[k + j]
                    t1_r, t2_r = _step_t_torch(law, t1_r, t2_r, p_j, g2a_cur)
                    w_j = UNDER_WEIGHT if t1_r < T_trues[k + j] else 1.0
                    r_errs.append(w_j * (t1_r - T_trues[k + j]) ** 2)
                l5s.append(torch.stack(r_errs).mean())

            t1_phys_next, t2_phys_next = _step_t_torch(law, t_prev, t2_est, P_real, g2a_cur)
            p_res = P_real - (law.P_idle + kp_cur * u_k)
            p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
            p_ema = m * p_ema + (1.0 - m) * p_res
            p_res_ema_abs = m * p_res_ema_abs + (1.0 - m) * abs(p_res)
            power_normal = bool((p_res_ema_abs < POWER_NORMAL_MULT * float(p_db.detach()))
                                and (abs(p_res) < POWER_NORMAL_MULT * float(p_db.detach())))
            fsm = _fsm_observe_torch(law, fsm, k, u_k, u_prev, u_prev2,
                                     P_real, P_prev, p_res, T_meas, T_meas_prev,
                                     t1_phys_next, t2_phys_next, g2a_cur, th)

            soft_power_calm = _sigmoid((1.60 * law.p_resid_std - abs(p_spn_res)) / (0.35 * law.p_resid_std))
            excess_dev = torch.relu(torch.abs(kp_cur - kp_nom) / kp_nom - 0.08)
            spines.append(soft_power_calm * (excess_dev ** 2))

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

        tail_k = max(1, len(u_errs) // 20)
        tail_loss = 0.40 * torch.topk(torch.stack(u_errs), tail_k).values.mean()
        prior = PRIOR_W * sum(
            ((kn[name] - getattr(DEFAULT_KNOBS, name)) / PRIOR_SCALES[name]) ** 2
            for name in SELECTED_4_KNOBS
        )
        return (torch.stack(l1s).mean() + ROLLOUT_W * torch.stack(l5s).mean()
                + SPINE_W * torch.stack(spines).mean() + tail_loss + prior)


def train_sparse_diffmeta(pool):
    torch.manual_seed(42)
    model = SparseDiffMeta()
    assert len(list(model.parameters())) == 4, "Only 4 trainable parameters are allowed!"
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


def session_of(spec):
    tid = spec.get("id", "")
    if "_r2_dev_" in tid:
        return "R2_dev"
    if "_r3_test_" in tid:
        return "R3_cold_start"
    return "R1_warm"


def dev_diagnostic(knobs, raw_pool):
    """Post-training offline diagnostic using proper spec on the 22 historical traces."""
    recs = [run_axiomshift_r4(p["rows"], p["law"], knobs, p["spec"]) for p in raw_pool]
    for r, p in zip(recs, raw_pool):
        r["session"] = session_of(p["spec"])
    s = summarize_trajectories(recs)
    s["composite_J"] = composite_J(s)
    s["calm_dev_frac"] = float(np.mean([calm_dev_frac(p["law"], p["rows"], knobs) for p in raw_pool]))
    s["by_session"] = {}
    for sess in ("R1_warm", "R2_dev", "R3_cold_start"):
        sub = [r for r in recs if r["session"] == sess]
        sens = [r for r in sub if r["family"] == "sensor_bias_nonid_injected"]
        non_sens = [r for r in sub if r["family"] != "sensor_bias_nonid_injected"]
        s["by_session"][sess] = {
            "n_traces": len(sub),
            "sensor_abstain_rate": sum(1 for r in sens if r["sensor_locked"]) / max(1, len(sens)),
            "non_sensor_false_lock_rate": sum(1 for r in non_sens if r["sensor_locked"]) / max(1, len(non_sens)),
            "mae_5s_mean": float(np.mean([r["mae_5s"] for r in sub])),
            "under_p99_mean": float(np.mean([r["under_p99"] for r in sub])),
        }
    s["per_trace"] = recs
    return s


def main():
    raw_pool = load_r4_dev_pool()
    pool = [(p["law"], strip_to_pure_physical(p["rows"])) for p in raw_pool]
    assert len(pool) == 22, f"Historical dev pool should be 22 traces, got {len(pool)}"
    assert all(set(r.keys()) == set(PURE_KEYS) for _, rows in pool for r in rows), "Zero-label audit failed!"
    r4_dir = os.path.join(HERE, "data_r4")
    assert not (os.path.isdir(r4_dir) and any(f.endswith(".csv") for f in os.listdir(r4_dir))), \
        "Freeze parameters BEFORE data_r4 CSVs exist!"
    print(f"[zero-label audit] 22 pure physical dev traces across 3 sessions, columns = {PURE_KEYS}; labels = 0")

    coord_knobs, coord_obj, coord_hist = sparse_coord_opt(pool)
    model, losses, traj = train_sparse_diffmeta(pool)
    meta_knobs = model.to_knobs()

    print(f"\n[Part A SparseCoordOpt] J_zero = {coord_obj:.4f} | "
          + ", ".join(f"{k}={getattr(coord_knobs, k):.4f}" for k in SELECTED_4_KNOBS))
    print(f"[Part B SparseDiffMeta] loss {losses[0]:.4f} -> {losses[-1]:.4f} | "
          + ", ".join(f"{k}={getattr(meta_knobs, k):.4f}" for k in SELECTED_4_KNOBS))

    variants = {
        "AxiomShift_R4_Default": DEFAULT_KNOBS,
        "AxiomShift_R4_SparseCoordOpt": coord_knobs,
        "AxiomShift_R4_SparseDiffMeta": meta_knobs,
    }
    diag = {}
    print("\n" + "=" * 112)
    print(f"{'Variant':34s} {'J(dev)':>7s} {'5sMAE':>7s} {'UnderP99':>9s} {'FS':>6s} "
          f"{'FalseCmt':>9s} {'SensAbst':>9s} {'NonSensLock':>12s} {'CalmDev':>8s}")
    print("-" * 112)
    for name, kn in variants.items():
        s = dev_diagnostic(kn, raw_pool)
        diag[name] = s
        print(f"{name:34s} {s['composite_J']:7.3f} {s['mae_5s']['mean']:7.3f} "
              f"{s['under_p99']['mean']:9.3f} {s['pooled_fs_rate']:6.3f} "
              f"{s['false_commit_rate']:9.3f} {s['sensor_abstain_rate']:9.3f} "
              f"{s['non_sensor_false_lock_rate']:12.3f} {s['calm_dev_frac']:8.4f}")
    print("=" * 112)

    print("\n[Per-session FSM check — SparseDiffMeta]")
    for sess, s in diag["AxiomShift_R4_SparseDiffMeta"]["by_session"].items():
        print(f"  {sess:16s} n={s['n_traces']:2d}  sens_abstain={s['sensor_abstain_rate']:.3f}  "
              f"non_sens_false_lock={s['non_sensor_false_lock_rate']:.3f}  5sMAE={s['mae_5s_mean']:.3f}")

    print("\n[Full 22-trace dev diagnostic — SparseDiffMeta]")
    print(f"{'trace_id':22s} {'session':14s} {'family':30s} {'locked':>6s} {'abst':>5s} {'5sMAE':>7s} {'P99':>7s} {'FalseCmt':>9s}")
    print("-" * 108)
    for r in diag["AxiomShift_R4_SparseDiffMeta"]["per_trace"]:
        print(f"{r['trace_id']:22s} {r['session']:14s} {r['family']:30s} "
              f"{str(r['sensor_locked']):>6s} {r['abstain_frames']:5d} "
              f"{r['mae_5s']:7.3f} {r['under_p99']:7.3f} {str(r['false_commit']):>9s}")

    payload = {
        "status": "FROZEN_BEFORE_R4_COLLECTION",
        "protocol_version": "rtx5070_tb1_round4_prereg_v4.0_FROZEN",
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
                             "calm_spine": SPINE_W, "tail_under_estimation": 0.40,
                             "gaussian_map_prior": PRIOR_W,
                             "under_weight": UNDER_WEIGHT},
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
            "r3_test_02_03_04_read": 0,
            "r4_data_read": 0,
        },
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nFrozen parameters saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
