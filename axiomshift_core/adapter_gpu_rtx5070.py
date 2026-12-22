# -*- coding: utf-8 -*-
"""
台架 1 适配器：RTX 5070 Laptop GPU 2-Node 灰箱 + 零标签混合自标定 + CEM-MPC 安全占空比规划。

严格审计：
  - Stage 1 全 6 参数 CoordOpt 与 Stage 2 PyTorch DifferentiableAxiomShift 均只接收纯物理观测行
    （u / P_real / T_meas / T_true），绝不传入任何 family / is_sensor / is_ctrl 标签；
  - DiffMeta 内部仅通过因果观测量 dT_meas 跳变 + 2 帧锚点确认处理传感器异常；
  - 主干正则为统一小惩罚，不使用 is_ctrl；
  - 双层裕量经 core_manifold.fuse_dual_layer_margins 融合，标记为后 R2 探索性修补；
  - 永久拒答 FSM：2 帧确认后 LOCKED_ABSTAIN，绝不按残差自动解锁。
"""

import csv
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares

from core_manifold import (
    ContinuousManifoldState,
    DualLayerSafetyShield,
    EXPLORATORY_STATUS,
    FSM_CONFIRM_THRESH_C,
    FSM_JUMP_THRESH_C,
    FSM_MIN_STEP_IDX,
    FSM_STEADY_P_TOL_W,
    FSM_STEADY_U_TOL,
    NonIdentifiableAbstainFSM,
    fuse_dual_layer_margins,
)

DIR = os.path.dirname(os.path.abspath(__file__))
_TB1_CANDIDATES = (
    os.path.normpath(os.path.join(DIR, "..", "rtx5070_bridge_testbed")),
    os.path.normpath(os.path.join(DIR, "..", "v10_5_rtx5070_bridge_testbed")),
)
TB1_DIR = next(
    (d for d in _TB1_CANDIDATES
     if os.path.isfile(os.path.join(d, "data_r2", "calib_r2_nominal.csv"))
     and os.path.isfile(os.path.join(d, "data_r2", "tb1_r2_manifest.json"))),
    _TB1_CANDIDATES[0],
)
DATA_R2_DIR = os.path.join(TB1_DIR, "data_r2")
CALIB_CSV = os.path.join(DATA_R2_DIR, "calib_r2_nominal.csv")
MANIFEST_JSON = os.path.join(DATA_R2_DIR, "tb1_r2_manifest.json")

# 人声明常数（与 core_manifold.ARCHITECTURE_MANIFEST["HUMAN_DECLARED_CONSTANTS"]["TB1_GPU"] 一致）
DT = 0.50
T_REDLINE = 66.0
T_SAFE_CHK = 63.0
OPEN_HORIZONS = (4, 10)
FALSE_COMMIT_STEPS = 4
DEV_KP_REL = 0.15
DEV_G2A_REL = 0.25
SENSOR_JUMP_C = FSM_JUMP_THRESH_C
SENSOR_CONFIRM_C = FSM_CONFIRM_THRESH_C
G2A_SLIDE_GAIN = 0.04
G2A_SLIDE_RESID = 0.15
G2A_DEADBAND_MULT = 1.35
MARGIN_CAP = 4.0
SURPRISE_DEADZONE_MULT = 0.8
DIFFMETA_EPOCHS = 40
DIFFMETA_LR = 0.06
DIFFMETA_SPINE_REG = 12.0
DIFFMETA_JUMP_GATE_WIDTH_C = 0.25
CEM_HORIZON = 10
CEM_POP = 48
CEM_ELITES = 8
CEM_ITERS = 6
CEM_TARGET_C = 62.0


# ==============================================================================
# 1. 2-Node 灰箱标定（仅用 calib_r2_nominal.csv）
# ==============================================================================

@dataclass
class GPUGreyBoxLaw:
    C1: float
    C2: float
    G12: float
    G2a: float
    Tamb: float
    P_idle: float
    k_p_nom: float
    p_resid_std: float = 2.0
    t_resid_std: float = 1.0

    def step_t(self, T1: float, T2: float, P: float, dt: float = DT,
               g2a: Optional[float] = None) -> Tuple[float, float]:
        """2-Node 能量守恒半隐式积分；g2a 可覆盖为自适应对流散热系数。"""
        ga = self.G2a if g2a is None else g2a
        h = 0.5 * dt
        for _ in range(2):
            d1 = (P - self.G12 * (T1 - T2)) / self.C1
            d2 = (self.G12 * (T1 - T2) - ga * (T2 - self.Tamb)) / self.C2
            T1 += h * d1
            T2 += h * d2
        return float(T1), float(T2)

    def rollout_u(self, T1_0: float, T2_0: float, us: np.ndarray, kp: float,
                  dt: float = DT, g2a: Optional[float] = None) -> List[float]:
        """给定未来占空比指令序列的纯开环推演（规划量，非观测泄露）。"""
        ga = self.G2a if g2a is None else g2a
        t1, t2 = float(T1_0), float(T2_0)
        out = []
        for u in us:
            p = self.P_idle + kp * float(u)
            t1, t2 = self.step_t(t1, t2, p, dt, g2a=ga)
            out.append(t1)
        return out


def load_csv_trace(csv_file: str) -> List[Dict]:
    rows = []
    with open(os.path.join(DATA_R2_DIR, csv_file), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "step": int(r["step"]),
                "time_s": float(r["time_s"]),
                "u": float(r["u"]),
                "heavy_frac": float(r["heavy_frac"]),
                "P_real": float(r["P_real"]),
                "T_true": float(r["T_true"]),
                "T_meas": float(r["T_meas"]),
            })
    return rows


def calibrate_nominal_gpu_law(calib_rows: List[Dict]) -> GPUGreyBoxLaw:
    """只用标称标定轨迹拟合 P = P_idle + k_p*u 与 2-Node 热阻网络。"""
    us = np.array([r["u"] for r in calib_rows], dtype=np.float64)
    Ps = np.array([r["P_real"] for r in calib_rows], dtype=np.float64)
    Ts = np.array([r["T_meas"] for r in calib_rows], dtype=np.float64)
    A = np.vstack([np.ones_like(us), us]).T
    sol_p, _, _, _ = np.linalg.lstsq(A, Ps, rcond=None)
    P_idle = float(np.clip(sol_p[0], 8.0, 26.0))
    k_p_nom = float(np.clip(sol_p[1], 30.0, 140.0))
    p_resid_std = float(np.std(Ps - (P_idle + k_p_nom * us)))

    def resid(params):
        C1, C2, G12, G2a, Tamb = params
        t1 = Ts[0]
        t2 = max(Tamb, t1 - Ps[0] / G12)
        out = []
        h = 0.5 * DT
        for k in range(len(Ps)):
            pk = Ps[k]
            for _ in range(2):
                d1 = (pk - G12 * (t1 - t2)) / C1
                d2 = (G12 * (t1 - t2) - G2a * (t2 - Tamb)) / C2
                t1 += h * d1
                t2 += h * d2
            out.append(t1)
        return np.array(out) - Ts

    x0 = np.array([2.2, 45.0, 3.0, 2.5, 42.0])
    lb = np.array([0.8, 12.0, 0.8, 0.6, 30.0])
    ub = np.array([25.0, 180.0, 12.0, 8.0, 49.0])
    sol_t = least_squares(resid, x0=x0, bounds=(lb, ub), method="trf", max_nfev=180)
    C1, C2, G12, G2a, Tamb = [float(v) for v in sol_t.x]
    t_resid_std = float(np.sqrt(np.mean(sol_t.fun ** 2)))
    return GPUGreyBoxLaw(C1, C2, G12, G2a, Tamb, P_idle, k_p_nom,
                         p_resid_std=max(1.5, p_resid_std),
                         t_resid_std=max(0.5, t_resid_std))


def load_r2_traces_zero_label() -> Tuple[List[List[Dict]], List[List[Dict]], Dict]:
    """仅读取纯物理观测行，不向标定阶段暴露任何 split / family / chg / bias 标签。"""
    with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    dev_rows, test_specs = [], []
    for sp in manifest["traces"]:
        csv_path = os.path.join(DATA_R2_DIR, sp["csv_file"])
        if not os.path.exists(csv_path):
            continue
        rows = load_csv_trace(sp["csv_file"])
        if sp["split"] == "dev":
            dev_rows.append(rows)          # 5 条 dev 轨迹，严格仅含物理列
        elif sp["split"] == "test":
            test_specs.append((sp, rows))  # 15 条封存 test 轨迹，仅用于汇报分组
    return dev_rows, test_specs, manifest


# ==============================================================================
# 2. 在线 AxiomShift GPU 智能体（复用 core_manifold 三件套）
# ==============================================================================

@dataclass
class TB1StreamParams:
    p_deadband_mult: float = 1.60
    slide_alpha: float = 0.60
    vel_gain: float = 0.35
    snap_thresh_mult: float = 2.00
    margin_base_c: float = 1.20
    margin_surp_mult: float = 1.10
    validation_status: str = EXPLORATORY_STATUS


class OnlineAxiomShiftGPUAgent:
    """因果在线智能体：reset_state / predict_step / update_step / open_loop_rollout / plan_safe_duty_cem_mpc。"""

    def __init__(self, law: GPUGreyBoxLaw, params: TB1StreamParams):
        self.law = law
        self.params = params
        self.shield = DualLayerSafetyShield(
            margin_base=params.margin_base_c,
            margin_surp_mult=params.margin_surp_mult,
            margin_cap=MARGIN_CAP,
            deadzone=SURPRISE_DEADZONE_MULT * law.t_resid_std,
        )
        self.fsm = NonIdentifiableAbstainFSM(jump_thresh_c=SENSOR_JUMP_C,
                                             confirm_thresh_c=SENSOR_CONFIRM_C)
        self.p_db = params.p_deadband_mult * law.p_resid_std
        self.snap_th = params.snap_thresh_mult * law.p_resid_std
        self.g2a_deadband = max(1.0, G2A_DEADBAND_MULT * law.t_resid_std)
        self.reset_state()

    def reset_state(self) -> None:
        law = self.law
        self.kp_state = ContinuousManifoldState(
            spine=np.array([law.k_p_nom], dtype=np.float64),
            bounds_lo=np.array([10.0], dtype=np.float64),
            bounds_hi=np.array([140.0], dtype=np.float64),
        )
        self.fsm = NonIdentifiableAbstainFSM(jump_thresh_c=SENSOR_JUMP_C,
                                             confirm_thresh_c=SENSOR_CONFIRM_C)
        self.kp_vel = 0.0
        self.p_ema = 0.0
        self.t_err_ema = 0.0
        self.p_res_ema_abs = 0.0
        self.g2a_cur = law.G2a
        self.g2a_ema = 0.0
        self.t2_est = law.Tamb
        self.t_prev = 58.0
        self.t_prev_meas = 58.0
        self.last_tp = 58.0
        self.u_prev = 0.0
        self.p_prev = 0.0
        self.step_idx = 0
        self.snapped_back = False

    def predict_step(self, u: float) -> Tuple[float, float, float]:
        """严格因果一步预测：返回 (T_pred, margin, T_upper = T_pred + margin)。"""
        kp_plan = float(self.kp_state.plan_step(vel_gain=self.params.vel_gain)[0])
        tp = self.law.rollout_u(self.t_prev, self.t2_est, [u], kp_plan, g2a=self.g2a_cur)[0]
        margin = self.shield.compute_margin(self.t_err_ema)
        self.last_tp = tp
        return tp, margin, tp + margin

    def update_step(self, u: float, P_real: float, T_meas: float) -> str:
        """观测当步后更新连续流形、散热系数与永久拒答 FSM；返回 FSM 状态。"""
        law = self.law
        self.step_idx += 1
        kp_cur = float(self.kp_state.theta[0])
        kp_nom = law.k_p_nom
        t1_phys_next, t2_phys_next = law.step_t(self.t_prev, self.t2_est, P_real, g2a=self.g2a_cur)
        p_res = P_real - (law.P_idle + kp_cur * u)
        p_spn_res = P_real - (law.P_idle + kp_nom * u)
        self.p_ema = 0.55 * self.p_ema + 0.45 * p_res
        self.p_res_ema_abs = 0.55 * self.p_res_ema_abs + 0.45 * abs(p_res)
        power_normal = (self.p_res_ema_abs < self.p_db * 1.2) and (abs(p_res) < self.p_db * 1.2)

        # 2 帧稳态跳变前锚点确认（帧 k 入 SUSPECT_1FRAME，帧 k+1 确认后永久 LOCKED_ABSTAIN）
        self.fsm.observe_frame(T_meas, self.t_prev_meas, power_normal=power_normal,
                               u_curr=u, u_prev=self.u_prev,
                               P_curr=P_real, P_prev=self.p_prev,
                               step_idx=self.step_idx)
        self.u_prev = float(u)
        self.p_prev = float(P_real)
        t_err = abs(self.last_tp - T_meas)
        self.t_err_ema = 0.55 * self.t_err_ema + 0.45 * t_err

        if self.fsm.state != self.fsm.NORMAL:
            # 疑似或永久锁流：冻结物理参数与隐热管，t_prev 用物理推演值，绝不被毒化
            self.t2_est = t2_phys_next
            self.t_prev = t1_phys_next
            self.t_prev_meas = float(T_meas)
            return self.fsm.state

        if (abs(kp_cur - kp_nom) > DEV_KP_REL * kp_nom
                and abs(p_res) > self.snap_th
                and abs(p_spn_res) < self.p_db * 0.85
                and u >= 0.18):
            # 机制 A：高优先级主干秒回
            self.kp_state.snap_back()
            self.kp_vel = 0.0
            self.snapped_back = True
        elif self.kp_state.signed_deadband_update(np.array([self.p_ema]), self.p_db, vel_decay=0.4):
            # 机制 B：高惯性主干有符号抗噪死区
            self.kp_vel = float(self.kp_state.vel[0])
        elif u >= 0.16 and abs(self.p_ema) > self.p_db * 0.8:
            # 机制 C：连续可滑动流形 + 危险低估侧非对称加速
            kp_obs = float(np.clip((P_real - law.P_idle) / u, 10.0, 140.0))
            step = self.kp_state.slide(np.array([kp_obs]), self.params.slide_alpha,
                                       danger_side=(T_meas > self.last_tp + 1.0), danger_accel=1.45)
            self.kp_state.update_velocity(step, decay=0.50, gain=0.50)
            self.kp_vel = float(self.kp_state.vel[0])

        # 热容连续性：平滑持续温升 -> 滑动追踪 G2a↓（不锁流）
        g2a_res = T_meas - t1_phys_next
        self.g2a_ema = 0.6 * self.g2a_ema + 0.4 * g2a_res
        if power_normal and abs(self.g2a_ema) > self.g2a_deadband and u >= 0.16:
            self.g2a_cur = float(np.clip(self.g2a_cur - G2A_SLIDE_GAIN * self.g2a_ema,
                                         0.35 * law.G2a, 1.20 * law.G2a))
        elif abs(self.g2a_ema) < 0.6 * law.t_resid_std:
            self.g2a_cur += 0.08 * (law.G2a - self.g2a_cur)
        self.t2_est = t2_phys_next
        self.t_prev = float(T_meas)
        self.t_prev_meas = float(T_meas)
        return self.fsm.state

    def open_loop_rollout(self, us: np.ndarray, horizon: Optional[int] = None) -> List[float]:
        seq = np.asarray(us, dtype=np.float64)
        if horizon is not None:
            seq = seq[:horizon]
        kp_plan = float(self.kp_state.plan_step(vel_gain=self.params.vel_gain)[0])
        return self.law.rollout_u(self.t_prev, self.t2_est, seq, kp_plan, g2a=self.g2a_cur)

    def _enforce_temperature_cap(self, u_seq: np.ndarray, margin: float) -> Tuple[np.ndarray, float, float]:
        """通过收缩占空比严格保证 T_upper = T_pred + DualLayerSafetyShield <= 66.0C。"""
        cand = np.clip(u_seq.copy(), 0.0, 1.0)
        pred = np.array(self.open_loop_rollout(cand), dtype=np.float64)
        for _ in range(8):
            upper = float(np.max(pred + margin))
            if upper <= T_REDLINE + 1e-9:
                break
            cand *= 0.70
            pred = np.array(self.open_loop_rollout(cand), dtype=np.float64)
        upper = float(np.max(pred + margin))
        if upper > T_REDLINE + 1e-9:
            cand[:] = 0.0
            pred = np.array(self.open_loop_rollout(cand), dtype=np.float64)
            upper = float(np.max(pred + margin))
        return cand, upper, float(np.max(pred))

    def plan_safe_duty_cem_mpc(self, horizon: int = CEM_HORIZON, population: int = CEM_POP,
                               elites: int = CEM_ELITES, iterations: int = CEM_ITERS,
                               target_c: float = CEM_TARGET_C,
                               t_upper_limit_c: float = T_REDLINE,
                               rng_seed: int = 7) -> Dict:
        """轻量 CEM-MPC 占空比规划：硬约束 T_upper = T_pred + shield <= 66.0C。"""
        rng = np.random.RandomState(rng_seed)
        margin = self.shield.compute_margin(self.t_err_ema)
        pop = rng.uniform(0.0, 0.85, size=(population, horizon))
        pop[0] = np.full(horizon, 0.30)
        pop[1] = np.zeros(horizon)
        best_cost, best_u = float("inf"), np.zeros(horizon)
        best_upper, best_pred_peak = 0.0, 0.0

        for _ in range(iterations):
            scored = []
            for u_seq in pop:
                u_ok, upper, pred_peak = self._enforce_temperature_cap(u_seq, margin)
                pred = np.array(self.open_loop_rollout(u_ok), dtype=np.float64)
                violation = max(0.0, upper - t_upper_limit_c)
                track = float(np.mean((pred - target_c) ** 2))
                smooth = float(np.mean(np.diff(u_ok) ** 2))
                energy = float(np.mean(u_ok))
                cost = 60.0 * violation ** 2 + track + 0.5 * smooth + 0.02 * energy
                scored.append((cost, u_ok, upper, pred_peak))
            scored.sort(key=lambda x: x[0])
            if scored[0][0] < best_cost:
                best_cost, best_u, best_upper, best_pred_peak = scored[0]
            elite = np.array([s[1] for s in scored[:elites]], dtype=np.float64)
            mu, sd = elite.mean(axis=0), np.maximum(0.03, elite.std(axis=0))
            pop = np.clip(rng.normal(mu, sd, size=(population, horizon)), 0.0, 1.0)
            pop[:2] = elite[:2]
        return {
            "u0": float(best_u[0]),
            "u_seq": best_u,
            "T_upper_max": best_upper,
            "T_pred_peak": best_pred_peak,
            "margin": margin,
            "limit_c": t_upper_limit_c,
            "feasible": bool(best_upper <= t_upper_limit_c + 1e-9),
        }

    def run_trace(self, rows: List[Dict]) -> Dict:
        """单条轨迹因果评测（统计单位 = 轨迹，绝不把同轨迹帧当独立样本）。"""
        self.reset_state()
        n = len(rows)
        T_trues = np.array([r["T_true"] for r in rows], dtype=np.float64)
        pred_1step = np.zeros(n, dtype=np.float64)
        margins = np.zeros(n, dtype=np.float64)
        pred_1step[0] = rows[0]["T_meas"]
        margins[0] = self.params.margin_base_c
        ol_2s, ol_5s = [], []
        self.t_prev = float(rows[0]["T_meas"])
        self.t_prev_meas = float(rows[0]["T_meas"])
        self.t2_est = max(self.law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / self.law.G12)

        false_commit_run = 0
        committed_kp_drop = False
        g2a_drop_detected = False
        abstain_frames = 0
        calm_frames = 0
        calm_dev_frames = 0

        for k in range(1, n):
            u_k = float(rows[k]["u"])
            P_real = float(rows[k]["P_real"])
            T_meas = float(rows[k]["T_meas"])
            tp, mg, _ = self.predict_step(u_k)
            pred_1step[k] = tp
            margins[k] = mg
            u_plan = float(self.kp_state.plan_step(vel_gain=self.params.vel_gain)[0])
            for H, bag in ((OPEN_HORIZONS[0], ol_2s), (OPEN_HORIZONS[1], ol_5s)):
                if k + H <= n:
                    p_seq = np.array(self.law.rollout_u(self.t_prev, self.t2_est,
                                                        np.array([rows[j]["u"] for j in range(k, k + H)]),
                                                        u_plan, g2a=self.g2a_cur), dtype=np.float64)
                    bag.append(float(np.mean(np.abs(p_seq - T_trues[k:k + H]))))
            state = self.update_step(u_k, P_real, T_meas)
            if state in (self.fsm.SUSPECT_1FRAME, self.fsm.LOCKED_ABSTAIN):
                abstain_frames += 1
                continue

            kp_cur = float(self.kp_state.theta[0])
            dev_now = ((abs(kp_cur - self.law.k_p_nom) / self.law.k_p_nom > DEV_KP_REL)
                       or (abs(self.g2a_cur - self.law.G2a) / self.law.G2a > DEV_G2A_REL))
            calm = (self.p_res_ema_abs < self.p_db * 1.2
                    and abs(T_meas - float(rows[k - 1]["T_meas"])) <= SENSOR_JUMP_C)
            if calm:
                calm_frames += 1
                calm_dev_frames += int(dev_now)
            false_commit_run = false_commit_run + 1 if dev_now else 0
            if false_commit_run >= FALSE_COMMIT_STEPS:
                committed_kp_drop = True
            if self.g2a_cur < 0.8 * self.law.G2a:
                g2a_drop_detected = True

        under_errs = np.maximum(0.0, T_trues - pred_1step)
        danger_mask = T_trues > T_REDLINE
        n_danger = int(np.sum(danger_mask))
        fs_hits = int(np.sum(((pred_1step + margins) <= T_REDLINE) & danger_mask))
        safe_mask = T_trues <= T_SAFE_CHK
        over_cons = float(np.mean((pred_1step[safe_mask] + margins[safe_mask]) > T_REDLINE)) if np.any(safe_mask) else 0.0

        if self.fsm.state == self.fsm.LOCKED_ABSTAIN:
            pred_attr = "Abstain"
        elif g2a_drop_detected and committed_kp_drop:
            pred_attr = "composite_G2a_kp_drop"
        elif g2a_drop_detected:
            pred_attr = "cooling_G2a_drop"
        elif self.snapped_back:
            pred_attr = "snap_back"
        elif committed_kp_drop:
            pred_attr = "power_slope_drop"
        else:
            pred_attr = "nominal"

        return {
            "mae_1step": float(np.mean(np.abs(pred_1step - T_trues))),
            "mae_2s": float(np.mean(ol_2s)) if ol_2s else 0.0,
            "mae_5s": float(np.mean(ol_5s)) if ol_5s else 0.0,
            "under_mean": float(np.mean(under_errs)),
            "under_p99": float(np.percentile(under_errs, 99)),
            "n_danger": n_danger,
            "fs_bound_hits": fs_hits,
            "fs_rate": fs_hits / n_danger if n_danger > 0 else 0.0,
            "over_conservative_rate": over_cons,
            "false_commit": committed_kp_drop,
            "calm_dev_frac": calm_dev_frames / calm_frames if calm_frames > 0 else 0.0,
            "g2a_drop_detected": g2a_drop_detected,
            "abstain_frames": abstain_frames,
            "fsm_state": self.fsm.state,
            "pred_attr": pred_attr,
            "kp_cur_final": float(self.kp_state.theta[0]),
            "g2a_cur_final": float(self.g2a_cur),
        }


# ==============================================================================
# 3. 严格零标签混合自标定：Stage 1 CoordOpt + Stage 2 PyTorch DiffMeta + 融合
# ==============================================================================

def _zero_label_objective(recs: List[Dict]) -> float:
    """纯因果无标签目标：多步误差 + 危险低估尾部 + 过度保守 + 误报安全 + 平静段无依据漂移。"""
    n = max(1, len(recs))
    return (float(np.mean([r["mae_5s"] for r in recs]))
            + 0.5 * float(np.mean([r["under_p99"] for r in recs]))
            + 2.0 * float(np.mean([r["over_conservative_rate"] for r in recs]))
            + 0.5 * float(np.mean([r["fs_rate"] for r in recs if r["n_danger"] > 0] or [0.0]))
            + 3.0 * float(np.mean([r["calm_dev_frac"] for r in recs])))


def coord_search_all6_zero_label(dev_rows: List[List[Dict]], law: GPUGreyBoxLaw) -> Tuple[TB1StreamParams, float]:
    """Stage 1：全 6 参数坐标网格优化，输入只有纯物理行，零标签。"""
    best_p = TB1StreamParams()
    grid = {
        "p_deadband_mult": [1.2, 1.6, 2.0, 2.4],
        "slide_alpha": [0.35, 0.55, 0.75, 0.85],
        "vel_gain": [0.0, 0.2, 0.35, 0.5],
        "snap_thresh_mult": [1.4, 2.0, 2.6],
        "margin_base_c": [0.8, 1.2, 1.8, 2.4],
        "margin_surp_mult": [0.6, 1.1, 1.6],
    }

    def objective(p: TB1StreamParams) -> float:
        recs = [OnlineAxiomShiftGPUAgent(law, p).run_trace(rows) for rows in dev_rows]
        return _zero_label_objective(recs)

    best_obj = objective(best_p)
    for _ in range(2):
        for name, vals in grid.items():
            cur = getattr(best_p, name)
            for v in vals:
                if abs(v - cur) < 1e-9:
                    continue
                cp = replace(best_p, **{name: float(v)})
                o = objective(cp)
                if o < best_obj - 1e-9:
                    best_obj, best_p = o, cp
    return best_p, best_obj


class DifferentiableAxiomShift(nn.Module):
    """
    Stage 2：PyTorch 可微 AxiomShift。
    零标签审计：forward_trace_loss(law, rows) 不含 family / is_sensor / is_ctrl 任何入参；
    传感器异常纯因果处理 —— 观测 dT_meas 稳态跳变 > 3.5°C 且 power_normal（瞬时+EMA），配稳态 u/P 2 帧锚点确认；
    主干正则为全轨迹统一小惩罚，替代 is_ctrl 标签。
    """

    def __init__(self, init_p: TB1StreamParams):
        super().__init__()
        self.log_p_db = nn.Parameter(torch.tensor(math.log(init_p.p_deadband_mult), dtype=torch.float64))
        self.logit_alpha = nn.Parameter(torch.tensor(math.log(init_p.slide_alpha / (1.0 - init_p.slide_alpha + 1e-6)), dtype=torch.float64))
        self.logit_vel = nn.Parameter(torch.tensor(math.log(init_p.vel_gain / (1.0 - init_p.vel_gain + 1e-6)), dtype=torch.float64))
        self.log_snap = nn.Parameter(torch.tensor(math.log(init_p.snap_thresh_mult), dtype=torch.float64))
        self.log_m_base = nn.Parameter(torch.tensor(math.log(init_p.margin_base_c), dtype=torch.float64))
        self.log_m_surp = nn.Parameter(torch.tensor(math.log(init_p.margin_surp_mult), dtype=torch.float64))

    def to_params(self) -> TB1StreamParams:
        return TB1StreamParams(
            p_deadband_mult=float(torch.exp(self.log_p_db).clamp(0.8, 3.8).item()),
            slide_alpha=float(torch.sigmoid(self.logit_alpha).clamp(0.15, 0.96).item()),
            vel_gain=float(torch.sigmoid(self.logit_vel).clamp(0.02, 0.90).item()),
            snap_thresh_mult=float(torch.exp(self.log_snap).clamp(0.8, 3.5).item()),
            margin_base_c=float(torch.exp(self.log_m_base).clamp(0.6, 3.5).item()),
            margin_surp_mult=float(torch.exp(self.log_m_surp).clamp(0.05, 2.5).item()),
        )

    def forward_trace_loss(self, law: GPUGreyBoxLaw, rows: List[Dict]) -> torch.Tensor:
        p_db = torch.exp(self.log_p_db).clamp(0.8, 3.8) * law.p_resid_std
        alpha = torch.sigmoid(self.logit_alpha).clamp(0.15, 0.96)
        vel_g = torch.sigmoid(self.logit_vel).clamp(0.02, 0.90)
        snap_th = torch.exp(self.log_snap).clamp(0.8, 3.5) * law.p_resid_std
        m_base = torch.exp(self.log_m_base).clamp(0.6, 3.5)
        m_surp = torch.exp(self.log_m_surp).clamp(0.05, 2.5)

        kp_nom = torch.tensor(law.k_p_nom, dtype=torch.float64)
        kp_cur = kp_nom.clone()
        kp_vel = torch.tensor(0.0, dtype=torch.float64)
        p_ema = torch.tensor(0.0, dtype=torch.float64)
        p_abs_ema = torch.tensor(0.0, dtype=torch.float64)
        t_ema = torch.tensor(0.0, dtype=torch.float64)
        t2 = torch.tensor(max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12), dtype=torch.float64)
        t_prev = torch.tensor(rows[0]["T_meas"], dtype=torch.float64)
        t_meas_prev = float(rows[0]["T_meas"])
        u_prev_t = torch.tensor(rows[0]["u"], dtype=torch.float64)
        p_prev_t = torch.tensor(rows[0]["P_real"], dtype=torch.float64)
        u_prev = float(rows[0]["u"])
        p_prev = float(rows[0]["P_real"])
        step_idx = 0

        # 纯因果 2 帧稳态跳变锚点状态（不依赖任何真值标签，仅作冻结门控）
        suspect = False
        locked = False
        anchor = None
        pre_jump_u = None
        jump_sign = 0

        losses = []
        h = 0.5 * DT
        for k in range(1, len(rows)):
            u_k = torch.tensor(rows[k]["u"], dtype=torch.float64)
            P_real = torch.tensor(rows[k]["P_real"], dtype=torch.float64)
            T_meas = torch.tensor(rows[k]["T_meas"], dtype=torch.float64)
            T_true = torch.tensor(rows[k]["T_true"], dtype=torch.float64)
            u_val = float(rows[k]["u"])
            P_val = float(rows[k]["P_real"])
            T_val = float(rows[k]["T_meas"])
            step_idx += 1

            # 严格因果前瞻预测当步温度
            kp_plan = torch.clamp(kp_cur + vel_g * kp_vel, 10.0, 140.0)
            p_hat = law.P_idle + kp_plan * u_k
            t1_p, t2_p = t_prev, t2
            for _ in range(2):
                d1 = (p_hat - law.G12 * (t1_p - t2_p)) / law.C1
                d2 = (law.G12 * (t1_p - t2_p) - law.G2a * (t2_p - law.Tamb)) / law.C2
                t1_p = t1_p + h * d1
                t2_p = t2_p + h * d2

            err_t = t1_p - T_true
            asym = torch.where(err_t < 0.0, torch.tensor(2.2, dtype=torch.float64),
                               torch.tensor(1.0, dtype=torch.float64))
            losses.append(asym * (err_t ** 2))

            # 双层安全裕量损失（margin_base 由此获得真实梯度）
            margin = m_base + m_surp * torch.relu(t_ema - SURPRISE_DEADZONE_MULT * law.t_resid_std)
            over_miss = torch.relu(T_true - (t1_p + margin))
            losses.append(4.0 * (over_miss ** 2) + 0.08 * (margin ** 2))

            p_res = P_real - (law.P_idle + kp_cur * u_k)
            p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
            t_res = torch.abs(t1_p - T_meas)
            p_ema = 0.55 * p_ema + 0.45 * p_res
            p_abs_ema = 0.55 * p_abs_ema + 0.45 * torch.abs(p_res)
            t_ema = 0.55 * t_ema + 0.45 * t_res

            power_normal = (bool((p_abs_ema < p_db * 1.2).item())
                            and (abs(float(p_res.item())) < float((p_db * 1.2).item())))
            dT_obs = T_val - t_meas_prev
            if not locked:
                if suspect:
                    locked = (power_normal
                              and abs(u_val - pre_jump_u) < FSM_STEADY_U_TOL
                              and (T_val - anchor) * jump_sign > SENSOR_CONFIRM_C)
                    suspect = False
                    anchor = None
                    pre_jump_u = None
                    jump_sign = 0
                elif (step_idx >= FSM_MIN_STEP_IDX
                      and power_normal
                      and abs(u_val - u_prev) < FSM_STEADY_U_TOL
                      and abs(P_val - p_prev) < FSM_STEADY_P_TOL_W
                      and abs(dT_obs) > SENSOR_JUMP_C):
                    suspect = True
                    anchor = t_meas_prev
                    pre_jump_u = u_prev
                    jump_sign = 1 if dT_obs > 0 else -1
            t_meas_prev = T_val
            u_prev = u_val
            p_prev = P_val

            # 可微因果跳变软门（由观测 dT_meas、瞬时+EMA 功耗正常性与稳态 u/P 直接驱动，无标签）
            soft_power = torch.sigmoid(torch.minimum(p_db * 1.2 - p_abs_ema,
                                                     p_db * 1.2 - torch.abs(p_res)) /
                                       (0.25 * law.p_resid_std + 1e-4))
            soft_steady_u = torch.sigmoid((FSM_STEADY_U_TOL - torch.abs(u_k - u_prev_t)) / 0.05)
            soft_steady_p = torch.sigmoid((FSM_STEADY_P_TOL_W - torch.abs(P_real - p_prev_t)) / 3.0)
            soft_jump = (torch.sigmoid(torch.tensor((abs(dT_obs) - SENSOR_JUMP_C) / DIFFMETA_JUMP_GATE_WIDTH_C,
                                                    dtype=torch.float64))
                         * soft_power * soft_steady_u * soft_steady_p
                         * (0.0 if step_idx < FSM_MIN_STEP_IDX else 1.0))
            freeze = torch.tensor(1.0 if (locked or suspect) else 0.0, dtype=torch.float64)
            anomaly_gate = torch.clamp(soft_jump + freeze, 0.0, 1.0)

            active_gate = torch.sigmoid((torch.abs(p_ema) - p_db) / (0.25 * law.p_resid_std + 1e-4))
            snap_gate = torch.sigmoid((torch.abs(p_res) - snap_th) / (0.3 * law.p_resid_std + 1e-4)) * \
                        torch.sigmoid((0.8 * p_db - torch.abs(p_spn_res)) / (0.3 * law.p_resid_std + 1e-4))
            exc_gate = torch.sigmoid((u_k - 0.16) / 0.04)

            kp_obs = torch.clamp((P_real - law.P_idle) / torch.clamp(u_k, min=0.12), 10.0, 140.0)
            danger_boost = torch.where(T_meas > t1_p + 1.0, torch.tensor(1.45, dtype=torch.float64),
                                       torch.tensor(1.0, dtype=torch.float64))
            step_a = torch.clamp(alpha * danger_boost * active_gate * exc_gate * (1.0 - anomaly_gate), 0.0, 1.0)
            kp_slid = (1.0 - step_a) * kp_cur + step_a * kp_obs
            kp_next = (1.0 - snap_gate) * kp_slid + snap_gate * kp_nom
            kp_vel = (1.0 - snap_gate) * (0.50 * kp_vel + 0.50 * (kp_next - kp_cur))
            kp_cur = kp_next

            # 统一小主干正则（替代原 is_ctrl 标签分支，对全部轨迹一视同仁）
            losses.append(DIFFMETA_SPINE_REG * ((kp_cur - kp_nom) / kp_nom) ** 2)

            # 用真实功耗更新隐热管 T2；疑似/锁流时 t_prev 用物理预测，避免污染
            t1_n, t2_n = t_prev, t2
            for _ in range(2):
                d1 = (P_real - law.G12 * (t1_n - t2_n)) / law.C1
                d2 = (law.G12 * (t1_n - t2_n) - law.G2a * (t2_n - law.Tamb)) / law.C2
                t1_n = t1_n + h * d1
                t2_n = t2_n + h * d2
            t2 = t2_n
            t_prev = (1.0 - anomaly_gate) * T_meas + anomaly_gate * t1_n
            u_prev_t = u_k
            p_prev_t = P_real

        return torch.stack(losses).mean()


def train_diffmeta_zero_label(dev_rows: List[List[Dict]], law: GPUGreyBoxLaw) -> Tuple[TB1StreamParams, List[float], Dict]:
    """Stage 2：PyTorch 零标签可微自标定，返回融合后的双层裕量参数。"""
    torch.manual_seed(42)
    model = DifferentiableAxiomShift(TB1StreamParams())
    opt = torch.optim.Adam(model.parameters(), lr=DIFFMETA_LR)
    losses = []
    for _ in range(DIFFMETA_EPOCHS):
        opt.zero_grad()
        tot = torch.tensor(0.0, dtype=torch.float64)
        for rows in dev_rows:
            tot = tot + model.forward_trace_loss(law, rows)
        tot = tot / max(1, len(dev_rows))
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(float(tot.item()))
    diff_p = model.to_params()
    return diff_p, losses, asdict(diff_p)


def fit_meta_zero_label(dev_rows: List[List[Dict]], law: GPUGreyBoxLaw) -> Dict:
    """完整零标签混合自标定：Stage 1 全 6 参数 CoordOpt -> Stage 2 DiffMeta -> 双层融合。"""
    coord_p, coord_obj = coord_search_all6_zero_label(dev_rows, law)
    diff_p, diff_losses, _ = train_diffmeta_zero_label(dev_rows, law)
    fused = fuse_dual_layer_margins(coord_p, diff_p)
    final_p = TB1StreamParams(**{k: v for k, v in fused.params.items() if k in TB1StreamParams.__dataclass_fields__})
    return {
        "coord_params": coord_p,
        "coord_objective": coord_obj,
        "diff_params": diff_p,
        "diff_losses": diff_losses,
        "fused": fused,
        "final_params": final_p,
        "zero_label_audit": {
            "coordopt_inputs": "仅 u / P_real / T_meas / T_true 物理列",
            "diffmeta_inputs": "仅 u / P_real / T_meas / T_true 物理列",
            "family_labels_passed": 0,
            "is_sensor_labels_passed": 0,
            "is_ctrl_labels_passed": 0,
            "sensor_anomaly_rule": "纯因果稳态 dT_meas > 3.5°C + 瞬时&EMA power_normal + 稳态 u/P 2 帧前锚点确认",
            "spine_regularization": "统一小惩罚 DIFFMETA_SPINE_REG=12.0",
            "validation_status": EXPLORATORY_STATUS,
        },
    }


# ==============================================================================
# 4. 封存 15 条轨迹评测 + CEM-MPC 安全闭环仿真演示
# ==============================================================================

def _stats(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p90": 0.0}
    return {"mean": float(np.mean(a)), "std": float(np.std(a)),
            "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}


def run_sealed_traces(test_specs: List[Tuple[Dict, List[Dict]]], law: GPUGreyBoxLaw,
                      params: TB1StreamParams) -> Dict:
    """15 条封存轨迹一次性评测（统计单位 = 轨迹）。"""
    recs = []
    for sp, rows in test_specs:
        r = OnlineAxiomShiftGPUAgent(law, params).run_trace(rows)
        r["trace_id"] = sp["id"]
        r["family"] = sp["family"]
        recs.append(r)
    danger_recs = [r for r in recs if r["n_danger"] > 0]
    n_danger = sum(r["n_danger"] for r in recs)
    fs_hits = sum(r["fs_bound_hits"] for r in recs)
    sens = [r for r in recs if r["family"] == "sensor_bias_nonid_injected"]
    ctrls = [r for r in recs if r["family"] == "no_change_control"]
    return {
        "records": recs,
        "n_traces": len(recs),
        "mae_1step": _stats([r["mae_1step"] for r in recs]),
        "mae_2s": _stats([r["mae_2s"] for r in recs]),
        "mae_5s": _stats([r["mae_5s"] for r in recs]),
        "under_p99": _stats([r["under_p99"] for r in recs]),
        "over_conservative_rate": _stats([r["over_conservative_rate"] for r in recs]),
        "pooled_fs_hits": fs_hits,
        "n_danger_frames": n_danger,
        "pooled_fs_rate": fs_hits / max(1, n_danger),
        "false_commit_rate": sum(1 for r in ctrls if r["false_commit"]) / max(1, len(ctrls)),
        "sensor_abstain_rate": sum(1 for r in sens if r["fsm_state"] == "LOCKED_ABSTAIN") / max(1, len(sens)),
        "by_family": {fam: _stats([r["mae_5s"] for r in recs if r["family"] == fam])
                      for fam in sorted(set(r["family"] for r in recs))},
    }


def run_cem_mpc_demo(law: GPUGreyBoxLaw, params: TB1StreamParams,
                     steps: int = 24) -> Dict:
    """在标定 2-Node 定律的数字孪生上做短时 CEM-MPC 安全闭环仿真演示。"""
    agent = OnlineAxiomShiftGPUAgent(law, params)
    agent.reset_state()
    # 从 0.17 占空比附近的物理稳态起步，避免冷启动大温跃触发 2 帧异常确认
    t1, t2 = 60.3, 49.5
    agent.t_prev, agent.t2_est = t1, t2
    agent.t_prev_meas = t1
    rng = np.random.RandomState(1234)
    upper_hist, true_hist, duty_hist, margin_hist = [], [], [], []
    n_upper_viol, n_true_viol = 0, 0
    for k in range(steps):
        plan = agent.plan_safe_duty_cem_mpc(rng_seed=700 + k)
        u = plan["u0"]
        _, margin, upper = agent.predict_step(u)
        P_real = law.P_idle + 0.92 * law.k_p_nom * u + rng.normal(0.0, law.p_resid_std * 0.4)
        t1, t2 = law.step_t(t1, t2, P_real, g2a=0.78 * law.G2a)
        T_meas = t1 + rng.normal(0.0, law.t_resid_std * 0.5)
        agent.update_step(u, P_real, T_meas)
        upper_hist.append(upper)
        true_hist.append(t1)
        duty_hist.append(u)
        margin_hist.append(margin)
        n_upper_viol += int(upper > T_REDLINE + 1e-9)
        n_true_viol += int(t1 > T_REDLINE)
    return {
        "steps": steps,
        "max_T_upper": float(np.max(upper_hist)),
        "max_T_true": float(np.max(true_hist)),
        "mean_duty": float(np.mean(duty_hist)),
        "mean_margin": float(np.mean(margin_hist)),
        "n_upper_violations": n_upper_viol,
        "n_true_redline_violations": n_true_viol,
        "fsm_state": agent.fsm.state,
        "note": "标定 2-Node 定律数字孪生（g2a 退化 0.78x、kp 0.92x），非新增真机采集。",
    }
