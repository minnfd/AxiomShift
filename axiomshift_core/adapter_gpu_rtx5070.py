# -*- coding: utf-8 -*-
"""
台架 1 适配器：RTX 5070 2-Node 灰箱 + R4 合并统一核心 + CEM-MPC 安全占空比规划。

合并自 Round 4 预注册协议 rtx5070_tb1_round4_prereg_v4.0_FROZEN：
  - GPUGreyBoxLawR4 仅在 data_r4/calib_r4_nominal.csv 上拟合，含解耦高频噪声尺度
    t_hf_scale / p_hf_scale（模型拟合残差 ≠ 高频稳态测温噪声）；
  - TB1R4Knobs 的 10 个旋钮直接读自 results/tb1_r4_frozen_params.json，并做运行时 SHA-256 校验；
  - OnlineAxiomShiftGPUAgent 复用 core_manifold 的 ContinuousManifoldState、
    DualLayerSafetyShield 与 NonIdentifiableAbstainFSM.observe_physics_frame(...)，
    在 data_r4/ 20 条全新未见轨迹上逐数值复现 R4 封存评测。
"""

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from core_manifold import (
    ContinuousManifoldState,
    DualLayerSafetyShield,
    NonIdentifiableAbstainFSM,
)

DIR = os.path.dirname(os.path.abspath(__file__))
_TB1_CANDIDATES = (
    os.path.normpath(os.path.join(DIR, "..", "rtx5070_bridge_testbed")),
    os.path.normpath(os.path.join(DIR, "..", "v10_5_rtx5070_bridge_testbed")),
)


def _detect_tb1_dir() -> str:
    """双目录布局自动探测：本地 rtx5070_bridge_testbed 或 GitHub v10_5_rtx5070_bridge_testbed。"""
    required = (
        ("data_r4", "calib_r4_nominal.csv"),
        ("data_r4", "tb1_r4_manifest.json"),
        ("results", "tb1_r4_frozen_params.json"),
        ("results", "tb1_r4_sealed_test_raw.json"),
    )
    for d in _TB1_CANDIDATES:
        if all(os.path.isfile(os.path.join(d, *parts)) for parts in required):
            return d
    return _TB1_CANDIDATES[0]


TB1_DIR = _detect_tb1_dir()
DATA_R4_DIR = os.path.join(TB1_DIR, "data_r4")
RESULTS_DIR = os.path.join(TB1_DIR, "results")
CALIB_CSV = os.path.join(DATA_R4_DIR, "calib_r4_nominal.csv")
MANIFEST_JSON = os.path.join(DATA_R4_DIR, "tb1_r4_manifest.json")
FROZEN_PARAMS_JSON = os.path.join(RESULTS_DIR, "tb1_r4_frozen_params.json")
SEALED_RAW_JSON = os.path.join(RESULTS_DIR, "tb1_r4_sealed_test_raw.json")

# 冻结 4 旋钮 JSON 的 SHA-256（先冻后采，运行时 fail-closed 校验）
FROZEN_R4_PARAMS_SHA256 = "7627DE205EEFF4EB1A6712E3C39D08A52750273CCFEAE7B3BAF38705A8CDF73B"
R4_VALIDATION_STATUS = "R4_UNIFIED_CORE_SEALED_6_OF_6_PASS"

# 人声明常数（与 core_manifold.ARCHITECTURE_MANIFEST["HUMAN_DECLARED_CONSTANTS"]["TB1_GPU"] 一致）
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
FSM_POWER_RESID_MULT = 1.35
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
MARGIN_CAP_MULT = 4.0
CEM_HORIZON = 10
CEM_POP = 48
CEM_ELITES = 8
CEM_ITERS = 6
CEM_TARGET_C = 62.0


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


# ==============================================================================
# 1. R4 2-Node 灰箱标定（仅用 data_r4/calib_r4_nominal.csv）
# ==============================================================================

@dataclass
class GPUGreyBoxLawR4:
    """R2 2-Node 能量守恒灰箱 + 解耦高频稳态噪声尺度 t_hf_scale / p_hf_scale。"""
    C1: float
    C2: float
    G12: float
    G2a: float
    Tamb: float
    P_idle: float
    k_p_nom: float
    p_resid_std: float = 2.0
    t_resid_std: float = 1.0
    t_hf_scale: float = 0.75
    p_hf_scale: float = 6.50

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


def calibrate_nominal_gpu_law_r4(calib_rows: List[Dict]) -> GPUGreyBoxLawR4:
    """保持 R2 2-Node 拟合，另从连续 4 步稳态 u 窗口提取高频测温/功率噪声尺度。"""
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

    steady = [k for k in range(3, len(calib_rows))
              if abs(us[k] - us[k - 1]) < 1e-3
              and abs(us[k - 1] - us[k - 2]) < 1e-3
              and abs(us[k - 2] - us[k - 3]) < 1e-3]
    dT_steady = np.abs(np.array([Ts[k] - Ts[k - 1] for k in steady], dtype=np.float64))
    dP_steady = np.abs(np.array([Ps[k] - Ps[k - 1] for k in steady], dtype=np.float64))
    t_hf_scale = float(max(0.75, 0.50 * np.percentile(dT_steady, 95)))
    p_hf_scale = float(max(6.5, min(8.5, np.percentile(dP_steady, 95))))

    return GPUGreyBoxLawR4(
        C1, C2, G12, G2a, Tamb, P_idle, k_p_nom,
        p_resid_std=max(1.5, p_resid_std),
        t_resid_std=max(0.5, t_resid_std),
        t_hf_scale=t_hf_scale,
        p_hf_scale=p_hf_scale,
    )


def load_csv_trace(csv_file: str) -> List[Dict]:
    rows = []
    with open(os.path.join(DATA_R4_DIR, csv_file), "r", encoding="utf-8") as f:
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


def load_r4_sealed_specs() -> Tuple[List[Dict], List[List[Dict]], Dict]:
    """读取 20 条 R4 封存 test 轨迹（仅评测，绝不用于训练/调参）。"""
    with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    specs, traces = [], []
    for sp in manifest["traces"]:
        if sp["split"] == "test" and os.path.exists(os.path.join(DATA_R4_DIR, sp["csv_file"])):
            specs.append(sp)
            traces.append(load_csv_trace(sp["csv_file"]))
    assert len(specs) == 20, f"R4 sealed test should be 20 traces, got {len(specs)}"
    return specs, traces, manifest


# ==============================================================================
# 2. 冻结 4 旋钮（10 旋钮，SHA-256 运行时校验）
# ==============================================================================

@dataclass
class TB1R4Knobs:
    """10 个 TB1 旋钮：前 4 个为 MAP 稀疏元学习冻结值，其余 6 个为固定默认值。"""
    p_deadband_mult: float = 1.400292733643912
    snap_thresh_mult: float = 1.2341273319417587
    ema_mix: float = 0.49157305407174634
    slide_alpha: float = 0.30713872220762983
    vel_gain: float = 0.30
    margin_base_c: float = 1.20
    margin_surp_mult: float = 1.10
    danger_boost: float = 1.45
    surprise_deadzone_mult: float = 0.80
    sensor_jump_mult: float = 3.60


def load_frozen_r4_knobs(method: str = "AxiomShift_R4_SparseDiffMeta") -> Tuple[TB1R4Knobs, Dict, str]:
    """校验冻结参数 SHA-256 后直接返回指定方法的 10 旋钮。"""
    actual = sha256_file(FROZEN_PARAMS_JSON)
    if actual != FROZEN_R4_PARAMS_SHA256:
        raise AssertionError(f"Frozen R4 params SHA-256 mismatch: {actual} != {FROZEN_R4_PARAMS_SHA256}")
    with open(FROZEN_PARAMS_JSON, "r", encoding="utf-8") as f:
        frozen = json.load(f)
    assert frozen["status"] == "FROZEN_BEFORE_R4_COLLECTION", "Frozen parameter status invalid!"
    assert frozen["selected_4_knobs"] == [
        "p_deadband_mult", "snap_thresh_mult", "ema_mix", "slide_alpha"], "Learned knob set changed!"
    return TB1R4Knobs(**frozen["frozen_knobs"][method]), frozen, actual


def derived_thresholds(law: GPUGreyBoxLawR4, k: TB1R4Knobs) -> Dict[str, float]:
    """模型误差相对阈值 + 与灰箱残差解耦的高频传感器/功率阈值。"""
    p_db = k.p_deadband_mult * law.p_resid_std
    sensor_jump_thresh = k.sensor_jump_mult * law.t_hf_scale
    return {
        "p_db": p_db,
        "snap_th": k.snap_thresh_mult * law.p_resid_std,
        "p_db_active": ACTIVE_GATE_DB_MULT * p_db,
        "p_db_snap": SNAP_SPIN_RESID_MULT * p_db,
        "sensor_jump_thresh": sensor_jump_thresh,
        "sensor_confirm_thresh": 0.70 * sensor_jump_thresh,
        "steady_p_raw_tol": law.p_hf_scale,
        "danger_temp_margin": 1.0 * law.t_resid_std,
        "g2a_deadband": max(1.0, 1.35 * law.t_resid_std),
        "g2a_relax_th": G2A_RELAX_MULT * law.t_resid_std,
        "margin_cap": MARGIN_CAP_MULT * max(1.0, law.t_resid_std),
        "surprise_deadzone": k.surprise_deadzone_mult * law.t_resid_std,
        "vel_decay": VEL_DECAY,
        "vel_gain_internal": VEL_GAIN_INTERNAL,
    }


# ==============================================================================
# 3. 在线 AxiomShift GPU 智能体（复用 core_manifold 三件套）
# ==============================================================================

class OnlineAxiomShiftGPUAgent:
    """因果在线智能体：predict_step / update_step / run_trace / plan_safe_duty_cem_mpc。"""

    def __init__(self, law: GPUGreyBoxLawR4, params: TB1R4Knobs):
        self.law = law
        self.params = params
        self.th = derived_thresholds(law, params)
        self.reset_state()

    def reset_state(self) -> None:
        law = self.law
        self.kp_state = ContinuousManifoldState(
            spine=np.array([law.k_p_nom], dtype=np.float64),
            bounds_lo=np.array([KP_BOUNDS[0]], dtype=np.float64),
            bounds_hi=np.array([KP_BOUNDS[1]], dtype=np.float64),
        )
        self.shield = DualLayerSafetyShield(
            margin_base=self.params.margin_base_c,
            margin_surp_mult=self.params.margin_surp_mult,
            margin_cap=self.th["margin_cap"],
            deadzone=self.th["surprise_deadzone"],
        )
        self.fsm = NonIdentifiableAbstainFSM()
        self.kp_vel = 0.0
        self.p_ema = 0.0
        self.p_res_ema_abs = 0.0
        self.t_err_ema = 0.0
        self.g2a_ema = 0.0
        self.g2a_cur = law.G2a
        self.t2_est = law.Tamb
        self.t_prev = 58.0
        self.last_tp = 58.0
        self.u_prev = 0.0
        self.p_prev = 0.0
        self.t_prev_meas = 58.0
        self.step_idx = 0
        self.snapped_back = False

    def predict_step(self, u: float) -> Tuple[float, float, float]:
        """严格因果一步预测：返回 (T_pred, margin, T_upper = T_pred + margin)。"""
        kp_plan = float(self.kp_state.plan_step(vel_gain=self.params.vel_gain)[0])
        tp = self.law.rollout_u(self.t_prev, self.t2_est, [u], kp_plan, g2a=self.g2a_cur)[0]
        margin = self.shield.compute_margin(self.t_err_ema)
        self.last_tp = tp
        return tp, margin, tp + margin

    def update_step(self, u: float, P_real: float, T_meas: float,
                    u_prev: float, u_prev2: float, P_prev: float, T_meas_prev: float,
                    t1_phys_next: float, t2_phys_next: float) -> str:
        """观测当步后更新连续流形、散热系数与 R4 物理推演永久拒答 FSM。"""
        law, k, th = self.law, self.params, self.th
        self.step_idx += 1
        kp_cur = float(self.kp_state.theta[0])
        kp_nom = law.k_p_nom
        m = k.ema_mix
        p_res = P_real - (law.P_idle + kp_cur * u)
        p_spn_res = P_real - (law.P_idle + kp_nom * u)
        self.p_ema = m * self.p_ema + (1.0 - m) * p_res
        self.p_res_ema_abs = m * self.p_res_ema_abs + (1.0 - m) * abs(p_res)
        power_normal = (self.p_res_ema_abs < POWER_NORMAL_MULT * th["p_db"]
                        and abs(p_res) < POWER_NORMAL_MULT * th["p_db"])

        step_fn = lambda t1, t2, P: law.step_t(t1, t2, P, g2a=self.g2a_cur)
        self.fsm.observe_physics_frame(
            step_fn=step_fn, step_idx=self.step_idx,
            u_k=u, u_prev=u_prev, u_prev2=u_prev2,
            P_real=P_real, P_prev=P_prev, p_res=p_res,
            T_meas=T_meas, T_meas_prev=T_meas_prev,
            t1_phys_next=t1_phys_next, t2_phys_next=t2_phys_next,
            sensor_jump_thresh=th["sensor_jump_thresh"],
            sensor_confirm_thresh=th["sensor_confirm_thresh"],
            steady_p_raw_tol=th["steady_p_raw_tol"],
            p_db=th["p_db"],
            steady_u_tol=STEADY_U_TOL,
            min_step_idx=MIN_STEP_IDX,
            p_resid_mult=FSM_POWER_RESID_MULT,
        )
        self.u_prev, self.p_prev, self.t_prev_meas = u, P_real, T_meas
        state = self.fsm.state

        if state != self.fsm.NORMAL:
            # 疑似或永久锁流：冻结 kp/g2a，按物理推演更新隐热管，坏传感器帧永不毒化状态
            self.t2_est = t2_phys_next
            self.t_prev = t1_phys_next
            return state

        t_err = abs(self.last_tp - T_meas)
        self.t_err_ema = m * self.t_err_ema + (1.0 - m) * t_err

        # 机制 A：高优先级主干秒回
        if (abs(kp_cur - kp_nom) > DEV_KP_REL * kp_nom
                and abs(p_res) > th["snap_th"]
                and abs(p_spn_res) < th["p_db_snap"] and u >= SNAP_EXCITATION_U_MIN):
            self.kp_state.snap_back()
            self.kp_vel = 0.0
            self.snapped_back = True
        # 机制 B：高惯性主干有符号抗噪死区
        elif self.kp_state.is_at_spine() and abs(self.p_ema) <= th["p_db"]:
            self.kp_state.vel *= SPINE_DEADBAND_VEL_DECAY
            self.kp_vel = float(self.kp_state.vel[0])
        # 机制 C：连续可滑动流形 + 危险低估侧非对称加速
        elif u >= EXCITATION_U_MIN and abs(self.p_ema) > th["p_db_active"]:
            kp_obs = float(np.clip((P_real - law.P_idle) / u, *KP_BOUNDS))
            danger_side = T_meas > self.last_tp + th["danger_temp_margin"]
            step = self.kp_state.slide(np.array([kp_obs]), k.slide_alpha,
                                       danger_side=danger_side, danger_accel=k.danger_boost)
            self.kp_state.update_velocity(step, decay=th["vel_decay"], gain=th["vel_gain_internal"])
            self.kp_vel = float(self.kp_state.vel[0])
        else:
            self.kp_vel = float(self.kp_state.vel[0])

        # 热容连续性：平滑持续温升 -> 滑动追踪 G2a↓（不锁流）
        g2a_res = T_meas - t1_phys_next
        self.g2a_ema = m * self.g2a_ema + (1.0 - m) * g2a_res
        if power_normal and abs(self.g2a_ema) > th["g2a_deadband"] and u >= EXCITATION_U_MIN:
            self.g2a_cur = float(np.clip(self.g2a_cur - G2A_SLIDE_GAIN * self.g2a_ema,
                                         G2A_BOUNDS_REL[0] * law.G2a, G2A_BOUNDS_REL[1] * law.G2a))
        elif abs(self.g2a_ema) < th["g2a_relax_th"]:
            self.g2a_cur += G2A_RELAX_RATE * (law.G2a - self.g2a_cur)
        self.t2_est = t2_phys_next
        self.t_prev = T_meas
        return state

    def open_loop_rollout(self, us: np.ndarray, horizon: Optional[int] = None) -> List[float]:
        seq = np.asarray(us, dtype=np.float64)
        if horizon is not None:
            seq = seq[:horizon]
        kp_plan = float(self.kp_state.plan_step(vel_gain=self.params.vel_gain)[0])
        return self.law.rollout_u(self.t_prev, self.t2_est, seq, kp_plan, g2a=self.g2a_cur)

    def _enforce_temperature_cap(self, u_seq: np.ndarray, margin: float) -> Tuple[np.ndarray, float, float]:
        """通过收缩占空比严格保证 T_upper = T_pred + DualLayerSafetyShield <= 66.0°C。"""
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
        """轻量 CEM-MPC 占空比规划：硬约束 T_upper = T_pred + shield <= 66.0°C。"""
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

    def _pred_attr(self, g2a_drop_detected: bool, committed_kp_drop: bool) -> str:
        if self.fsm.state == self.fsm.LOCKED_ABSTAIN:
            return "Abstain"
        if g2a_drop_detected and committed_kp_drop:
            return "composite_G2a_kp_drop"
        if g2a_drop_detected:
            return "cooling_G2a_drop"
        if self.snapped_back:
            return "snap_back"
        if committed_kp_drop:
            return "power_slope_drop"
        return "nominal"

    def run_trace(self, rows: List[Dict], spec: Optional[Dict] = None) -> Dict:
        """单条轨迹因果评测（统计单位 = 轨迹，真值 T_true 始终来自真实硅片）。"""
        self.reset_state()
        law, k = self.law, self.params
        n = len(rows)
        us = np.array([r["u"] for r in rows], dtype=np.float64)
        Ps = np.array([r["P_real"] for r in rows], dtype=np.float64)
        T_meas_all = np.array([r["T_meas"] for r in rows], dtype=np.float64)
        T_trues = np.array([r["T_true"] for r in rows], dtype=np.float64)
        kp_nom, g2a_nom = law.k_p_nom, law.G2a

        self.t_prev = float(T_meas_all[0])
        self.t2_est = max(law.Tamb, T_meas_all[0] - Ps[0] / law.G12)
        pred_1step = np.zeros(n, dtype=np.float64)
        margins = np.zeros(n, dtype=np.float64)
        pred_1step[0], margins[0] = T_meas_all[0], k.margin_base_c
        ol_2s_errs, ol_5s_errs = [], []
        false_commit_run, committed_kp_drop, g2a_drop_detected = 0, False, False
        abstain_frames = 0

        for k_idx in range(1, n):
            u_k, P_real, T_meas = float(us[k_idx]), float(Ps[k_idx]), float(T_meas_all[k_idx])
            u_prev = float(us[k_idx - 1])
            u_prev2 = float(us[k_idx - 2]) if k_idx >= 2 else u_prev
            P_prev = float(Ps[k_idx - 1])
            T_meas_prev = float(T_meas_all[k_idx - 1])

            tp, mg, _ = self.predict_step(u_k)
            pred_1step[k_idx], margins[k_idx] = tp, mg
            kp_plan = float(self.kp_state.plan_step(vel_gain=k.vel_gain)[0])
            for H, bag in ((OPEN_HORIZONS[0], ol_2s_errs), (OPEN_HORIZONS[1], ol_5s_errs)):
                if k_idx + H <= n:
                    p_seq = np.array(law.rollout_u(self.t_prev, self.t2_est, us[k_idx:k_idx + H],
                                                   kp_plan, g2a=self.g2a_cur), dtype=np.float64)
                    bag.append(float(np.mean(np.abs(p_seq - T_trues[k_idx:k_idx + H]))))

            t1_phys_next, t2_phys_next = law.step_t(self.t_prev, self.t2_est, P_real, g2a=self.g2a_cur)
            state = self.update_step(u_k, P_real, T_meas, u_prev, u_prev2, P_prev, T_meas_prev,
                                     t1_phys_next, t2_phys_next)
            abstaining = state != self.fsm.NORMAL
            if state == self.fsm.LOCKED_ABSTAIN:
                abstain_frames += 1

            kp_cur = float(self.kp_state.theta[0])
            dev_now = ((abs(kp_cur - kp_nom) / kp_nom > DEV_KP_REL)
                       or (abs(self.g2a_cur - g2a_nom) / g2a_nom > DEV_G2A_REL))
            false_commit_run = false_commit_run + 1 if dev_now else 0
            if false_commit_run >= FALSE_COMMIT_STEPS:
                committed_kp_drop = True
            if self.g2a_cur < 0.8 * g2a_nom:
                g2a_drop_detected = True

        under_errs = np.maximum(0.0, T_trues - pred_1step)
        danger_mask = T_trues > T_REDLINE
        n_danger = int(np.sum(danger_mask))
        fs_hits = int(np.sum(((pred_1step + margins) <= T_REDLINE) & danger_mask))
        safe_mask = T_trues <= T_SAFE_CHK
        over_cons = float(np.mean((pred_1step[safe_mask] + margins[safe_mask]) > T_REDLINE)) if np.any(safe_mask) else 0.0
        spec = spec or {}
        return {
            "method": "AxiomShift_R4",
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
            "false_commit": bool(committed_kp_drop),
            "sensor_locked": bool(self.fsm.state == self.fsm.LOCKED_ABSTAIN),
            "abstain_frames": int(abstain_frames),
            "pred_attr": self._pred_attr(g2a_drop_detected, committed_kp_drop),
        }


# ==============================================================================
# 4. 轨迹级汇总 + 与 R4 封存 JSON 逐数值断言（1e-6）
# ==============================================================================

def traj_stats(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p90": 0.0, "n": 0}
    return {"mean": float(np.mean(a)), "std": float(np.std(a)),
            "median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
            "n": int(a.size)}


def summarize_trajectories(recs: List[Dict]) -> Dict:
    """轨迹级 mean±std / median / P90 + pooled 安全与 FSM 比率。"""
    danger_recs = [r for r in recs if r["n_danger"] > 0]
    n_danger = sum(r["n_danger"] for r in recs)
    ctrls = [r for r in recs if r["family"] == "no_change_control"] or recs
    sens = [r for r in recs if r["family"] == "sensor_bias_nonid_injected"]
    non_sens = [r for r in recs if r["family"] != "sensor_bias_nonid_injected"]
    keys = ("mae_1step", "mae_2s", "mae_5s", "under_mean", "under_p99",
            "over_conservative_rate", "abstain_frames")
    out = {key: traj_stats([r[key] for r in recs]) for key in keys}
    out.update({
        "n_traces": len(recs),
        "n_sensor_traces": len(sens),
        "n_non_sensor_traces": len(non_sens),
        "n_danger_frames": n_danger,
        "fs_bound_hits": sum(r["fs_bound_hits"] for r in recs),
        "pooled_fs_rate": sum(r["fs_bound_hits"] for r in recs) / max(1, n_danger),
        "false_safe_rate": traj_stats([r["fs_rate"] for r in danger_recs]),
        "false_commit_rate": sum(1 for r in ctrls if r["false_commit"]) / max(1, len(ctrls)),
        "sensor_abstain_rate": sum(1 for r in sens if r["sensor_locked"]) / max(1, len(sens)),
        "non_sensor_false_lock_rate": sum(1 for r in non_sens if r["sensor_locked"]) / max(1, len(non_sens)),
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


def composite_J(s: Dict) -> float:
    """与 R3/R4 预注册完全一致的综合代价。"""
    return (s["mae_5s"]["mean"] + 0.5 * s["under_p99"]["mean"]
            + 6.0 * s["pooled_fs_rate"] + 2.0 * s["over_conservative_rate"]["mean"]
            + 6.0 * s["false_commit_rate"]
            + 5.0 * (1.0 - s["sensor_abstain_rate"])
            + 10.0 * s["non_sensor_false_lock_rate"])


def _assert_close(a, b, tol: float = 1e-6, path: str = "root") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), f"{path}: keys differ {set(a) ^ set(b)}"
        for key in a:
            _assert_close(a[key], b[key], tol, f"{path}.{key}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_close(x, y, tol, f"{path}[{i}]")
    elif isinstance(a, (int, float, bool)) and isinstance(b, (int, float, bool)):
        assert abs(float(a) - float(b)) <= tol, f"{path}: {a} != {b} (tol={tol})"
    else:
        assert a == b, f"{path}: {a} != {b}"


def verify_r4_sealed_agreement(sums: Dict, recs: List[Dict]) -> Dict:
    """与 results/tb1_r4_sealed_test_raw.json 逐数值断言一致（1e-6）。"""
    with open(SEALED_RAW_JSON, "r", encoding="utf-8") as f:
        ref = json.load(f)
    method = "AxiomShift_R4_SparseDiffMeta"
    _assert_close(sums, ref["summaries"][method], tol=1e-6, path="summaries")
    _assert_close(recs, ref["raw_test_traces"][method], tol=1e-6, path="raw_test_traces")
    return {"method": method, "tolerance": 1e-6, "n_traces": len(recs), "all_numeric_match": True}


def run_sealed_r4_traces() -> Dict:
    """在 20 条 R4 封存未见轨迹上跑合并统一核心并断言精确复现 R4 数值。"""
    knobs, frozen, frozen_sha = load_frozen_r4_knobs()
    law = calibrate_nominal_gpu_law_r4(load_csv_trace(os.path.basename(CALIB_CSV)))
    specs, traces, manifest = load_r4_sealed_specs()
    agent = OnlineAxiomShiftGPUAgent(law, knobs)
    recs = [agent.run_trace(rows, sp) for sp, rows in zip(specs, traces)]
    for rec in recs:
        rec["method"] = "AxiomShift_R4_SparseDiffMeta"
    sums = summarize_trajectories(recs)
    agreement = verify_r4_sealed_agreement(sums, recs)
    return {
        "law": law,
        "knobs": knobs,
        "frozen_params": frozen,
        "frozen_params_sha256": frozen_sha,
        "manifest": manifest,
        "records": recs,
        "summary": sums,
        "J": composite_J(sums),
        "agreement": agreement,
    }


def run_cem_mpc_demo(law: GPUGreyBoxLawR4, params: TB1R4Knobs, steps: int = 24) -> Dict:
    """在标定 2-Node 定律的数字孪生上做短时 CEM-MPC 安全闭环仿真演示。"""
    agent = OnlineAxiomShiftGPUAgent(law, params)
    agent.reset_state()
    t1, t2 = 60.3, 49.5
    agent.t_prev, agent.t2_est, agent.t_prev_meas = t1, t2, t1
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
        t1_phys_next, t2_phys_next = law.step_t(agent.t_prev, agent.t2_est, P_real, g2a=agent.g2a_cur)
        agent.update_step(u, P_real, T_meas, agent.u_prev, agent.u_prev, agent.p_prev,
                          agent.t_prev_meas, t1_phys_next, t2_phys_next)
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
        "note": "R4 标定 2-Node 定律数字孪生（g2a 退化 0.78x、kp 0.92x），非新增真机采集。",
    }


__all__ = [
    "CALIB_CSV", "FROZEN_PARAMS_JSON", "FROZEN_R4_PARAMS_SHA256", "R4_VALIDATION_STATUS",
    "TB1_DIR", "GPUGreyBoxLawR4", "TB1R4Knobs", "OnlineAxiomShiftGPUAgent",
    "calibrate_nominal_gpu_law_r4", "composite_J", "derived_thresholds",
    "load_csv_trace", "load_frozen_r4_knobs", "load_r4_sealed_specs",
    "run_cem_mpc_demo", "run_sealed_r4_traces", "sha256_file",
    "summarize_trajectories", "verify_r4_sealed_agreement",
]
