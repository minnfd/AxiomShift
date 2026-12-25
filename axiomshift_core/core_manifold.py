# -*- coding: utf-8 -*-
"""
AxiomShift 统一双台架认知核心（平台无关，TB1 与 TB2 共用）。

包含三件套：
  1. ContinuousManifoldState：连续可滑动流形 + 机制 A 主干秒回 / 机制 B 高惯性有符号死区 /
     机制 C 危险侧非对称加速；
  2. DualLayerSafetyShield：双层安全裕量融合（保留梯度学出的 margin_base，
     保护 margin_surp_mult = max(diff, coord)）；
  3. NonIdentifiableAbstainFSM：原理不可辨识永久拒答状态机（含快速传感器 2 帧锚点确认，
     一旦 LOCKED_ABSTAIN 绝不按残差自动解锁，只能显式离线重标定确认）。

以及 ARCHITECTURE_MANIFEST 与完整 HUMAN_DECLARED_CONSTANTS 显式披露。
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

# 后 R2 探索性修补的统一验证状态标签（绝不冒充预注册已验证）
EXPLORATORY_STATUS = "EXPLORATORY_POST_R2_REQUIRES_UNSEEN_SET"

# 快速传感器 2 帧稳态跳变确认：人声明常数（见 HUMAN_DECLARED_CONSTANTS["core_fsm"]）
FSM_JUMP_THRESH_C = 3.5
FSM_CONFIRM_THRESH_C = 2.5
FSM_STEADY_U_TOL = 0.15
FSM_STEADY_P_TOL_W = 15.0
FSM_MIN_STEP_IDX = 3


# ==============================================================================
# 1. 连续可滑动流形（三大机制的平台无关骨架）
# ==============================================================================

@dataclass
class ContinuousManifoldState:
    """连续流形状态：spine 为出厂高优先级主干，theta 为连续滑动中的当前规律。"""
    spine: np.ndarray
    theta: Optional[np.ndarray] = None
    vel: Optional[np.ndarray] = None
    signed_ema: Optional[np.ndarray] = None
    surprise_ema: float = 0.0
    bounds_lo: Optional[np.ndarray] = None
    bounds_hi: Optional[np.ndarray] = None

    def __post_init__(self):
        self.spine = np.asarray(self.spine, dtype=np.float64)
        n = self.spine.size
        if self.theta is None:
            self.theta = self.spine.copy()
        else:
            self.theta = np.asarray(self.theta, dtype=np.float64).copy()
        if self.vel is None:
            self.vel = np.zeros(n, dtype=np.float64)
        else:
            self.vel = np.asarray(self.vel, dtype=np.float64).copy()
        if self.signed_ema is None:
            self.signed_ema = np.zeros(n, dtype=np.float64)
        else:
            self.signed_ema = np.asarray(self.signed_ema, dtype=np.float64).copy()
        if self.bounds_lo is None:
            self.bounds_lo = np.full(n, -np.inf, dtype=np.float64)
        else:
            self.bounds_lo = np.asarray(self.bounds_lo, dtype=np.float64)
        if self.bounds_hi is None:
            self.bounds_hi = np.full(n, np.inf, dtype=np.float64)
        else:
            self.bounds_hi = np.asarray(self.bounds_hi, dtype=np.float64)

    def reset(self) -> None:
        self.theta[:] = self.spine
        self.vel[:] = 0.0
        self.signed_ema[:] = 0.0
        self.surprise_ema = 0.0

    def is_at_spine(self, tol: float = 1e-3) -> bool:
        return float(np.linalg.norm(self.theta - self.spine)) < tol

    def snap_back(self) -> None:
        """机制 A：高优先级出厂主干秒回（如 PM 清洗后机台突跳复原）。"""
        self.theta[:] = self.spine
        self.vel[:] = 0.0
        self.signed_ema[:] = 0.0
        self.surprise_ema = 0.0

    def signed_deadband_update(self, signed_resid: np.ndarray, deadband: float,
                               vel_decay: float = 0.4) -> bool:
        """
        机制 B：高惯性主干有符号抗噪死区。
        仅当停在主干附近且有符号残差 EMA 未越死区时抑制速度、拒绝滑动，返回 True 表示本次被死区拦截。
        """
        r = np.asarray(signed_resid, dtype=np.float64)
        if self.signed_ema.shape != r.shape:
            # 残差空间维度可与流形维度不同（如 TB2 三区残差 vs 四维流形）
            self.signed_ema = np.zeros_like(r)
        self.signed_ema = 0.50 * self.signed_ema + 0.50 * r
        if self.is_at_spine() and float(np.max(np.abs(self.signed_ema))) <= deadband:
            self.vel *= vel_decay
            return True
        return False

    def plan_step(self, vel_gain: float = 0.0) -> np.ndarray:
        """用漂移速度做半步前瞻，并施加物理边界约束。"""
        return np.clip(self.theta + vel_gain * self.vel, self.bounds_lo, self.bounds_hi)

    def slide(self, target: np.ndarray, alpha: float, danger_side: bool = False,
              danger_accel: float = 2.2) -> np.ndarray:
        """机制 C：连续可滑动流形；危险低估侧（真实比预测更热）施加非对称优先推力。"""
        a_eff = min(1.0, alpha * (danger_accel if danger_side else 1.0))
        prev = self.theta.copy()
        self.theta = np.clip((1.0 - a_eff) * self.theta + a_eff * np.asarray(target, dtype=np.float64),
                             self.bounds_lo, self.bounds_hi)
        return self.theta - prev

    def update_velocity(self, step_delta: np.ndarray, decay: float = 0.55, gain: float = 0.45) -> None:
        """连续缓漂速度更新（突跳时由调用方直接清零速度）。"""
        self.vel = decay * self.vel + gain * np.asarray(step_delta, dtype=np.float64)

    def fit_slide_target(self, residual_fn: Callable[[np.ndarray], np.ndarray],
                         reg_weight: float = 0.10, reg_scale: float = 16.0,
                         max_nfev: int = 16) -> np.ndarray:
        """带固定数值阻尼的单步正则化高斯-牛顿，求本片数据的流形目标位置。"""
        def r_all(th):
            e_data = residual_fn(th)
            e_reg = reg_weight * (th - self.theta) * reg_scale
            return np.concatenate([e_data, e_reg])

        sol = least_squares(r_all, x0=np.clip(self.theta, self.bounds_lo, self.bounds_hi),
                            bounds=(self.bounds_lo, self.bounds_hi), max_nfev=max_nfev)
        return sol.x.copy()


# ==============================================================================
# 2. 双层安全裕量护盾（CoordOpt + DiffMeta 融合）
# ==============================================================================

@dataclass
class DualLayerSafetyShield:
    """margin = margin_base + min(margin_cap, margin_surp_mult * max(0, surprise_ema - deadzone))。"""
    margin_base: float = 1.20
    margin_surp_mult: float = 1.10
    margin_cap: float = 4.00
    deadzone: float = 0.80
    validation_status: str = EXPLORATORY_STATUS

    def compute_margin(self, surprise_ema: float) -> float:
        surprise = max(0.0, float(surprise_ema) - self.deadzone)
        return float(self.margin_base + min(self.margin_cap, self.margin_surp_mult * surprise))


@dataclass
class FusedDualLayerMargins:
    """双层融合结果：显式携带梯度学出的 margin_base 与受保护的惊奇放大系数。"""
    params: Dict[str, Any]
    margin_base: float
    margin_surp_mult: float
    coord_margin_surp_mult: float
    diff_margin_surp_mult: float
    validation_status: str = EXPLORATORY_STATUS
    margin_base_source: str = "gradient_differentiable_axiomshift"
    margin_surp_mult_rule: str = "max(diff, coord)"

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.params)


def _to_dict(p: Any) -> Dict[str, Any]:
    if isinstance(p, dict):
        return dict(p)
    from dataclasses import asdict, is_dataclass
    if is_dataclass(p):
        return asdict(p)
    return {k: getattr(p, k) for k in dir(p) if not k.startswith("_") and isinstance(getattr(p, k), (int, float))}


def fuse_dual_layer_margins(coord_p: Any, diff_p: Any) -> FusedDualLayerMargins:
    """
    融合 Stage 1 坐标优化（coord_p）与 Stage 2 可微元学习（diff_p）：
      - 保留梯度学出的 margin_base（来自 DiffMeta）；
      - 保护 margin_surp_mult = max(diff_p, coord_p)，防止梯度塌縮导致惊奇裕量失效；
      - 其余流常数沿用坐标优化结果；
      - 强制标记 validation_status = EXPLORATORY_POST_R2_REQUIRES_UNSEEN_SET。
    """
    c = _to_dict(coord_p)
    d = _to_dict(diff_p)
    c_base = float(c.get("margin_base_c", c.get("margin_base", 1.20)))
    d_base = float(d.get("margin_base_c", d.get("margin_base", c_base)))
    c_mult = float(c.get("margin_surp_mult", 1.10))
    d_mult = float(d.get("margin_surp_mult", c_mult))
    fused = dict(c)
    base_key = "margin_base_c" if "margin_base_c" in c else "margin_base"
    fused[base_key] = d_base
    fused["margin_surp_mult"] = max(d_mult, c_mult)
    fused["validation_status"] = EXPLORATORY_STATUS
    fused["margin_base_source"] = "gradient_differentiable_axiomshift"
    fused["margin_surp_mult_rule"] = "max(diff, coord)"
    return FusedDualLayerMargins(
        params=fused,
        margin_base=d_base,
        margin_surp_mult=max(d_mult, c_mult),
        coord_margin_surp_mult=c_mult,
        diff_margin_surp_mult=d_mult,
    )


# ==============================================================================
# 3. 原理不可辨识永久拒答状态机
# ==============================================================================

class NonIdentifiableAbstainFSM:
    """
    状态：NORMAL / SUSPECT_1FRAME / LOCKED_ABSTAIN / RECALIBRATED。
    严格铁律：一旦进入 LOCKED_ABSTAIN，绝不因任何残差自动解锁；
    唯一出口是显式 acknowledge_offline_recalibration()（离线 TC 标定完成后由调用方触发）。
    """
    NORMAL = "NORMAL"
    SUSPECT_1FRAME = "SUSPECT_1FRAME"
    LOCKED_ABSTAIN = "LOCKED_ABSTAIN"
    RECALIBRATED = "RECALIBRATED"

    def __init__(self, jump_thresh_c: float = FSM_JUMP_THRESH_C,
                 confirm_thresh_c: float = FSM_CONFIRM_THRESH_C,
                 steady_u_tol: float = FSM_STEADY_U_TOL,
                 steady_p_tol_w: float = FSM_STEADY_P_TOL_W,
                 min_step_idx: int = FSM_MIN_STEP_IDX):
        self.jump_thresh_c = float(jump_thresh_c)
        self.confirm_thresh_c = float(confirm_thresh_c)
        self.steady_u_tol = float(steady_u_tol)
        self.steady_p_tol_w = float(steady_p_tol_w)
        self.min_step_idx = int(min_step_idx)
        self.state = self.NORMAL
        self.pre_jump_anchor: Optional[float] = None
        self.pre_jump_u: Optional[float] = None
        self.anchor_t1: Optional[float] = None
        self.anchor_t2: Optional[float] = None
        self.jump_sign: int = 0
        self.lock_reason: str = ""
        self.n_locks: int = 0
        self.n_recalibrations: int = 0

    def _clear_anchors(self) -> None:
        self.pre_jump_anchor = None
        self.pre_jump_u = None
        self.anchor_t1 = None
        self.anchor_t2 = None
        self.jump_sign = 0

    @property
    def is_locked(self) -> bool:
        return self.state == self.LOCKED_ABSTAIN

    @property
    def is_abstaining(self) -> bool:
        return self.is_locked

    def observe_frame(self, T_meas: float, T_meas_prev: float,
                      power_normal: bool = True,
                      u_curr: float = 0.0, u_prev: float = 0.0,
                      P_curr: float = 0.0, P_prev: float = 0.0,
                      step_idx: int = FSM_MIN_STEP_IDX,
                      jump_thresh_c: Optional[float] = None,
                      confirm_thresh_c: Optional[float] = None) -> str:
        """
        快速传感器 2 帧稳态跳变前锚点确认（排除真实 GPU 占空比/功率 duty 步进）：
          帧 k  ：step_idx >= min_step_idx 且 power_normal 且 |u[k]-u[k-1]| < steady_u_tol
                  且 |P[k]-P[k-1]| < steady_p_tol_w 且 |dT_meas| > jump_thresh_c
                  -> SUSPECT_1FRAME，保存 anchor = T_meas[k-1]、pre_jump_u = u[k-1]、jump_sign；
          帧 k+1：仅当 power_normal 且 |u[k+1]-pre_jump_u| < steady_u_tol
                  且 (T_meas[k+1] - anchor) * jump_sign > confirm_thresh_c
                  -> LOCKED_ABSTAIN（永久），否则回到 NORMAL。
        LOCKED_ABSTAIN 下本函数直接返回，绝不按残差自动解锁。
        """
        if self.state == self.LOCKED_ABSTAIN:
            return self.state

        jt = self.jump_thresh_c if jump_thresh_c is None else float(jump_thresh_c)
        ct = self.confirm_thresh_c if confirm_thresh_c is None else float(confirm_thresh_c)

        if self.state == self.SUSPECT_1FRAME:
            anchor = self.pre_jump_anchor if self.pre_jump_anchor is not None else float(T_meas_prev)
            pre_u = self.pre_jump_u if self.pre_jump_u is not None else float(u_prev)
            sign = self.jump_sign if self.jump_sign != 0 else (1 if float(T_meas) > anchor else -1)
            if (power_normal
                    and abs(float(u_curr) - pre_u) < self.steady_u_tol
                    and (float(T_meas) - anchor) * sign > ct):
                self.state = self.LOCKED_ABSTAIN
                self.lock_reason = (f"2帧稳态跳变锚点确认（|dT|>{jt}°C, "
                                    f"(T[k+1]-anchor)*sign>{ct}°C, 稳态u/P, power_normal）")
                self.n_locks += 1
                self._clear_anchors()
            else:
                self.state = self.NORMAL
                self._clear_anchors()
            return self.state

        # NORMAL 或 RECALIBRATED：允许重新进入 2 帧确认流程
        if (step_idx >= self.min_step_idx
                and power_normal
                and abs(float(u_curr) - float(u_prev)) < self.steady_u_tol
                and abs(float(P_curr) - float(P_prev)) < self.steady_p_tol_w
                and abs(float(T_meas) - float(T_meas_prev)) > jt):
            self.state = self.SUSPECT_1FRAME
            self.pre_jump_anchor = float(T_meas_prev)
            self.pre_jump_u = float(u_prev)
            self.jump_sign = 1 if float(T_meas) > float(T_meas_prev) else -1
        return self.state

    def observe_physics_frame(self, step_fn: Callable[[float, float, float], Tuple[float, float]],
                              step_idx: int,
                              u_k: float, u_prev: float, u_prev2: float,
                              P_real: float, P_prev: float, p_res: float,
                              T_meas: float, T_meas_prev: float,
                              t1_phys_next: float, t2_phys_next: float,
                              sensor_jump_thresh: float, sensor_confirm_thresh: float,
                              steady_p_raw_tol: float, p_db: float,
                              steady_u_tol: float = 0.15,
                              min_step_idx: int = 3,
                              p_resid_mult: float = 1.35) -> str:
        """
        R4 合并核心：能量守恒物理推演 2 帧永久拒答 FSM（TB1 专用，零 p_spn_res 旁路）。

        step_fn(t1, t2, P) -> (t1_next, t2_next) 为 2-Node 能量守恒半隐式积分。
        LOCKED_ABSTAIN 永不按残差自动解锁；唯一出口是显式离线重标定确认。
        """
        if self.state == self.LOCKED_ABSTAIN:
            return self.state

        if self.state == self.SUSPECT_1FRAME:
            anchor_t1_next, _ = step_fn(self.anchor_t1, self.anchor_t2, P_real)
            no_power_surge = (P_real - P_prev) * self.jump_sign < steady_p_raw_tol
            persisted = (T_meas - anchor_t1_next) * self.jump_sign > sensor_confirm_thresh
            self.state = self.LOCKED_ABSTAIN if (no_power_surge and persisted) else self.NORMAL
            if self.state == self.LOCKED_ABSTAIN:
                self.lock_reason = "R4 物理锚点外推 2 帧确认（稳态 u/P + 无同向功率浪涌 + 物理修正偏置持续）"
                self.n_locks += 1
            self._clear_anchors()
            return self.state

        dP = P_real - P_prev
        dT = T_meas - T_meas_prev
        if (step_idx >= min_step_idx
                and abs(u_k - u_prev) < steady_u_tol
                and abs(u_prev - u_prev2) < steady_u_tol
                and dP * (1 if dT > 0 else -1) < steady_p_raw_tol
                and abs(p_res) < p_resid_mult * p_db
                and abs(dT) > sensor_jump_thresh
                and abs(T_meas - t1_phys_next) > sensor_confirm_thresh):
            self.state = self.SUSPECT_1FRAME
            self.anchor_t1, self.anchor_t2 = t1_phys_next, t2_phys_next
            self.jump_sign = 1 if dT > 0 else -1
        return self.state

    def lock_optical_abstain(self, reason: str = "Wien 2.7um 单波段 eps_ratio*tau_win 原理不可分") -> str:
        """RTP 维恩光学锁：直接锁死连续流进入永久拒答（不做任何归因猜测）。"""
        if self.state != self.LOCKED_ABSTAIN:
            self.state = self.LOCKED_ABSTAIN
            self.lock_reason = reason
            self.n_locks += 1
            self._clear_anchors()
        return self.state

    def acknowledge_offline_recalibration(self) -> str:
        """LOCKED_ABSTAIN 的唯一合法出口：显式确认已完成离线 TC 标定。"""
        if self.state == self.LOCKED_ABSTAIN:
            self.state = self.RECALIBRATED
            self.n_recalibrations += 1
            self._clear_anchors()
        return self.state

    def audit_strict_rule(self) -> Dict[str, Any]:
        """自检：光学锁与 R4 物理帧锁都不能按残差自动解锁；只有显式 TC 确认能解锁。"""
        step_fn = lambda t1, t2, P: (t1, t2)
        optical = NonIdentifiableAbstainFSM()
        optical.lock_optical_abstain("audit")
        physical = NonIdentifiableAbstainFSM()
        phys_args = dict(step_fn=step_fn, u_k=0.30, u_prev=0.30, u_prev2=0.30,
                         P_real=60.0, P_prev=60.0, p_res=0.0, t1_phys_next=100.0,
                         t2_phys_next=48.0, sensor_jump_thresh=2.0,
                         sensor_confirm_thresh=1.5, steady_p_raw_tol=6.5, p_db=6.0)
        physical.observe_physics_frame(step_idx=3, T_meas=106.0, T_meas_prev=100.0, **phys_args)
        physical.observe_physics_frame(step_idx=4, T_meas=107.0, T_meas_prev=106.0, **phys_args)
        if physical.state != physical.LOCKED_ABSTAIN:
            return {"residual_cannot_unlock": False, "optical_lock_holds": False,
                    "physics_frame_lock_holds": False, "only_explicit_tc_ack_unlocks": False}
        for residual in (0.0, 0.5, 5.0, 100.0):
            optical.observe_frame(100.0 + residual, 100.0, power_normal=True)
            physical.observe_physics_frame(step_idx=5, T_meas=100.0 + residual,
                                           T_meas_prev=100.0, **phys_args)
            if optical.state != optical.LOCKED_ABSTAIN or physical.state != physical.LOCKED_ABSTAIN:
                return {"residual_cannot_unlock": False, "optical_lock_holds": False,
                        "physics_frame_lock_holds": False, "only_explicit_tc_ack_unlocks": False}
        unlocked = (optical.acknowledge_offline_recalibration() == optical.RECALIBRATED
                    and physical.acknowledge_offline_recalibration() == physical.RECALIBRATED)
        return {
            "residual_cannot_unlock": unlocked,
            "optical_lock_holds": True,
            "physics_frame_lock_holds": True,
            "only_explicit_tc_ack_unlocks": unlocked,
        }


# ==============================================================================
# 4. 架构清单与完整人声明常数披露（绝不宣称零硬编码常数）
# ==============================================================================

ARCHITECTURE_MANIFEST: Dict[str, Any] = {
    "package": "AxiomShift Unified Dual-Testbed Core（统一双台架架构包）",
    "shared_core_modules": [
        "ContinuousManifoldState（机制 A 主干秒回 / 机制 B 高惯性有符号噪声死区 / 机制 C 危险侧非对称加速连续流形）",
        "DualLayerSafetyShield（margin = margin_base + min(margin_cap, margin_surp_mult * max(0, surprise_ema - deadzone))）",
        "fuse_dual_layer_margins（保留梯度学出 margin_base，保护 margin_surp_mult = max(diff, coord)）",
        "NonIdentifiableAbstainFSM（NORMAL/SUSPECT_1FRAME/LOCKED_ABSTAIN/RECALIBRATED；TB1 已合并 R4 能量守恒物理推演 2 帧永久拒答 observe_physics_frame，绝不自动解锁）",
        "解耦高频稳态噪声尺度 t_hf_scale / p_hf_scale（模型拟合残差 ≠ 高频测温噪声；仅从标称标定稳态窗口提取）",
        "97 摊平常数 A/B/C/D 全量审计（23 A / 36 B / 29 C / 9 D -> 4 个 MAP 稀疏学习旋钮）",
        "ARCHITECTURE_MANIFEST + HUMAN_DECLARED_CONSTANTS（显式披露，不宣称零硬编码常数）",
    ],
    "active_adapters": {
        "TB1": "RTX 5070 2-Node 灰箱 + R4 解耦高频噪声尺度 + 零标签 4 旋钮 MAP 稀疏元学习 + 能量守恒物理推演 2 帧永久拒答 FSM + CEM-MPC 安全占空比规划（已合并 R4 统一核心，20 条 seeds 9000+ 封存轨迹 6/6 PASS）",
        "TB2": "300mm 三区 RTP 标称锚定差分物理 + 连续可滑动灯管/腔室/发射率流形 + Wien 2.7um 光学锁 + 计费低温探针/离线 TC 决策引擎 + 三区配方优化器",
    },
    "intentionally_retired_modules": {
        "Mentor / re-teaching（经验导师再教学）": "主动退役：废弃误导性离散导师发言权与拉黑机制，改由连续可滑动流形直接吸收真实物理残差。",
        "discrete left-right bank weights（离散左右双岸法典权重）": "主动退役：废弃离散法典 + 静态权重复用，改由连续可滑动流形 + 永久不可辨识拒答 FSM 统一承载。",
        "comparison baselines（全部对照基线）": "统一包内彻底移除 Persistence / Fixed / PID / EKF / Softmax / BlackBox / NoAbstain，仅保留 AxiomShift 本体。",
    },
    "verification_boundary": {
        "TB2_RTP": "预注册 v10.4（冻结仿真器 SHA-256 + 开发集 seeds 400..404 坐标优化 + 全新封存集 seeds 900..907）。",
        "TB1_RTX5070": (
            "已合并 R4 统一核心：R4 预注册 v4.0 在 20 条全新未见真硅片轨迹（seeds 9000+）上 6/6 PASS，"
            "SparseDiffMeta 5s MAE=1.820±0.602°C、P99=2.938±1.496°C、Over-Cons=5.28%、FS=14/517 (2.71%)、"
            "FalseCmt=0.0%、SensAbst=75.0% [3/4]、NonSensLock=6.25% [1/16]。"
            "诚实保留：综合代价 J=5.027 (Discrete_Softmax_Codex) < 5.433 (SparseDiffMeta)，"
            "误报安全 7/517 (1.35%) < 14/517 (2.71%)，尚未证明连续经验流全面胜过 Softmax；"
            "R4_Default 的 5s MAE=1.777°C 与误报安全 9/517 更优；"
            "SensAbst 3/4 与 NonSensLock 1/16 均为小样本压线过；"
            "airflow_blocked_G2a 与 silent_mode_composite 两个手动散热退化家族仍待外部时间戳预注册后采集。"
            "本统一核心只验证真实传感器噪声/隐藏风扇滞后/散热退化机制，不等价于晶圆厂产线。"
        ),
    },
    "constants_audit_R4": {
        "flattened_total": 97,
        "A_Safety_Business": 23,
        "B_Physical_Calib_Bounds": 36,
        "C_Relative_Or_Mergeable": 29,
        "D_Algorithmic_Knobs": 9,
        "learned_sparse_knobs": 4,
        "source": "v10_5_rtx5070_bridge_testbed/r3_constants_audit.py + results/r3_constants_classification.json",
    },
    "HUMAN_DECLARED_CONSTANTS": {
        "core_fsm": {
            "jump_thresh_c": FSM_JUMP_THRESH_C,
            "confirm_thresh_c": FSM_CONFIRM_THRESH_C,
            "steady_u_tol": FSM_STEADY_U_TOL,
            "steady_p_tol_w": FSM_STEADY_P_TOL_W,
            "min_step_idx": FSM_MIN_STEP_IDX,
            "note": "快速传感器 2 帧稳态跳变前锚点确认（power_normal + 稳态 u/P + min_step_idx）；LOCKED_ABSTAIN 绝不按残差自动解锁。",
        },
        "core_manifold": {
            "TB2_danger_accel": 2.2,
            "TB1_danger_boost": 1.45,
            "TB2_signed_ema_mix": 0.50,
            "TB1_ema_mix": 0.55,
            "TB2_vel_decay": 0.55,
            "TB2_vel_gain": 0.45,
            "TB1_vel_decay": 0.50,
            "TB1_vel_gain": 0.50,
            "TB2_spine_deadband_vel_decay": 0.4,
            "TB1_spine_deadband_vel_decay": 0.4,
            "note": "机制 A/B/C 的显式人声明结构常数，非数据学习。",
        },
        "TB1_GPU": {
            "dt_s": 0.50,
            "T_redline_c": 66.0,
            "T_safe_check_c": 63.0,
            "T_hard_fuse_c": 76.0,
            "open_loop_horizons_steps": [4, 10],
            "false_commit_streak_steps": 4,
            "dev_kp_rel": 0.15,
            "dev_g2a_rel": 0.25,
            "sensor_jump_c": 3.5,
            "sensor_confirm_c": 2.5,
            "steady_u_tol": 0.15,
            "steady_p_tol_w": 15.0,
            "min_step_idx": 3,
            "g2a_slide_gain": 0.04,
            "g2a_slide_resid_c": 0.15,
            "g2a_deadband_mult": 1.35,
            "g2a_bounds_rel": [0.35, 1.20],
            "kp_bounds_w_per_u": [10.0, 140.0],
            "excitation_u_min": 0.16,
            "snap_excitation_u_min": 0.18,
            "power_normal_ema_mult": 1.2,
            "snap_kp_dev_rel": 0.15,
            "snap_spn_resid_mult": 0.85,
            "danger_temp_margin_c": 1.0,
            "surprise_deadzone_mult": 0.8,
            "margin_cap_c": 4.0,
            "calib_P_idle_bounds_w": [8.0, 26.0],
            "calib_k_p_bounds_w_per_u": [30.0, 140.0],
            "calib_thermal_bounds": {"C1": [0.8, 25.0], "C2": [12.0, 180.0],
                                     "G12": [0.8, 12.0], "G2a": [0.6, 8.0], "Tamb": [30.0, 49.0]},
            "diffmeta_epochs": 40,
            "diffmeta_lr": 0.06,
            "diffmeta_grad_clip": 2.0,
            "diffmeta_spine_reg_weight": 12.0,
            "diffmeta_jump_gate_width_c": 0.25,
            "cem_mpc": {"horizon_steps": 10, "population": 48, "elites": 8,
                        "iterations": 6, "target_c": 62.0, "T_upper_limit_c": 66.0,
                        "violation_weight": 60.0, "smooth_weight": 0.5, "energy_weight": 0.02},
            "note": "2-Node 灰箱标定边界、人声明红线与 CEM-MPC 规划参数。",
        },
        "TB2_RTP": {
            "dt_s": 0.25,
            "recipe_steps": 80,
            "T_standby_c": 400.0,
            "T_target_c": 1000.0,
            "soak_tol_c": 8.0,
            "T_peak_redline_c": 1020.0,
            "delta_T_redline_c": 15.0,
            "standby_optical_invariant_c": 4.2,
            "numerical_reg_fixed": 0.10,
            "slide_reg_scale": 16.0,
            "max_nfev_slide": 16,
            "max_nfev_recipe": 22,
            "recipe_bounds": [0.05, 0.98],
            "theta_bounds_lo": [0.62, 0.62, 0.62, 0.35],
            "theta_bounds_hi": [1.02, 1.02, 1.02, 1.05],
            "margin_base_c": 1.8,
            "margin_surp_mult": 1.15,
            "margin_cap_c": 8.0,
            "under_danger_resid_c": 1.8,
            "ood_uncertain_mult": 1.4,
            "optical_eps_fit_rmse_c": 3.8,
            "optical_eps_bounds": [0.82, 1.18],
            "optical_T0_shift_c": 3.5,
            "optical_OPT_est_min": 0.032,
            "optical_rmse_ratio": 1.30,
            "optical_OPT_est_strong": 0.038,
            "optical_rmse_strong_ratio": 0.88,
            "probe_wafer_cost": 0.35,
            "offline_tc_cost": 0.50,
            "oos_wafer_cost": 1.0,
            "scrap_wafer_cost": 3.0,
            "lots": 40,
            "wafers_per_lot": 15,
            "sealed_seeds": [900, 901, 902, 903, 904, 905, 906, 907],
            "frozen_simulator_sha256": "082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41",
            "note": "预注册 v10.4 人声明常数 + 计费探针/TC 规则；4 项流常数来自开发集坐标优化，见数据学习参数表。",
        },
    },
}
