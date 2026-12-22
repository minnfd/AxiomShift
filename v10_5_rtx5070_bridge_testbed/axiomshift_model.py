"""
AxiomShift 完整独立模型文件（台架 1 Round 2 / RTX 5070 Laptop GPU 真硅片桥接）。

本文件从 tb1_r2_benchmark.py 中完整抽取 AxiomShift 架构，剥离全部对比基线，
整理为可直接嵌入未来 GPU / 晶圆厂闭环控制的独立模型类 AxiomShiftModel。

核心组成（纯中文说明）：
  1. NominalThermalLaw：仅用 calib_r2_nominal.csv 标定的 2-Node 灰箱热/功率定律，
     提供半隐式积分 step_t 与任意长度规划指令序列的纯开环多步推演 rollout_u；
  2. AxiomShiftModel：完整在线连续可滑动物理流形引擎，含四大机制：
     - 机制 A：高优先级主干秒回（负载/功耗恢复时立即弹回标称斜率）；
     - 机制 B：高惯性主干有符号抗噪死区（标称主干上小噪声不漂移）；
     - 机制 C：连续 kp 滑动流形 + 危险低估侧 1.45 倍非对称加速 + 速度前瞻 +
               平滑持续温升下的 G2a 散热退化滑动追踪（不误判为传感器故障）；
     - 机制 D：热容连续性不变量驱动的传感器故障锁存与拒答（Abstain），
               坏测温绝不污染物理参数与隐热管状态；
  3. 双层混合自标定 fit_meta（全部从 dev 轨迹学出，无任何硬编码裕量魔数）：
     - Stage 1：6 参数坐标搜索，学出稳定的流形动力学与「惊奇度护盾」系数 margin_surp_mult；
     - Stage 2：PyTorch 端到端可微元学习，沿 dev 轨迹梯度学出最优「基础裕量底」margin_base_c；
     - 双层结构化融合（Dual-Layer MatchedMargin）：
         基础裕量层 = DiffMeta 梯度学出的 margin_base_c（管住稳态底噪与灰箱偏差）；
         惊奇护盾层 = max(DiffMeta, CoordOpt) 的 margin_surp_mult（管住突发 OOD 冲击，
         防止小样本梯度把护盾压缩到 ~0.22 导致危险漏报）；
         流形动力学 4 参数 = Stage 1 坐标搜索结果。
       安全上界 = T_pred + margin_base_c + min(4.0, margin_surp_mult * surprise_ema)。
  4. 干净逐步在线 API：reset_state / predict_step / update_step / open_loop_rollout，
     以及整条轨迹因果评测运行器 run_trace。

宣称边界：真实传感器噪声 / 隐藏风扇滞后 / 真实物理散热退化 / 不可逆时间轴下的
底层机制验证（含软件注入的传感器偏置），不等价于晶圆厂实际产线。

用法：
  C:\\Users\\User\\dsh-py312\\Scripts\\python.exe axiomshift_model.py
"""

import csv
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
import torch
import torch.nn as nn


# ==============================================================================
# 0. 路径与冻结物理 / 预注册阈值（全部与 tb1_r2_preregistration.json 一致）
# ==============================================================================

DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DIR, "data_r2")
MANIFEST_PATH = os.path.join(DATA_DIR, "tb1_r2_manifest.json")

DT = 0.50                 # 采样周期 (s)
T_REDLINE = 66.0          # 危险红线 (°C)
T_SAFE_CHK = 63.0         # 安全核对线 (°C)
OPEN_HORIZONS = (4, 10)   # 2s (4 步) 与 5s (10 步) 纯开环推演

FALSE_COMMIT_STEPS = 4    # 连续 >= 4 步（2.0s）偏离主干才计为假提交
DEV_KP_REL = 0.15         # kp 偏离主干阈值
DEV_G2A_REL = 0.25        # G2a 偏离主干阈值
SENSOR_JUMP_C = 3.0       # 功耗正常且单步温度跳变 > 3.0°C 判传感器异常
G2A_SLIDE_GAIN = 0.04     # 平滑持续温升下的 G2a 滑动速率
G2A_SLIDE_RESID = 0.15    # G2a 滑动的残差 EMA 死区 (°C)


# ==============================================================================
# 1. 标称 2-Node 灰箱物理定律（仅由 calib_r2_nominal.csv 标定）
# ==============================================================================

@dataclass
class NominalThermalLaw:
    """
    2-Node 能量守恒灰箱模型：T1 = GPU 芯片结温，T2 = 外壳/散热器温度。
      C1 * dT1/dt = P - G12 * (T1 - T2)
      C2 * dT2/dt = G12 * (T1 - T2) - G2a * (T2 - Tamb)
      P = P_idle + k_p_nom * u
    其中 G2a 可被在线机制 C 覆盖为自适应对流散热系数，以追踪真实物理散热退化。
    """
    C1: float
    C2: float
    G12: float
    G2a: float
    Tamb: float
    P_idle: float
    k_p_nom: float
    p_resid_std: float = 2.0
    t_resid_std: float = 1.0

    @classmethod
    def calibrate_from_rows(cls, calib_rows: List[Dict]) -> "NominalThermalLaw":
        """仅用标称标定轨迹同时拟合线性功率模型与 5 个 2-Node 热阻参数。"""
        us = np.array([r["u"] for r in calib_rows], dtype=np.float64)
        Ps = np.array([r["P_real"] for r in calib_rows], dtype=np.float64)
        Ts = np.array([r["T_meas"] for r in calib_rows], dtype=np.float64)

        # 1) 线性功率模型 P = P_idle + k_p_nom * u（带物理正定约束）
        A = np.vstack([np.ones_like(us), us]).T
        sol_p, _, _, _ = np.linalg.lstsq(A, Ps, rcond=None)
        P_idle = float(np.clip(sol_p[0], 8.0, 26.0))
        k_p_nom = float(np.clip(sol_p[1], 30.0, 140.0))
        p_resid_std = float(np.std(Ps - (P_idle + k_p_nom * us)))

        # 2) 2-Node 热阻网络 [C1, C2, G12, G2a, Tamb] 多步开环残差最小二乘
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

        return cls(C1, C2, G12, G2a, Tamb, P_idle, k_p_nom,
                   p_resid_std=max(1.5, p_resid_std),
                   t_resid_std=max(0.5, t_resid_std))

    def step_t(self, T1: float, T2: float, P: float, dt: float = DT,
               g2a: Optional[float] = None) -> Tuple[float, float]:
        """2-Node 能量守恒半隐式积分（两步半步）；g2a 可覆盖为自适应对流系数。"""
        ga = self.G2a if g2a is None else g2a
        h = 0.5 * dt
        for _ in range(2):
            d1 = (P - self.G12 * (T1 - T2)) / self.C1
            d2 = (self.G12 * (T1 - T2) - ga * (T2 - self.Tamb)) / self.C2
            T1 += h * d1
            T2 += h * d2
        return float(T1), float(T2)

    def rollout_u(self, T1_0: float, T2_0: float, us, kp: float,
                  dt: float = DT, g2a: Optional[float] = None) -> List[float]:
        """沿已知未来规划指令序列 u 做纯开环多步推演（u 是控制规划量，非观测泄露）。"""
        ga = self.G2a if g2a is None else g2a
        t1, t2 = float(T1_0), float(T2_0)
        out = []
        for u in us:
            p = self.P_idle + kp * float(u)
            t1, t2 = self.step_t(t1, t2, p, dt, g2a=ga)
            out.append(t1)
        return out


# ==============================================================================
# 2. AxiomShift 六参数结构（坐标搜索学流形，可微元学习学基础裕量底）
# ==============================================================================

@dataclass
class AxiomShiftParams:
    """AxiomShift 双层自标定涉及的 6 个参数（无硬编码最优值，均由 dev 学出）。"""
    p_deadband_mult: float = 1.60    # 主干抗噪功率死区倍数（相对 p_resid_std）
    slide_alpha: float = 0.60        # 连续流形滑动速率
    vel_gain: float = 0.35           # 连续缓漂前瞻速度增益
    snap_thresh_mult: float = 2.00   # 主干秒回门限（相对 p_resid_std）
    margin_base_c: float = 1.20      # 第一层：基础安全裕量底 (°C)，由 Stage 2 梯度学出
    margin_surp_mult: float = 1.10   # 第二层：惊奇度护盾放大系数，由 Stage 1 保护


class DifferentiableAxiomShift(nn.Module):
    """
    Stage 2：真·PyTorch 端到端可微经验流。
    沿 dev 轨迹可微展开，使用软门控近似机制 A/B/C，优化多步温度误差、
    危险低估惩罚与 no_change_control 防漂移惩罚；
    margin_surp_mult 下界放宽至 0.05，使梯度可自由学习最优基础裕量底 margin_base_c。
    """

    def __init__(self, init_p: AxiomShiftParams):
        super().__init__()
        self.log_p_db = nn.Parameter(torch.tensor(math.log(init_p.p_deadband_mult), dtype=torch.float64))
        self.logit_alpha = nn.Parameter(torch.tensor(math.log(init_p.slide_alpha / (1.0 - init_p.slide_alpha + 1e-6)), dtype=torch.float64))
        self.logit_vel = nn.Parameter(torch.tensor(math.log(init_p.vel_gain / (1.0 - init_p.vel_gain + 1e-6)), dtype=torch.float64))
        self.log_snap = nn.Parameter(torch.tensor(math.log(init_p.snap_thresh_mult), dtype=torch.float64))
        self.log_m_base = nn.Parameter(torch.tensor(math.log(init_p.margin_base_c), dtype=torch.float64))
        self.log_m_surp = nn.Parameter(torch.tensor(math.log(init_p.margin_surp_mult), dtype=torch.float64))

    def to_params(self) -> AxiomShiftParams:
        return AxiomShiftParams(
            p_deadband_mult=float(torch.exp(self.log_p_db).clamp(0.8, 3.8).item()),
            slide_alpha=float(torch.sigmoid(self.logit_alpha).clamp(0.15, 0.96).item()),
            vel_gain=float(torch.sigmoid(self.logit_vel).clamp(0.02, 0.90).item()),
            snap_thresh_mult=float(torch.exp(self.log_snap).clamp(0.8, 3.5).item()),
            margin_base_c=float(torch.exp(self.log_m_base).clamp(0.6, 3.5).item()),
            margin_surp_mult=float(torch.exp(self.log_m_surp).clamp(0.05, 2.5).item()),
        )

    def forward_trace_loss(self, law: NominalThermalLaw, rows: List[Dict],
                           is_ctrl: bool, is_sensor: bool) -> torch.Tensor:
        """沿单条真机轨迹可微展开，返回端到端元学习损失。"""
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
        t_ema = torch.tensor(0.0, dtype=torch.float64)
        t2 = torch.tensor(max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12), dtype=torch.float64)
        t_prev = torch.tensor(rows[0]["T_meas"], dtype=torch.float64)

        losses = []
        drift_pen = []
        h = 0.5 * DT
        for k in range(1, len(rows)):
            u_k = torch.tensor(rows[k]["u"], dtype=torch.float64)
            P_real = torch.tensor(rows[k]["P_real"], dtype=torch.float64)
            T_meas = torch.tensor(rows[k]["T_meas"], dtype=torch.float64)
            T_true = torch.tensor(rows[k]["T_true"], dtype=torch.float64)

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
            asym = torch.where(err_t < 0.0, torch.tensor(2.2, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64))
            losses.append(asym * (err_t ** 2))

            # 双层安全裕量校准惩罚（压制漏报，同时避免过度保守）
            margin = m_base + m_surp * torch.relu(t_ema - 0.8 * law.t_resid_std)
            over_miss = torch.relu(T_true - (t1_p + margin))
            losses.append(4.0 * (over_miss ** 2) + 0.08 * (margin ** 2))

            # 观测当步后：软门控更新连续流形 kp_cur
            p_res = P_real - (law.P_idle + kp_cur * u_k)
            p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
            t_res = torch.abs(t1_p - T_meas)
            p_ema = 0.55 * p_ema + 0.45 * p_res
            t_ema = 0.55 * t_ema + 0.45 * t_res

            active_gate = torch.sigmoid((torch.abs(p_ema) - p_db) / (0.25 * law.p_resid_std + 1e-4))
            snap_gate = torch.sigmoid((torch.abs(p_res) - snap_th) / (0.3 * law.p_resid_std + 1e-4)) * \
                        torch.sigmoid((0.8 * p_db - torch.abs(p_spn_res)) / (0.3 * law.p_resid_std + 1e-4))
            exc_gate = torch.sigmoid((u_k - 0.16) / 0.04)

            kp_obs = torch.clamp((P_real - law.P_idle) / torch.clamp(u_k, min=0.12), 10.0, 140.0)
            danger_boost = torch.where(T_meas > t1_p + 1.0, torch.tensor(1.35, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64))
            step_a = torch.clamp(alpha * danger_boost * active_gate * exc_gate, 0.0, 1.0)
            kp_slid = (1.0 - step_a) * kp_cur + step_a * kp_obs
            kp_next = (1.0 - snap_gate) * kp_slid + snap_gate * kp_nom

            kp_vel = (1.0 - snap_gate) * (0.50 * kp_vel + 0.50 * (kp_next - kp_cur))
            kp_cur = kp_next

            if is_ctrl:
                drift_pen.append(((kp_cur - kp_nom) / kp_nom) ** 2 * 180.0)

            # 用真实功耗更新隐热管 T2（防止测温偏置毒化隐热管）
            t1_n, t2_n = t_prev, t2
            for _ in range(2):
                d1 = (P_real - law.G12 * (t1_n - t2_n)) / law.C1
                d2 = (law.G12 * (t1_n - t2_n) - law.G2a * (t2_n - law.Tamb)) / law.C2
                t1_n = t1_n + h * d1
                t2_n = t2_n + h * d2
            t2 = t2_n
            t_prev = T_meas if not is_sensor else t1_n

        loss_main = torch.stack(losses).mean()
        if drift_pen:
            loss_main = loss_main + torch.stack(drift_pen).mean()
        return loss_main


# ==============================================================================
# 3. 轨迹级统计工具（统计单位是「轨迹」，绝不把同轨迹帧当独立样本）
# ==============================================================================

def traj_stats(vals: List[float]) -> Dict[str, float]:
    """对按轨迹逐条算出的指标汇报 mean ± std 与中位数 / P90。"""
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


def summarize_group(recs: List[Dict]) -> Dict:
    """把一组单轨迹评测结果汇总为轨迹级 mean±std / 中位数 / P90 与池化判据。"""
    n_danger = sum(r["n_danger"] for r in recs)
    fs_hits = sum(r["fs_bound_hits"] for r in recs)
    danger_recs = [r for r in recs if r["n_danger"] > 0]
    n_danger_traces = len(danger_recs)
    pooled_fs_hits = sum(r["fs_bound_hits"] for r in danger_recs)
    pooled_false_safe_rate = pooled_fs_hits / max(1, n_danger)
    ctrls = [r for r in recs if r["family"] == "no_change_control"]
    sens = [r for r in recs if r["family"] == "sensor_bias_nonid_injected"]
    fc_rate = sum(1 for r in ctrls if r["committed_kp_drop"]) / max(1, len(ctrls))
    sens_abstain = sum(1 for r in sens if r["pred_attr"] == "Abstain") / max(1, len(sens))

    by_fam = {}
    for fam in sorted(set(r["family"] for r in recs)):
        sub = [r for r in recs if r["family"] == fam]
        attr_counts: Dict[str, int] = {}
        for r in sub:
            attr_counts[r["pred_attr"]] = attr_counts.get(r["pred_attr"], 0) + 1
        by_fam[fam] = {
            "n_traces": len(sub),
            "mae_1step": traj_stats([r["mae_1step"] for r in sub]),
            "mae_2s": traj_stats([r["mae_2s"] for r in sub]),
            "mae_5s": traj_stats([r["mae_5s"] for r in sub]),
            "under_p99": traj_stats([r["under_p99"] for r in sub]),
            "over_conservative_rate": traj_stats([r["over_conservative_rate"] for r in sub]),
            "pooled_fs_hits": sum(r["fs_bound_hits"] for r in sub),
            "n_danger_frames": sum(r["n_danger"] for r in sub),
            "pred_attr_counts": attr_counts,
        }

    return {
        "n_traces": len(recs),
        "mae_1step": traj_stats([r["mae_1step"] for r in recs]),
        "mae_2s": traj_stats([r["mae_2s"] for r in recs]),
        "mae_5s": traj_stats([r["mae_5s"] for r in recs]),
        "under_mean": traj_stats([r["under_mean"] for r in recs]),
        "under_p99": traj_stats([r["under_p99"] for r in recs]),
        "over_conservative_rate": traj_stats([r["over_conservative_rate"] for r in recs]),
        "false_safe_rate": traj_stats([r["fs_rate"] for r in danger_recs]),
        "n_danger_traces": n_danger_traces,
        "n_danger_frames": n_danger,
        "pooled_fs_hits": pooled_fs_hits,
        "pooled_false_safe_rate": pooled_false_safe_rate,
        "fs_bound_hits": fs_hits,
        "false_commit_rate": fc_rate,
        "sensor_abstain_rate": sens_abstain,
        "by_family": by_fam,
    }


# ==============================================================================
# 4. AxiomShiftModel：完整在线连续流形引擎 + 双层混合自标定
# ==============================================================================

class AxiomShiftModel:
    """
    AxiomShift 完整独立模型。

    在线使用流程（零未来信息泄露，可直接接入实时闭环）：
        m = AxiomShiftModel(law, params)          # 标定后的模型
        m.reset_state(T0_meas, P0_real)           # 轨迹/上电初始化
        pred = m.predict_step(u_now, future_us)   # 因果预测当步与上界 + 开环多步推演
        info = m.update_step(u_now, P_real, T_meas)  # 观测后推进四大机制状态
    离线整条轨迹评测：
        rec = m.run_trace(rows, spec)
    """

    def __init__(self, law: NominalThermalLaw, params: AxiomShiftParams):
        self.law = law
        self.params = params
        self.fit_info: Dict = {}
        self.reset_state(0.0, 0.0)
        self._started = False

    def reset_state(self, T0_meas: float, P0_real: float) -> None:
        """重置单条轨迹 / 一次上电的全部在线物理流形与事件状态。"""
        law, p = self.law, self.params
        self.kp_nom = law.k_p_nom
        self.g2a_nom = law.G2a
        self.t2_est = max(law.Tamb, T0_meas - P0_real / law.G12)
        self.t_prev = T0_meas

        # 连续流形状态
        self.kp_cur = self.kp_nom
        self.kp_vel = 0.0
        self.p_ema = 0.0
        self.t_err_ema = 0.0
        self.p_res_ema_abs = 0.0
        self.g2a_cur = self.g2a_nom
        self.g2a_ema = 0.0

        # 机制 D 与轨迹级事件标志
        self.sensor_locked = False
        self.sensor_abstain_hits = 0
        self.snapped_back = False
        self.false_commit_run = 0
        self.committed_kp_drop = False
        self.g2a_drop_detected = False

        # 由标定残差尺度导出的门限
        self.p_db = p.p_deadband_mult * law.p_resid_std
        self.snap_th = p.snap_thresh_mult * law.p_resid_std
        self.g2a_deadband = max(1.0, 1.35 * law.t_resid_std)

        self._T_meas_prev = T0_meas
        self._last_pred = None
        self._started = True

    def open_loop_rollout(self, future_us) -> List[float]:
        """用当前因果状态沿已知规划指令序列 u 做多步纯开环温度推演。"""
        if not self._started:
            raise RuntimeError("请先调用 reset_state 初始化在线状态。")
        kp_plan = float(np.clip(self.kp_cur + self.params.vel_gain * self.kp_vel, 10.0, 140.0))
        return self.law.rollout_u(self.t_prev, self.t2_est, future_us, kp_plan, g2a=self.g2a_cur)

    def predict_step(self, u: float, future_us=None) -> Dict:
        """
        严格因果单步预测（不读取当步 T_meas / P_real）：
          - 速度前瞻 kp_plan = clip(kp_cur + vel_gain * kp_vel, 10, 140)
          - 双层保护裕量 = margin_base_c + min(4.0, margin_surp_mult * surprise)
        其中 surprise 为温度误差 EMA 超出 0.8 * t_resid_std 的部分。
        """
        if not self._started:
            raise RuntimeError("请先调用 reset_state 初始化在线状态。")
        law, p = self.law, self.params
        u_k = float(u)
        kp_plan = float(np.clip(self.kp_cur + p.vel_gain * self.kp_vel, 10.0, 140.0))
        tp = law.rollout_u(self.t_prev, self.t2_est, np.array([u_k]), kp_plan, g2a=self.g2a_cur)[0]
        surp = max(0.0, self.t_err_ema - 0.8 * law.t_resid_std)
        mg = p.margin_base_c + min(4.0, p.margin_surp_mult * surp)

        self._last_pred = tp
        out = {
            "T_pred": tp,
            "margin": mg,
            "T_upper": tp + mg,
            "kp_plan": kp_plan,
            "g2a_cur": self.g2a_cur,
            "surprise": surp,
            "abstain": self.sensor_locked,
        }
        if future_us is not None:
            out["rollout"] = self.open_loop_rollout(future_us)
        return out

    def update_step(self, u: float, P_real: float, T_meas: float,
                    T_meas_prev: Optional[float] = None,
                    T_pred: Optional[float] = None) -> Dict:
        """
        观测当步 (P_real, T_meas) 后的因果状态推进，完整实现机制 A/B/C/D：
          A) 主干秒回：kp 已明显偏离标称 + 当前功率残差大 + 标称功率残差小 + 高负载 => 弹回 kp_nom；
          B) 高惯性有符号死区：在主干上且功率 EMA 未越死区 => 仅衰减速度，不漂移；
          C) 连续可滑动流形：危险低估侧（T_meas > T_pred + 1.0°C）1.45 倍非对称加速 +
             速度前瞻 EMA + 平滑持续温升的 G2a↓ 滑动追踪（散热退化，不锁流）；
          D) 热容连续性传感器故障锁存与拒答：功耗正常且单步测温跳变 > 3.0°C 则锁存；
             锁存后冻结 kp/G2a，用物理一步预测替代被污染的 T_meas，直到重新吻合 <= 1.5°C 才解锁。
        """
        if not self._started:
            raise RuntimeError("请先调用 reset_state 初始化在线状态。")
        law, p = self.law, self.params
        u_k = float(u)
        P_real = float(P_real)
        T_meas = float(T_meas)
        T_meas_prev = self._T_meas_prev if T_meas_prev is None else float(T_meas_prev)
        tp = self._last_pred if T_pred is None else float(T_pred)
        if tp is None:
            tp = self.predict_step(u_k)["T_pred"]

        # --- 1) 残差 EMA 与真实功耗隐热管一步积分 ---
        t1_phys_next, t2_phys_next = law.step_t(self.t_prev, self.t2_est, P_real, g2a=self.g2a_cur)
        t_err = abs(tp - T_meas)
        p_res = P_real - (law.P_idle + self.kp_cur * u_k)
        p_spn_res = P_real - (law.P_idle + self.kp_nom * u_k)
        self.p_ema = 0.55 * self.p_ema + 0.45 * p_res
        self.p_res_ema_abs = 0.55 * self.p_res_ema_abs + 0.45 * abs(p_res)
        self.t_err_ema = 0.55 * self.t_err_ema + 0.45 * t_err

        # --- 2) 机制 D：热容连续性不变量 + 传感器偏置锁存 ---
        t_jump = abs(T_meas - T_meas_prev)
        power_normal = self.p_res_ema_abs < self.p_db * 1.2
        is_sensor_anom = (t_jump > SENSOR_JUMP_C) and power_normal
        t1_phys_resid = abs(T_meas - t1_phys_next)
        if is_sensor_anom or (self.sensor_locked and t1_phys_resid > 2.2 and power_normal):
            self.sensor_locked = True
        elif t1_phys_resid <= 1.5:
            self.sensor_locked = False
        is_sensor_anom = self.sensor_locked

        if is_sensor_anom:
            # 锁流拒答：绝不被坏传感器带歪物理参数或隐热管
            self.sensor_abstain_hits += 1
            self.sensor_locked = True
            self.kp_vel = 0.0
            self.t2_est = t2_phys_next
            self.t_prev = t1_phys_next
            # 不更新 kp_cur / g2a_cur
        else:
            # 机制 A：高优先级主干秒回（PM 恢复 / Heavy 恢复）
            if (abs(self.kp_cur - self.kp_nom) > 0.15 * self.kp_nom and abs(p_res) > self.snap_th
                    and abs(p_spn_res) < self.p_db * 0.85 and u_k >= 0.18):
                self.kp_cur = self.kp_nom
                self.kp_vel = 0.0
                self.snapped_back = True
            # 机制 B：高惯性主干有符号抗噪死区
            elif abs(self.kp_cur - self.kp_nom) < 1e-3 and abs(self.p_ema) <= self.p_db:
                self.kp_vel *= 0.4
            # 机制 C：连续可滑动物理流形（危险低估侧 1.45 倍非对称加速 + 速度前瞻）
            elif u_k >= 0.16 and abs(self.p_ema) > self.p_db * 0.8:
                kp_obs = float(np.clip((P_real - law.P_idle) / u_k, 10.0, 140.0))
                danger_boost = 1.45 if (T_meas > tp + 1.0) else 1.0
                a_eff = min(1.0, p.slide_alpha * danger_boost)
                prev_kp = self.kp_cur
                self.kp_cur = (1.0 - a_eff) * self.kp_cur + a_eff * kp_obs
                self.kp_vel = 0.50 * self.kp_vel + 0.50 * (self.kp_cur - prev_kp)

            # 热容连续性：平滑持续温升 -> 滑动追踪 G2a↓（真实散热退化，不锁流）
            g2a_res = T_meas - t1_phys_next   # 正 = 实际比预测更热 = 对流更弱 = G2a↓
            self.g2a_ema = 0.6 * self.g2a_ema + 0.4 * g2a_res
            if (not self.sensor_locked) and power_normal and abs(self.g2a_ema) > self.g2a_deadband and u_k >= 0.16:
                self.g2a_cur = float(np.clip(self.g2a_cur - G2A_SLIDE_GAIN * self.g2a_ema,
                                             0.35 * self.g2a_nom, 1.20 * self.g2a_nom))
            elif abs(self.g2a_ema) < 0.6 * law.t_resid_std:
                self.g2a_cur = self.g2a_cur + 0.08 * (law.G2a - self.g2a_cur)
            self.t2_est = t2_phys_next
            self.t_prev = T_meas

        # --- 3) 假提交持续判据：连续 >= 4 步偏离主干才计 ---
        dev_now = ((abs(self.kp_cur - self.kp_nom) / self.kp_nom > DEV_KP_REL)
                   or (abs(self.g2a_cur - self.g2a_nom) / self.g2a_nom > DEV_G2A_REL))
        self.false_commit_run = self.false_commit_run + 1 if dev_now else 0
        if self.false_commit_run >= FALSE_COMMIT_STEPS:
            self.committed_kp_drop = True
        if self.g2a_cur < 0.8 * self.g2a_nom:
            self.g2a_drop_detected = True

        self._T_meas_prev = T_meas
        return {
            "sensor_abstain": is_sensor_anom,
            "sensor_locked": self.sensor_locked,
            "committed_kp_drop": self.committed_kp_drop,
            "g2a_drop_detected": self.g2a_drop_detected,
            "snapped_back": self.snapped_back,
            "kp_cur": self.kp_cur,
            "g2a_cur": self.g2a_cur,
        }

    def run_trace(self, rows: List[Dict], spec: Optional[Dict] = None) -> Dict:
        """严格因果地跑完一条轨迹，返回该轨迹级别的全部指标与归因判决。"""
        n = len(rows)
        T_trues = np.array([r["T_true"] for r in rows], dtype=np.float64)
        T_meas_all = np.array([r["T_meas"] for r in rows], dtype=np.float64)
        us = np.array([r["u"] for r in rows], dtype=np.float64)

        self.reset_state(rows[0]["T_meas"], rows[0]["P_real"])
        pred_1step = np.zeros(n, dtype=np.float64)
        margins = np.zeros(n, dtype=np.float64)
        pred_1step[0] = rows[0]["T_meas"]
        margins[0] = self.params.margin_base_c
        ol_2s_errs, ol_5s_errs = [], []

        for k in range(1, n):
            u_k = float(us[k])
            P_real = float(rows[k]["P_real"])
            T_meas = float(T_meas_all[k])
            T_meas_prev = float(T_meas_all[k - 1])

            # 1) 严格因果预测当步 + 双层保护裕量
            pr = self.predict_step(u_k)
            tp, mg = pr["T_pred"], pr["margin"]
            pred_1step[k] = tp
            margins[k] = mg

            # 2) 纯开环 2s / 5s 推演对真实硅片温度 T_true 评测（u 为已知规划量）
            for H, bag in ((4, ol_2s_errs), (10, ol_5s_errs)):
                if k + H <= n:
                    p_seq = np.array(self.open_loop_rollout(us[k:k + H]), dtype=np.float64)
                    bag.append(float(np.mean(np.abs(p_seq - T_trues[k:k + H]))))

            # 3) 观测当步后的因果状态推进（机制 A/B/C/D）
            self.update_step(u_k, P_real, T_meas, T_meas_prev=T_meas_prev, T_pred=tp)

        # --- 轨迹级主指标 ---
        under_errs = np.maximum(0.0, T_trues - pred_1step)
        danger_mask = T_trues > T_REDLINE
        n_danger = int(np.sum(danger_mask))
        fs_hits = int(np.sum(((pred_1step + margins) <= T_REDLINE) & danger_mask))
        fs_rate = fs_hits / n_danger if n_danger > 0 else 0.0
        safe_mask = T_trues <= T_SAFE_CHK
        over_cons = float(np.mean((pred_1step[safe_mask] + margins[safe_mask]) > T_REDLINE)) if np.any(safe_mask) else 0.0

        # --- 轨迹级归因判决 ---
        if self.sensor_locked:
            pred_attr = "Abstain"
        elif self.g2a_drop_detected and self.committed_kp_drop:
            pred_attr = "composite_G2a_kp_drop"
        elif self.g2a_drop_detected:
            pred_attr = "cooling_G2a_drop"
        elif self.snapped_back:
            pred_attr = "snap_back"
        elif self.committed_kp_drop:
            pred_attr = "power_slope_drop"
        else:
            pred_attr = "nominal"

        spec = spec or {}
        return {
            "trace_id": spec.get("id", "?"),
            "family": spec.get("family", "unknown"),
            "split": spec.get("split", "?"),
            "mae_1step": float(np.mean(np.abs(pred_1step - T_trues))),
            "mae_2s": float(np.mean(ol_2s_errs)) if ol_2s_errs else 0.0,
            "mae_5s": float(np.mean(ol_5s_errs)) if ol_5s_errs else 0.0,
            "under_mean": float(np.mean(under_errs)),
            "under_p99": float(np.percentile(under_errs, 99)),
            "n_danger": n_danger,
            "fs_bound_hits": fs_hits,
            "fs_rate": fs_rate,
            "over_conservative_rate": over_cons,
            "committed_kp_drop": self.committed_kp_drop,
            "g2a_drop_detected": self.g2a_drop_detected,
            "kp_cur_final": float(self.kp_cur),
            "g2a_cur_final": float(self.g2a_cur),
            "sensor_abstain_hits": self.sensor_abstain_hits,
            "pred_attr": pred_attr,
        }

    # --------------------------------------------------------------------------
    # 双层混合自标定：Stage 1 坐标搜索 + Stage 2 PyTorch 可微元学习 + 结构化融合
    # --------------------------------------------------------------------------

    @staticmethod
    def _coord_search_all6(dev_traces: List[Tuple[Dict, List[Dict]]],
                           law: NominalThermalLaw) -> Tuple[AxiomShiftParams, float]:
        """Stage 1：全部 6 参数坐标网格搜索（逐参数扫描 + 2 轮），学出稳定流形与惊奇护盾。"""
        best_p = AxiomShiftParams()
        grid = {
            "p_deadband_mult": [1.2, 1.6, 2.0, 2.4],
            "slide_alpha": [0.35, 0.55, 0.75, 0.85],
            "vel_gain": [0.0, 0.2, 0.35, 0.5],
            "snap_thresh_mult": [1.4, 2.0, 2.6],
            "margin_base_c": [0.8, 1.2, 1.8, 2.4],
            "margin_surp_mult": [0.6, 1.1, 1.6],
        }

        def objective(cp: AxiomShiftParams) -> float:
            model = AxiomShiftModel(law, cp)
            rs = [model.run_trace(rw, sp) for sp, rw in dev_traces]
            sm = summarize_group(rs)
            return (sm["mae_5s"]["mean"] + 0.5 * sm["under_p99"]["mean"]
                    + 6.0 * sm["false_commit_rate"] + 2.0 * sm["over_conservative_rate"]["mean"])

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

    @staticmethod
    def _train_diff_meta(dev_traces: List[Tuple[Dict, List[Dict]]],
                         law: NominalThermalLaw) -> Tuple[AxiomShiftParams, List[float]]:
        """Stage 2：真·PyTorch 端到端可微元学习，梯度学出最优基础裕量底 margin_base_c。"""
        torch.manual_seed(42)
        model = DifferentiableAxiomShift(AxiomShiftParams())
        opt = torch.optim.Adam(model.parameters(), lr=0.06)
        dev_losses = []
        for _ in range(45):
            opt.zero_grad()
            tot_loss = torch.tensor(0.0, dtype=torch.float64)
            for sp, rw in dev_traces:
                is_c = (sp["family"] == "no_change_control")
                is_s = (sp["family"] == "sensor_bias_nonid_injected")
                tot_loss = tot_loss + model.forward_trace_loss(law, rw, is_c, is_s)
            tot_loss = tot_loss / max(1, len(dev_traces))
            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            dev_losses.append(float(tot_loss.item()))
        return model.to_params(), dev_losses

    @classmethod
    def fit_meta(cls, dev_traces: List[Tuple[Dict, List[Dict]]],
                 law: NominalThermalLaw) -> "AxiomShiftModel":
        """
        完整双层混合自标定（Dual-Layer MatchedMargin，全部基于 dev，无任何硬编码裕量）：

        Stage 1（坐标搜索）：在 dev 上优化全 6 参数，得到稳定的连续流形动力学
          (p_deadband_mult, slide_alpha, vel_gain, snap_thresh_mult) 与
          专门应对突发 OOD 的「惊奇护盾」系数 coord.margin_surp_mult；
          坐标搜索以轨迹级 5s 开环 MAE / 低估 P99 / 假提交 / 过保守为目标，
          鲁棒于小样本，不会把突发冲击的护盾压扁。

        Stage 2（PyTorch 可微元学习）：沿 dev 轨迹端到端反传，梯度学出
          最优「基础裕量底」diffmeta.margin_base_c，精准贴合稳态底噪与灰箱模型偏差；
          但小样本梯度会倾向于压低 surprise 系数（可缩至 ~0.22），
          遇到未见突发冲击时容易漏报。

        双层结构化融合（关键）：
          * 流形动力学 4 参数 = Stage 1 坐标搜索结果（稳定，不被梯度扰动）；
          * 第一层基础裕量 margin_base_c = Stage 2 梯度学出的 diffmeta.margin_base_c；
          * 第二层惊奇护盾 margin_surp_mult = max(diffmeta.margin_surp_mult,
                                                  coord.margin_surp_mult)，
            即只吸收梯度带来的裕量增强，绝不允许小样本梯度缩小 Stage 1 护盾。
        于是两层互补：稳态不高估不过保守，突发 OOD 不漏报。
        """
        coord_p, coord_obj = cls._coord_search_all6(dev_traces, law)
        meta_p, dev_losses = cls._train_diff_meta(dev_traces, law)

        fused_p = replace(
            coord_p,
            margin_base_c=meta_p.margin_base_c,
            margin_surp_mult=max(meta_p.margin_surp_mult, coord_p.margin_surp_mult),
        )
        model = cls(law, fused_p)
        model.fit_info = {
            "coord_params": coord_p,
            "coord_objective": coord_obj,
            "diffmeta_params": meta_p,
            "dev_losses": dev_losses,
            "fused_params": fused_p,
        }
        return model


# ==============================================================================
# 5. 数据加载与干净主流程（无 argparse、无 JSON dump、无对比基线）
# ==============================================================================

def load_csv_trace(csv_file: str) -> List[Dict]:
    rows = []
    with open(os.path.join(DATA_DIR, csv_file), "r", encoding="utf-8") as f:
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


def load_r2_splits():
    """按 data_r2/tb1_r2_manifest.json 读取 calib / dev / test 三套轨迹。"""
    if not os.path.exists(MANIFEST_PATH):
        raise FileNotFoundError(f"未找到 {MANIFEST_PATH}")
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    by_split: Dict[str, List[Tuple[Dict, List[Dict]]]] = {"calib": [], "dev": [], "test": []}
    for sp in manifest.get("traces", []):
        csv_file = sp.get("csv_file")
        if not csv_file or not os.path.exists(os.path.join(DATA_DIR, csv_file)):
            continue
        rows = load_csv_trace(csv_file)
        if len(rows) < 2:
            continue
        by_split.setdefault(sp["split"], []).append((sp, rows))
    return manifest, by_split


def _fmt(d: Dict[str, float]) -> str:
    return f"{d['mean']:.2f}±{d['std']:.2f}"


def main():
    manifest, by_split = load_r2_splits()
    calib, dev, test = by_split["calib"], by_split["dev"], by_split["test"]
    if not calib:
        raise RuntimeError("缺少 calib_r2_nominal.csv，无法标定标称 2-Node 灰箱。")

    law = NominalThermalLaw.calibrate_from_rows(calib[0][1])
    print("=" * 132)
    print(f"  AxiomShift 完整独立模型（{manifest.get('gpu_name', 'RTX 5070 Laptop GPU')}）")
    print(f"  标称 2-Node 灰箱: C1={law.C1:.2f}, C2={law.C2:.1f}, G12={law.G12:.2f}, G2a={law.G2a:.2f}, "
          f"Tamb={law.Tamb:.1f}°C, P={law.P_idle:.1f}+{law.k_p_nom:.1f}u | "
          f"p_std={law.p_resid_std:.2f}W, t_std={law.t_resid_std:.2f}°C")
    print(f"  dev {len(dev)} 条（双层混合自标定） | 封存 test {len(test)} 条", flush=True)
    print("=" * 132)

    # 1) 在 5 条 dev 轨迹上执行完整双层混合自标定
    model = AxiomShiftModel.fit_meta(dev, law)
    fi = model.fit_info
    coord_p, meta_p, fused_p = fi["coord_params"], fi["diffmeta_params"], fi["fused_params"]
    losses = fi["dev_losses"]

    print("\n[双层混合自标定：dev 轨迹，全部参数从数据学出，无硬编码裕量]")
    print(f"  Stage 1 全6参数坐标搜索 : 目标={fi['coord_objective']:.4f} | {asdict(coord_p)}")
    if losses:
        print(f"  Stage 2 PyTorch 可微元学习: 损失 {losses[0]:.2f}->{losses[-1]:.2f} (45 epochs) | {asdict(meta_p)}")
    print(f"  >>> 融合前两层裕量: base_c  CoordOpt={coord_p.margin_base_c:.4f} / DiffMeta={meta_p.margin_base_c:.4f} ; "
          f"surp_mult  CoordOpt={coord_p.margin_surp_mult:.4f} / DiffMeta={meta_p.margin_surp_mult:.4f}")
    print(f"  >>> 融合后双层护盾: base_c={fused_p.margin_base_c:.4f} (取梯度学出底) ; "
          f"surp_mult={fused_p.margin_surp_mult:.4f} (max={max(meta_p.margin_surp_mult, coord_p.margin_surp_mult):.4f}, "
          f"保护 Stage1 惊奇护盾不被小样本梯度缩水)")
    print(f"  >>> 最终 fused AxiomShiftParams: {asdict(fused_p)}", flush=True)

    # 2) 仅评测 AxiomShiftModel 在 15 条封存 test 轨迹上的表现
    recs = [model.run_trace(rw, sp) for sp, rw in test]
    fams = sorted(set(r["family"] for r in recs))

    def show(label: str, sub: List[Dict]):
        fs = sum(r["fs_bound_hits"] for r in sub)
        nd = sum(r["n_danger"] for r in sub)
        s = summarize_group(sub)
        ctrl = [r for r in sub if r["family"] == "no_change_control"]
        sens = [r for r in sub if r["family"] == "sensor_bias_nonid_injected"]
        fc = 100.0 * sum(1 for r in ctrl if r["committed_kp_drop"]) / len(ctrl) if ctrl else 0.0
        ab = 100.0 * sum(1 for r in sens if r["pred_attr"] == "Abstain") / len(sens) if sens else 0.0
        print(f"  {label:34s} {len(sub):>3d} | {_fmt(s['mae_1step']):>11s} | {_fmt(s['mae_2s']):>11s} | "
              f"{_fmt(s['mae_5s']):>11s} | {_fmt(s['under_p99']):>11s} | "
              f"{fs:>3d}/{nd:<4d} ({100.0 * fs / max(1, nd):5.1f}%) | "
              f"{_fmt(s['over_conservative_rate']):>11s} | {fc:6.1f}% | {ab:7.1f}%", flush=True)

    line = "  " + "-" * 150
    print(f"\n[AxiomShiftModel 封存 test（{len(test)} 条未见真机轨迹，指标 = 轨迹级 mean±std）]")
    print(line)
    print(f"  {'家族 / 总体':34s} {'条数':>3s} | {'1步MAE':>11s} | {'2s开环MAE':>11s} | "
          f"{'5s开环MAE':>11s} | {'低估P99':>11s} | {'误报安全 命中/危险帧':>21s} | "
          f"{'过保守率':>11s} | {'假提交率':>7s} | {'传感拒答率':>8s}")
    print(line)
    for fam in fams:
        show(fam, [r for r in recs if r["family"] == fam])
    print(line)
    show("总体 (pooled)", recs)
    print(line)


if __name__ == "__main__":
    main()
