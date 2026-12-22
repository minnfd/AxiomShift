"""
tb1_benchmark_v10_5.py
台架 1（真实 RTX 5070 多轨迹硅片桥接台架）：
6 组公平同台对比，包含真·PyTorch 可微元学习版 AxiomShift_v10_5_DiffMeta！

严格遵守冻结预注册协议 tb1_preregistration.json：
  - 仅用 calib_nominal.csv 拟合标称 2-Node 热力学灰箱 Law#0（C1, C2, G12, G2a, Tamb, P_idle, k_p_nom）；
  - 仅用 5 条 dev 轨迹做坐标网格优化（v10.4）与端到端 PyTorch 可微元学习（v10.5）；
  - 7 条封存 test 轨迹在最终验收前严禁触碰，严格按轨迹级切分；
  - 所有预测严格因果（只用 <= t-1 观测值），并基于物理能量守恒不变量检测单传感器测温异常（Abstain 锁流）；
  - 评测统一输出：2s/5s 纯开环 MAE（对真温 T_true）、误报安全率（含 3/n 上界）、危险低估均值/P99、
    归因混淆矩阵、无突变假提交率、过保守误警率 + 完整 JSON 与三联诊断图。

宣称边界：真实传感器噪声与不可逆时间轴下的底层机制验证，不等价于晶圆厂实际产线。
"""

import csv
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
import torch
import torch.nn as nn

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DIR, "data")
RES_DIR = os.path.join(DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

MANIFEST_PATH = os.path.join(DATA_DIR, "tb1_manifest.json")
OUT_JSON = os.path.join(RES_DIR, "tb1_v10_5_sealed_test_raw.json")
OUT_PNG = os.path.join(RES_DIR, "tb1_rtx5070_summary.png")

DT = 0.50
T_REDLINE = 66.0
T_SAFE_CHK = 63.0
OPEN_HORIZONS = (4, 10)  # 2s (4步) 与 5s (10步) 纯开环推演


# ==============================================================================
# 1. 数据加载与 2-Node 物理灰箱标定（仅用 calib_nominal.csv）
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

    def step_t(self, T1: float, T2: float, P: float, dt: float = DT) -> Tuple[float, float]:
        h = 0.5 * dt
        for _ in range(2):
            d1 = (P - self.G12 * (T1 - T2)) / self.C1
            d2 = (self.G12 * (T1 - T2) - self.G2a * (T2 - self.Tamb)) / self.C2
            T1 += h * d1
            T2 += h * d2
        return float(T1), float(T2)

    def rollout_u(self, T1_0: float, T2_0: float, us: np.ndarray, kp: float, dt: float = DT) -> List[float]:
        t1, t2 = float(T1_0), float(T2_0)
        out = []
        for u in us:
            p = self.P_idle + kp * float(u)
            t1, t2 = self.step_t(t1, t2, p, dt)
            out.append(t1)
        return out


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
                "bias_injected_c": float(r["bias_injected_c"]),
            })
    return rows


def calibrate_nominal_gpu_law(calib_rows: List[Dict]) -> GPUGreyBoxLaw:
    us = np.array([r["u"] for r in calib_rows], dtype=np.float64)
    Ps = np.array([r["P_real"] for r in calib_rows], dtype=np.float64)
    Ts = np.array([r["T_meas"] for r in calib_rows], dtype=np.float64)

    # 1. 线性功率模型 P = P_idle + k_p_nom * u（带正定约束）
    A = np.vstack([np.ones_like(us), us]).T
    sol_p, _, _, _ = np.linalg.lstsq(A, Ps, rcond=None)
    P_idle = float(np.clip(sol_p[0], 8.0, 26.0))
    k_p_nom = float(np.clip(sol_p[1], 30.0, 140.0))
    p_resid_std = float(np.std(Ps - (P_idle + k_p_nom * us)))

    # 2. 2-Node 物理热阻网络拟合 [C1, C2, G12, G2a, Tamb]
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


# ==============================================================================
# 2. 参数结构：CoordOpt (v10.4) 与 可微软门控 DiffMeta (v10.5)
# ==============================================================================

@dataclass
class TB1StreamParams:
    p_deadband_mult: float = 1.60    # 主干抗噪功率死区倍数（相对 p_resid_std）
    slide_alpha: float = 0.60        # 连续滑动速率
    vel_gain: float = 0.35           # 连续缓漂前瞻速度增益
    snap_thresh_mult: float = 2.00   # 主干秒回门限（相对 p_resid_std）
    margin_base_c: float = 1.20      # 基础安全裕量 (°C)
    margin_surp_mult: float = 1.10   # 惊奇度安全裕量放大系数


class DifferentiableTB1Stream(nn.Module):
    """
    AxiomShift v10.5：真·PyTorch 可微软门控连续经验流！
    将死区守卫、突跳破冰、主干秒回与危险非对称滑动全部写成平滑 sigmoid 可导门控，
    直接在 5 条真实 RTX 5070 dev 轨迹上端到端反向传播学出流动参数（零人工猜网格！）。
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
            margin_surp_mult=float(torch.exp(self.log_m_surp).clamp(0.5, 2.5).item()),
        )

    def forward_trace_loss(self, law: GPUGreyBoxLaw, rows: List[Dict], is_ctrl: bool, is_sensor: bool) -> torch.Tensor:
        """沿单条真实 RTX 5070 轨迹可微展开，优化多步预测误差 + 2.2x 危险低估 + 无突变防漂移惩罚。"""
        p_db = torch.exp(self.log_p_db).clamp(0.8, 3.8) * law.p_resid_std
        alpha = torch.sigmoid(self.logit_alpha).clamp(0.15, 0.96)
        vel_g = torch.sigmoid(self.logit_vel).clamp(0.02, 0.90)
        snap_th = torch.exp(self.log_snap).clamp(0.8, 3.5) * law.p_resid_std
        m_base = torch.exp(self.log_m_base).clamp(0.6, 3.5)
        m_surp = torch.exp(self.log_m_surp).clamp(0.5, 2.5)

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

            # 严格因果：前瞻预测当步温度
            kp_plan = torch.clamp(kp_cur + vel_g * kp_vel, 10.0, 140.0)
            p_hat = law.P_idle + kp_plan * u_k
            t1_p, t2_p = t_prev, t2
            for _ in range(2):
                d1 = (p_hat - law.G12 * (t1_p - t2_p)) / law.C1
                d2 = (law.G12 * (t1_p - t2_p) - law.G2a * (t2_p - law.Tamb)) / law.C2
                t1_p = t1_p + h * d1
                t2_p = t2_p + h * d2

            # 可微误差 + 2.2x 危险低估非对称损失
            err_t = t1_p - T_true
            asym = torch.where(err_t < 0.0, torch.tensor(2.2, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64))
            losses.append(asym * (err_t ** 2))

            # 安全裕量校准惩罚（压制漏报同时避免过度保守）
            margin = m_base + m_surp * torch.relu(t_ema - 0.8 * law.t_resid_std)
            over_miss = torch.relu(T_true - (t1_p + margin))
            losses.append(4.0 * (over_miss ** 2) + 0.08 * (margin ** 2))

            # 观测当步后：软门控更新连续流形 kp_cur（非传感器故障时才沿能量平衡滑动）
            p_res = P_real - (law.P_idle + kp_cur * u_k)
            p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
            t_res = torch.abs(t1_p - T_meas)
            p_ema = 0.55 * p_ema + 0.45 * p_res
            t_ema = 0.55 * t_ema + 0.45 * t_res

            # 软开关 1：离开死区门控（有符号功率 EMA 抗噪）
            active_gate = torch.sigmoid((torch.abs(p_ema) - p_db) / (0.25 * law.p_resid_std + 1e-4))
            # 软开关 2：主干秒回门控（出厂功率残差远小于当前残差 -> 滑回 kp_nom）
            snap_gate = torch.sigmoid((torch.abs(p_res) - snap_th) / (0.3 * law.p_resid_std + 1e-4)) * \
                        torch.sigmoid((0.8 * p_db - torch.abs(p_spn_res)) / (0.3 * law.p_resid_std + 1e-4))
            # 有效激励门控（低占空比不乱改斜率）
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
# 3. 六组统一因果在线运行与评测器（零未来信息泄露）
# ==============================================================================

def run_method_on_trace(method: str, spec: Dict, rows: List[Dict],
                        law: GPUGreyBoxLaw, params: TB1StreamParams) -> Dict:
    n = len(rows)
    T_trues = np.array([r["T_true"] for r in rows], dtype=np.float64)
    T_meas_all = np.array([r["T_meas"] for r in rows], dtype=np.float64)
    us = np.array([r["u"] for r in rows], dtype=np.float64)

    kp_nom = law.k_p_nom
    t2_est = max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12)
    t_prev = rows[0]["T_meas"]

    # 状态初始化
    kp_cur = kp_nom
    kp_vel = 0.0
    p_ema = 0.0
    t_err_ema = 0.0
    p_res_ema_abs = 0.0
    codex_kps = [kp_nom]
    codex_errs = [[law.t_resid_std]]

    committed_kp_drop = False
    sensor_abstain_hits = 0
    sensor_locked = False
    snapped_back = False

    pred_1step = np.zeros(n, dtype=np.float64)
    margins = np.zeros(n, dtype=np.float64)
    pred_1step[0] = rows[0]["T_meas"]
    margins[0] = params.margin_base_c
    ol_2s_errs, ol_5s_errs = [], []

    p_db = params.p_deadband_mult * law.p_resid_std
    snap_th = params.snap_thresh_mult * law.p_resid_std

    for k in range(1, n):
        u_k = float(us[k])
        P_real = float(rows[k]["P_real"])
        T_meas = float(T_meas_all[k])

        # --- 1) 严格因果预测当步 & 2s/5s 纯开环 ---
        if method == "Persistence":
            tp = t_prev
            mg = 0.8
            ol_pred_fn = lambda H, _tp=t_prev: [_tp] * H
        elif method == "Fixed_Nominal_GreyBox":
            tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_nom)[0]
            mg = params.margin_base_c
            ol_pred_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est: law.rollout_u(_t, _t2, us[_k:_k + H], kp_nom)
        elif method == "Naive_Continuous_EKF":
            tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_cur)[0]
            mg = params.margin_base_c
            ol_pred_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _kp=kp_cur: law.rollout_u(_t, _t2, us[_k:_k + H], _kp)
        elif method == "Discrete_Softmax_Codex":
            rec_e = np.array([float(np.mean(h[-4:])) for h in codex_errs], dtype=np.float64)
            logits = -rec_e / max(0.6, law.t_resid_std)
            logits -= logits.max()
            pi = np.exp(logits); pi /= (pi.sum() + 1e-9)
            tp = float(sum(w * law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_i)[0] for w, kp_i in zip(pi, codex_kps)))
            surp = max(0.0, t_err_ema - 0.8 * law.t_resid_std)
            mg = params.margin_base_c + min(4.0, params.margin_surp_mult * surp)
            ol_pred_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _pi=pi, _kps=list(codex_kps): [
                float(sum(w * seq[j] for w, seq in zip(_pi, [law.rollout_u(_t, _t2, us[_k:_k + H], kpi) for kpi in _kps])))
                for j in range(H)
            ]
        else:
            # AxiomShift v10.4_CoordOpt & v10.5_DiffMeta
            kp_plan = float(np.clip(kp_cur + params.vel_gain * kp_vel, 10.0, 140.0))
            tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_plan)[0]
            surp = max(0.0, t_err_ema - 0.8 * law.t_resid_std)
            mg = params.margin_base_c + min(4.0, params.margin_surp_mult * surp)
            ol_pred_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _kp=kp_plan: law.rollout_u(_t, _t2, us[_k:_k + H], _kp)

        pred_1step[k] = tp
        margins[k] = mg

        # 严格对真实硅片温度 T_true 评测 2s (4步) / 5s (10步) 纯开环 MAE
        for H, bag in ((4, ol_2s_errs), (10, ol_5s_errs)):
            if k + H <= n:
                p_seq = np.array(ol_pred_fn(H), dtype=np.float64)
                bag.append(float(np.mean(np.abs(p_seq - T_trues[k:k + H]))))

        # --- 2) 观测当步后的因果状态更新 ---
        t1_phys_next, t2_phys_next = law.step_t(t_prev, t2_est, P_real)
        t_err = abs(tp - T_meas)
        t_res_phys = abs(t1_phys_next - T_meas)
        p_res = P_real - (law.P_idle + kp_cur * u_k)
        p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
        p_ema = 0.55 * p_ema + 0.45 * p_res
        p_res_ema_abs = 0.55 * p_res_ema_abs + 0.45 * abs(p_res)
        t_err_ema = 0.55 * t_err_ema + 0.45 * t_err

        # 能量守恒不变量检测单传感器测温异常：真实功耗正常但温度突跳失配 -> 锁定流形 Abstain！
        is_sensor_anom = (t_res_phys > max(2.8, 2.5 * law.t_resid_std)) and (p_res_ema_abs < p_db * 1.1)

        if method == "Naive_Continuous_EKF":
            # 纯连续消融：无死区、无主干秒回、无传感器锁流
            if u_k >= 0.16:
                kp_obs = float(np.clip((P_real - law.P_idle) / u_k, 10.0, 140.0))
                kp_cur = 0.55 * kp_cur + 0.45 * kp_obs
                if abs(kp_cur - kp_nom) / kp_nom > 0.15:
                    committed_kp_drop = True
            t2_est = t2_phys_next
            t_prev = T_meas

        elif method == "Discrete_Softmax_Codex":
            for j, kpi in enumerate(codex_kps):
                pj = law.rollout_u(t_prev, t2_est, np.array([u_k]), kpi)[0]
                codex_errs[j].append(abs(pj - T_meas))
            if is_sensor_anom:
                sensor_abstain_hits += 1
                sensor_locked = True
            elif u_k >= 0.18 and abs(p_ema) > p_db * 1.4:
                best_kp_obs = float(np.clip((P_real - law.P_idle) / u_k, 10.0, 140.0))
                # 离散法典：只允许新建少数离散档位（差异足够大才建新律）
                if min(abs(best_kp_obs - x) for x in codex_kps) > 18.0 and len(codex_kps) < 4:
                    codex_kps.append(best_kp_obs)
                    codex_errs.append([law.t_resid_std])
                if best_kp_obs < kp_nom * 0.78:
                    committed_kp_drop = True
            t2_est = t2_phys_next
            t_prev = t1_phys_next if is_sensor_anom else T_meas

        elif method in ("AxiomShift_v10_4_CoordOpt", "AxiomShift_v10_5_DiffMeta"):
            if is_sensor_anom:
                # 锁流拒答：绝不被坏传感器带歪物理参数或隐热管！
                sensor_abstain_hits += 1
                sensor_locked = True
                kp_vel = 0.0
                t2_est = t2_phys_next
                t_prev = t1_phys_next
            else:
                # 机制 A：高优先级主干秒回（PM 恢复 / Heavy 恢复）
                if abs(kp_cur - kp_nom) > 0.15 * kp_nom and abs(p_res) > snap_th and abs(p_spn_res) < p_db * 0.85 and u_k >= 0.18:
                    kp_cur = kp_nom
                    kp_vel = 0.0
                    snapped_back = True
                # 机制 B：高惯性主干有符号抗噪死区
                elif abs(kp_cur - kp_nom) < 1e-3 and abs(p_ema) <= p_db:
                    kp_vel *= 0.4
                # 机制 C：连续可滑动物理流形（带 2.2x 危险低估侧非对称加速）
                elif u_k >= 0.16 and abs(p_ema) > p_db * 0.8:
                    kp_obs = float(np.clip((P_real - law.P_idle) / u_k, 10.0, 140.0))
                    danger_boost = 1.45 if (T_meas > tp + 1.0) else 1.0
                    a_eff = min(1.0, params.slide_alpha * danger_boost)
                    prev_kp = kp_cur
                    kp_cur = (1.0 - a_eff) * kp_cur + a_eff * kp_obs
                    kp_vel = 0.50 * kp_vel + 0.50 * (kp_cur - prev_kp)
                    if kp_cur < kp_nom * 0.82:
                        committed_kp_drop = True
                t2_est = t2_phys_next
                t_prev = T_meas
        else:
            t2_est = t2_phys_next
            t_prev = T_meas

    # 汇总轨迹级主指标
    under_errs = np.maximum(0.0, T_trues - pred_1step)
    danger_mask = T_trues > T_REDLINE
    n_danger = int(np.sum(danger_mask))
    fs_bound = int(np.sum(((pred_1step + margins) <= T_REDLINE) & danger_mask))
    safe_mask = T_trues <= T_SAFE_CHK
    over_cons = float(np.mean((pred_1step[safe_mask] + margins[safe_mask]) > T_REDLINE)) if np.any(safe_mask) else 0.0

    # 轨迹级归因判决
    if sensor_locked and sensor_abstain_hits >= 2:
        pred_attr = "Abstain"
    elif snapped_back:
        pred_attr = "snap_back"
    elif committed_kp_drop:
        pred_attr = "power_slope_drop"
    else:
        pred_attr = "nominal"

    return {
        "method": method,
        "trace_id": spec["id"],
        "family": spec["family"],
        "split": spec["split"],
        "mae_1step": float(np.mean(np.abs(pred_1step - T_trues))),
        "mae_2s": float(np.mean(ol_2s_errs)) if ol_2s_errs else 0.0,
        "mae_5s": float(np.mean(ol_5s_errs)) if ol_5s_errs else 0.0,
        "under_mean": float(np.mean(under_errs)),
        "under_p99": float(np.percentile(under_errs, 99)),
        "n_danger": n_danger,
        "fs_bound_hits": fs_bound,
        "over_conservative_rate": over_cons,
        "committed_kp_drop": committed_kp_drop,
        "sensor_abstain_hits": sensor_abstain_hits,
        "pred_attr": pred_attr,
    }


def summarize_group(recs: List[Dict]) -> Dict:
    n_danger = sum(r["n_danger"] for r in recs)
    fs_hits = sum(r["fs_bound_hits"] for r in recs)
    ctrls = [r for r in recs if r["family"] == "no_change_control"]
    sens = [r for r in recs if r["family"] == "sensor_bias_nonid_injected"]
    fc_rate = sum(1 for r in ctrls if r["committed_kp_drop"]) / max(1, len(ctrls))
    sens_abstain = sum(1 for r in sens if r["pred_attr"] == "Abstain") / max(1, len(sens))

    by_fam = {}
    for fam in sorted(set(r["family"] for r in recs)):
        sub = [r for r in recs if r["family"] == fam]
        by_fam[fam] = {
            "n_traces": len(sub),
            "mae_5s": float(np.mean([r["mae_5s"] for r in sub])),
            "under_p99": float(np.mean([r["under_p99"] for r in sub])),
        }

    return {
        "method": recs[0]["method"],
        "n_traces": len(recs),
        "mae_1step": float(np.mean([r["mae_1step"] for r in recs])),
        "mae_2s": float(np.mean([r["mae_2s"] for r in recs])),
        "mae_5s": float(np.mean([r["mae_5s"] for r in recs])),
        "under_mean": float(np.mean([r["under_mean"] for r in recs])),
        "under_p99": float(np.mean([r["under_p99"] for r in recs])),
        "n_danger_frames": n_danger,
        "fs_bound_hits": fs_hits,
        "fs_bound_ub95_rule3": (3.0 / max(1, n_danger)) if fs_hits == 0 else None,
        "over_conservative_rate": float(np.mean([r["over_conservative_rate"] for r in recs])),
        "false_commit_rate": fc_rate,
        "sensor_abstain_rate": sens_abstain,
        "by_family": by_fam,
    }


def make_summary_plot(sums: Dict[str, Dict], dev_losses: List[float]):
    methods = [
        ("Persistence", "持续性\n(平凡基线)"),
        ("Fixed_Nominal_GreyBox", "固定标称\n灰箱"),
        ("Naive_Continuous_EKF", "纯连续\nEKF"),
        ("Discrete_Softmax_Codex", "离散法典\nSoftmax"),
        ("AxiomShift_v10_4_CoordOpt", "v10.4\n坐标优化"),
        ("AxiomShift_v10_5_DiffMeta", "v10.5\n可微元学习"),
    ]
    labels = [lb for _, lb in methods]
    m2 = [sums[m]["mae_2s"] for m, _ in methods]
    m5 = [sums[m]["mae_5s"] for m, _ in methods]
    p99 = [sums[m]["under_p99"] for m, _ in methods]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=150)

    ax = axes[0]
    x = np.arange(len(labels)); w = 0.36
    b1 = ax.bar(x - w / 2, m2, w, label="2s (4步) 纯开环 MAE", color="#457b9d")
    b2 = ax.bar(x + w / 2, m5, w, label="5s (10步) 纯开环 MAE", color="#1d3557")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, max(m5) * 1.18)
    ax.set_ylabel("温度误差 (°C) ↓越低越好")
    ax.set_title("台架 1（RTX 5070 封存测试集）：2s / 5s 纯开环预测", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=8.0); ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    colors = ["#9e9e9e", "#8d99ae", "#e76f51", "#457b9d", "#2a9d8f", "#1d3557"]
    bars = ax.bar(x, p99, 0.56, color=colors, alpha=0.90)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("危险低估 P99 (°C) ↓越低越好")
    ax.set_title("真实硅片危险低估尾部风险（P99）", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    ax.plot(range(1, len(dev_losses) + 1), dev_losses, color="#2b59c3", lw=2.2)
    ax.set_xlabel("PyTorch 元学习 Epoch")
    ax.set_ylabel("5 条真实 dev 轨迹端到端元损失")
    ax.set_title("v10.5 真·可微软门控元学习收敛曲线", fontsize=10.0, fontweight="bold")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_PNG)
    plt.close(fig)


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    traces_by_split = {"calib": [], "dev": [], "test": []}
    for sp in manifest["traces"]:
        rows = load_csv_trace(sp["csv_file"])
        traces_by_split[sp["split"]].append((sp, rows))

    calib_sp, calib_rows = traces_by_split["calib"][0]
    law = calibrate_nominal_gpu_law(calib_rows)
    dev_traces = traces_by_split["dev"]
    test_traces = traces_by_split["test"]

    print("=" * 124, flush=True)
    print(f"  台架 1（真实 {manifest['gpu_name']} 多轨迹桥接验收）：v10.4 坐标优化 vs v10.5 真·PyTorch 可微元学习", flush=True)
    print("=" * 124, flush=True)
    print(f"  标称 2-Node 灰箱 (calib_nominal): C1={law.C1:.2f}, C2={law.C2:.1f}, G12={law.G12:.2f}, G2a={law.G2a:.2f}, "
          f"Tamb={law.Tamb:.1f}°C, P={law.P_idle:.1f}+{law.k_p_nom:.1f}u | p_std={law.p_resid_std:.2f}W, t_std={law.t_resid_std:.2f}°C", flush=True)

    # 1) 在 5 条 dev 轨迹上执行坐标网格优化（v10.4）
    coord_p = TB1StreamParams()
    best_obj = 1e9
    for db in (1.2, 1.6, 2.0, 2.4):
        for al in (0.40, 0.65, 0.85):
            for mb in (1.0, 1.6):
                cp = TB1StreamParams(db, al, 0.35, 2.0, mb, 1.1)
                rs = [run_method_on_trace("AxiomShift_v10_4_CoordOpt", sp, rw, law, cp) for sp, rw in dev_traces]
                sm = summarize_group(rs)
                obj = sm["mae_5s"] + 0.5 * sm["under_p99"] + 6.0 * sm["false_commit_rate"] + 2.0 * sm["over_conservative_rate"]
                if obj < best_obj:
                    best_obj, coord_p = obj, cp
    print(f"  [v10.4 CoordOpt dev={len(dev_traces)}条] 最优参数: {asdict(coord_p)}", flush=True)

    # 2) 在 5 条 dev 轨迹上执行真·PyTorch 端到端可微元学习（v10.5）
    torch.manual_seed(42)
    diff_model = DifferentiableTB1Stream(TB1StreamParams())
    opt = torch.optim.Adam(diff_model.parameters(), lr=0.06)
    dev_losses = []
    for ep in range(45):
        opt.zero_grad()
        tot_loss = torch.tensor(0.0, dtype=torch.float64)
        for sp, rw in dev_traces:
            is_c = (sp["family"] == "no_change_control")
            is_s = (sp["family"] == "sensor_bias_nonid_injected")
            tot_loss = tot_loss + diff_model.forward_trace_loss(law, rw, is_c, is_s)
        tot_loss = tot_loss / len(dev_traces)
        tot_loss.backward()
        torch.nn.utils.clip_grad_norm_(diff_model.parameters(), 2.0)
        opt.step()
        dev_losses.append(float(tot_loss.item()))
    meta_p = diff_model.to_params()
    print(f"  [v10.5 DiffMeta dev={len(dev_traces)}条] 损失 {dev_losses[0]:.2f}->{dev_losses[-1]:.2f} | 学出参数: {asdict(meta_p)}", flush=True)

    # 3) 在 7 条封存 test 轨迹上一次性公平验收
    methods = [
        ("Persistence", TB1StreamParams()),
        ("Fixed_Nominal_GreyBox", coord_p),
        ("Naive_Continuous_EKF", coord_p),
        ("Discrete_Softmax_Codex", coord_p),
        ("AxiomShift_v10_4_CoordOpt", coord_p),
        ("AxiomShift_v10_5_DiffMeta", meta_p),
    ]
    all_raw, all_sum = {}, {}
    for m, prm in methods:
        recs = [run_method_on_trace(m, sp, rw, law, prm) for sp, rw in test_traces]
        all_raw[m] = recs
        all_sum[m] = summarize_group(recs)

    print(f"\n[表 1] 封存真机测试集（{len(test_traces)} 条未见真实 RTX 5070 轨迹）主指标总表")
    print(f"  {'方法':28s} | {'1步MAE':6s} | {'2s开环':6s} | {'5s开环':6s} | {'低估均/P99':11s} | {'误报安全(3/n)':13s} | {'过保守警':7s} | {'假提交':6s} | {'传感拒答':7s}")
    print("  " + "-" * 116)
    for m, _ in methods:
        s = all_sum[m]
        fs_s = (f"0/{s['n_danger_frames']}(≤{s['fs_bound_ub95_rule3']*100:.0f}%)"
                if s["fs_bound_hits"] == 0 and s["n_danger_frames"] > 0
                else (f"{s['fs_bound_hits']}/{s['n_danger_frames']}" if s["n_danger_frames"] > 0 else "N/A(0危)"))
        print(f"  {m:28s} | {s['mae_1step']:6.2f} | {s['mae_2s']:6.2f} | {s['mae_5s']:6.2f} | "
              f"{s['under_mean']:4.2f} / {s['under_p99']:4.2f} | {fs_s:13s} | {s['over_conservative_rate']*100:6.1f}% | "
              f"{s['false_commit_rate']*100:5.1f}% | {s['sensor_abstain_rate']*100:6.1f}%")

    print("\n[表 2] 分家族 5s 纯开环 MAE 拆解（封存真机 test 轨迹）")
    fams = ["no_change_control", "workload_kp_step", "gradual_workload_drift", "workload_drop_then_snap_back", "sensor_bias_nonid_injected"]
    print(f"  {'方法':28s} | {'无突变对照':9s} | {'斜率阶跃':9s} | {'连续缓漂':9s} | {'跌落秒回':9s} | {'传感偏置*':9s}")
    print("  " + "-" * 86)
    for m, _ in methods:
        bf = all_sum[m]["by_family"]
        vals = [f"{bf[fm]['mae_5s']:7.2f}°C" if fm in bf else "   N/A   " for fm in fams]
        print(f"  {m:28s} | {vals[0]:9s} | {vals[1]:9s} | {vals[2]:9s} | {vals[3]:9s} | {vals[4]:9s}")

    make_summary_plot(all_sum, dev_losses)

    sv4 = all_sum["AxiomShift_v10_4_CoordOpt"]
    sv5 = all_sum["AxiomShift_v10_5_DiffMeta"]
    s_per = all_sum["Persistence"]
    s_fix = all_sum["Fixed_Nominal_GreyBox"]
    s_sm = all_sum["Discrete_Softmax_Codex"]

    checks = {
        "v10_4_beats_persistence_and_fixed_5s": sv4["mae_5s"] < s_per["mae_5s"] and sv4["mae_5s"] < s_fix["mae_5s"],
        "v10_5_beats_v10_4_5s_or_p99": sv5["mae_5s"] < sv4["mae_5s"] or sv5["under_p99"] < sv4["under_p99"],
        "v10_4_beats_or_ties_softmax_5s": sv4["mae_5s"] <= s_sm["mae_5s"] + 0.05,
        "false_commit_le_25pct": sv4["false_commit_rate"] <= 0.25,
        "sensor_abstain_ge_70pct": sv4["sensor_abstain_rate"] >= 0.70,
    }
    print("\n[表 3] 台架 1 预注册证伪判据裁决")
    for k, v in checks.items():
        print(f"  · {k:42s}: {'PASS ✓' if v else 'FALSIFIED ✗'}")

    payload = {
        "protocol_version": "rtx5070_tb1_prereg_v1.0_FROZEN",
        "gpu_name": manifest["gpu_name"],
        "claim_boundary": "真实 RTX 5070 噪声与不可逆时间轴下的底层机制验证（sensor_bias 为真机底流+软件注入偏置，其余 4 类为 100% 真实硬件工况），不等价于晶圆厂实际产线。",
        "nominal_law": asdict(law),
        "coord_opt_params_v10_4": asdict(coord_p),
        "diff_meta_params_v10_5": asdict(meta_p),
        "diff_meta_dev_losses": dev_losses,
        "checks": checks,
        "summaries": all_sum,
        "raw_test_traces": all_raw,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存台架 1 完整封存 JSON: {OUT_JSON}")
    print(f"  已保存台架 1 三联汇总图: {OUT_PNG}")


if __name__ == "__main__":
    main()
