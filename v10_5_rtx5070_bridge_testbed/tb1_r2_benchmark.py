"""
tb1_r2_benchmark.py
台架 1 Round 2（RTX 5070 Laptop GPU 21+ 条封存多轨迹真硅片桥接台架）公平评测脚本。

严格遵守冻结预注册协议 tb1_r2_preregistration.json（rtx5070_tb1_round2_prereg_v2.0_FROZEN）：
  1) 统计单位严格为「轨迹」：所有指标按封存轨迹逐条计算并汇报 mean ± std 与中位数 / P90，
     绝不把同轨迹高度相关的帧当作独立样本；
  2) 假提交持续判据：no_change_control 上须连续 >= 4 步（2.0s）偏离主干
     （|kp-kp_nom|/kp_nom > 0.15 或 |G2a-G2a_nom|/G2a_nom > 0.25）才计为假提交；
  3) 热容连续性不变量：仅当「功耗正常且单步温度跳变 > 3.0°C」时判传感器异常并锁流 Abstain，
     而平滑持续温升允许滑动追踪 G2a↓（真实物理散热退化，不误判为传感器故障）；
  4) 7 组方法公平同台对比（含全部 6 参数坐标优化、MatchedMargin 消融、放宽下界的真·PyTorch 可微元学习）；
  5) 兼容「仅自动 5 家族 15 条封存 test」或「含手动 7 家族 21 条封存 test」，自动跳过尚未采集的家族。

宣称边界：真实传感器噪声 / 隐藏风扇滞后 / 真实物理散热退化 / 不可逆时间轴下的底层机制验证，
不等价于晶圆厂实际产线。

用法（待用户采集完 data_r2 后自行运行，本脚本编写阶段不执行 GPU 采集）：
  C:\\Users\\User\\dsh-py312\\Scripts\\python.exe tb1_r2_benchmark.py
"""

import csv
import json
import math
import os
from dataclasses import asdict, dataclass, replace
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
DATA_DIR = os.path.join(DIR, "data_r2")
RES_DIR = os.path.join(DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

MANIFEST_PATH = os.path.join(DATA_DIR, "tb1_r2_manifest.json")
OUT_JSON = os.path.join(RES_DIR, "tb1_r2_sealed_test_raw.json")
OUT_PNG = os.path.join(RES_DIR, "tb1_r2_summary.png")

DT = 0.50
T_REDLINE = 66.0
T_SAFE_CHK = 63.0
OPEN_HORIZONS = (4, 10)  # 2s (4步) 与 5s (10步) 纯开环推演

# --- 预注册 v2.0 冻结阈值 ---
FALSE_COMMIT_STEPS = 4     # 持续 >= 4 步（2.0s）偏离主干才计假提交
DEV_KP_REL = 0.15          # kp 偏离主干阈值
DEV_G2A_REL = 0.25         # G2a 偏离主干阈值
SENSOR_JUMP_C = 3.0        # 功耗正常且单步温度跳变 > 3.0°C 判传感器异常
G2A_SLIDE_GAIN = 0.04      # 平滑持续温升下的 G2a 滑动速率
G2A_SLIDE_RESID = 0.15     # G2a 滑动的残差 EMA 死区 (°C)

ALL_FAMILIES = [
    "no_change_control",
    "workload_kp_step",
    "gradual_workload_drift",
    "workload_drop_then_snap_back",
    "sensor_bias_nonid_injected",
    "airflow_blocked_G2a",
    "silent_mode_composite",
]

AXIOM_METHODS = {
    "AxiomShift_v10_4_CoordOpt",
    "AxiomShift_v10_4_MatchedMargin",
    "AxiomShift_v10_5_DiffMeta",
}

PLOT_METHODS = [
    ("Persistence", "Persistence"),
    ("Fixed_Nominal_GreyBox", "Fixed\nGreyBox"),
    ("Naive_Continuous_EKF", "Naive\nEKF"),
    ("Discrete_Softmax_Codex", "Softmax\nCodex"),
    ("AxiomShift_v10_4_CoordOpt", "v10.4\nCoordOpt"),
    ("AxiomShift_v10_4_MatchedMargin", "v10.4\nMatchedMargin"),
    ("AxiomShift_v10_5_DiffMeta", "v10.5\nDiffMeta"),
]


# ==============================================================================
# 1. 数据加载与 2-Node 物理灰箱标定（仅用 calib_r2_nominal.csv）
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
               g2a: float = None) -> Tuple[float, float]:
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
                  dt: float = DT, g2a: float = None) -> List[float]:
        """给定未来指令序列 u 的纯开环推演（控制指令为已知规划量，非观测泄露）。"""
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
# 2. 参数结构：CoordOpt (v10.4 全 6 参数) 与 可微软门控 DiffMeta (v10.5)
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
    AxiomShift v10.5：真·PyTorch 可微软门控连续经验流。
    Round 2 升级：margin_surp_mult 下界由 0.5 放宽至 0.05（避免梯度顶死下界）。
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
            margin_surp_mult=float(torch.exp(self.log_m_surp).clamp(0.05, 2.5).item()),  # R2 放宽下界
        )

    def forward_trace_loss(self, law: GPUGreyBoxLaw, rows: List[Dict], is_ctrl: bool, is_sensor: bool) -> torch.Tensor:
        """沿单条真实 RTX 5070 轨迹可微展开，优化多步预测误差 + 危险低估 + 无突变防漂移惩罚。"""
        p_db = torch.exp(self.log_p_db).clamp(0.8, 3.8) * law.p_resid_std
        alpha = torch.sigmoid(self.logit_alpha).clamp(0.15, 0.96)
        vel_g = torch.sigmoid(self.logit_vel).clamp(0.02, 0.90)
        snap_th = torch.exp(self.log_snap).clamp(0.8, 3.5) * law.p_resid_std
        m_base = torch.exp(self.log_m_base).clamp(0.6, 3.5)
        m_surp = torch.exp(self.log_m_surp).clamp(0.05, 2.5)  # R2 放宽下界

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

            # 安全裕量校准惩罚（压制漏报同时避免过度保守）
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
# 3. 轨迹级统计工具（绝不把同轨迹帧当独立样本）
# ==============================================================================

def traj_stats(vals: List[float]) -> Dict[str, float]:
    """对「按轨迹逐条算出的指标」汇报 mean ± std 与中位数 / P90。"""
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


# ==============================================================================
# 4. 七组统一因果在线运行与评测器（零未来信息泄露）
# ==============================================================================

def run_method_on_trace(method: str, spec: Dict, rows: List[Dict],
                        law: GPUGreyBoxLaw, params: TB1StreamParams) -> Dict:
    n = len(rows)
    T_trues = np.array([r["T_true"] for r in rows], dtype=np.float64)
    T_meas_all = np.array([r["T_meas"] for r in rows], dtype=np.float64)
    us = np.array([r["u"] for r in rows], dtype=np.float64)

    kp_nom = law.k_p_nom
    g2a_nom = law.G2a
    t2_est = max(law.Tamb, rows[0]["T_meas"] - rows[0]["P_real"] / law.G12)
    t_prev = rows[0]["T_meas"]

    # 连续流形状态
    kp_cur = kp_nom
    kp_vel = 0.0
    p_ema = 0.0
    t_err_ema = 0.0
    p_res_ema_abs = 0.0
    g2a_cur = g2a_nom          # 自适应对流散热系数（平滑追踪 G2a↓）
    g2a_ema = 0.0

    # 离散法典状态
    codex_kps = [kp_nom]
    codex_errs = [[law.t_resid_std]]

    # 轨迹级事件标志
    false_commit_run = 0
    committed_kp_drop = False
    g2a_drop_detected = False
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
    g2a_deadband = max(1.0, 1.35 * law.t_resid_std)   # 真实 RTX 5070 噪声量级，避免 no_change_control 误提交

    for k in range(1, n):
        u_k = float(us[k])
        P_real = float(rows[k]["P_real"])
        T_meas = float(T_meas_all[k])
        T_meas_prev = float(T_meas_all[k - 1])

        # --- 1) 严格因果预测当步 & 2s/5s 纯开环 ---
        if method == "Persistence":
            tp = t_prev
            mg = 0.8
            ol_pred_fn = lambda H, _tp=t_prev: [_tp] * H
        elif method == "Fixed_Nominal_GreyBox":
            tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_nom, g2a=g2a_nom)[0]
            mg = params.margin_base_c
            ol_pred_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est: law.rollout_u(
                _t, _t2, us[_k:_k + H], kp_nom, g2a=g2a_nom)
        elif method == "Naive_Continuous_EKF":
            tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_cur, g2a=g2a_nom)[0]
            mg = params.margin_base_c
            ol_pred_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _kp=kp_cur: law.rollout_u(
                _t, _t2, us[_k:_k + H], _kp, g2a=g2a_nom)
        elif method == "Discrete_Softmax_Codex":
            rec_e = np.array([float(np.mean(h[-4:])) for h in codex_errs], dtype=np.float64)
            logits = -rec_e / max(0.6, law.t_resid_std)
            logits -= logits.max()
            pi = np.exp(logits); pi /= (pi.sum() + 1e-9)
            tp = float(sum(w * law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_i, g2a=g2a_nom)[0]
                           for w, kp_i in zip(pi, codex_kps)))
            surp = max(0.0, t_err_ema - 0.8 * law.t_resid_std)
            mg = params.margin_base_c + min(4.0, params.margin_surp_mult * surp)
            kp_eff = float(sum(w * kp_i for w, kp_i in zip(pi, codex_kps)))
            ol_pred_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _pi=pi, _kps=list(codex_kps): [
                float(sum(w * seq[j] for w, seq in zip(
                    _pi, [law.rollout_u(_t, _t2, us[_k:_k + H], kpi, g2a=g2a_nom) for kpi in _kps])))
                for j in range(H)
            ]
        else:
            # AxiomShift v10.4_CoordOpt / v10.4_MatchedMargin / v10.5_DiffMeta
            kp_plan = float(np.clip(kp_cur + params.vel_gain * kp_vel, 10.0, 140.0))
            tp = law.rollout_u(t_prev, t2_est, np.array([u_k]), kp_plan, g2a=g2a_cur)[0]
            surp = max(0.0, t_err_ema - 0.8 * law.t_resid_std)
            mg = params.margin_base_c + min(4.0, params.margin_surp_mult * surp)
            ol_pred_fn = lambda H, _k=k, _t=t_prev, _t2=t2_est, _kp=kp_plan, _g=g2a_cur: law.rollout_u(
                _t, _t2, us[_k:_k + H], _kp, g2a=_g)

        pred_1step[k] = tp
        margins[k] = mg

        # 严格对真实硅片温度 T_true 评测 2s (4步) / 5s (10步) 纯开环 MAE
        for H, bag in ((4, ol_2s_errs), (10, ol_5s_errs)):
            if k + H <= n:
                p_seq = np.array(ol_pred_fn(H), dtype=np.float64)
                bag.append(float(np.mean(np.abs(p_seq - T_trues[k:k + H]))))

        # --- 2) 观测当步后的因果状态更新 ---
        t1_phys_next, t2_phys_next = law.step_t(t_prev, t2_est, P_real, g2a=g2a_cur)
        t_err = abs(tp - T_meas)
        p_res = P_real - (law.P_idle + kp_cur * u_k)
        p_spn_res = P_real - (law.P_idle + kp_nom * u_k)
        p_ema = 0.55 * p_ema + 0.45 * p_res
        p_res_ema_abs = 0.55 * p_res_ema_abs + 0.45 * abs(p_res)
        t_err_ema = 0.55 * t_err_ema + 0.45 * t_err

        # 热容连续性不变量 + 传感器偏置锁存：功耗正常 + 单步温度跳变 > 3.0°C 触发锁存；
        # 锁存后只要 T_meas 与物理一步预测持续偏离 > 2.2°C 就保持锁定，
        # 防止 k==chg+1 时 t_prev 被毒化 T_meas 覆盖；直到重新吻合 <= 1.5°C 才释放。
        # 平滑持续温升（遮风道 G2a↓ / 静音复合）不产生瞬时跳变，绝不误判为传感器故障。
        t_jump = abs(T_meas - T_meas_prev)
        power_normal = p_res_ema_abs < p_db * 1.2
        is_sensor_anom = (t_jump > SENSOR_JUMP_C) and power_normal
        if method == "Discrete_Softmax_Codex" or method in AXIOM_METHODS:
            t1_phys_resid = abs(T_meas - t1_phys_next)
            if is_sensor_anom or (sensor_locked and t1_phys_resid > 2.2 and power_normal):
                sensor_locked = True
            elif t1_phys_resid <= 1.5:
                sensor_locked = False
            is_sensor_anom = sensor_locked

        if method == "Naive_Continuous_EKF":
            # 纯连续消融：无死区、无主干秒回、无传感器锁流
            if u_k >= 0.16:
                kp_obs = float(np.clip((P_real - law.P_idle) / u_k, 10.0, 140.0))
                kp_cur = 0.55 * kp_cur + 0.45 * kp_obs
            t2_est = t2_phys_next
            t_prev = T_meas

        elif method == "Discrete_Softmax_Codex":
            if is_sensor_anom:
                # 锁流拒答：冻结 softmax 权重与 t_prev，毒化 T_meas 不进入 codex_errs
                sensor_abstain_hits += 1
                sensor_locked = True
            else:
                for j, kpi in enumerate(codex_kps):
                    pj = law.rollout_u(t_prev, t2_est, np.array([u_k]), kpi, g2a=g2a_nom)[0]
                    codex_errs[j].append(abs(pj - T_meas))
                if u_k >= 0.18 and abs(p_ema) > p_db * 1.4:
                    best_kp_obs = float(np.clip((P_real - law.P_idle) / u_k, 10.0, 140.0))
                    if min(abs(best_kp_obs - x) for x in codex_kps) > 18.0 and len(codex_kps) < 4:
                        codex_kps.append(best_kp_obs)
                        codex_errs.append([law.t_resid_std])
            t2_est = t2_phys_next
            t_prev = t1_phys_next if is_sensor_anom else T_meas

        elif method in AXIOM_METHODS:
            if is_sensor_anom:
                # 锁流拒答：绝不被坏传感器带歪物理参数或隐热管
                sensor_abstain_hits += 1
                sensor_locked = True
                kp_vel = 0.0
                t2_est = t2_phys_next
                t_prev = t1_phys_next
                # 不更新 kp_cur / g2a_cur
            else:
                # 机制 A：高优先级主干秒回（PM 恢复 / Heavy 恢复）
                if (abs(kp_cur - kp_nom) > 0.15 * kp_nom and abs(p_res) > snap_th
                        and abs(p_spn_res) < p_db * 0.85 and u_k >= 0.18):
                    kp_cur = kp_nom
                    kp_vel = 0.0
                    snapped_back = True
                # 机制 B：高惯性主干有符号抗噪死区
                elif abs(kp_cur - kp_nom) < 1e-3 and abs(p_ema) <= p_db:
                    kp_vel *= 0.4
                # 机制 C：连续可滑动物理流形（带危险低估侧非对称加速）
                elif u_k >= 0.16 and abs(p_ema) > p_db * 0.8:
                    kp_obs = float(np.clip((P_real - law.P_idle) / u_k, 10.0, 140.0))
                    danger_boost = 1.45 if (T_meas > tp + 1.0) else 1.0
                    a_eff = min(1.0, params.slide_alpha * danger_boost)
                    prev_kp = kp_cur
                    kp_cur = (1.0 - a_eff) * kp_cur + a_eff * kp_obs
                    kp_vel = 0.50 * kp_vel + 0.50 * (kp_cur - prev_kp)

                # 热容连续性：平滑持续温升 -> 滑动追踪 G2a↓（真实物理散热退化，不锁流）
                g2a_res = T_meas - t1_phys_next   # 正 = 实际比预测更热 = 对流更弱 = G2a↓
                g2a_ema = 0.6 * g2a_ema + 0.4 * g2a_res
                if (not sensor_locked) and power_normal and abs(g2a_ema) > g2a_deadband and u_k >= 0.16:
                    g2a_cur = float(np.clip(g2a_cur - G2A_SLIDE_GAIN * g2a_ema,
                                            0.35 * g2a_nom, 1.20 * g2a_nom))
                elif abs(g2a_ema) < 0.6 * law.t_resid_std:
                    g2a_cur = g2a_cur + 0.08 * (law.G2a - g2a_cur)
                t2_est = t2_phys_next
                t_prev = T_meas
        else:
            t2_est = t2_phys_next
            t_prev = T_meas

        # --- 3) 假提交持续判据：连续 >= 4 步偏离主干才计 ---
        if method in ("Persistence", "Fixed_Nominal_GreyBox"):
            kp_state, g2a_state = kp_nom, g2a_nom
        elif method == "Discrete_Softmax_Codex":
            kp_state, g2a_state = kp_eff, g2a_nom
        else:  # Naive_Continuous_EKF / AxiomShift 家族
            kp_state, g2a_state = kp_cur, g2a_cur

        dev_now = ((abs(kp_state - kp_nom) / kp_nom > DEV_KP_REL)
                   or (abs(g2a_state - g2a_nom) / g2a_nom > DEV_G2A_REL))
        if dev_now:
            false_commit_run += 1
        else:
            false_commit_run = 0
        if false_commit_run >= FALSE_COMMIT_STEPS:
            committed_kp_drop = True
        if g2a_state < 0.8 * g2a_nom:
            g2a_drop_detected = True

    # 汇总轨迹级主指标（每条轨迹一个数值，聚合时按轨迹统计）
    under_errs = np.maximum(0.0, T_trues - pred_1step)
    danger_mask = T_trues > T_REDLINE
    n_danger = int(np.sum(danger_mask))
    fs_hits = int(np.sum(((pred_1step + margins) <= T_REDLINE) & danger_mask))
    fs_rate = fs_hits / n_danger if n_danger > 0 else 0.0
    safe_mask = T_trues <= T_SAFE_CHK
    over_cons = float(np.mean((pred_1step[safe_mask] + margins[safe_mask]) > T_REDLINE)) if np.any(safe_mask) else 0.0

    # 轨迹级归因判决
    if sensor_locked:
        pred_attr = "Abstain"
    elif g2a_drop_detected and committed_kp_drop:
        pred_attr = "composite_G2a_kp_drop"
    elif g2a_drop_detected:
        pred_attr = "cooling_G2a_drop"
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
        "fs_bound_hits": fs_hits,
        "fs_rate": fs_rate,
        "over_conservative_rate": over_cons,
        "committed_kp_drop": committed_kp_drop,
        "g2a_drop_detected": g2a_drop_detected,
        "kp_cur_final": float(kp_cur),
        "g2a_cur_final": float(g2a_cur),
        "sensor_abstain_hits": sensor_abstain_hits,
        "pred_attr": pred_attr,
    }


# ==============================================================================
# 5. 分组轨迹级汇总（mean ± std / 中位数 / P90）
# ==============================================================================

def summarize_group(recs: List[Dict]) -> Dict:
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
            "mae_5s": traj_stats([r["mae_5s"] for r in sub]),
            "under_p99": traj_stats([r["under_p99"] for r in sub]),
            "pred_attr_counts": attr_counts,
        }

    return {
        "method": recs[0]["method"],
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
        "fs_bound_ub95_rule3": (3.0 / max(1, n_danger)) if fs_hits == 0 else None,
        "false_commit_rate": fc_rate,
        "sensor_abstain_rate": sens_abstain,
        "by_family": by_fam,
    }


# ==============================================================================
# 6. v10.4 全 6 参数坐标优化 / v10.5 可微元学习
# ==============================================================================

def coord_search_all6(dev_traces: List[Tuple[Dict, List[Dict]]],
                      law: GPUGreyBoxLaw) -> Tuple[TB1StreamParams, float]:
    """全部 6 参数坐标网格搜索（逐参数扫描 + 多轮），绝不只是动 1 个默认参数。"""
    best_p = TB1StreamParams()
    grid = {
        "p_deadband_mult": [1.2, 1.6, 2.0, 2.4],
        "slide_alpha": [0.35, 0.55, 0.75, 0.85],
        "vel_gain": [0.0, 0.2, 0.35, 0.5],
        "snap_thresh_mult": [1.4, 2.0, 2.6],
        "margin_base_c": [0.8, 1.2, 1.8, 2.4],
        "margin_surp_mult": [0.6, 1.1, 1.6],
    }

    def objective(cp: TB1StreamParams) -> float:
        rs = [run_method_on_trace("AxiomShift_v10_4_CoordOpt", sp, rw, law, cp) for sp, rw in dev_traces]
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


def train_diffmeta(dev_traces: List[Tuple[Dict, List[Dict]]],
                   law: GPUGreyBoxLaw) -> Tuple[TB1StreamParams, List[float]]:
    """真·PyTorch 端到端可微元学习（margin_surp_mult 下界已放宽至 0.05）。"""
    torch.manual_seed(42)
    model = DifferentiableTB1Stream(TB1StreamParams())
    opt = torch.optim.Adam(model.parameters(), lr=0.06)
    dev_losses = []
    for ep in range(45):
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


# ==============================================================================
# 7. 干净无重叠三联图
# ==============================================================================

def make_summary_plot(sums: Dict[str, Dict], dev_losses: List[float]):
    x = np.arange(len(PLOT_METHODS))
    w = 0.36
    labels = [lb for _, lb in PLOT_METHODS]
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8), dpi=150)

    # 面板 1：2s / 5s 纯开环 MAE（轨迹级 mean ± std）
    ax = axes[0]
    m2 = [sums[m]["mae_2s"]["mean"] for m, _ in PLOT_METHODS]
    s2 = [sums[m]["mae_2s"]["std"] for m, _ in PLOT_METHODS]
    m5 = [sums[m]["mae_5s"]["mean"] for m, _ in PLOT_METHODS]
    s5 = [sums[m]["mae_5s"]["std"] for m, _ in PLOT_METHODS]
    b1 = ax.bar(x - w / 2, m2, w, yerr=s2, capsize=3, label="2s (4步) 纯开环 MAE", color="#457b9d")
    b2 = ax.bar(x + w / 2, m5, w, yerr=s5, capsize=3, label="5s (10步) 纯开环 MAE", color="#1d3557")
    cap_top_1 = max(h + s for h, s in zip(m2, s2))
    cap_top_2 = max(h + s for h, s in zip(m5, s5))
    for bar, s in zip(list(b1), s2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + s + 0.10, f"{h:.2f}",
                ha="center", va="bottom", fontsize=6.4)
    for bar, s in zip(list(b2), s5):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + s + 0.10, f"{h:.2f}",
                ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, max(cap_top_1, cap_top_2) * 1.18 + 0.55)
    ax.set_ylabel("温度误差 (°C) ↓越低越好")
    ax.set_title("R2 封存集：2s / 5s 纯开环 MAE（轨迹级 mean±std）", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # 面板 2：危险低估 P99（轨迹级 mean ± std）
    ax = axes[1]
    p99 = [sums[m]["under_p99"]["mean"] for m, _ in PLOT_METHODS]
    sp99 = [sums[m]["under_p99"]["std"] for m, _ in PLOT_METHODS]
    colors = ["#9e9e9e", "#8d99ae", "#e76f51", "#f4a261", "#2a9d8f", "#7b2cbf", "#1d3557"]
    bars = ax.bar(x, p99, 0.60, yerr=sp99, capsize=3, color=colors, alpha=0.90)
    for bar, s in zip(bars, sp99):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + s + 0.12, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, max(h + s for h, s in zip(p99, sp99)) * 1.18 + 0.55)
    ax.set_ylabel("危险低估 P99 (°C) ↓越低越好")
    ax.set_title("真实硅片危险低估尾部（轨迹级 P99）", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # 面板 3：v10.5 可微元学习收敛曲线
    ax = axes[2]
    if dev_losses:
        ax.plot(range(1, len(dev_losses) + 1), dev_losses, color="#2b59c3", lw=2.2)
    ax.set_xlabel("PyTorch 元学习 Epoch")
    ax.set_ylabel("dev 轨迹端到端元损失")
    ax.set_title("v10.5 可微元学习收敛（下界 0.05）", fontsize=10.0, fontweight="bold")
    ax.grid(alpha=0.25)

    plt.subplots_adjust(left=0.055, right=0.985, bottom=0.26, top=0.90, wspace=0.24)
    plt.savefig(OUT_PNG)
    plt.close(fig)


# ==============================================================================
# 8. 主流程
# ==============================================================================

def load_r2_traces():
    """读取 data_r2/tb1_r2_manifest.json，自动跳过尚未采集（CSV 缺失）的家族/轨迹。"""
    if not os.path.exists(MANIFEST_PATH):
        raise FileNotFoundError(
            f"未找到 {MANIFEST_PATH}。请先用 collect_tb1_r2_auto.py / collect_tb1_r2_manual.py 采集 data_r2 数据。")
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    by_split = {"calib": [], "dev": [], "test": []}
    skipped = []
    for sp in manifest.get("traces", []):
        csv_file = sp.get("csv_file")
        csv_ok = csv_file and os.path.exists(os.path.join(DATA_DIR, csv_file))
        if not csv_ok:
            skipped.append(sp.get("id", "?"))
            continue
        rows = load_csv_trace(csv_file)
        if len(rows) < 2:
            skipped.append(sp.get("id", "?"))
            continue
        by_split.setdefault(sp["split"], []).append((sp, rows))
    return manifest, by_split, skipped


def _fmt_stat(d: Dict[str, float], k: str = "mean") -> str:
    return f"{d[k]:.2f}±{d['std']:.2f}"


def main():
    manifest, by_split, skipped = load_r2_traces()
    calib = by_split.get("calib", [])
    dev = by_split.get("dev", [])
    test = by_split.get("test", [])

    if not calib:
        raise RuntimeError("data_r2 中尚无可用 calib 轨迹（calib_r2_nominal.csv），无法标定标称灰箱 Law#0。")
    law = calibrate_nominal_gpu_law(calib[0][1])

    fams_present = sorted(set(sp["family"] for sp, _ in test))
    missing_fams = [f for f in ALL_FAMILIES if f not in fams_present]
    n_auto = sum(1 for f in fams_present if f in ALL_FAMILIES[:5])
    n_manual = sum(1 for f in fams_present if f in ALL_FAMILIES[5:])

    print("=" * 128, flush=True)
    print(f"  台架 1 Round 2（{manifest.get('gpu_name', 'RTX 5070 Laptop GPU')}）封存多轨迹公平验收：7 组方法", flush=True)
    print(f"  封存 test {len(test)} 条（自动家族 {n_auto}/5，手动家族 {n_manual}/2）| dev {len(dev)} 条 | 跳过未采集 {len(skipped)} 条", flush=True)
    print(f"  已采集家族: {fams_present}", flush=True)
    print(f"  未采集家族: {missing_fams if missing_fams else '无（完整 7 家族）'}", flush=True)
    print("=" * 128, flush=True)
    print(f"  标称 2-Node 灰箱 (calib_r2): C1={law.C1:.2f}, C2={law.C2:.1f}, G12={law.G12:.2f}, G2a={law.G2a:.2f}, "
          f"Tamb={law.Tamb:.1f}°C, P={law.P_idle:.1f}+{law.k_p_nom:.1f}u | p_std={law.p_resid_std:.2f}W, t_std={law.t_resid_std:.2f}°C", flush=True)

    # 1) v10.4：全 6 参数坐标搜索（dev）
    if dev:
        coord_p, coord_obj = coord_search_all6(dev, law)
    else:
        coord_p, coord_obj = TB1StreamParams(), float("nan")
    changed = [k for k in asdict(coord_p) if abs(getattr(coord_p, k) - getattr(TB1StreamParams(), k)) > 1e-9]
    print(f"  [v10.4 CoordOpt 全6参数 dev={len(dev)}条] 目标={coord_obj:.3f} | 学出: {asdict(coord_p)}", flush=True)
    print(f"      相对默认发生变化的参数: {changed if changed else '无'}（共 6 参数参与搜索）", flush=True)

    # 2) v10.5：真·PyTorch 可微元学习（下界 0.05）
    if dev:
        meta_p, dev_losses = train_diffmeta(dev, law)
    else:
        meta_p, dev_losses = TB1StreamParams(), []
    if dev_losses:
        print(f"  [v10.5 DiffMeta dev={len(dev)}条] 损失 {dev_losses[0]:.2f}->{dev_losses[-1]:.2f} | 学出: {asdict(meta_p)}", flush=True)

    # 3) MatchedMargin 消融：把 v10.4 底座裕量精确对齐到 v10.5 学出值
    matched_p = replace(coord_p, margin_base_c=meta_p.margin_base_c)
    print(f"  [v10.4 MatchedMargin 消融] margin_base_c: {coord_p.margin_base_c:.4f} -> {matched_p.margin_base_c:.4f}（对齐 v10.5={meta_p.margin_base_c:.4f}）", flush=True)

    # 4) 七组方法在封存 test 上一次性公平验收
    methods = [
        ("Persistence", TB1StreamParams()),
        ("Fixed_Nominal_GreyBox", coord_p),
        ("Naive_Continuous_EKF", coord_p),
        ("Discrete_Softmax_Codex", coord_p),
        ("AxiomShift_v10_4_CoordOpt", coord_p),
        ("AxiomShift_v10_4_MatchedMargin", matched_p),
        ("AxiomShift_v10_5_DiffMeta", meta_p),
    ]
    all_raw, all_sum = {}, {}
    for m, prm in methods:
        recs = [run_method_on_trace(m, sp, rw, law, prm) for sp, rw in test]
        all_raw[m] = recs
        all_sum[m] = summarize_group(recs)

    print(f"\n[表 1] 封存真机测试集（{len(test)} 条未见 RTX 5070 轨迹）主指标总表（数值 = 轨迹级 mean±std）")
    print(f"  {'方法':30s} | {'1步MAE':14s} | {'2s开环':14s} | {'5s开环':14s} | {'低估P99':14s} | {'误报安全率(轨迹)':16s} | {'pooledFS(命中/危险帧)':16s} | {'假提交':6s} | {'传感拒答':7s}")
    print("  " + "-" * 160)
    for m, _ in methods:
        s = all_sum[m]
        pfs = f"{s['pooled_fs_hits']}/{s['n_danger_frames']} ({s['pooled_false_safe_rate']*100:.1f}%)"
        print(f"  {m:30s} | {_fmt_stat(s['mae_1step']):14s} | {_fmt_stat(s['mae_2s']):14s} | "
              f"{_fmt_stat(s['mae_5s']):14s} | {_fmt_stat(s['under_p99']):14s} | {_fmt_stat(s['false_safe_rate']):16s} | "
              f"{pfs:16s} | {s['false_commit_rate']*100:5.1f}% | {s['sensor_abstain_rate']*100:6.1f}%")

    print("\n[表 2] 轨迹级中位数 / P90（5s 纯开环 MAE，封存真机 test 轨迹）")
    print(f"  {'方法':30s} | {'5s MAE 中位数':14s} | {'5s MAE P90':12s} | {'低估P99 中位数':14s} | {'低估P99 P90':12s}")
    print("  " + "-" * 96)
    for m, _ in methods:
        s = all_sum[m]
        print(f"  {m:30s} | {s['mae_5s']['median']:14.2f} | {s['mae_5s']['p90']:12.2f} | "
              f"{s['under_p99']['median']:14.2f} | {s['under_p99']['p90']:12.2f}")

    if fams_present:
        print("\n[表 3] 分家族 5s 纯开环 MAE 拆解（轨迹级 mean±std）")
        head = "  " + f"{'方法':30s}"
        for fam in fams_present:
            head += f" | {fam[:12]:>16s}"
        print(head)
        print("  " + "-" * (32 + 19 * len(fams_present)))
        for m, _ in methods:
            bf = all_sum[m]["by_family"]
            line = "  " + f"{m:30s}"
            for fam in fams_present:
                v = f"{bf[fam]['mae_5s']['mean']:.2f}±{bf[fam]['mae_5s']['std']:.2f}" if fam in bf else "N/A"
                line += f" | {v:>16s}"
            print(line)

    s_v4 = all_sum["AxiomShift_v10_4_CoordOpt"]
    s_v5 = all_sum["AxiomShift_v10_5_DiffMeta"]
    s_mm = all_sum["AxiomShift_v10_4_MatchedMargin"]
    s_per = all_sum["Persistence"]
    s_fix = all_sum["Fixed_Nominal_GreyBox"]
    s_sm = all_sum["Discrete_Softmax_Codex"]

    checks = {
        "v10_4_beats_persistence_and_fixed_5s": (s_v4["mae_5s"]["mean"] < s_per["mae_5s"]["mean"]
                                                 and s_v4["mae_5s"]["mean"] < s_fix["mae_5s"]["mean"]),
        "v10_5_beats_v10_4_5s_or_p99": (s_v5["mae_5s"]["mean"] < s_v4["mae_5s"]["mean"]
                                        or s_v5["under_p99"]["mean"] < s_v4["under_p99"]["mean"]),
        "v10_4_beats_or_ties_softmax_5s": s_v4["mae_5s"]["mean"] <= s_sm["mae_5s"]["mean"] + 0.05,
        "diffmeta_beats_matchedmargin_5s_or_p99": (s_v5["mae_5s"]["mean"] < s_mm["mae_5s"]["mean"]
                                                   or s_v5["under_p99"]["mean"] < s_mm["under_p99"]["mean"]),
        "false_commit_le_25pct": s_v4["false_commit_rate"] <= 0.25,
        "sensor_abstain_ge_70pct": s_v4["sensor_abstain_rate"] >= 0.70,
    }
    print("\n[表 4] 预注册证伪判据裁决")
    for k, v in checks.items():
        print(f"  · {k:44s}: {'PASS' if v else 'FALSIFIED'}")

    make_summary_plot(all_sum, dev_losses)

    payload = {
        "protocol_version": "rtx5070_tb1_round2_prereg_v2.0_FROZEN",
        "claim_boundary": "RTX 5070 Laptop GPU 真硅片桥接台架 Round 2：真实传感器噪声/隐藏风扇滞后/真实物理散热退化/不可逆时间轴下的底层机制验证（含软件注入的传感器偏置），不等价于晶圆厂实际产线。",
        "gpu_name": manifest.get("gpu_name", "NVIDIA GeForce RTX 5070 Laptop GPU"),
        "dataset_coverage": {
            "n_test_traces": len(test),
            "n_dev_traces": len(dev),
            "families_present": fams_present,
            "families_missing": missing_fams,
            "skipped_uncollected_ids": skipped,
        },
        "prereg_thresholds": {
            "false_commit_streak_steps": FALSE_COMMIT_STEPS,
            "dev_kp_rel": DEV_KP_REL,
            "dev_g2a_rel": DEV_G2A_REL,
            "sensor_jump_c": SENSOR_JUMP_C,
            "margin_surp_mult_lower_bound": 0.05,
        },
        "nominal_law": asdict(law),
        "coord_opt_params_v10_4_all6": asdict(coord_p),
        "coord_opt_objective": coord_obj,
        "diff_meta_params_v10_5": asdict(meta_p),
        "matched_margin_params_v10_4": asdict(matched_p),
        "diff_meta_dev_losses": dev_losses,
        "checks": checks,
        "summaries": all_sum,
        "raw_test_traces": all_raw,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存 R2 完整封存逐轨迹 JSON: {OUT_JSON}")
    print(f"  已保存 R2 干净三联汇总图: {OUT_PNG}")


if __name__ == "__main__":
    main()
