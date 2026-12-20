"""
rtx5070_greybox_v2.py
真实 RTX 5070 平滑数据盲考（v8.1）：加入“功耗传感器一阶滞后”与“EKF 慢时间尺度散热约束”

严格按时间切分（前 60s 训练 / 后 40s 严格留出测试，零打散泄漏）：
  1. 1-Node 教科书白箱 RC
  2. 2-Node 物理灰箱 + 传感器滞后 τ_p + 雅可比 95% 置信区间
  3. 2-Node 慢尺度 EKF（约束隐藏风扇电导 G2a 只能按秒级平滑变化，不再把快噪声错怪给散热）
  4. 纯黑盒神经网络（标准 Adam + 历史特征强基线）
"""

import csv
import math
import os
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import least_squares
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
CSV_PATH = os.path.join(DIR, "rtx5070_smooth_thermal_log.csv")
OUT_PNG = os.path.join(DIR, "rtx5070_smooth_v8_1.png")

torch.manual_seed(42)
np.random.seed(42)


def softplus_np(x: float) -> float:
    return math.log1p(math.exp(x)) if x < 20.0 else x


def load_data(path: str):
    ts, temps, pwrs, phases = [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts.append(float(row["time_s"]))
            temps.append(float(row["temp_c"]))
            pwrs.append(float(row["power_w"]))
            phases.append(row["phase"])
    t = np.array(ts, dtype=np.float64)
    T = np.array(temps, dtype=np.float64)
    P = np.array(pwrs, dtype=np.float64)
    split = next(i for i, p in enumerate(phases) if p.startswith("test_"))
    return t, T, P, phases, split


def eval_metrics(T_true: np.ndarray, T_pred: np.ndarray) -> Dict[str, float]:
    err = T_true - T_pred
    abs_err = np.abs(err)
    return {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "p95": float(np.percentile(abs_err, 95)),
        "max_err": float(np.max(abs_err)),
        "peak_under": float(np.max(T_true) - np.max(T_pred)),
    }


def filter_power_lag(P: np.ndarray, dt: np.ndarray, tau_p: float) -> np.ndarray:
    """一阶传感器滞后/平滑环节：模拟 PMIC 功耗读数与芯片实际发热之间的微秒/亚秒级平滑差。"""
    if tau_p <= 0.02:
        return P.copy()
    out = np.empty_like(P)
    out[0] = P[0]
    for k in range(len(dt)):
        alpha = 1.0 - math.exp(-dt[k] / tau_p)
        out[k + 1] = out[k] + alpha * (P[k + 1] - out[k])
    return out


# ==============================================================================
# 1. 教科书 1-Node RC 白箱
# ==============================================================================

def rollout_1rc(params: np.ndarray, P: np.ndarray, dt: np.ndarray, T0: float) -> np.ndarray:
    C1, G1, Tamb = params
    out = np.empty(len(P), dtype=np.float64)
    T = T0
    out[0] = T
    for k in range(len(dt)):
        p_mid = 0.5 * (P[k] + P[k + 1])
        T_eq = Tamb + p_mid / G1
        T = T_eq + (T - T_eq) * math.exp(-(G1 / C1) * dt[k])
        out[k + 1] = T
    return out


def fit_1rc(P_tr: np.ndarray, dt_tr: np.ndarray, T_tr: np.ndarray) -> np.ndarray:
    res = least_squares(
        lambda p: rollout_1rc(p, P_tr, dt_tr, T_tr[0]) - T_tr,
        x0=np.array([10.0, 2.0, 38.0]),
        bounds=([0.5, 0.1, 20.0], [500.0, 20.0, 50.0]),
        method="trf",
    )
    return res.x


# ==============================================================================
# 2. 2-Node 结构化灰箱 + 传感器滞后 τ_p + 雅可比 95% 区间
# ==============================================================================

def rollout_2rc_lag(params: np.ndarray, P: np.ndarray, dt: np.ndarray, T1_0: float, T2_0: float) -> Tuple[np.ndarray, np.ndarray]:
    C1, C2, G12, G20, Gfan, Tfan0, Tamb, tau_p = params
    P_eff = filter_power_lag(P, dt, tau_p)
    t1s = np.empty(len(P), dtype=np.float64)
    t2s = np.empty(len(P), dtype=np.float64)
    T1, T2 = T1_0, T2_0
    t1s[0], t2s[0] = T1, T2
    for k in range(len(dt)):
        p_mid = 0.5 * (P_eff[k] + P_eff[k + 1])
        h = 0.5 * dt[k]
        for _ in range(2):
            G2a = G20 + Gfan * softplus_np((T2 - Tfan0) / 5.0)
            d1 = (p_mid - G12 * (T1 - T2)) / C1
            d2 = (G12 * (T1 - T2) - G2a * (T2 - Tamb)) / C2
            T1_m, T2_m = T1 + 0.5 * h * d1, T2 + 0.5 * h * d2
            G2a_m = G20 + Gfan * softplus_np((T2_m - Tfan0) / 5.0)
            d1_m = (p_mid - G12 * (T1_m - T2_m)) / C1
            d2_m = (G12 * (T1_m - T2_m) - G2a_m * (T2_m - Tamb)) / C2
            T1 += h * d1_m
            T2 += h * d2_m
        t1s[k + 1], t2s[k + 1] = T1, T2
    return t1s, t2s


def fit_2rc_lag(P_tr: np.ndarray, dt_tr: np.ndarray, T_tr: np.ndarray) -> np.ndarray:
    T1_0 = T_tr[0]
    lb = np.array([0.8, 10.0, 0.5, 0.2, 0.0, 44.0, 20.0, 0.0])
    ub = np.array([60.0, 500.0, 20.0, 12.0, 4.0, 70.0, 48.0, 1.5])
    best = None
    inits = [
        np.array([4.0, 45.0, 3.5, 1.8, 0.3, 52.0, 38.0, 0.25]),
        np.array([8.0, 90.0, 4.5, 2.2, 0.6, 56.0, 36.0, 0.40]),
        np.array([2.5, 25.0, 2.8, 1.5, 0.1, 50.0, 40.0, 0.10]),
    ]
    for x0 in inits:
        def resid(p):
            t2_init = T1_0 - P_tr[0] / p[2]
            t1_p, _ = rollout_2rc_lag(p, P_tr, dt_tr, T1_0, t2_init)
            return t1_p - T_tr
        res = least_squares(resid, x0=x0, bounds=(lb, ub), method="trf", max_nfev=400)
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def predict_2rc_with_ci(params: np.ndarray, P_all: np.ndarray, dt_all: np.ndarray, T_all: np.ndarray, split: int):
    T1_0 = T_all[0]
    t2_0 = T1_0 - P_all[0] / params[2]
    t1_all, t2_all = rollout_2rc_lag(params, P_all, dt_all, T1_0, t2_0)

    J_all = np.zeros((len(T_all), len(params)), dtype=np.float64)
    for j in range(len(params)):
        eps = max(1e-4, abs(params[j]) * 1e-3)
        p_hi = params.copy(); p_hi[j] += eps
        p_lo = params.copy(); p_lo[j] = max(0.0, p_lo[j] - eps)
        if p_hi[j] == p_lo[j]:
            continue
        f_hi, _ = rollout_2rc_lag(p_hi, P_all, dt_all, T1_0, T1_0 - P_all[0] / p_hi[2])
        f_lo, _ = rollout_2rc_lag(p_lo, P_all, dt_all, T1_0, T1_0 - P_all[0] / p_lo[2])
        J_all[:, j] = (f_hi - f_lo) / (p_hi[j] - p_lo[j])

    resid_tr = t1_all[:split] - T_all[:split]
    sigma2 = float(np.mean(resid_tr ** 2))
    J_tr = J_all[:split]
    cov_p = (4.0 * sigma2) * np.linalg.inv(J_tr.T @ J_tr + 1e-3 * np.eye(len(params)))
    var_param = np.maximum(0.0, np.sum((J_all @ cov_p) * J_all, axis=1))
    std_pred = np.sqrt(sigma2 + var_param)
    return t1_all, t2_all, std_pred


# ==============================================================================
# 3. 慢时间尺度约束的 2-Node EKF（物理约束：风扇散热只能按秒级缓慢变化）
# ==============================================================================

def run_slow_ekf(params_2rc: np.ndarray, P: np.ndarray, dt: np.ndarray, T_obs: np.ndarray, split: int):
    C1, C2, G12, G20, _, _, Tamb, tau_p = params_2rc
    P_eff = filter_power_lag(P, dt, tau_p)

    x = np.array([T_obs[0], T_obs[0] - P_eff[0] / G12, math.log(G20)], dtype=np.float64)
    P_cov = np.diag([0.5, 4.0, 0.04])
    # 关键改进：Q_logG 从 0.0025 降到 2e-5（缩小 125 倍）！风扇/灰尘是慢变量，绝不允许半秒乱跳
    Q = np.diag([0.04, 0.02, 2e-5])
    R = np.array([[0.60]])
    H = np.array([[1.0, 0.0, 0.0]])

    def f_step(state, p_mid, h):
        T1, T2, lg = state
        G2a = math.exp(np.clip(lg, -1.5, 2.5))
        d1 = (p_mid - G12 * (T1 - T2)) / C1
        d2 = (G12 * (T1 - T2) - G2a * (T2 - Tamb)) / C2
        return np.array([T1 + d1 * h, T2 + d2 * h, lg])

    def jac_F(state, h):
        _, T2, lg = state
        G2a = math.exp(np.clip(lg, -1.5, 2.5))
        return np.array([
            [1.0 - h * G12 / C1, h * G12 / C1, 0.0],
            [h * G12 / C2, 1.0 - h * (G12 + G2a) / C2, -h * G2a * (T2 - Tamb) / C2],
            [0.0, 0.0, 1.0],
        ])

    G2a_est = [math.exp(x[2])]
    pred_4s_err = []
    ekf_open_test = None

    for k in range(len(dt)):
        p_mid = 0.5 * (P_eff[k] + P_eff[k + 1])
        if k >= split and k + 16 < len(T_obs):
            xs = x.copy()
            for j in range(16):
                xs = f_step(xs, 0.5 * (P_eff[k + j] + P_eff[k + j + 1]), dt[k + j])
            pred_4s_err.append(abs(T_obs[k + 16] - xs[0]))

        if k == split:
            xs = x.copy()
            tr = [xs[0]]
            for j in range(split, len(dt)):
                xs = f_step(xs, 0.5 * (P_eff[j] + P_eff[j + 1]), dt[j])
                tr.append(xs[0])
            ekf_open_test = np.array(tr)

        F_mat = jac_F(x, dt[k])
        x_pred = f_step(x, p_mid, dt[k])
        P_pred = F_mat @ P_cov @ F_mat.T + Q

        y = T_obs[k + 1] - x_pred[0]
        S_inn = (H @ P_pred @ H.T + R)[0, 0]
        K = (P_pred @ H.T) / S_inn
        x = x_pred + K[:, 0] * y
        x[2] = float(np.clip(x[2], -1.0, 2.2))
        P_cov = (np.eye(3) - K @ H) @ P_pred
        G2a_est.append(math.exp(x[2]))

    return {
        "G2a_est": np.array(G2a_est),
        "ekf_open_test": ekf_open_test,
        "mae_4s": float(np.mean(pred_4s_err)),
    }


# ==============================================================================
# 4. 纯黑盒神经网络对照（标准 Adam + 滞后特征）
# ==============================================================================

class BlackBoxThermalNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_and_eval_nn(T: np.ndarray, P: np.ndarray, dt: np.ndarray, split: int):
    X_tr, Y_tr = [], []
    for k in range(1, split - 1):
        X_tr.append([(T[k] - 60.0) / 15.0, (T[k - 1] - 60.0) / 15.0, (P[k] - 35.0) / 20.0, (P[k - 1] - 35.0) / 20.0])
        Y_tr.append((T[k + 1] - T[k]) / dt[k])
    X_tr = torch.tensor(X_tr, dtype=torch.float32)
    Y_tr = torch.tensor(Y_tr, dtype=torch.float32)

    model = BlackBoxThermalNN()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(1000):
        opt.zero_grad()
        loss = F.mse_loss(model(X_tr), Y_tr)
        loss.backward(); opt.step()

    @torch.no_grad()
    def rollout_from(start_k: int, steps: int) -> np.ndarray:
        t_cur, t_prev = float(T[start_k]), float(T[max(0, start_k - 1)])
        preds = [t_cur]
        for j in range(steps):
            k = start_k + j
            inp = torch.tensor([[(t_cur - 60.0) / 15.0, (t_prev - 60.0) / 15.0,
                                 (P[k] - 35.0) / 20.0, (P[max(0, k - 1)] - 35.0) / 20.0]], dtype=torch.float32)
            dT = float(model(inp).item())
            t_next = float(np.clip(t_cur + dT * dt[k], 20.0, 120.0))
            t_prev, t_cur = t_cur, t_next
            preds.append(t_cur)
        return np.array(preds)

    nn_open_test = rollout_from(split, len(T) - 1 - split)
    errs_4s = [abs(T[k + 16] - rollout_from(k, 16)[-1]) for k in range(split, len(T) - 16)]
    return nn_open_test, float(np.mean(errs_4s))


def eval_2rc_4s(params_2rc: np.ndarray, P: np.ndarray, dt: np.ndarray, T: np.ndarray, T2_all: np.ndarray, split: int):
    errs_4s = []
    for k in range(split, len(T) - 16):
        t1_p, _ = rollout_2rc_lag(params_2rc, P[k:k + 17], dt[k:k + 16], T[k], T2_all[k])
        errs_4s.append(abs(T[k + 16] - t1_p[-1]))
    return float(np.mean(errs_4s))


def main():
    t, T, P, phases, split = load_data(CSV_PATH)
    dt = np.diff(t)

    print("=" * 92)
    print(f"  AxiomShift v8.1 · 真实 RTX 5070 平滑数据盲考（总帧={len(t)}, 训练=0..{split-1}, 留出测试={split}..{len(t)-1}）")
    print("=" * 92)

    p1 = fit_1rc(P[:split], dt[:split - 1], T[:split])
    T_1rc_test = rollout_1rc(p1, P[split:], dt[split:], T[split])

    p2 = fit_2rc_lag(P[:split], dt[:split - 1], T[:split])
    C1, C2, G12, G20, Gfan, Tfan0, Tamb, tau_p = p2
    T_2rc_all, T2_all, std_2rc = predict_2rc_with_ci(p2, P, dt, T, split)
    T_2rc_test, _ = rollout_2rc_lag(p2, P[split:], dt[split:], T[split], T2_all[split])
    mae4_2rc = eval_2rc_4s(p2, P, dt, T, T2_all, split)

    ekf = run_slow_ekf(p2, P, dt, T, split)
    T_nn_test, mae4_nn = fit_and_eval_nn(T, P, dt, split)

    print("\n[1] 平滑真硅片数据辨识出的物理参数：")
    print(f"  · 1-Node 教科书 RC : C1={p1[0]:.2f} J/°C | G1={p1[1]:.2f} W/°C (τ={p1[0]/p1[1]:.1f}s) | Tamb={p1[2]:.1f}°C")
    print(f"  · 2-Node 灰箱+滞后 : C1(硅片)={C1:.2f} J/°C | C2(热管)={C2:.1f} J/°C | G12(界面)={G12:.2f} W/°C")
    print(f"                       G20(基础散热)={G20:.2f} W/°C | Gfan(隐风扇)={Gfan:.3f} (拐点 {Tfan0:.1f}°C)")
    print(f"                       Tamb={Tamb:.1f}°C | 传感器滞后 τ_p={tau_p:.2f}s | 快τ={C1/G12:.2f}s, 慢τ={C2/G20:.1f}s")
    print(f"  · 慢尺度 EKF 反演隐散热 G2a(t) 范围: {ekf['G2a_est'].min():.2f} ~ {ekf['G2a_est'].max():.2f} W/°C（平滑无毛刺！）")

    T_test = T[split:]
    m_1rc = eval_metrics(T_test, T_1rc_test)
    m_2rc = eval_metrics(T_test, T_2rc_test)
    m_ekf = eval_metrics(T_test, ekf["ekf_open_test"])
    m_nn = eval_metrics(T_test, T_nn_test)

    lo95 = T_2rc_all[split:] - 1.96 * std_2rc[split:]
    hi95 = T_2rc_all[split:] + 1.96 * std_2rc[split:]
    cov95 = 100.0 * float(np.mean((T_test >= lo95) & (T_test <= hi95)))

    print("\n[2] 严格留出 40 秒测试段（160 步纯开环，仅输入真实功耗 P(t)）盲考对比：")
    print(f"  {'模型':26s} | {'MAE(°C)':8s} | {'RMSE(°C)':8s} | {'P95(°C)':8s} | {'最大误差':8s} | {'峰值低估':8s} | {'4s前瞻MAE':9s}")
    print("  " + "-" * 90)
    print(f"  {'1-Node 教科书 RC 白箱':23s} | {m_1rc['mae']:8.2f} | {m_1rc['rmse']:8.2f} | {m_1rc['p95']:8.2f} | {m_1rc['max_err']:8.2f} | {m_1rc['peak_under']:+8.2f} | {'--':>9s}")
    print(f"  {'2-Node 灰箱+滞后 (v8.1)':23s} | {m_2rc['mae']:8.2f} | {m_2rc['rmse']:8.2f} | {m_2rc['p95']:8.2f} | {m_2rc['max_err']:8.2f} | {m_2rc['peak_under']:+8.2f} | {mae4_2rc:9.2f}")
    print(f"  {'2-Node 慢尺度 EKF':24s} | {m_ekf['mae']:8.2f} | {m_ekf['rmse']:8.2f} | {m_ekf['p95']:8.2f} | {m_ekf['max_err']:8.2f} | {m_ekf['peak_under']:+8.2f} | {ekf['mae_4s']:9.2f}")
    print(f"  {'纯黑盒神经 (Adam+滞后特征)':21s} | {m_nn['mae']:8.2f} | {m_nn['rmse']:8.2f} | {m_nn['p95']:8.2f} | {m_nn['max_err']:8.2f} | {m_nn['peak_under']:+8.2f} | {mae4_nn:9.2f}")
    print(f"\n  · 2-Node 灰箱 95% 预测区间在 40s 留出测试段的实测覆盖率: {cov95:.1f}%（平均半宽 ±{1.96*std_2rc[split:].mean():.2f}°C）")

    # 诊断三联图
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), dpi=140)
    t_split = t[split]

    ax = axes[0]
    ax.axvline(t_split, color="#444", ls="--", lw=1.4, label=f"训练/测试切分 ({t_split:.0f}s)")
    ax.fill_between(t, T_2rc_all - 1.96 * std_2rc, T_2rc_all + 1.96 * std_2rc, color="#2a9d8f", alpha=0.18, label=f"灰箱 95% 区间 (测试覆盖 {cov95:.0f}%)")
    ax.plot(t, T, color="#1d3557", lw=2.2, label="真实 RTX 5070 结温 T1")
    ax.plot(t, T_2rc_all, color="#2a9d8f", lw=1.8, label="2-Node 灰箱全程开环")
    ax.plot(t, T2_all, color="#e9c46a", lw=1.7, ls=":", label="反演的隐藏热管温度 T2")
    ax.set_title("平滑真实 RTX 5070：100s 全程开环与隐热管反演", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("温度 (°C)")
    ax.legend(fontsize=7.6, loc="lower right"); ax.grid(alpha=0.25)

    ax = axes[1]
    t_te = t[split:]
    ax.plot(t_te, T_test, color="#1d3557", lw=2.5, label="真实 RTX 5070 结温")
    ax.plot(t_te, T_1rc_test, color="#9e9e9e", lw=1.6, ls="--", label=f"1-Node 教科书 RC (MAE={m_1rc['mae']:.2f}°C)")
    ax.plot(t_te, T_2rc_test, color="#2a9d8f", lw=2.3, label=f"2-Node 灰箱+滞后 (MAE={m_2rc['mae']:.2f}°C)")
    ax.plot(t_te, ekf["ekf_open_test"], color="#f4a261", lw=1.9, ls="-.", label=f"2-Node 慢尺度 EKF (MAE={m_ekf['mae']:.2f}°C)")
    ax.plot(t_te, T_nn_test, color="#e76f51", lw=1.8, ls=":", label=f"纯黑盒神经 Adam (MAE={m_nn['mae']:.2f}°C)")
    ax.set_title("留出 40s 测试段：仅输真实功耗 P(t) 纯开环盲考", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("GPU 结温 (°C)")
    ax.legend(fontsize=7.6, loc="lower left"); ax.grid(alpha=0.25)

    ax = axes[2]
    ax.axvline(t_split, color="#444", ls="--", lw=1.2)
    ax.plot(t, P, color="#457b9d", lw=1.4, alpha=0.65, label="真实 GPU 功耗 P(t) [左轴]")
    ax.set_ylabel("功耗 (W)", color="#457b9d"); ax.set_xlabel("时间 (s)")
    ax2 = ax.twinx()
    ax2.plot(t, ekf["G2a_est"], color="#e76f51", lw=2.4, label="慢尺度 EKF 反演隐散热 G2a(t) [右轴]")
    ax2.set_ylabel("有效散热电导 G2a (W/°C)", color="#c0392b")
    ax.set_title("慢尺度 EKF：平滑反演隐藏笔记本风扇散热曲线", fontsize=10.5, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left"); ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"\n  🎨 平滑版 RTX 5070 诊断三联图已保存: {OUT_PNG}")


if __name__ == "__main__":
    main()
