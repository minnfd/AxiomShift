"""纯 AxiomShift 单文件最小实现：只用 2-Node 灰箱物理 + 双层安全裕量 + 连续流形 + 传感锁流。"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
DATA = Path(__file__).resolve().parent / "data_r2"
DT, T_REDLINE, T_SAFE_CHK = 0.50, 66.0, 63.0          # 采样周期、红线、安全核对线
FALSE_COMMIT_STEPS, DEV_KP_REL, DEV_G2A_REL = 4, 0.15, 0.25
SENSOR_JUMP_C, G2A_SLIDE_GAIN, G2A_DEADBAND_MULT = 3.0, 0.04, 1.35
# 核心设计：双层安全裕量（MatchedMargin 最佳平衡）
# 第一层 BASE：v10.5 学出的 1.424°C，管住稳态底噪与模型偏差；
# 第二层 SURPRISE：保留 v10.4 的 0.60，不缩到 v10.5 的 0.22，专门管突发 OOD 冲击；
# 只调底层而缩掉惊奇层，稳态很省但一遇突变就漏报，两层合起来才兼顾不漏报与不过保守。
MARGIN_BASE_C, MARGIN_SURP_MULT = 1.424, 0.60
# safety_margin = MARGIN_BASE_C + MARGIN_SURP_MULT * surprise_ema; T_upper = T_pred + safety_margin
# 连续可滑动流形（纯 v10.4 主干，无速度前瞻、无参数搜索、无神经网络）
P_DEADBAND_MULT, SLIDE_ALPHA, SNAP_THRESH_MULT, DANGER_BOOST = 1.6, 0.35, 2.0, 1.45


def load_trace(csv_name):
    """读一条真机轨迹，列名与 tb1_r2_benchmark.py 完全一致。"""
    with (DATA / csv_name).open("r", encoding="utf-8") as f:
        return [{k: float(r[k]) for k in ("u", "P_real", "T_true", "T_meas")}
                for r in csv.DictReader(f)]


def step_t(law, t1, t2, P, g2a=None):
    """2-Node 能量守恒半隐式积分：每步分两个半步更新芯片 T1 与外壳 T2。"""
    ga = law["G2a"] if g2a is None else g2a
    for _ in range(2):
        d1, d2 = (P - law["G12"] * (t1 - t2)) / law["C1"], (law["G12"] * (t1 - t2) - ga * (t2 - law["Tamb"])) / law["C2"]
        t1, t2 = t1 + 0.5 * DT * d1, t2 + 0.5 * DT * d2
    return t1, t2


def rollout(law, t1, t2, us, kp, g2a=None):
    """沿已知未来指令序列纯开环推演，返回每一步的芯片温度。"""
    out = []
    for u in us:
        t1, t2 = step_t(law, t1, t2, law["P_idle"] + kp * float(u), g2a=g2a)
        out.append(t1)
    return out


def calibrate(rows):
    """只用 calib_r2_nominal.csv 标定功率斜率与 2-Node 热阻网络。"""
    us = np.array([r["u"] for r in rows])
    Ps = np.array([r["P_real"] for r in rows])
    Ts = np.array([r["T_meas"] for r in rows])
    p_idle, k_p_nom = np.linalg.lstsq(np.vstack([np.ones_like(us), us]).T, Ps, rcond=None)[0]
    p_idle, k_p_nom = float(np.clip(p_idle, 8.0, 26.0)), float(np.clip(k_p_nom, 30.0, 140.0))
    p_std = max(1.5, float(np.std(Ps - (p_idle + k_p_nom * us))))

    def resid(x):
        C1, C2, G12, G2a, Tamb = x
        t1, t2 = Ts[0], max(Tamb, Ts[0] - Ps[0] / G12)
        out = []
        for pk in Ps:
            for _ in range(2):
                d1, d2 = (pk - G12 * (t1 - t2)) / C1, (G12 * (t1 - t2) - G2a * (t2 - Tamb)) / C2
                t1, t2 = t1 + 0.5 * DT * d1, t2 + 0.5 * DT * d2
            out.append(t1)
        return np.array(out) - Ts

    sol = least_squares(resid, x0=[2.2, 45.0, 3.0, 2.5, 42.0],
                        bounds=([0.8, 12.0, 0.8, 0.6, 30.0], [25.0, 180.0, 12.0, 8.0, 49.0]),
                        method="trf", max_nfev=180)
    return dict(zip(("C1", "C2", "G12", "G2a", "Tamb"), [float(v) for v in sol.x]),
                P_idle=p_idle, k_p_nom=k_p_nom, p_std=p_std,
                t_std=max(0.5, float(np.sqrt(np.mean(sol.fun ** 2)))))


def run_trace(rows, law):
    """一条轨迹上严格因果运行纯 AxiomShift，按轨迹汇总指标。"""
    n = len(rows)
    T_true = np.array([r["T_true"] for r in rows])
    T_meas = np.array([r["T_meas"] for r in rows])
    us = np.array([r["u"] for r in rows])
    Ps = np.array([r["P_real"] for r in rows])

    kp_nom, g2a_nom = law["k_p_nom"], law["G2a"]
    p_db, snap_th = P_DEADBAND_MULT * law["p_std"], SNAP_THRESH_MULT * law["p_std"]
    g2a_db = max(1.0, G2A_DEADBAND_MULT * law["t_std"])
    kp_cur, g2a_cur = kp_nom, g2a_nom
    p_ema = t_err_ema = p_res_abs_ema = g2a_ema = 0.0
    t2 = max(law["Tamb"], rows[0]["T_meas"] - rows[0]["P_real"] / law["G12"])
    t_prev = rows[0]["T_meas"]
    sensor_locked, false_run, committed = False, 0, False
    pred, margins = np.zeros(n), np.zeros(n)
    pred[0], margins[0] = rows[0]["T_meas"], MARGIN_BASE_C
    ol2, ol5 = [], []

    for k in range(1, n):
        u_k, P_k, Tm = float(us[k]), float(Ps[k]), float(T_meas[k])
        # 1) 因果预测：当步 + 2s(4步)/5s(10步) 纯开环（未来 u 为已知规划量）
        tp = rollout(law, t_prev, t2, [u_k], kp_cur, g2a_cur)[0]
        surprise = max(0.0, t_err_ema - 0.8 * law["t_std"])
        pred[k], margins[k] = tp, MARGIN_BASE_C + min(4.0, MARGIN_SURP_MULT * surprise)
        for H, bag in ((4, ol2), (10, ol5)):
            if k + H <= n:
                bag.append(float(np.mean(np.abs(np.array(
                    rollout(law, t_prev, t2, us[k:k + H], kp_cur, g2a_cur)) - T_true[k:k + H]))))

        # 2) 观测当步后更新状态
        t1_phys, t2_phys = step_t(law, t_prev, t2, P_k, g2a_cur)
        p_res, p_spn = P_k - (law["P_idle"] + kp_cur * u_k), P_k - (law["P_idle"] + kp_nom * u_k)
        p_ema = 0.55 * p_ema + 0.45 * p_res
        p_res_abs_ema = 0.55 * p_res_abs_ema + 0.45 * abs(p_res)
        t_err_ema = 0.55 * t_err_ema + 0.45 * abs(tp - Tm)
        power_normal = p_res_abs_ema < p_db * 1.2
        dT_meas = Tm - float(T_meas[k - 1])
        dT_phys = t1_phys - t_prev
        # 传感器锁流：必须先观测到真实温度瞬跳 > 3.0°C，且物理温变 dT_phys 无法解释该跳变（抵消机壳稳态漂移）；锁存后不自动解锁
        if (not sensor_locked and power_normal and abs(p_res) < p_db * 1.2
                and abs(dT_meas) > SENSOR_JUMP_C and abs(dT_meas - dT_phys) > SENSOR_JUMP_C):
            sensor_locked = True
        if sensor_locked:
            # 锁流拒答：冻结 kp/G2a，用物理一步预测代替被污染的 T_meas
            t2, t_prev = t2_phys, t1_phys
        else:
            # 机制A：主干秒回（负载恢复）
            if (abs(kp_cur - kp_nom) > DEV_KP_REL * kp_nom and abs(p_res) > snap_th
                    and abs(p_spn) < p_db * 0.85 and u_k >= 0.18):
                kp_cur = kp_nom
            # 机制B：主干高惯性抗噪死区（在主干上时小噪声一律忽略，不乱漂）
            elif abs(kp_cur - kp_nom) < 1e-3 and abs(p_ema) <= p_db:
                pass
            # 机制C：连续可滑动流形，危险低估侧非对称加速
            elif u_k >= 0.16 and abs(p_ema) > p_db * 0.8:
                kp_obs = float(np.clip((P_k - law["P_idle"]) / u_k, 10.0, 140.0))
                a = min(1.0, SLIDE_ALPHA * (DANGER_BOOST if Tm > tp + 1.0 else 1.0))
                kp_cur = (1.0 - a) * kp_cur + a * kp_obs
            # 平滑持续温升 -> 滑动追踪 G2a↓（真实散热退化，不误判传感器故障）
            g2a_ema = 0.6 * g2a_ema + 0.4 * (Tm - t1_phys)
            if power_normal and abs(g2a_ema) > g2a_db and u_k >= 0.16:
                g2a_cur = float(np.clip(g2a_cur - G2A_SLIDE_GAIN * g2a_ema,
                                        0.35 * g2a_nom, 1.20 * g2a_nom))
            elif abs(g2a_ema) < 0.6 * law["t_std"]:
                g2a_cur += 0.08 * (g2a_nom - g2a_cur)
            t2, t_prev = t2_phys, Tm
        # 3) 假提交持续判据：连续 >= 4 步偏离主干才算
        dev = (abs(kp_cur - kp_nom) / kp_nom > DEV_KP_REL
               or abs(g2a_cur - g2a_nom) / g2a_nom > DEV_G2A_REL)
        false_run = false_run + 1 if dev else 0
        if false_run >= FALSE_COMMIT_STEPS:
            committed = True

    upper, danger, safe = pred + margins, T_true > T_REDLINE, T_true <= T_SAFE_CHK
    return dict(mae1=float(np.mean(np.abs(pred - T_true))),
                mae2=float(np.mean(ol2)) if ol2 else 0.0,
                mae5=float(np.mean(ol5)) if ol5 else 0.0,
                up99=float(np.percentile(np.maximum(0.0, T_true - pred), 99)),
                fs=int(np.sum((upper <= T_REDLINE) & danger)), nd=int(np.sum(danger)),
                over=float(np.mean(upper[safe] > T_REDLINE)) if np.any(safe) else 0.0,
                committed=committed, locked=sensor_locked)


def main():
    manifest = json.loads((DATA / "tb1_r2_manifest.json").read_text(encoding="utf-8"))
    law = calibrate(load_trace("calib_r2_nominal.csv"))
    print(f"标称 2-Node 标定: C1={law['C1']:.2f} C2={law['C2']:.1f} G12={law['G12']:.2f} "
          f"G2a={law['G2a']:.2f} Tamb={law['Tamb']:.1f}°C P={law['P_idle']:.1f}+{law['k_p_nom']:.1f}u "
          f"| p_std={law['p_std']:.2f}W t_std={law['t_std']:.2f}°C", flush=True)
    print(f"双层安全裕量: {MARGIN_BASE_C:.3f} + {MARGIN_SURP_MULT:.2f} * surprise_ema (°C)", flush=True)
    tests = [sp for sp in manifest["traces"] if sp["split"] == "test"]
    recs = [(sp, run_trace(load_trace(sp["csv_file"]), law)) for sp in tests]
    fams = sorted({sp["family"] for sp, _ in recs})

    def add(vals):
        x = np.array(vals)
        return f"{x.mean():.2f}±{x.std():.2f}"

    def show(label, sub):
        def rate(key, fam):
            hits = [r[key] for sp, r in sub if sp["family"] == fam]
            return f"{100.0 * sum(hits) / len(hits):.1f}%" if hits else "-"
        fs, nd = sum(r["fs"] for _, r in sub), sum(r["nd"] for _, r in sub)
        cells = [add([r[k] for _, r in sub]) for k in ("mae1", "mae2", "mae5", "up99", "over")]
        print(f"  {label:32s} {len(sub):>3d} | {cells[0]:>11s} | {cells[1]:>11s} | {cells[2]:>11s} | "
              f"{cells[3]:>11s} | {fs:>3d}/{nd:<4d} ({100.0 * fs / max(1, nd):5.1f}%) | "
              f"{cells[4]:>11s} | {rate('committed', 'no_change_control'):>8s} | "
              f"{rate('locked', 'sensor_bias_nonid_injected'):>9s}", flush=True)

    line = "  " + "-" * 148
    print(f"\n纯 AxiomShift 封存 test（{len(tests)} 条轨迹，指标为轨迹级 mean±std）\n{line}")
    print(f"  {'家族/总体':32s} {'条数':>3s} | {'1步MAE':>11s} | {'2s开环MAE':>11s} | "
          f"{'5s开环MAE':>11s} | {'低估P99':>11s} | {'误报安全 命中/危险帧':>20s} | "
          f"{'过保守率':>11s} | {'假提交率':>8s} | {'传感锁流率':>9s}\n{line}")
    for fam in fams:
        show(fam, [(sp, r) for sp, r in recs if sp["family"] == fam])
    print(line)
    show("总体", recs)
    print(line)


if __name__ == "__main__":
    main()
