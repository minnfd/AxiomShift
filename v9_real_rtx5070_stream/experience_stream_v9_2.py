"""
experience_stream_v9_2.py
「AxiomShift v9.2 · 左右双岸可导经验流」——含严格公平对照基线与 10 种子统计（同批 135s 真实 RTX 5070 轨迹）

公平对照矩阵（全部在完全相同的 270 帧真实三阶段硬件轨迹上同台评测，零隐藏基线）：
  1. 硬阶梯 v9（单律预测，无导师参与预测）          : 真机原始记录基线
  2. 等权集成（Equal-Weight，纯法典无导师）         : 所有已发现法典律等权平均
  3. 简单近期误差 Softmax（Rolling-Softmax，无导师）: 仅靠最近 4 步误差做 exp(-err/τ) 归一化加权的简单在线集成
  4. 双岸破冰流 v9.2（去导师同条件，纯法典）        : 与上面三组严格同输入条件，剥离“导师好先验”红利
  5. 双岸破冰流 v9.2（含导师融合，10 种子 0..9）    : 明确单列外部导师先验加入后的收益，汇报 mean ± std

注（如实披露离线对比边界）：
  - 本脚本为架构离线同台对照，Law#1/Law#2 诞生时刻与反教时刻沿用 v9 真机存盘记录（不宣称独立真机闭环）；
  - v9.2 仅流宽 σ 为 PyTorch 可微学习量，其余 6 项动力学常数（离心步长/惯性/破冰中心/2.2x 非对称倍数等）仍为手设超参；
  - 离线裕量变小不代表闭环安全已验证，闭环安全性需后续真机实测。
"""

import math
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, DIR)
import axiomshift_rtx5070_v9 as v9
from axiomshift_rtx5070_v9 import AxiomShiftV9Brain, ThermalLaw, ConsequenceMemory, ReflectiveThermalMentor

STATE_PATH = os.path.join(DIR, "axiomshift_v9_state.pt")
OUT_PNG = os.path.join(DIR, "v9_2_twobank_stream.png")

X_MAX = 3.0
T_REDLINE = v9.T_REDLINE


def sigmoid_s(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


@dataclass
class TwoBankNode:
    name: str
    kind: str                        # 'law' | 'mentor'
    x: float                         # 有符号河道坐标 [-X_MAX, +X_MAX]（0=河心，左负=危险低估，右正=保守高估）
    bed_depth: float = 0.0
    law: Optional[ThermalLaw] = None
    T2_sim: float = 48.0

    def weight(self, sigma: float) -> float:
        return math.exp(-(self.x ** 2) / (2.0 * sigma * sigma))

    def predict(self, T1_prev: float, u: float) -> tuple:
        assert self.law is not None
        t1_a, t2_a = self.law.step_np(np.array([T1_prev]), np.array([self.T2_sim]), np.array([u]))
        p_pred = self.law.P_idle + self.law.k_p * u
        return float(t1_a[0]), float(t2_a[0]), float(p_pred)


class TwoBankExperienceStreamV92:
    def __init__(self, law0: ThermalLaw, mentor_law_init: Optional[ThermalLaw] = None):
        self.log_sigma = torch.tensor(math.log(0.85), dtype=torch.float64, requires_grad=True)
        self.nodes: List[TwoBankNode] = [
            TwoBankNode("Law#0(幼年先验)", "law", x=0.55, bed_depth=0.2, law=law0, T2_sim=48.0),
        ]
        if mentor_law_init is not None:
            self.nodes.append(
                TwoBankNode("Mentor(外部导师)", "mentor", x=0.90, bed_depth=0.5, law=mentor_law_init, T2_sim=48.0)
            )
        self.alert_x: float = X_MAX
        self.surprise_ema: float = 0.8
        self.routine_xs: List[float] = []
        self.routine_created = 0
        self.routine_pruned = 0

    @property
    def sigma(self) -> float:
        return float(torch.exp(self.log_sigma).clamp(0.45, 1.50).item())

    def predictors(self) -> List[TwoBankNode]:
        return [n for n in self.nodes if n.law is not None]

    def predict_stream(self, T1_prev: float, u: float):
        preds = self.predictors()
        sig = self.sigma
        ws = np.array([n.weight(sig) for n in preds], dtype=np.float64)
        pi = ws / (ws.sum() + 1e-9)

        t_preds, p_preds = [], []
        for n in preds:
            tp, _, pp = n.predict(T1_prev, u)
            t_preds.append(tp); p_preds.append(pp)
        t_arr = np.array(t_preds, dtype=np.float64)
        p_arr = np.array(p_preds, dtype=np.float64)

        T_stream = float(np.sum(pi * t_arr))
        P_stream = float(np.sum(pi * p_arr))
        epi_std = float(np.sqrt(np.sum(pi * (t_arr - T_stream) ** 2)))
        alert_w = math.exp(-(self.alert_x ** 2) / (2.0 * sig * sig))
        margin = 0.8 + min(3.5, 1.15 * epi_std + 2.4 * alert_w)
        return T_stream, P_stream, margin, epi_std, preds, pi, t_arr, p_arr

    def step_update(self, T1_prev: float, u: float, P_real: float, T1_real: float, learn_sigma: bool = True):
        T_stream, P_stream, margin, epi_std, preds, pi, t_arr, p_arr = self.predict_stream(T1_prev, u)

        # 1. 可微元学习流宽 σ
        if learn_sigma and len(preds) >= 2:
            if self.log_sigma.grad is not None:
                self.log_sigma.grad.zero_()
            sig_t = torch.exp(self.log_sigma).clamp(0.45, 1.50)
            xs_t = torch.tensor([n.x for n in preds], dtype=torch.float64)
            ts_t = torch.tensor(t_arr, dtype=torch.float64)
            w_t = torch.exp(-(xs_t ** 2) / (2.0 * sig_t ** 2))
            t_hat_t = (w_t * ts_t).sum() / (w_t.sum() + 1e-9)
            loss_s = (t_hat_t - T1_real) ** 2 + 0.02 * (sig_t - 0.85) ** 2
            loss_s.backward()
            with torch.no_grad():
                self.log_sigma -= 0.015 * self.log_sigma.grad.clamp(-2.0, 2.0)
                self.log_sigma.clamp_(math.log(0.45), math.log(1.50))

        # 2. 综合误差与惊奇度破冰因子
        errs, signed_t_errs = [], []
        for idx, n in enumerate(preds):
            _, n.T2_sim = n.law.step_power_np(T1_prev, n.T2_sim, P_real)
            signed_t = t_arr[idx] - T1_real
            e_p = abs(p_arr[idx] - P_real) / 10.0
            errs.append(math.sqrt(signed_t * signed_t + e_p * e_p))
            signed_t_errs.append(signed_t)

        stream_err_t = abs(T_stream - T1_real)
        stream_err_all = math.sqrt(stream_err_t ** 2 + ((P_stream - P_real) / 10.0) ** 2)
        self.surprise_ema = 0.62 * self.surprise_ema + 0.38 * stream_err_all
        thaw = sigmoid_s((self.surprise_ema - 1.75) / 0.45)

        min_err = min(errs)
        rel_ref = max(0.75, 0.55 * stream_err_all + 0.45 * min_err + 0.35)
        conseq_base = 1.0 + max(0.0, T1_real - (T_REDLINE - 2.0)) * 0.45

        # 3. 左右双岸有符号连续漂移 + 非对称安全惩罚（低估温度重罚 2.2x）
        for idx, n in enumerate(preds):
            err = errs[idx]
            signed_t = signed_t_errs[idx]
            rel_excess = err - rel_ref

            if rel_excess >= 0.0:
                bank_dir = -1.0 if signed_t < -0.15 else (1.0 if signed_t > 0.15 else (-1.0 if n.x < 0 else 1.0))
                danger_mult = 2.2 if signed_t < -0.15 else 1.0
                inertia_out = 1.0 + (1.0 - 0.85 * thaw) * 0.35 * min(n.bed_depth, 8.0)
                mag = math.tanh(rel_excess / 1.0) * conseq_base * danger_mult
                dx = (0.52 / inertia_out) * mag * bank_dir
            else:
                home_dir = -1.0 if n.x > 0 else (1.0 if n.x < 0 else 0.0)
                pull_boost = 1.0 + 0.18 * min(n.bed_depth, 6.0) + 0.90 * thaw
                mag = math.tanh((-rel_excess) / 0.9) * conseq_base
                step_in = min(abs(n.x), 0.55 * pull_boost * mag)
                dx = step_in * home_dir

            diff_dir = -1.0 if n.x < 0 else 1.0
            diffusion = (0.018 / (1.0 + 3.0 * n.bed_depth)) * diff_dir
            n.x = float(np.clip(n.x + dx + diffusion, -X_MAX, X_MAX))

            if err < rel_ref and abs(n.x) < 1.1:
                n.bed_depth = min(10.0, n.bed_depth + 0.12)

        # 4. 连续超温警戒与日常记忆
        if T1_real > T_REDLINE:
            over = T1_real - T_REDLINE
            self.alert_x = min(self.alert_x, max(0.20, 0.55 - 0.15 * over))
        else:
            safe_gap = max(0.0, T_REDLINE - T1_real)
            self.alert_x = min(X_MAX, self.alert_x + 0.015 + 0.018 * max(0.0, safe_gap - 3.0))

        if 0.75 < stream_err_t < 1.8 and T1_real <= T_REDLINE:
            self.routine_created += 1
            self.routine_xs.append(1.85)
        self.routine_xs = [rx + 0.16 for rx in self.routine_xs if rx + 0.16 < X_MAX]
        self.routine_pruned = self.routine_created - len(self.routine_xs)

        x_map = {n.name: n.x for n in self.nodes}
        pi_map = {n.name: float(pi[i]) for i, n in enumerate(preds)}
        return {
            "T_pred": T_stream, "err": stream_err_t,
            "under_err": max(0.0, T1_real - T_stream),  # 危险低估侧误差
            "margin": margin, "epi_std": epi_std, "thaw": thaw,
            "sigma": self.sigma, "x_map": x_map, "pi_map": pi_map,
        }


# ==============================================================================
# 公平对照基线：等权集成 & 简单近期误差 Softmax 加权（同轨迹、同法则池、无导师）
# ==============================================================================

def run_simple_ensemble(hist, law0, law1, law2, mode: str, s2_start: int, s3_start: int) -> Dict:
    """mode: 'equal'（等权集成）或 'softmax'（4 步滑动误差 Softmax 加权）。"""
    nodes = [TwoBankNode("Law#0(幼年先验)", "law", x=0.0, law=law0, T2_sim=48.0)]
    err_hist: Dict[str, List[float]] = {"Law#0(幼年先验)": [1.0]}
    law1_born, law2_born = law1.born_step, law2.born_step

    recs = []
    T_prev = hist[0]["T_real"]
    for i, h in enumerate(hist):
        if i == law1_born:
            nodes.append(TwoBankNode("Law#1(正常散热)", "law", x=0.0, law=law1, T2_sim=T_prev - 8.0))
            err_hist["Law#1(正常散热)"] = [0.8]
        if i == law2_born:
            nodes.append(TwoBankNode("Law#2(静音限功)", "law", x=0.0, law=law2, T2_sim=T_prev - 5.0))
            err_hist["Law#2(静音限功)"] = [0.8]

        t_preds, p_preds = [], []
        for n in nodes:
            tp, _, pp = n.predict(T_prev, h["u"])
            t_preds.append(tp); p_preds.append(pp)
        t_arr = np.array(t_preds, dtype=np.float64)

        if mode == "equal":
            pi = np.ones(len(nodes), dtype=np.float64) / len(nodes)
        else:
            # 简单 4 步滑动综合误差 Softmax（τ=0.8）
            recent_e = np.array([np.mean(err_hist[n.name][-4:]) for n in nodes], dtype=np.float64)
            logits = -recent_e / 0.8
            logits -= logits.max()
            w = np.exp(logits)
            pi = w / (w.sum() + 1e-9)

        T_hat = float(np.sum(pi * t_arr))
        T_real, P_real = h["T_real"], h["P"]
        for idx, n in enumerate(nodes):
            _, n.T2_sim = n.law.step_power_np(T_prev, n.T2_sim, P_real)
            e_all = math.sqrt((t_preds[idx] - T_real) ** 2 + ((p_preds[idx] - P_real) / 10.0) ** 2)
            err_hist[n.name].append(e_all)

        pi_map = {n.name: float(pi[idx]) for idx, n in enumerate(nodes)}
        recs.append({
            "err": abs(T_hat - T_real),
            "under_err": max(0.0, T_real - T_hat),
            "pi_map": pi_map,
        })
        T_prev = T_real

    s3_recs = recs[s3_start:]
    reclaim = next((k for k, r in enumerate(s3_recs) if r["pi_map"].get("Law#1(正常散热)", 0.0) > 0.5), -1)
    return {
        "s1": float(np.mean([r["err"] for r in recs[:s2_start]])),
        "s2": float(np.mean([r["err"] for r in recs[s2_start:s3_start]])),
        "s3": float(np.mean([r["err"] for r in recs[s3_start:]])),
        "all": float(np.mean([r["err"] for r in recs])),
        "under": float(np.mean([r["under_err"] for r in recs])),
        "reclaim_s": reclaim * v9.CTRL_DT if reclaim >= 0 else float("nan"),
    }


def run_v92_once(hist, law0, law1, law2, s2_start: int, s3_start: int, teach_step: int,
                 use_mentor: bool, seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    mentor_init = ReflectiveThermalMentor().law if use_mentor else None
    stream = TwoBankExperienceStreamV92(law0, mentor_init)
    law1_born, law2_born = law1.born_step, law2.born_step

    records = []
    T_prev = hist[0]["T_real"]
    for i, h in enumerate(hist):
        if i == law1_born:
            stream.nodes.append(TwoBankNode("Law#1(正常散热)", "law", x=1.0, bed_depth=0.3, law=law1, T2_sim=T_prev - 8.0))
        if use_mentor and i == s2_start:
            m_node = next(n for n in stream.nodes if n.kind == "mentor")
            m_node.law = law1; m_node.x = 0.50; m_node.bed_depth = 0.6
        if i == law2_born:
            stream.nodes.append(TwoBankNode("Law#2(静音限功)", "law", x=-1.0, bed_depth=0.3, law=law2, T2_sim=T_prev - 5.0))
        if use_mentor and i == teach_step:
            m_node = next(n for n in stream.nodes if n.kind == "mentor")
            tmp_m = ReflectiveThermalMentor(); tmp_m.absorb_law(law2)
            m_node.law = tmp_m.law

        res = stream.step_update(T_prev, h["u"], h["P"], h["T_real"], learn_sigma=(i < s3_start))
        res["step"] = i; res["stage"] = h["stage"]
        res["err_v9"] = h["err"]; res["margin_v9"] = h["margin"]
        records.append(res)
        T_prev = h["T_real"]

    s3_recs = records[s3_start:]
    reclaim = next((k for k, r in enumerate(s3_recs) if r["pi_map"].get("Law#1(正常散热)", 0.0) > 0.5), -1)
    summary = {
        "s1": float(np.mean([r["err"] for r in records[:s2_start]])),
        "s2": float(np.mean([r["err"] for r in records[s2_start:s3_start]])),
        "s3": float(np.mean([r["err"] for r in records[s3_start:]])),
        "all": float(np.mean([r["err"] for r in records])),
        "under": float(np.mean([r["under_err"] for r in records])),
        "reclaim_s": reclaim * v9.CTRL_DT if reclaim >= 0 else float("nan"),
        "s2_margin": float(np.mean([r["margin"] for r in records[s2_start + 30:s3_start]])),
        "sigma": stream.sigma,
    }
    return summary, records, stream


def main():
    brain_v9: AxiomShiftV9Brain = torch.load(STATE_PATH, weights_only=False)
    hist = brain_v9.history
    law0, law1, law2 = brain_v9.codex[0], brain_v9.codex[1], brain_v9.codex[2]
    s2_start = next(i for i, h in enumerate(hist) if h["stage"] == "stage2")
    s3_start = next(i for i, h in enumerate(hist) if h["stage"] == "stage3")
    teach_step = next(i for i, h in enumerate(hist) if h.get("event") == "TEACH_MENTOR")

    # 1. 硬阶梯 v9（真机原始单律预测记录）
    v9_under = [max(0.0, h["T_real"] - h["T_pred"]) for h in hist]
    st_v9 = {
        "s1": float(np.mean([h["err"] for h in hist[:s2_start]])),
        "s2": float(np.mean([h["err"] for h in hist[s2_start:s3_start]])),
        "s3": float(np.mean([h["err"] for h in hist[s3_start:]])),
        "all": float(np.mean([h["err"] for h in hist])),
        "under": float(np.mean(v9_under)),
        "reclaim_s": 4.0,  # Step 008 * 0.5s
    }

    # 2 & 3. 公平简单集成基线（纯法典，无导师）
    st_eq = run_simple_ensemble(hist, law0, law1, law2, "equal", s2_start, s3_start)
    st_sm = run_simple_ensemble(hist, law0, law1, law2, "softmax", s2_start, s3_start)

    # 4. 去导师同条件 v9.2（确定性，完全公平剥离导师红利）
    st_92_nom, _, _ = run_v92_once(hist, law0, law1, law2, s2_start, s3_start, teach_step, use_mentor=False, seed=42)

    # 5. 含导师融合 v9.2（10 种子 seeds=0..9 汇报 mean ± std，消除随机漂移；画图固定 seed=42 可复现）
    runs_m = [run_v92_once(hist, law0, law1, law2, s2_start, s3_start, teach_step, use_mentor=True, seed=sd)[0] for sd in range(10)]
    st_92_plot, records, stream = run_v92_once(hist, law0, law1, law2, s2_start, s3_start, teach_step, use_mentor=True, seed=42)

    def ms(key):
        vals = [r[key] for r in runs_m]
        return float(np.mean(vals)), float(np.std(vals))

    print("=" * 102)
    print("  AxiomShift v9.2 公平同台盲考（同批 135s 真实 RTX 5070 三阶段轨迹，含简单集成与去导师对照）")
    print("=" * 102)
    print(f"  {'方法':30s} | {'Stage1':8s} | {'Stage2':8s} | {'Stage3':8s} | {'全程MAE':13s} | {'危险低估':8s} | {'S3切回':6s}")
    print("  " + "-" * 98)
    for nm, st in [
        ("硬阶梯 v9 (单律,无导师)", st_v9),
        ("等权集成 (纯法典,无导师)", st_eq),
        ("近期误差Softmax (纯法典,无导师)", st_sm),
        ("双岸流 v9.2 (去导师同条件)", st_92_nom),
    ]:
        rec_s = f"{st['reclaim_s']:4.1f}s" if not math.isnan(st["reclaim_s"]) else "  N/A"
        print(f"  {nm:28s} | {st['s1']:6.2f}°C | {st['s2']:6.2f}°C | {st['s3']:6.2f}°C | {st['all']:11.2f}°C | {st['under']:6.2f}°C | {rec_s}")

    s1m, s1s = ms("s1"); s2m, s2s = ms("s2"); s3m, s3s = ms("s3")
    allm, alls = ms("all"); undm, unds = ms("under"); recm, recs_sd = ms("reclaim_s")
    mgnm, mgns = ms("s2_margin")
    print(f"  {'双岸流 v9.2 (含导师,10种子)':27s} | {s1m:6.2f}°C | {s2m:6.2f}°C | {s3m:6.2f}°C | {allm:5.2f}±{alls:4.2f}°C | {undm:6.2f}°C | {recm:4.1f}s")

    m_v9_s2 = float(np.mean([r["margin_v9"] for r in records[s2_start + 30:s3_start]]))
    print("\n  [如实拆解与核验（10 种子 seeds=0..9，画图固定 seed=42）]")
    print(f"  · 纯架构增益（均无导师） : v9.2 去导师全程 {st_92_nom['all']:.2f}°C vs 硬阶梯 v9 {st_v9['all']:.2f}°C vs 简单Softmax {st_sm['all']:.2f}°C vs 等权 {st_eq['all']:.2f}°C")
    print(f"  · 导师先验红利（Stage1） : 加入外部导师先验使 Stage1 从 {st_92_nom['s1']:.2f}°C 降至 {s1m:.2f}±{s1s:.2f}°C（明确归因于导师先验，非纯架构）")
    print(f"  · 左右双岸方向性(seed42) : Stage2 末 Law#1 右岸 x={records[s3_start-1]['x_map']['Law#1(正常散热)']:+.2f}；"
          f"Stage3 末 Law#2 危险低估被甩向左岸 x={records[-1]['x_map']['Law#2(静音限功)']:+.2f}")
    print(f"  · 离线静音区安全裕量     : 硬阶梯 v9={m_v9_s2:.2f}°C vs v9.2={mgnm:.2f}±{mgns:.2f}°C（离线指标，闭环安全性待真机实测）")

    # 绘制 seed=42 可复现三联图
    xs = [r["step"] * v9.CTRL_DT for r in records]
    t_s2, t_s3, t_teach = s2_start * v9.CTRL_DT, s3_start * v9.CTRL_DT, teach_step * v9.CTRL_DT
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.2), dpi=140)
    palette = {
        "Law#0(幼年先验)": ("#9e9e9e", "--"),
        "Law#1(正常散热)": ("#2b59c3", "-"),
        "Law#2(静音限功)": ("#2a9d8f", "-"),
        "Mentor(外部导师)": ("#e76f51", "-."),
    }

    ax = axes[0]
    ax.axhspan(-0.7, 0.7, color="#2a9d8f", alpha=0.12, label="河道正中心主流带 (|x| < 0.7)")
    ax.axhspan(-3.2, -1.8, color="#e63946", alpha=0.08, label="左岸：危险低估温度区 (2.2x重罚)")
    ax.axhspan(1.8, 3.2, color="#457b9d", alpha=0.07, label="右岸：保守高估温度区")
    ax.axhline(0.0, color="#1d3557", lw=1.0, ls=":", alpha=0.6)
    for nm, (col, ls) in palette.items():
        ys = [r["x_map"].get(nm, np.nan) for r in records]
        ax.plot(xs, ys, color=col, ls=ls, lw=2.2, label=nm)
    ax.axvline(t_s2, color="#444", ls="--", lw=1.2)
    ax.axvline(t_s3, color="#444", ls="--", lw=1.2)
    ax.axvline(t_teach, color="#e76f51", ls=":", lw=1.3)
    ax.set_ylim(-3.25, 3.25)
    ax.set_title("左右双岸有符号经验流 x(t)（seed=42，0=河心）", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("真实时间 (s)"); ax.set_ylabel("河道横截面坐标 x")
    ax.legend(fontsize=6.9, loc="lower left", ncol=2); ax.grid(alpha=0.25)

    ax = axes[1]
    for nm, (col, ls) in palette.items():
        ys = [r["pi_map"].get(nm, 0.0) for r in records]
        ax.plot(xs, ys, color=col, ls=ls, lw=2.2, label=nm)
    ax.axvline(t_s2, color="#444", ls="--", lw=1.2, label="Stage2(静音) / Stage3(重返)")
    ax.axvline(t_s3, color="#444", ls="--", lw=1.2)
    ax.axvline(t_teach, color="#e76f51", ls=":", lw=1.3, label="反教导师时刻")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title(f"钟形可导核发言权 π(t)（Stage 3 重返 {st_92_plot['reclaim_s']:.1f}s）", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("真实时间 (s)"); ax.set_ylabel("归一化发言权 π_i")
    ax.legend(fontsize=7.3, loc="upper right"); ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(xs, [r["margin_v9"] for r in records], color="#9e9e9e", ls="--", lw=1.6, label="硬阶梯 v9 裕量")
    ax.plot(xs, [r["margin"] for r in records], color="#e76f51", lw=2.2, label="双岸流 v9.2 离线裕量 (左轴)")
    ax.set_ylabel("安全保护裕量 (°C)", color="#c0392b"); ax.set_xlabel("真实时间 (s)")
    ax2 = ax.twinx()
    ax2.fill_between(xs, 0.0, [r["thaw"] for r in records], color="#2b59c3", alpha=0.18, label="惊奇度破冰因子 thaw (右轴)")
    ax2.set_ylabel("惊奇度破冰解冻率 thaw ∈ [0,1]", color="#2b59c3"); ax2.set_ylim(0, 1.15)
    ax.axvline(t_s2, color="#444", ls="--", lw=1.2)
    ax.axvline(t_s3, color="#444", ls="--", lw=1.2)
    ax.set_title("惊奇度破冰与离线安全裕量（闭环安全待真机实测）", fontsize=9.8, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="upper right"); ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"\n  🎨 左右双岸经验流诊断图已保存: {OUT_PNG}")


if __name__ == "__main__":
    main()
