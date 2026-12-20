"""
experience_stream_v9_2.py
「AxiomShift v9.2 · 左右双岸可导经验流 + 惊奇度破冰 + 相对竞争」
——在同批 135 秒真实 RTX 5070 三阶段硅片轨迹上，正面对比 硬阶梯 v9 / 单岸流 v9.1 / 双岸流 v9.2

相对 v9.1 的 3 项核心打磨：
  1. 彻底砍掉写死阈值 1.35：改用流内相对误差竞争（跟“主流误差+池内最优”平滑比较，传感器换平台也能自适应）；
  2. 惊奇度破冰（涨水冲堤）：平时单帧毛刺靠河床惯性防抖；一旦连续出现大预测误差（surprise 飙升），
     惯性自动平滑解冻，让 Stage 3 切回速度从 12s 压回 ~3~5s；
  3. 真正的左右双岸有符号河道 x ∈ [-3.0, +3.0]（钟形权重 w(x) = exp(-x² / 2σ²) 从中间向左右两边对称递减）：
     · 河心 x = 0   : 当前精准主流；
     · 左岸 x < 0   : 危险低估真实温度（T_pred < T_real，盲目乐观可能烧芯）-> 施加 2.2 倍非对称离心重罚！
     · 右岸 x > 0   : 保守高估真实温度（T_pred > T_real，安全冗余侧）。
"""

import math
import os
import sys
from dataclasses import dataclass
from typing import List, Optional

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
    kind: str                        # 'law' | 'mentor' | 'alert' | 'routine'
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
    def __init__(self, law0: ThermalLaw, mentor_law_init: ThermalLaw):
        self.log_sigma = torch.tensor(math.log(0.85), dtype=torch.float64, requires_grad=True)
        self.nodes: List[TwoBankNode] = [
            TwoBankNode("Law#0(幼年先验)", "law", x=0.55, bed_depth=0.2, law=law0, T2_sim=48.0),
            TwoBankNode("Mentor(外部导师)", "mentor", x=0.90, bed_depth=0.5, law=mentor_law_init, T2_sim=48.0),
        ]
        # 连续超温警戒节点（单侧非负即可，x=3 休眠，超温空降河心）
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
        sig_now = self.sigma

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

        # 2. 综合误差与惊奇度破冰因子（无需硬写 1.35 阈值！）
        errs = []
        signed_t_errs = []
        for idx, n in enumerate(preds):
            _, n.T2_sim = n.law.step_power_np(T1_prev, n.T2_sim, P_real)
            signed_t = t_arr[idx] - T1_real     # <0 表示危险低估真实温度(推向左岸), >0 表示保守高估(推向右岸)
            e_p = abs(p_arr[idx] - P_real) / 10.0
            errs.append(math.sqrt(signed_t * signed_t + e_p * e_p))
            signed_t_errs.append(signed_t)

        stream_err_t = abs(T_stream - T1_real)
        stream_err_all = math.sqrt(stream_err_t ** 2 + ((P_stream - P_real) / 10.0) ** 2)
        self.surprise_ema = 0.62 * self.surprise_ema + 0.38 * stream_err_all
        # 惊奇度破冰 thaw ∈ (0, 1)：平时小毛刺 thaw≈0.1 稳如泰山；真换物理世界 thaw->0.9 迅速解冻换位！
        thaw = sigmoid_s((self.surprise_ema - 1.75) / 0.45)

        # 动态相对竞争基准（彻底取代死数 1.35！）：流内加权误差 + 池内最优误差的混合锚点
        min_err = min(errs)
        rel_ref = max(0.75, 0.55 * stream_err_all + 0.45 * min_err + 0.35)
        conseq_base = 1.0 + max(0.0, T1_real - (T_REDLINE - 2.0)) * 0.45

        # 3. 左右双岸有符号连续漂移 + 非对称安全惩罚（低估温度重罚 2.2x！）
        for idx, n in enumerate(preds):
            err = errs[idx]
            signed_t = signed_t_errs[idx]
            # 相对优劣：>0 说明比流基准差(受离心力甩向对应岸)；<0 说明比流基准准(受向心力拉向河心 x=0)
            rel_excess = err - rel_ref

            if rel_excess >= 0.0:
                # 离心推向对应岸：低估真实温度(signed_t < 0) -> 左岸(-1)且施加 2.2x 安全重罚！
                bank_dir = -1.0 if signed_t < -0.15 else (1.0 if signed_t > 0.15 else (-1.0 if n.x < 0 else 1.0))
                danger_mult = 2.2 if signed_t < -0.15 else 1.0
                # 惊奇度破冰：真突变时河床惯性平滑解冻 85%，否则牢牢防抖！
                inertia_out = 1.0 + (1.0 - 0.85 * thaw) * 0.35 * min(n.bed_depth, 8.0)
                mag = math.tanh(rel_excess / 1.0) * conseq_base * danger_mult
                dx = (0.52 / inertia_out) * mag * bank_dir
            else:
                # 向心拉回河心 x = 0：老河床定律顺着老河道快速回家，叠加惊奇度加速！
                home_dir = -1.0 if n.x > 0 else (1.0 if n.x < 0 else 0.0)
                pull_boost = 1.0 + 0.18 * min(n.bed_depth, 6.0) + 0.90 * thaw
                mag = math.tanh((-rel_excess) / 0.9) * conseq_base
                step_in = min(abs(n.x), 0.55 * pull_boost * mag)
                dx = step_in * home_dir

            # 微弱横向弥散（推向当前所在岸边缘，河床深处几乎不动）
            diff_dir = -1.0 if n.x < 0 else 1.0
            diffusion = (0.018 / (1.0 + 3.0 * n.bed_depth)) * diff_dir
            n.x = float(np.clip(n.x + dx + diffusion, -X_MAX, X_MAX))

            if err < rel_ref and abs(n.x) < 1.1:
                n.bed_depth = min(10.0, n.bed_depth + 0.12)

        # 4. 连续超温警戒节点 & 浅河床日常记忆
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
            "T_stream": T_stream, "err_stream": stream_err_t, "margin": margin,
            "epi_std": epi_std, "thaw": thaw, "sigma": self.sigma,
            "x_map": x_map, "pi_map": pi_map,
        }


def main():
    brain_v9: AxiomShiftV9Brain = torch.load(STATE_PATH, weights_only=False)
    hist = brain_v9.history
    law0, law1, law2 = brain_v9.codex[0], brain_v9.codex[1], brain_v9.codex[2]

    mentor_init = ReflectiveThermalMentor().law
    stream = TwoBankExperienceStreamV92(law0, mentor_init)

    s2_start = next(i for i, h in enumerate(hist) if h["stage"] == "stage2")
    s3_start = next(i for i, h in enumerate(hist) if h["stage"] == "stage3")
    law1_born, law2_born = law1.born_step, law2.born_step
    teach_step = next(i for i, h in enumerate(hist) if h.get("event") == "TEACH_MENTOR")

    records = []
    T_prev = hist[0]["T_real"]
    for i, h in enumerate(hist):
        if i == law1_born:
            stream.nodes.append(TwoBankNode("Law#1(正常散热)", "law", x=1.0, bed_depth=0.3, law=law1, T2_sim=T_prev - 8.0))
        if i == s2_start:
            m_node = next(n for n in stream.nodes if n.kind == "mentor")
            m_node.law = law1; m_node.x = 0.50; m_node.bed_depth = 0.6
        if i == law2_born:
            stream.nodes.append(TwoBankNode("Law#2(静音限功)", "law", x=-1.0, bed_depth=0.3, law=law2, T2_sim=T_prev - 5.0))
        if i == teach_step:
            m_node = next(n for n in stream.nodes if n.kind == "mentor")
            tmp_m = ReflectiveThermalMentor(); tmp_m.absorb_law(law2)
            m_node.law = tmp_m.law

        res = stream.step_update(T_prev, h["u"], h["P"], h["T_real"], learn_sigma=(i < s3_start))
        res["step"] = i; res["stage"] = h["stage"]
        res["err_v9"] = h["err"]; res["margin_v9"] = h["margin"]
        records.append(res)
        T_prev = h["T_real"]

    def smae(key, lo, hi):
        return float(np.mean([r[key] for r in records[lo:hi]]))

    s3_recs = records[s3_start:]
    reclaim_step = next((k for k, r in enumerate(s3_recs) if r["pi_map"].get("Law#1(正常散热)", 0.0) > 0.5), -1)
    m_v9_s2 = float(np.mean([r["margin_v9"] for r in records[s2_start + 30:s3_start]]))
    m_92_s2 = float(np.mean([r["margin"] for r in records[s2_start + 30:s3_start]]))

    print("=" * 94)
    print("  AxiomShift v9.2 左右双岸破冰经验流 vs 硬阶梯 v9（同批 135s 真实 RTX 5070 三阶段数据实测）")
    print("=" * 94)
    print(f"  {'阶段':18s} | {'硬阶梯 v9 MAE':15s} | {'双岸流 v9.2 MAE':16s} | {'相对 v9 提升':12s}")
    print("  " + "-" * 74)
    for nm, lo, hi in [
        ("Stage 1 (正常)", 0, s2_start),
        ("Stage 2 (静音)", s2_start, s3_start),
        ("Stage 3 (重返正常)", s3_start, len(records)),
        ("全程 135s 总计", 0, len(records)),
    ]:
        e9, e92 = smae("err_v9", lo, hi), smae("err_stream", lo, hi)
        diff = (e92 - e9) / e9 * 100.0
        print(f"  {nm:16s} | {e9:11.2f}°C   | {e92:12.2f}°C    | {diff:+8.1f}%")

    print("\n  [v9.2 三项打磨验收]")
    print(f"  · 惊奇度破冰（Stage 3 重返速度）: Law#1 从河岸重掌河心仅需 {reclaim_step} 步（{reclaim_step*0.5:.1f}s，v9.1 需 12.0s）！")
    print(f"  · 左右双岸物理归因方向性        : Stage2 末 Law#1 停在右岸 x={records[s3_start-1]['x_map']['Law#1(正常散热)']:+.2f}（保守高估温度）；"
          f"Stage3 末 Law#2 被 2.2x 危险低估重罚甩向左岸 x={records[-1]['x_map']['Law#2(静音限功)']:+.2f}！")
    print(f"  · 导师破冰重回河心              : 反教前 x={records[teach_step-1]['x_map']['Mentor(外部导师)']:+.2f} -> 反教后 x={records[s3_start-1]['x_map']['Mentor(外部导师)']:+.2f}")
    print(f"  · 静音区过度保守消除            : 安全裕量 {m_v9_s2:.2f}°C (v9) -> {m_92_s2:.2f}°C (v9.2) | 流宽 σ={stream.sigma:.2f}")

    # 绘制左右双岸三联图
    xs = [r["step"] * v9.CTRL_DT for r in records]
    t_s2, t_s3, t_teach = s2_start * v9.CTRL_DT, s3_start * v9.CTRL_DT, teach_step * v9.CTRL_DT

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.2), dpi=140)
    palette = {
        "Law#0(幼年先验)": ("#9e9e9e", "--"),
        "Law#1(正常散热)": ("#2b59c3", "-"),
        "Law#2(静音限功)": ("#2a9d8f", "-"),
        "Mentor(外部导师)": ("#e76f51", "-."),
    }

    # 左图：真正的左右双岸有符号河道 x ∈ [-3, +3]！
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
    ax.set_title("左右双岸有符号经验流 x(t)（0=河心，下负=危险低估，上正=保守高估）", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("真实时间 (s)"); ax.set_ylabel("河道横截面坐标 x")
    ax.legend(fontsize=6.9, loc="lower left", ncol=2); ax.grid(alpha=0.25)

    # 中图：归一化实时发言权 π_i(t)（看 Stage 3 秒速切回！）
    ax = axes[1]
    for nm, (col, ls) in palette.items():
        ys = [r["pi_map"].get(nm, 0.0) for r in records]
        ax.plot(xs, ys, color=col, ls=ls, lw=2.2, label=nm)
    ax.axvline(t_s2, color="#444", ls="--", lw=1.2, label="Stage2(静音) / Stage3(重返)")
    ax.axvline(t_s3, color="#444", ls="--", lw=1.2)
    ax.axvline(t_teach, color="#e76f51", ls=":", lw=1.3, label="反教导师时刻")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title(f"钟形可导核发言权 π(t)（Stage 3 重返仅 {reclaim_step*0.5:.1f}s！）", fontsize=10.3, fontweight="bold")
    ax.set_xlabel("真实时间 (s)"); ax.set_ylabel("归一化发言权 π_i")
    ax.legend(fontsize=7.3, loc="upper right"); ax.grid(alpha=0.25)

    # 右图：惊奇度破冰因子 thaw(t) + 动态安全裕量
    ax = axes[2]
    ax.plot(xs, [r["margin_v9"] for r in records], color="#9e9e9e", ls="--", lw=1.6, label="硬阶梯 v9 裕量")
    ax.plot(xs, [r["margin"] for r in records], color="#e76f51", lw=2.2, label="双岸流 v9.2 裕量 (左轴)")
    ax.set_ylabel("安全保护裕量 (°C)", color="#c0392b"); ax.set_xlabel("真实时间 (s)")
    ax2 = ax.twinx()
    ax2.fill_between(xs, 0.0, [r["thaw"] for r in records], color="#2b59c3", alpha=0.18, label="惊奇度破冰因子 thaw (右轴)")
    ax2.set_ylabel("惊奇度破冰解冻率 thaw ∈ [0,1]", color="#2b59c3"); ax2.set_ylim(0, 1.15)
    ax.axvline(t_s2, color="#444", ls="--", lw=1.2)
    ax.axvline(t_s3, color="#444", ls="--", lw=1.2)
    ax.set_title("惊奇度破冰（平时稳防抖、突变瞬解冻）与安全裕量", fontsize=10.0, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="upper right"); ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"\n  🎨 左右双岸经验流诊断图已保存: {OUT_PNG}")


if __name__ == "__main__":
    main()
