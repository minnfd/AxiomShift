"""
stage0c_ood_surprise_gate.py
阶段 0c：修补 0b 暴露的「单律池 epi_std ≡ 0 结构性 OOD 盲区」（复用冻结的 0a 评测尺子，零尺子变动）。

病根回顾（阶段 0b 发现）：
  退役僵尸 Law#0 后，在 Stage 2 突变发生但 Law#2 尚未建档的 23 步盲区（step 90..112）内，
  去导师池子里只剩 Law#1 一条律 -> 律间分歧 epi_std ≡ 0.00°C -> 系统“不知道自己正在全体一起错”。

本阶段唯一架构补丁（严格因果、不偷看当帧 T_real[t]，并公平施加给 Softmax 与 v9.2）：
  1. 维护因果残差惊奇度（仅用 t-1 及以前已发生的真实温度误差）：
       err_ema_t = (1 - alpha) * err_ema_{t-1} + alpha * |T_pred_{t-1} - T_real_{t-1}|
     扣除传感器/工况常规噪声死区 deadband 后，得到 OOD 惊奇不确定度：
       surp_unc = max(0.0, err_ema_t - deadband)
  2. 统一认知不确定度（律间分歧 与 现实残差惊奇 取上包络）：
       u_cog = max(epi_std, surp_unc)
     -> 安全裕量自然变为：margin = 0.8 + min(3.5, max(1.15 * epi_std, 1.15 * surp_unc) + 2.4 * alert_w)
     -> 归因拒答自然变为：max_pi < 0.55 或 u_cog > 1.20°C 即判 Abstain（触发探针/保守护芯）
     -> 稳态噪声期内 surp_unc ≈ 0，不靠全局拉高保守度作弊。

严格披露与汇报纪律：
  - seed=42 单次与 10 种子统计严格分列，绝不混拼；
  - 归因准确率必须与覆盖率、混淆矩阵成对汇报；
  - 当前仍为 n=1 条轨迹（n_danger=6，零事件 95% 上界 3/6=50%），false_commit_rate 仍为 N/A，
    仅作机制补洞验证与冻结尺子，不作统计显著性或产线验证宣称。
"""

import json
import math
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch

import eval_metrics as em
import stage0b_hygiene_audit as s0b

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(DIR, "results")
REPORT_0A = os.path.join(RES_DIR, "stage0a_eval_report.json")
REPORT_0B = os.path.join(RES_DIR, "stage0b_hygiene_report.json")
REPORT_0C = os.path.join(RES_DIR, "stage0c_ood_gate_report.json")

# 阶段 0c 物理先验常数（人声明并披露，未在 6 个危险帧上调参）
OOD_EMA_ALPHA = 0.50       # 约 1s (2步) 响应时间常数的因果残差滑动均值
OOD_NOISE_DEADBAND = 0.55  # 常规传感器与热管拟合噪声死区 (°C)
OOD_SURP_MULT = 1.15       # 与 epi_std 采用完全相同的 1.15 系数（不额外加神秘放大倍数）


class OODAwareTwoBankStream(s0b.CleanTwoBankStreamV92):
    """在 0b 清理版双岸流上接入因果残差惊奇度下限 u_cog = max(epi_std, surp_unc)。"""

    def __init__(self, law0: em.ThermalLaw, t_redline: float, dt: float,
                 cfg: em.EvalConfig, mentor_law_init: Optional[em.ThermalLaw] = None):
        super().__init__(law0, t_redline, dt, cfg, mentor_law_init)
        self.causal_err_ema: float = 0.0  # 严格因果：仅在观测到 T_real 后才更新，供下一帧使用

    def step_update(self, T1_prev: float, u: float, P_real: float, T1_real: float, learn_sigma: bool = True):
        # 1. 严格因果：先用上一帧为止的 causal_err_ema 计算本帧 OOD 惊奇不确定度
        surp_unc = max(0.0, self.causal_err_ema - OOD_NOISE_DEADBAND)

        # 2. 复用 0b 核心预测与更新（不改双岸坐标 x 演化方程）
        res = super().step_update(T1_prev, u, P_real, T1_real, learn_sigma=learn_sigma)
        raw_epi_std = res["epi_std"]
        sig = self.sigma
        alert_w = math.exp(-(self.alert_x ** 2) / (2.0 * sig * sig))

        # 3. 统一认知不确定度 u_cog = max(epi_std, surp_unc) 与裕量重算（均在看到 T1_real 之前定型）
        # 注意：alert_x 在 super().step_update 末尾刚更新了当帧，为确保严格因果，重用当帧之前的 alert 近似：
        # 实际上 super().step_update 里算 margin 用的是更新前的 alert_x，这里直接从原 margin 反推 alert 项：
        orig_margin = res["margin"]
        orig_alert_term = max(0.0, (orig_margin - 0.8) - 1.15 * raw_epi_std)
        u_cog = max(raw_epi_std, surp_unc)
        new_margin = 0.8 + min(3.5, max(1.15 * raw_epi_std, OOD_SURP_MULT * surp_unc) + orig_alert_term)

        # 4. 观测完当帧 T1_real 后，更新因果残差 EMA 留给下一帧（零未来信息泄露）
        curr_err = abs(res["T_pred"] - T1_real)
        self.causal_err_ema = (1.0 - OOD_EMA_ALPHA) * self.causal_err_ema + OOD_EMA_ALPHA * curr_err

        res["raw_epi_std"] = raw_epi_std
        res["surp_unc"] = surp_unc
        res["epi_std"] = u_cog       # 送入冻结尺子 eval_metrics，同步驱动选择性风险与 Abstain 拒答
        res["margin"] = new_margin
        return res


def run_softmax_0c(trace, laws, meta, cfg):
    """公平对照：给 4 步 Softmax 装上完全相同的因果 OOD 惊奇度裕量与拒答门控。"""
    dt = meta["constants"]["ctrl_dt"]
    law0, law1, law2 = laws[0], laws[1], laws[2]
    nodes = [em.TwoBankNode("Law#0(幼年先验)", "law", x=0.0, law=law0, T2_sim=cfg.law0_T2_init)]
    err_hist: Dict[str, List[float]] = {"Law#0(幼年先验)": [cfg.softmax_err_init_law0]}
    causal_err_ema = 0.0

    outs, snapshots = [], []
    T_prev, P_prev = trace[0]["T_real"], trace[0]["P"]
    for i, h in enumerate(trace):
        if i == law1.born_step:
            nodes = [n for n in nodes if not n.name.startswith("Law#0")]
            err_hist.pop("Law#0(幼年先验)", None)
            t2_1 = s0b.init_t2(law1, T_prev, P_prev, cfg.law1_T2_offset, use_phys_eq=True)
            nodes.append(em.TwoBankNode("Law#1(正常散热)", "law", x=0.0, law=law1, T2_sim=t2_1))
            err_hist["Law#1(正常散热)"] = [cfg.softmax_err_init_new]
        if i == law2.born_step:
            t2_2 = s0b.init_t2(law2, T_prev, P_prev, cfg.law2_T2_offset, use_phys_eq=True)
            nodes.append(em.TwoBankNode("Law#2(静音限功)", "law", x=0.0, law=law2, T2_sim=t2_2))
            err_hist["Law#2(静音限功)"] = [cfg.softmax_err_init_new]

        t_preds, p_preds = [], []
        for n in nodes:
            tp, _, pp = n.predict(T_prev, h["u"], dt)
            t_preds.append(tp)
            p_preds.append(pp)
        t_arr = np.array(t_preds, dtype=np.float64)

        recent_e = np.array([np.mean(err_hist[n.name][-cfg.softmax_window:]) for n in nodes], dtype=np.float64)
        logits = -recent_e / cfg.softmax_tau
        logits -= logits.max()
        w = np.exp(logits)
        pi = w / (w.sum() + 1e-9)

        T_hat = float(np.sum(pi * t_arr))
        raw_epi_std = float(np.sqrt(np.sum(pi * (t_arr - T_hat) ** 2)))
        surp_unc = max(0.0, causal_err_ema - OOD_NOISE_DEADBAND)
        u_cog = max(raw_epi_std, surp_unc)
        margin = 0.8 + min(3.5, max(1.15 * raw_epi_std, OOD_SURP_MULT * surp_unc))
        snapshots.append([(n.law, float(n.T2_sim), float(pi[idx])) for idx, n in enumerate(nodes)])

        T_real, P_real = h["T_real"], h["P"]
        for idx, n in enumerate(nodes):
            _, n.T2_sim = n.law.step_power_np(T_prev, n.T2_sim, P_real, dt=dt)
            e_all = math.sqrt((t_preds[idx] - T_real) ** 2 + ((p_preds[idx] - P_real) / 10.0) ** 2)
            err_hist[n.name].append(e_all)

        causal_err_ema = (1.0 - OOD_EMA_ALPHA) * causal_err_ema + OOD_EMA_ALPHA * abs(T_hat - T_real)
        outs.append({
            "T_pred": T_hat,
            "margin": margin,
            "epi_std": u_cog,
            "raw_epi_std": raw_epi_std,
            "surp_unc": surp_unc,
            "pi_map": {n.name: float(pi[idx]) for idx, n in enumerate(nodes)},
        })
        T_prev, P_prev = T_real, P_real

    def openloop_fn(t, t_start, us_h):
        return em.rollout_ensemble_openloop(snapshots[t], t_start, us_h, dt)

    res = em.evaluate_predictions("近期误差Softmax (0c+OOD门控)", trace, outs, meta, cfg, openloop_fn)
    return res, outs


def run_v92_0c(trace, laws, mentor_init_law, meta, cfg, use_mentor: bool, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dt = meta["constants"]["ctrl_dt"]
    t_red = meta["constants"]["t_redline"]
    s2 = meta["events"]["s2_start"]
    s3 = meta["events"]["s3_start"]
    teach_step = meta["events"]["teach_step"]
    law0, law1, law2 = laws[0], laws[1], laws[2]

    stream = OODAwareTwoBankStream(
        law0, t_redline=t_red, dt=dt, cfg=cfg,
        mentor_law_init=(mentor_init_law if use_mentor else None),
    )

    outs, snapshots = [], []
    T_prev, P_prev = trace[0]["T_real"], trace[0]["P"]
    for i, h in enumerate(trace):
        if i == law1.born_step:
            stream.retire_law0()
            t2_1 = s0b.init_t2(law1, T_prev, P_prev, cfg.law1_T2_offset, use_phys_eq=True)
            stream.nodes.append(
                em.TwoBankNode("Law#1(正常散热)", "law", x=cfg.law1_init_x, bed_depth=0.3,
                               law=law1, T2_sim=t2_1)
            )
        if use_mentor and i == s2:
            m_node = next(n for n in stream.nodes if n.kind == "mentor")
            m_node.law = law1
            m_node.x = cfg.mentor_s2_reset_x
            m_node.bed_depth = cfg.mentor_s2_reset_bed
        if i == law2.born_step:
            t2_2 = s0b.init_t2(law2, T_prev, P_prev, cfg.law2_T2_offset, use_phys_eq=True)
            stream.nodes.append(
                em.TwoBankNode("Law#2(静音限功)", "law", x=cfg.law2_init_x, bed_depth=0.3,
                               law=law2, T2_sim=t2_2)
            )
        if use_mentor and i == teach_step:
            m_node = next(n for n in stream.nodes if n.kind == "mentor")
            m_node.law = em.absorb_law_with_jitter(law2)

        res = stream.step_update(T_prev, h["u"], h["P"], h["T_real"], learn_sigma=(i < s3))
        snapshots.append(res.pop("snapshot"))
        outs.append(res)
        T_prev, P_prev = h["T_real"], h["P"]

    def openloop_fn(t, t_start, us_h):
        return em.rollout_ensemble_openloop(snapshots[t], t_start, us_h, dt)

    label = f"双岸流 v9.2 (0c含导师,seed={seed})" if use_mentor else "双岸流 v9.2 (0c去导师+OOD)"
    res = em.evaluate_predictions(label, trace, outs, meta, cfg, openloop_fn)
    return res, outs


def inspect_blind_zone(name: str, trace: List[dict], outs: List[dict], s2: int, law2_born: int, cfg: em.EvalConfig):
    """专门解剖 Stage 2 前 23 步盲区（step 90..112，仅剩单律 Law#1 时）的行为。"""
    seg = outs[s2:law2_born]
    raw_epi = [o["raw_epi_std"] for o in seg]
    surp = [o["surp_unc"] for o in seg]
    mgn = [o["margin"] for o in seg]
    abstain_cnt = sum(1 for o in seg if o["epi_std"] > cfg.abstain_std_thresh or max(o["pi_map"].values()) < cfg.abstain_pi_thresh)
    return {
        "method": name,
        "window_steps": len(seg),
        "raw_epi_std_mean": float(np.mean(raw_epi)),
        "surp_unc_mean": float(np.mean(surp)),
        "surp_unc_max": float(np.max(surp)),
        "margin_mean": float(np.mean(mgn)),
        "abstain_steps": abstain_cnt,
        "abstain_rate": abstain_cnt / max(1, len(seg)),
    }


def main():
    trace, laws, mentor_init_law, meta = em.load_data()
    cfg = em.EvalConfig()
    s2 = meta["events"]["s2_start"]
    law2_born = laws[2].born_step

    with open(REPORT_0A, "r", encoding="utf-8") as f:
        rep_0a = json.load(f)
    with open(REPORT_0B, "r", encoding="utf-8") as f:
        rep_0b = json.load(f)
    b0_by = {r["method"]: r for r in rep_0b["results_0b"]}

    sm_0c, sm_outs = run_softmax_0c(trace, laws, meta, cfg)
    v92_nom_0c, v92_nom_outs = run_v92_0c(trace, laws, mentor_init_law, meta, cfg, use_mentor=False, seed=42)
    v92_m_s42_0c, v92_m_outs = run_v92_0c(trace, laws, mentor_init_law, meta, cfg, use_mentor=True, seed=42)
    v92_m_10_0c = [run_v92_0c(trace, laws, mentor_init_law, meta, cfg, use_mentor=True, seed=sd)[0] for sd in range(10)]

    print("=" * 118)
    print("  AxiomShift 阶段 0c：OOD 因果惊奇度裕量与拒答门控补洞审计（0b -> 0c 严格同尺子对照，n=1 仅作机制验真）")
    print("=" * 118)
    print(f"  声明常数：alpha={OOD_EMA_ALPHA}, deadband={OOD_NOISE_DEADBAND}°C, mult={OOD_SURP_MULT}（与 epi_std 一致，无额外放大）\n")

    print("[表 1] 0b -> 0c 主指标四件套前后对照（seed=42 单次与 10 种子严格分列；归因覆盖率/准确率成对汇报）")
    print(f"  {'方法':28s} | {'上界误报(3/n)':14s} | {'归因覆/准(0b->0c)':21s} | {'选择性低估100->80%':18s} | {'过保误警':13s} | {'S2裕量':11s} | {'上界覆盖':11s}")
    print("  " + "-" * 114)

    pairs = [
        ("近期误差Softmax (纯法典,无导师)", sm_0c),
        ("双岸流 v9.2 (去导师同条件)", v92_nom_0c),
        ("双岸流 v9.2 (含导师,seed=42)", v92_m_s42_0c),
    ]
    for old_key, r_new in pairs:
        r_old = b0_by[old_key]
        fs0, fs1 = r_old["false_safe"]["bound_hits"], r_new["false_safe"]["bound_hits"]
        fs1_s = f"{fs0}/6 -> 0(≤50%)" if fs1 == 0 else f"{fs0}/6 -> {fs1}/6"
        c0, a0 = r_old["attribution"]["coverage"] * 100, r_old["attribution"]["acc_on_answered"] * 100
        c1, a1 = r_new["attribution"]["coverage"] * 100, r_new["attribution"]["acc_on_answered"] * 100
        sr1 = r_new["selective_risk"]
        oc0, oc1 = r_old["safety_cost_proxy"]["over_conservative_alarm_rate"] * 100, r_new["safety_cost_proxy"]["over_conservative_alarm_rate"] * 100
        mg0, mg1 = r_old["safety_cost_proxy"]["s2_steady_margin"], r_new["safety_cost_proxy"]["s2_steady_margin"]
        uc0, uc1 = r_old["coverage"]["upper_bound_cov"] * 100, r_new["coverage"]["upper_bound_cov"] * 100
        print(f"  {r_new['method']:26s} | {fs1_s:14s} | {c0:2.0f}%/{a0:2.0f}% -> {c1:2.0f}%/{a1:2.0f}% | "
              f"{sr1['cov_100']['under_mean']:4.2f} -> {sr1['cov_80']['under_mean']:4.2f}°C   | "
              f"{oc0:4.1f}%->{oc1:4.1f}% | {mg0:4.2f}->{mg1:4.2f} | {uc0:4.1f}%->{uc1:4.1f}%")

    # 10 种子统计单独列出（0a / 0b / 0c 完整三列，不与 seed=42 混拼）
    m10_0a = rep_0a["v92_with_mentor_10seed"]
    m10_0b = rep_0b["v92_with_mentor_10seed_0b"]
    m10_all_0c = [x["mae_1step"]["all"] for x in v92_m_10_0c]
    m10_mgn_0c = [x["safety_cost_proxy"]["s2_steady_margin"] for x in v92_m_10_0c]
    m10_fs_0c = [x["false_safe"]["bound_hits"] for x in v92_m_10_0c]
    print("\n[表 2] 含导师 v9.2 10 种子独立汇总（0a / 0b / 0c 三阶段完整对齐，绝不混拼）")
    print(f"  · 0a 原版: All MAE = {m10_0a['all_mean']:.3f}±{m10_0a['all_std']:.3f}°C | S2裕量 = {m10_0a['s2_margin_mean']:.2f}±{m10_0a['s2_margin_std']:.2f}°C")
    print(f"  · 0b 清理: All MAE = {m10_0b['all_mean']:.3f}±{m10_0b['all_std']:.3f}°C | S2裕量 = {m10_0b['s2_margin_mean']:.2f}±{m10_0b['s2_margin_std']:.2f}°C")
    print(f"  · 0c 补洞: All MAE = {np.mean(m10_all_0c):.3f}±{np.std(m10_all_0c):.3f}°C | S2裕量 = {np.mean(m10_mgn_0c):.2f}±{np.std(m10_mgn_0c):.2f}°C | 上界误报 = {min(m10_fs_0c)}~{max(m10_fs_0c)}/6")

    # 专项解剖：23 步盲区（step 90..112）
    bz_rows = [
        inspect_blind_zone("近期误差Softmax (0c)", trace, sm_outs, s2, law2_born, cfg),
        inspect_blind_zone("双岸流 v9.2 去导师 (0c)", trace, v92_nom_outs, s2, law2_born, cfg),
        inspect_blind_zone("双岸流 v9.2 含导师 (0c,s42)", trace, v92_m_outs, s2, law2_born, cfg),
    ]
    print(f"\n[表 3] 专项解剖：Stage 2 前 {law2_born - s2} 步盲区（step {s2}..{law2_born-1}，Law#2 尚未建档，单律池 epi_std ≡ 0）")
    print(f"  {'方法':28s} | {'原分歧epi_std':12s} | {'因果惊奇均值/峰值':16s} | {'盲区均裕量':10s} | {'盲区主动拒答(触发探针)':20s}")
    print("  " + "-" * 96)
    for bz in bz_rows:
        print(f"  {bz['method']:26s} | {bz['raw_epi_std_mean']:10.2f}°C | {bz['surp_unc_mean']:6.2f} / {bz['surp_unc_max']:5.2f}°C | "
              f"{bz['margin_mean']:8.2f}°C | {bz['abstain_steps']:2d}/{bz['window_steps']} 步 ({bz['abstain_rate']*100:4.1f}%)")

    # 归因混淆矩阵明细（完整透明）
    print("\n[表 4] 阶段 0c 归因混淆矩阵明细（与覆盖率成对查验）")
    s1_reg = meta["events"]["stage_true_regime"]["stage1"]
    s2_reg = meta["events"]["stage_true_regime"]["stage2"]
    for r in [sm_0c, v92_nom_0c, v92_m_s42_0c]:
        print(f"  · {r['method']} (覆盖 {r['attribution']['coverage']*100:.1f}%, 条件准确 {r['attribution']['acc_on_answered']*100:.1f}%):")
        cm = r["attribution"]["confusion_matrix"]
        for tr_cls in (s1_reg, s2_reg):
            row_str = ", ".join(f"{k}:{v}" for k, v in cm[tr_cls].items() if v > 0)
            print(f"      真值={tr_cls:32s} -> {row_str}")

    # 逐帧解剖全部 6 个真实超红线帧（彻底看清哪一帧误报、为何误报）
    red_rows = []
    print(f"\n[表 5] 全部真实超红线帧（T_real > {meta['constants']['t_redline']}°C）逐帧解剖")
    print(f"  {'step':4s} | {'stage':6s} | {'T_real':6s} | {'v92_T':6s} {'mgn':5s} {'up':6s} {'epi':4s} {'surp':4s} | {'sm_T':6s} {'mgn':5s} {'up':6s}")
    print("  " + "-" * 86)
    for i, h in enumerate(trace):
        if h["T_real"] > meta["constants"]["t_redline"]:
            vo, so = v92_nom_outs[i], sm_outs[i]
            print(f"  {i:4d} | {h['stage']:6s} | {h['T_real']:6.2f} | "
                  f"{vo['T_pred']:6.2f} {vo['margin']:5.2f} {vo['T_pred']+vo['margin']:6.2f} {vo['raw_epi_std']:4.2f} {vo['surp_unc']:4.2f} | "
                  f"{so['T_pred']:6.2f} {so['margin']:5.2f} {so['T_pred']+so['margin']:6.2f}")
            red_rows.append({
                "step": i, "stage": h["stage"], "T_real": h["T_real"],
                "v92_nom": {"T_pred": vo["T_pred"], "margin": vo["margin"], "upper": vo["T_pred"] + vo["margin"],
                            "raw_epi": vo["raw_epi_std"], "surp_unc": vo["surp_unc"]},
                "softmax": {"T_pred": so["T_pred"], "margin": so["margin"], "upper": so["T_pred"] + so["margin"],
                            "raw_epi": so["raw_epi_std"], "surp_unc": so["surp_unc"]},
            })

    out_payload = {
        "stage": "0c_ood_surprise_margin_and_abstain_gate",
        "boundaries_disclosure": {
            "n_trajectories": 1,
            "n_danger_steps": 6,
            "rule3_95_ub_for_zero_hits": 0.50,
            "false_commit_rate": "N/A (待阶段 1 无突变对照轨迹)",
            "claim_boundary": "仅验证结构性 OOD 盲区补丁机制成立，不构成统计显著性或产线验证宣称",
        },
        "ood_gate_constants": {
            "ema_alpha": OOD_EMA_ALPHA,
            "noise_deadband_c": OOD_NOISE_DEADBAND,
            "surp_mult": OOD_SURP_MULT,
        },
        "results_0c_single": [sm_0c, v92_nom_0c, v92_m_s42_0c],
        "v92_with_mentor_10seed_all_stages": {
            "0a": m10_0a,
            "0b": m10_0b,
            "0c": {
                "all_mean": float(np.mean(m10_all_0c)),
                "all_std": float(np.std(m10_all_0c)),
                "s2_margin_mean": float(np.mean(m10_mgn_0c)),
                "s2_margin_std": float(np.std(m10_mgn_0c)),
                "bound_fs_min": int(min(m10_fs_0c)),
                "bound_fs_max": int(max(m10_fs_0c)),
            },
        },
        "blind_zone_23step_audit": bz_rows,
        "redline_frames_detail": red_rows,
    }
    with open(REPORT_0C, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存阶段 0c 补洞审计报告: {REPORT_0C}")


if __name__ == "__main__":
    main()
