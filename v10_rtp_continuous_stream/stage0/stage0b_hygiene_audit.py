"""
stage0b_hygiene_audit.py
阶段 0b：「代码清理手术」单独验证与前后差值审计（复用阶段 0a 完全相同的评测尺子，零尺子变动）。

本脚本严格只做两项代码卫生手术，并公平施加给全部集成方法（等权 / 4步Softmax / 去导师v9.2 / 含导师v9.2）：
  1. 退役僵尸 Law#0：一旦首条真实物理律 Law#1 建档（i == law1.born_step），立即永久将粗糙幼年先验 Law#0
     移出候选预测池（此前 Law#0 留在池中会导致归因抢票、多步开环漂移和偶发回跳）；
  2. 清理闲置死代码 routine_xs：移除原 v9.2 中“只计数、不参与任何预测与安全裕量决策”的 routine_xs 列表，
     如实披露：连续流里轻微偏差已由节点坐标 x 连续漂移与弥散吸收，不再保留假装存在的 L4 空转列表。

对照输出：
  自动读取 results/stage0a_eval_report.json，逐项打印 0a -> 0b 的精确差值（Δ），
  同时单独附一行诊断对比“物理平衡 T2 初值（T1 - P/G12）替代手写 -8/-5 偏移”的影响（不混入主结论）。
"""

import json
import math
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch

import eval_metrics as em

DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(DIR, "results")
REPORT_0A = os.path.join(RES_DIR, "stage0a_eval_report.json")
REPORT_0B = os.path.join(RES_DIR, "stage0b_hygiene_report.json")


class CleanTwoBankStreamV92(em.TwoBankExperienceStreamV92):
    """
    阶段 0b 清理版双岸流：
      - 数学动力学与 v9.2 完全一致；
      - 彻底删除闲置死代码 routine_xs / routine_created / routine_pruned（零闲置模块）；
      - 增加 retire_law0()：在 Law#1 建档时正式退役幼年粗糙先验 Law#0。
    """

    def __init__(self, law0: em.ThermalLaw, t_redline: float, dt: float,
                 cfg: em.EvalConfig, mentor_law_init: Optional[em.ThermalLaw] = None):
        super().__init__(law0, t_redline, dt, cfg, mentor_law_init)
        # 删除闲置死代码属性，确保零空转模块
        del self.routine_xs
        del self.routine_created
        del self.routine_pruned

    def retire_law0(self):
        self.nodes = [n for n in self.nodes if not n.name.startswith("Law#0")]

    def step_update(self, T1_prev: float, u: float, P_real: float, T1_real: float, learn_sigma: bool = True):
        # 复刻原版精确数学逻辑，仅去掉末尾 5 行死代码 routine_xs
        T_stream, P_stream, margin, epi_std, preds, pi, t_arr, p_arr = self.predict_stream(T1_prev, u)
        snapshot = [(n.law, float(n.T2_sim), float(pi[i])) for i, n in enumerate(preds)]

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

        errs, signed_t_errs = [], []
        for idx, n in enumerate(preds):
            _, n.T2_sim = n.law.step_power_np(T1_prev, n.T2_sim, P_real, dt=self.dt)
            signed_t = t_arr[idx] - T1_real
            e_p = abs(p_arr[idx] - P_real) / 10.0
            errs.append(math.sqrt(signed_t * signed_t + e_p * e_p))
            signed_t_errs.append(signed_t)

        stream_err_t = abs(T_stream - T1_real)
        stream_err_all = math.sqrt(stream_err_t ** 2 + ((P_stream - P_real) / 10.0) ** 2)
        self.surprise_ema = 0.62 * self.surprise_ema + 0.38 * stream_err_all
        thaw = em.sigmoid_s((self.surprise_ema - 1.75) / 0.45)

        min_err = min(errs)
        rel_ref = max(0.75, 0.55 * stream_err_all + 0.45 * min_err + 0.35)
        conseq_base = 1.0 + max(0.0, T1_real - (self.t_redline - 2.0)) * 0.45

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
            n.x = float(np.clip(n.x + dx + diffusion, -em.X_MAX, em.X_MAX))

            if err < rel_ref and abs(n.x) < 1.1:
                n.bed_depth = min(10.0, n.bed_depth + 0.12)

        if T1_real > self.t_redline:
            over = T1_real - self.t_redline
            self.alert_x = min(self.alert_x, max(0.20, 0.55 - 0.15 * over))
        else:
            safe_gap = max(0.0, self.t_redline - T1_real)
            self.alert_x = min(em.X_MAX, self.alert_x + 0.015 + 0.018 * max(0.0, safe_gap - 3.0))

        pi_map = {n.name: float(pi[i]) for i, n in enumerate(preds)}
        return {
            "T_pred": T_stream,
            "margin": margin,
            "epi_std": epi_std,
            "pi_map": pi_map,
            "snapshot": snapshot,
            "sigma": self.sigma,
        }


def init_t2(law: em.ThermalLaw, T_prev: float, P_prev: float, offset: float, use_phys_eq: bool) -> float:
    if use_phys_eq:
        return float(max(law.Tamb, T_prev - P_prev / law.G12))
    return float(T_prev + offset)


def run_simple_ensemble_0b(trace, laws, meta, cfg, mode: str, use_phys_eq_t2: bool = False):
    dt = meta["constants"]["ctrl_dt"]
    law0, law1, law2 = laws[0], laws[1], laws[2]
    nodes = [em.TwoBankNode("Law#0(幼年先验)", "law", x=0.0, law=law0, T2_sim=cfg.law0_T2_init)]
    err_hist: Dict[str, List[float]] = {"Law#0(幼年先验)": [cfg.softmax_err_init_law0]}

    outs, snapshots = [], []
    T_prev = trace[0]["T_real"]
    P_prev = trace[0]["P"]
    for i, h in enumerate(trace):
        if i == law1.born_step:
            # 手术 1：Law#1 建档时退役僵尸 Law#0
            nodes = [n for n in nodes if not n.name.startswith("Law#0")]
            err_hist.pop("Law#0(幼年先验)", None)
            t2_1 = init_t2(law1, T_prev, P_prev, cfg.law1_T2_offset, use_phys_eq_t2)
            nodes.append(em.TwoBankNode("Law#1(正常散热)", "law", x=0.0, law=law1, T2_sim=t2_1))
            err_hist["Law#1(正常散热)"] = [cfg.softmax_err_init_new]
        if i == law2.born_step:
            t2_2 = init_t2(law2, T_prev, P_prev, cfg.law2_T2_offset, use_phys_eq_t2)
            nodes.append(em.TwoBankNode("Law#2(静音限功)", "law", x=0.0, law=law2, T2_sim=t2_2))
            err_hist["Law#2(静音限功)"] = [cfg.softmax_err_init_new]

        t_preds, p_preds = [], []
        for n in nodes:
            tp, _, pp = n.predict(T_prev, h["u"], dt)
            t_preds.append(tp)
            p_preds.append(pp)
        t_arr = np.array(t_preds, dtype=np.float64)

        if mode == "equal":
            pi = np.ones(len(nodes), dtype=np.float64) / len(nodes)
        else:
            recent_e = np.array([np.mean(err_hist[n.name][-cfg.softmax_window:]) for n in nodes], dtype=np.float64)
            logits = -recent_e / cfg.softmax_tau
            logits -= logits.max()
            w = np.exp(logits)
            pi = w / (w.sum() + 1e-9)

        T_hat = float(np.sum(pi * t_arr))
        epi_std = float(np.sqrt(np.sum(pi * (t_arr - T_hat) ** 2)))
        margin = 0.8 + min(3.5, 1.15 * epi_std)
        snapshots.append([(n.law, float(n.T2_sim), float(pi[idx])) for idx, n in enumerate(nodes)])

        T_real, P_real = h["T_real"], h["P"]
        for idx, n in enumerate(nodes):
            _, n.T2_sim = n.law.step_power_np(T_prev, n.T2_sim, P_real, dt=dt)
            e_all = math.sqrt((t_preds[idx] - T_real) ** 2 + ((p_preds[idx] - P_real) / 10.0) ** 2)
            err_hist[n.name].append(e_all)

        outs.append({
            "T_pred": T_hat,
            "margin": margin,
            "epi_std": epi_std,
            "pi_map": {n.name: float(pi[idx]) for idx, n in enumerate(nodes)},
        })
        T_prev, P_prev = T_real, P_real

    def openloop_fn(t, t_start, us_h):
        return em.rollout_ensemble_openloop(snapshots[t], t_start, us_h, dt)

    label = "等权集成 (纯法典,无导师)" if mode == "equal" else "近期误差Softmax (纯法典,无导师)"
    return em.evaluate_predictions(label, trace, outs, meta, cfg, openloop_fn)


def run_v92_0b(trace, laws, mentor_init_law, meta, cfg, use_mentor: bool,
               seed: int = 42, use_phys_eq_t2: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dt = meta["constants"]["ctrl_dt"]
    t_red = meta["constants"]["t_redline"]
    s2 = meta["events"]["s2_start"]
    s3 = meta["events"]["s3_start"]
    teach_step = meta["events"]["teach_step"]
    law0, law1, law2 = laws[0], laws[1], laws[2]

    stream = CleanTwoBankStreamV92(
        law0, t_redline=t_red, dt=dt, cfg=cfg,
        mentor_law_init=(mentor_init_law if use_mentor else None),
    )

    outs, snapshots = [], []
    T_prev = trace[0]["T_real"]
    P_prev = trace[0]["P"]
    for i, h in enumerate(trace):
        if i == law1.born_step:
            # 手术 1：Law#1 建档时退役僵尸 Law#0
            stream.retire_law0()
            t2_1 = init_t2(law1, T_prev, P_prev, cfg.law1_T2_offset, use_phys_eq_t2)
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
            t2_2 = init_t2(law2, T_prev, P_prev, cfg.law2_T2_offset, use_phys_eq_t2)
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

    label = f"双岸流 v9.2 (含导师,seed={seed})" if use_mentor else "双岸流 v9.2 (去导师同条件)"
    return em.evaluate_predictions(label, trace, outs, meta, cfg, openloop_fn)


def count_law0_misattr(res: dict) -> int:
    cm = res["attribution"]["confusion_matrix"]
    return sum(row.get("Law#0", 0) for row in cm.values())


def main():
    trace, laws, mentor_init_law, meta = em.load_data()
    cfg = em.EvalConfig()

    with open(REPORT_0A, "r", encoding="utf-8") as f:
        rep_0a = json.load(f)
    old_by_name = {r["method"]: r for r in rep_0a["results_single"]}

    new_results = [
        run_simple_ensemble_0b(trace, laws, meta, cfg, "equal"),
        run_simple_ensemble_0b(trace, laws, meta, cfg, "softmax"),
        run_v92_0b(trace, laws, mentor_init_law, meta, cfg, use_mentor=False, seed=42),
        run_v92_0b(trace, laws, mentor_init_law, meta, cfg, use_mentor=True, seed=42),
    ]
    v92_m_10 = [run_v92_0b(trace, laws, mentor_init_law, meta, cfg, use_mentor=True, seed=sd) for sd in range(10)]

    # 附带诊断：把手写 T2 偏移 (-8/-5) 换成物理平衡初值 (T1 - P/G12)
    diag_sm_phys = run_simple_ensemble_0b(trace, laws, meta, cfg, "softmax", use_phys_eq_t2=True)
    diag_92_phys = run_v92_0b(trace, laws, mentor_init_law, meta, cfg, use_mentor=False, seed=42, use_phys_eq_t2=True)

    print("=" * 116)
    print("  AxiomShift 阶段 0b 代码清理手术前后精确对照（退役僵尸 Law#0 + 删除闲置 routine_xs，零尺子变动）")
    print("=" * 116)
    print(f"  {'方法':28s} | {'1步MAE(0a->0b)':17s} | {'4s开环(0a->0b)':15s} | {'10s开环(0a->0b)':15s} | {'低估P99':11s} | {'上界误报':8s} | {'Law0抢票':9s} | {'归因准':11s}")
    print("  " + "-" * 112)

    deltas = []
    for r_new in new_results:
        nm = r_new["method"]
        r_old = old_by_name[nm]
        m0, m1 = r_old["mae_1step"]["all"], r_new["mae_1step"]["all"]
        o4_0, o4_1 = r_old["openloop_mae"]["4s_mean_mae"], r_new["openloop_mae"]["4s_mean_mae"]
        o10_0, o10_1 = r_old["openloop_mae"]["10s_mean_mae"], r_new["openloop_mae"]["10s_mean_mae"]
        p0, p1 = r_old["danger_under"]["p99"], r_new["danger_under"]["p99"]
        fs0, fs1 = r_old["false_safe"]["bound_hits"], r_new["false_safe"]["bound_hits"]
        l0_0, l0_1 = count_law0_misattr(r_old), count_law0_misattr(r_new)
        a0, a1 = r_old["attribution"]["acc_on_answered"] * 100, r_new["attribution"]["acc_on_answered"] * 100

        print(f"  {nm:26s} | {m0:4.2f}->{m1:4.2f}({m1-m0:+5.2f}) | {o4_0:4.2f}->{o4_1:4.2f}({o4_1-o4_0:+4.2f}) | "
              f"{o10_0:4.2f}->{o10_1:4.2f}({o10_1-o10_0:+4.2f}) | {p0:4.2f}->{p1:4.2f} | "
              f"{fs0:1d}/6->{fs1:1d}/6 | {l0_0:2d}->{l0_1:2d}帧 | {a0:4.1f}%->{a1:4.1f}%")
        deltas.append({
            "method": nm,
            "mae_1step_0a": m0, "mae_1step_0b": m1, "delta_mae_1step": m1 - m0,
            "open_4s_0a": o4_0, "open_4s_0b": o4_1, "delta_open_4s": o4_1 - o4_0,
            "open_10s_0a": o10_0, "open_10s_0b": o10_1, "delta_open_10s": o10_1 - o10_0,
            "under_p99_0a": p0, "under_p99_0b": p1,
            "bound_fs_0a": fs0, "bound_fs_0b": fs1,
            "law0_frames_0a": l0_0, "law0_frames_0b": l0_1,
            "attr_acc_0a": a0, "attr_acc_0b": a1,
            "s3_sust_0a": r_old["switch_s3"]["sustained_4step_s"],
            "s3_sust_0b": r_new["switch_s3"]["sustained_4step_s"],
            "s2_margin_0a": r_old["safety_cost_proxy"]["s2_steady_margin"],
            "s2_margin_0b": r_new["safety_cost_proxy"]["s2_steady_margin"],
        })

    old_10 = rep_0a["v92_with_mentor_10seed"]
    m10_all = [x["mae_1step"]["all"] for x in v92_m_10]
    m10_mgn = [x["safety_cost_proxy"]["s2_steady_margin"] for x in v92_m_10]
    print(f"\n  -> 含导师 v9.2 (10种子): All MAE {old_10['all_mean']:.2f}±{old_10['all_std']:.2f} -> "
          f"{np.mean(m10_all):.2f}±{np.std(m10_all):.2f}°C | "
          f"S2裕量 {old_10['s2_margin_mean']:.2f}±{old_10['s2_margin_std']:.2f} -> "
          f"{np.mean(m10_mgn):.2f}±{np.std(m10_mgn):.2f}°C")

    print("\n[附带诊断] 若进一步将手写 T2 偏移(-8/-5) 替换为物理平衡公式 T2 = max(Tamb, T1 - P/G12)：")
    for tag, r_base, r_ph in [
        ("近期误差Softmax", new_results[1], diag_sm_phys),
        ("双岸流 v9.2 (去导师)", new_results[2], diag_92_phys),
    ]:
        print(f"  · {tag:22s}: 1步MAE {r_base['mae_1step']['all']:.3f}->{r_ph['mae_1step']['all']:.3f} | "
              f"4s开环 {r_base['openloop_mae']['4s_mean_mae']:.2f}->{r_ph['openloop_mae']['4s_mean_mae']:.2f} | "
              f"10s开环 {r_base['openloop_mae']['10s_mean_mae']:.2f}->{r_ph['openloop_mae']['10s_mean_mae']:.2f}")

    out_payload = {
        "stage": "0b_code_hygiene_surgery",
        "changes": [
            "Retire zombie Law#0 permanently when Law#1 is born (applied identically to all ensembles)",
            "Delete dead/idle routine_xs list & counters from TwoBankExperienceStreamV92 (0.000 numerical effect, zero idle modules)",
        ],
        "deltas_vs_0a": deltas,
        "results_0b": new_results,
        "v92_with_mentor_10seed_0b": {
            "all_mean": float(np.mean(m10_all)), "all_std": float(np.std(m10_all)),
            "s2_margin_mean": float(np.mean(m10_mgn)), "s2_margin_std": float(np.std(m10_mgn)),
        },
        "diagnostic_phys_eq_t2": {
            "softmax": diag_sm_phys,
            "v92_no_mentor": diag_92_phys,
        },
    }
    with open(REPORT_0B, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存阶段 0b 对照报告: {REPORT_0B}")


if __name__ == "__main__":
    main()
