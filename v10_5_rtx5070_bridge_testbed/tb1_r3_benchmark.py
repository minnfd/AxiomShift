# -*- coding: utf-8 -*-
"""Round 3 一次性封存评测：只加载冻结参数，绝不在 Round 3 上重训或调参。

仅用 data_r3/calib_r3_nominal.csv 拟合 GPUGreyBoxLaw，在 20 条未见封存 test 上
评测 7 个对照方法，按 tb1_r3_preregistration.json 的 6 条预注册判据诚实裁决。
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tb1_r2_benchmark import calibrate_nominal_gpu_law
from tb1_r3_engine import (BASES, TB1R3Knobs, load_rows, run_axiomshift_r3,
                           run_baseline, summarize_trajectories)

PREREG_JSON = os.path.join(HERE, "tb1_r3_preregistration.json")
FROZEN_JSON = os.path.join(HERE, "results", "tb1_r3_frozen_params.json")
MANIFEST_JSON = os.path.join(HERE, "data_r3", "tb1_r3_manifest.json")
CALIB_CSV = os.path.join(HERE, "data_r3", "calib_r3_nominal.csv")
OUT_JSON = os.path.join(HERE, "results", "tb1_r3_sealed_test_raw.json")
OUT_PNG = os.path.join(HERE, "results", "tb1_r3_summary.png")

AXIOM_METHODS = ("AxiomShift_R3_Default", "AxiomShift_R3_SparseCoordOpt",
                 "AxiomShift_R3_SparseDiffMeta")
METHODS = list(BASES) + list(AXIOM_METHODS)
PLOT_LABELS = {
    "Persistence": "Persistence",
    "Fixed_Nominal_GreyBox": "Fixed\nGreyBox",
    "Naive_Continuous_EKF": "Naive\nEKF",
    "Discrete_Softmax_Codex": "Softmax\nCodex",
    "AxiomShift_R3_Default": "R3\nDefault",
    "AxiomShift_R3_SparseCoordOpt": "R3\nCoordOpt",
    "AxiomShift_R3_SparseDiffMeta": "R3\nDiffMeta",
}
BAR_COLORS = ["#9e9e9e", "#8d99ae", "#e76f51", "#f4a261", "#2a9d8f", "#7b2cbf", "#1d3557"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def composite_J(s):
    """与 tb1_r3_sensitivity.py 完全一致的复合目标 J。"""
    return (s["mae_5s"]["mean"] + 0.5 * s["under_p99"]["mean"]
            + 6.0 * s["pooled_fs_rate"] + 2.0 * s["over_conservative_rate"]["mean"]
            + 6.0 * s["false_commit_rate"]
            + 5.0 * (1.0 - s["sensor_abstain_rate"])
            + 10.0 * s["non_sensor_false_lock_rate"])


def make_plot(sums, frozen):
    x = np.arange(len(METHODS))
    labels = [PLOT_LABELS[m] for m in METHODS]
    fig, axes = plt.subplots(1, 3, figsize=(20.0, 6.2), dpi=150,
                             gridspec_kw={"width_ratios": [1.35, 1.05, 1.15]})

    # 面板 1：2s / 5s 纯开环 MAE（轨迹级 mean ± std）
    ax = axes[0]
    w = 0.36
    m2 = [sums[m]["mae_2s"]["mean"] for m in METHODS]
    s2 = [sums[m]["mae_2s"]["std"] for m in METHODS]
    m5 = [sums[m]["mae_5s"]["mean"] for m in METHODS]
    s5 = [sums[m]["mae_5s"]["std"] for m in METHODS]
    b1 = ax.bar(x - w / 2, m2, w, yerr=s2, capsize=3, label="2s (4步) 纯开环 MAE", color="#5aa9e6")
    b2 = ax.bar(x + w / 2, m5, w, yerr=s5, capsize=3, label="5s (10步) 纯开环 MAE", color="#1d3557")
    for bars, errs in ((b1, s2), (b2, s5)):
        for bar, sd in zip(bars, errs):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.14, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    top1 = max(h + sd for h, sd in zip(m2, s2))
    top2 = max(h + sd for h, sd in zip(m5, s5))
    ax.set_ylim(0, max(top1, top2) * 1.28 + 0.65)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("温度误差 (°C) ↓越低越好", fontsize=9.5)
    ax.set_title("R3 封存集：2s / 5s 纯开环 MAE（轨迹级 mean±std）", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # 面板 2：危险低估 P99（轨迹级 mean ± std）
    ax = axes[1]
    p99 = [sums[m]["under_p99"]["mean"] for m in METHODS]
    sp99 = [sums[m]["under_p99"]["std"] for m in METHODS]
    bars = ax.bar(x, p99, 0.62, yerr=sp99, capsize=3, color=BAR_COLORS, alpha=0.92)
    for bar, sd in zip(bars, sp99):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.16, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_ylim(0, max(h + sd for h, sd in zip(p99, sp99)) * 1.28 + 0.65)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("危险低估 P99 (°C) ↓越低越好", fontsize=9.5)
    ax.set_title("真实硅片危险低估尾部（轨迹级 P99）", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # 面板 3：Sparse DiffMeta 4 旋钮 MAP 先验训练收敛（损失 + 归一化 4 旋钮路径）
    ax = axes[2]
    losses = frozen["sparse_diffmeta"]["loss_history"]
    traj = frozen["sparse_diffmeta"]["epoch_trajectory"]
    defaults = frozen["frozen_knobs"]["AxiomShift_R3_Default"]
    epochs = list(range(1, len(losses) + 1))
    ax.plot(epochs, losses, color="#1d3557", lw=2.4, label="元损失 (左轴)")
    ax.set_xlabel("PyTorch 元学习 Epoch", fontsize=9.5)
    ax.set_ylabel("MAP 元损失", fontsize=9.5, color="#1d3557")
    ax.tick_params(axis="y", labelcolor="#1d3557")
    ax.grid(alpha=0.25)

    ax_r = ax.twinx()
    knob_colors = {"p_deadband_mult": "#e76f51", "snap_thresh_mult": "#2a9d8f",
                   "ema_mix": "#7b2cbf", "slide_alpha": "#e9a23b"}
    for name in frozen["selected_4_knobs"]:
        vals = [t[name] / defaults[name] for t in traj]
        ax_r.plot(epochs, vals, lw=1.7, color=knob_colors[name], label=f"{name} / 默认")
    ax_r.axhline(1.0, color="#666666", ls="--", lw=1.0)
    ax_r.set_ylabel("旋钮 / 标称默认值 (右轴)", fontsize=9.5)
    norm_vals = [t[name] / defaults[name] for t in traj for name in frozen["selected_4_knobs"]]
    lo, hi = min(norm_vals), max(norm_vals)
    pad = max(0.08, (hi - lo) * 0.25)
    ax_r.set_ylim(lo - pad, hi + pad)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax_r.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper right", framealpha=0.92)
    ax.set_title("Sparse DiffMeta：MAP 先验收敛与 4 旋钮零塌缩", fontsize=10.5, fontweight="bold")
    ax.set_xlim(1, len(epochs))

    fig.suptitle("TB1 Round 3 封存评测（20 条未见 RTX 5070 真硅片轨迹 · 零标签稀疏元学习）",
                 fontsize=12.5, fontweight="bold", y=0.98)
    plt.subplots_adjust(left=0.055, right=0.975, bottom=0.16, top=0.88, wspace=0.30)
    plt.savefig(OUT_PNG, dpi=150)
    plt.close(fig)


def main():
    with open(PREREG_JSON, "r", encoding="utf-8") as f:
        prereg = json.load(f)
    with open(FROZEN_JSON, "r", encoding="utf-8") as f:
        frozen = json.load(f)
    with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert frozen["status"] == "FROZEN_BEFORE_R3_COLLECTION", "冻结参数状态异常！"
    assert prereg["status"] == "FROZEN_BEFORE_R3_COLLECTION", "预注册状态异常！"

    law = calibrate_nominal_gpu_law(load_rows(CALIB_CSV))
    knobs = {m: TB1R3Knobs(**frozen["frozen_knobs"][m]) for m in AXIOM_METHODS}
    default_knobs = TB1R3Knobs()

    test_specs = [sp for sp in manifest["traces"]
                  if sp["split"] == "test"
                  and os.path.exists(os.path.join(HERE, "data_r3", sp["csv_file"]))]
    assert len(test_specs) == 20, f"封存 test 应为 20 条，实际 {len(test_specs)}"

    all_raw = {m: [] for m in METHODS}
    for sp in test_specs:
        rows = load_rows(os.path.join(HERE, "data_r3", sp["csv_file"]))
        for m in METHODS:
            if m in BASES:
                rec = run_baseline(m, rows, law, default_knobs, sp)
            else:
                rec = run_axiomshift_r3(rows, law, knobs[m], sp)
                rec["method"] = m
            all_raw[m].append(rec)

    sums, J_vals = {}, {}
    for m in METHODS:
        sums[m] = summarize_trajectories(all_raw[m])
        J_vals[m] = composite_J(sums[m])
        s = sums[m]
        print(f"{m:32s} J={J_vals[m]:7.3f} | 5s={s['mae_5s']['mean']:.3f}±{s['mae_5s']['std']:.3f} "
              f"| P99={s['under_p99']['mean']:.3f} | FalseCmt={s['false_commit_rate']:.3f} "
              f"| SensAbst={s['sensor_abstain_rate']:.3f} | NonSensLock={s['non_sensor_false_lock_rate']:.3f}")

    dm, per, fix = sums["AxiomShift_R3_SparseDiffMeta"], sums["Persistence"], sums["Fixed_Nominal_GreyBox"]
    sm = sums["Discrete_Softmax_Codex"]
    co = sums["AxiomShift_R3_SparseCoordOpt"]
    df = sums["AxiomShift_R3_Default"]
    th = prereg["falsification_checks"]["checks"]
    checks = {
        "r3_diffmeta_beats_persistence_and_fixed_5s": (
            dm["mae_5s"]["mean"] < min(per["mae_5s"]["mean"], fix["mae_5s"]["mean"])),
        "r3_diffmeta_beats_or_ties_softmax_5s": (
            dm["mae_5s"]["mean"] <= sm["mae_5s"]["mean"] + th["r3_diffmeta_beats_or_ties_softmax_5s"]["tolerance"]),
        "r3_diffmeta_improves_over_default": (
            J_vals["AxiomShift_R3_SparseDiffMeta"] < J_vals["AxiomShift_R3_Default"]
            or (dm["false_commit_rate"] < df["false_commit_rate"]
                and dm["mae_5s"]["mean"] <= df["mae_5s"]["mean"] + th["r3_diffmeta_improves_over_default"]["alt_tolerance_mae_5s"])),
        "r3_diffmeta_competitive_with_coordopt": (
            dm["mae_5s"]["mean"] <= co["mae_5s"]["mean"] + th["r3_diffmeta_competitive_with_coordopt"]["tolerance_mae_5s"]
            and dm["under_p99"]["mean"] <= co["under_p99"]["mean"] + th["r3_diffmeta_competitive_with_coordopt"]["tolerance_under_p99"]),
        "r3_false_commit_le_25pct": (
            dm["false_commit_rate"] <= th["r3_false_commit_le_25pct"]["threshold"]),
        "r3_fsm_abstain_and_clean": (
            dm["sensor_abstain_rate"] >= th["r3_fsm_abstain_and_clean"]["sensor_abstain_rate_min"]
            and dm["non_sensor_false_lock_rate"] <= th["r3_fsm_abstain_and_clean"]["non_sensor_false_lock_rate_max"]),
    }
    assert set(checks) == set(th), "预注册判据条目不齐！"
    print("\n[预注册证伪判据裁决]")
    for name, ok in checks.items():
        print(f"  · {name:46s}: {'PASS' if ok else 'FALSIFIED'}")

    make_plot(sums, frozen)
    payload = {
        "protocol_version": prereg["protocol_version"],
        "claim_boundary": prereg["claim_boundary"],
        "gpu_name": manifest.get("gpu_name", "NVIDIA GeForce RTX 5070 Laptop GPU"),
        "n_test_traces": len(test_specs),
        "nominal_law": law.__dict__,
        "frozen_knobs": frozen["frozen_knobs"],
        "composite_objective_J": J_vals,
        "checks": checks,
        "summaries": sums,
        "raw_test_traces": all_raw,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n已保存: {OUT_JSON}\n已保存: {OUT_PNG}")


if __name__ == "__main__":
    main()
