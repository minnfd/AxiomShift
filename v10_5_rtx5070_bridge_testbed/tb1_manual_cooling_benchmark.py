# -*- coding: utf-8 -*-
"""TB1 v4.1 手动散热退化一次性封存评测（绝不重训、绝不调参）。

运行时 fail-closed 校验 6 个冻结文件的 SHA-256：
  - results/tb1_r4_frozen_params.json
  - tb1_r4_engine.py
  - axiomshift_core/core_manifold.py
  - axiomshift_core/adapter_gpu_rtx5070.py
  - collect_tb1_manual_cooling.py
  - tb1_manual_cooling_benchmark.py
仅用 data_manual_cooling/calib_manual_nominal.csv 标定 GPUGreyBoxLawR4；
在 8 条手动散热退化 sealed test 轨迹上评测 7 个方法，裁决 4 项预注册证伪判据。
"""

import hashlib
import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tb1_r4_engine import (  # noqa: E402
    BASES,
    TB1R4Knobs,
    calibrate_nominal_gpu_law_r4,
    composite_J,
    load_rows,
    run_axiomshift_r4,
    run_baseline,
    traj_stats,
)

PREREG_JSON = os.path.join(HERE, "tb1_manual_cooling_preregistration.json")
FROZEN_JSON = os.path.join(HERE, "results", "tb1_r4_frozen_params.json")
DATA_DIR = os.path.join(HERE, "data_manual_cooling")
MANIFEST_JSON = os.path.join(DATA_DIR, "tb1_manual_cooling_manifest.json")
CALIB_CSV = os.path.join(DATA_DIR, "calib_manual_nominal.csv")
OUT_JSON = os.path.join(HERE, "results", "tb1_manual_cooling_sealed_raw.json")
OUT_PNG = os.path.join(HERE, "results", "tb1_manual_cooling_summary.png")

AXIOM_METHODS = ("AxiomShift_R4_Default", "AxiomShift_R4_SparseCoordOpt",
                 "AxiomShift_R4_SparseDiffMeta")
METHODS = list(BASES) + list(AXIOM_METHODS)
PLOT_LABELS = {
    "Persistence": "Persistence",
    "Fixed_Nominal_GreyBox": "Fixed\nGreyBox",
    "Naive_Continuous_EKF": "Naive\nEKF",
    "Discrete_Softmax_Codex": "Softmax\nCodex",
    "AxiomShift_R4_Default": "R4\nDefault",
    "AxiomShift_R4_SparseCoordOpt": "R4\nCoordOpt",
    "AxiomShift_R4_SparseDiffMeta": "R4\nDiffMeta",
}
BAR_COLORS = ["#9e9e9e", "#8d99ae", "#e76f51", "#f4a261", "#2a9d8f", "#7b2cbf", "#1d3557"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def verify_frozen_hashes(prereg: Dict) -> Dict:
    """逐条比对预注册 SHA-256 清单，任一不符立即 fail-closed。"""
    expected = prereg["sha256"]
    actual = {}
    for rel, want in expected.items():
        # 本地目录名 rtx5070_bridge_testbed 与 GitHub 目录名 v10_5_rtx5070_bridge_testbed 等价
        local_rel = rel.replace("v10_5_rtx5070_bridge_testbed/", os.path.basename(HERE) + "/")
        path = os.path.join(ROOT, local_rel)
        assert os.path.isfile(path), f"Missing frozen artifact: {rel}"
        got = sha256_file(path)
        assert got.upper() == want.upper(), f"SHA-256 mismatch for {rel}: {got} != {want}"
        actual[rel] = got
    assert len(actual) == 6, f"Expected 6 frozen SHA-256 entries, got {len(actual)}"
    print("[SHA-256] 6 frozen artifacts verified OK.", flush=True)
    return actual


def summarize(recs: List[Dict]) -> Dict:
    """8 条手动散热退化轨迹的汇总（统计单位 = 轨迹）。"""
    n = len(recs)
    n_danger = sum(r["n_danger"] for r in recs)
    fs_hits = sum(r["fs_bound_hits"] for r in recs)
    return {
        "n_traces": n,
        "mae_5s": traj_stats([r["mae_5s"] for r in recs]),
        "under_p99": traj_stats([r["under_p99"] for r in recs]),
        "over_conservative_rate": traj_stats([r["over_conservative_rate"] for r in recs]),
        "pooled_fs_rate": fs_hits / max(1, n_danger),
        "fs_bound_hits": fs_hits,
        "n_danger_frames": n_danger,
        "false_lock_rate": sum(1 for r in recs if r["sensor_locked"]) / max(1, n),
        "g2a_drop_detected_rate": sum(1 for r in recs if "G2a_drop" in r["pred_attr"]) / max(1, n),
        "false_commit_rate": sum(1 for r in recs if r["false_commit"]) / max(1, n),
        "sensor_abstain_rate": 0.0,
        "non_sensor_false_lock_rate": sum(1 for r in recs if r["sensor_locked"]) / max(1, n),
    }


def make_plot(sums: Dict) -> None:
    """零重叠 2 面板图：5s MAE 与 手动退化检测/误锁率。"""
    x = np.arange(len(METHODS))
    labels = [PLOT_LABELS[m] for m in METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=150,
                             gridspec_kw={"width_ratios": [1.2, 1.0]})

    ax = axes[0]
    mae = [sums[m]["mae_5s"]["mean"] for m in METHODS]
    sd = [sums[m]["mae_5s"]["std"] for m in METHODS]
    bars = ax.bar(x, mae, 0.62, yerr=sd, capsize=3, color=BAR_COLORS, alpha=0.92)
    for bar, val, s in zip(bars, mae, sd):
        ax.text(bar.get_x() + bar.get_width() / 2, val + s + 0.10, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(v + s for v, s in zip(mae, sd)) * 1.32 + 0.60)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("5s open-loop MAE (°C) ↓", fontsize=9.5)
    ax.set_title("Manual Cooling: 5s Open-Loop MAE (mean±std)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    w = 0.36
    lock = [sums[m]["false_lock_rate"] for m in METHODS]
    g2a = [sums[m]["g2a_drop_detected_rate"] for m in METHODS]
    b1 = ax.bar(x - w / 2, lock, w, label="False sensor lock rate ↓", color="#e76f51")
    b2 = ax.bar(x + w / 2, g2a, w, label="G2a↓ tracking detection rate ↑", color="#2a9d8f")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, 1.32)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Rate over 8 non-sensor traces", fontsize=9.5)
    ax.set_title("Manual Cooling: False Lock vs G2a↓ Detection", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("TB1 v4.1 Manual Cooling Degradation (8 Unseen Physical Traces · Frozen R4 Parameters)",
                 fontsize=12.0, fontweight="bold", y=0.98)
    plt.subplots_adjust(left=0.055, right=0.975, bottom=0.24, top=0.86, wspace=0.26)
    plt.savefig(OUT_PNG, dpi=150)
    plt.close(fig)


def main() -> None:
    with open(PREREG_JSON, "r", encoding="utf-8") as f:
        prereg = json.load(f)
    assert prereg["status"] == "FROZEN_BEFORE_MANUAL_COLLECTION", "Preregistration status invalid!"
    hashes = verify_frozen_hashes(prereg)
    with open(FROZEN_JSON, "r", encoding="utf-8") as f:
        frozen = json.load(f)
    with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["protocol_version"] == prereg["protocol_version"], "Manifest protocol mismatch!"

    law = calibrate_nominal_gpu_law_r4(load_rows(CALIB_CSV))
    knobs = {m: TB1R4Knobs(**frozen["frozen_knobs"][m]) for m in AXIOM_METHODS}
    default_knobs = TB1R4Knobs()

    test_specs = [sp for sp in manifest["traces"]
                  if sp["split"] == "test"
                  and os.path.exists(os.path.join(DATA_DIR, sp["csv_file"]))]
    assert len(test_specs) == 8, f"Manual cooling sealed test should be 8 traces, got {len(test_specs)}"

    all_raw = {m: [] for m in METHODS}
    for sp in test_specs:
        rows = load_rows(os.path.join(DATA_DIR, sp["csv_file"]))
        for m in METHODS:
            if m in BASES:
                rec = run_baseline(m, rows, law, default_knobs, sp)
            else:
                rec = run_axiomshift_r4(rows, law, knobs[m], sp)
                rec["method"] = m
            all_raw[m].append(rec)

    sums, J_vals = {}, {}
    for m in METHODS:
        sums[m] = summarize(all_raw[m])
        J_vals[m] = composite_J(sums[m])
        s = sums[m]
        print(f"{m:32s} J={J_vals[m]:7.3f} | 5s={s['mae_5s']['mean']:.3f}±{s['mae_5s']['std']:.3f} "
              f"| P99={s['under_p99']['mean']:.3f} | FS={s['pooled_fs_rate']:.3f} "
              f"| G2aDet={s['g2a_drop_detected_rate']:.3f} | FalseLock={s['false_lock_rate']:.3f}")

    dm = sums["AxiomShift_R4_SparseDiffMeta"]
    fix = sums["Fixed_Nominal_GreyBox"]
    sm = sums["Discrete_Softmax_Codex"]
    th = prereg["falsification_checks"]["checks"]
    checks = {
        "manual_no_false_sensor_lock": dm["false_lock_rate"] <= th["manual_no_false_sensor_lock"]["threshold"],
        "manual_g2a_degradation_detected": dm["g2a_drop_detected_rate"] >= th["manual_g2a_degradation_detected"]["threshold"],
        "manual_beats_fixed_greybox_5s": dm["mae_5s"]["mean"] < fix["mae_5s"]["mean"],
        "manual_beats_or_ties_softmax_5s": dm["mae_5s"]["mean"] <= sm["mae_5s"]["mean"] + th["manual_beats_or_ties_softmax_5s"]["tolerance"],
    }
    assert set(checks) == set(th), "Preregistered check entries mismatch!"
    print("\n[Pre-registered falsification checks]")
    for name, ok in checks.items():
        print(f"  · {name:38s}: {'PASS' if ok else 'FALSIFIED'}")

    make_plot(sums)
    payload = {
        "protocol_version": prereg["protocol_version"],
        "claim_boundary": prereg["claim_boundary"],
        "gpu_name": manifest.get("gpu_name", "NVIDIA GeForce RTX 5070 Laptop GPU"),
        "n_test_traces": len(test_specs),
        "verified_sha256": hashes,
        "nominal_law": law.__dict__,
        "frozen_knobs": frozen["frozen_knobs"],
        "composite_objective_J": J_vals,
        "checks": checks,
        "summaries": sums,
        "raw_test_traces": all_raw,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {OUT_JSON}\nSaved: {OUT_PNG}")


if __name__ == "__main__":
    main()
