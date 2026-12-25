# -*- coding: utf-8 -*-
"""Round 3 OAT ±30% 敏感度扫描：在 17 条历史 dev 轨迹上筛选稀疏重要旋钮。"""

import json
import os
from dataclasses import fields, replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tb1_r3_engine import (TB1R3Knobs, load_historical_dev_pool,
                           run_axiomshift_r3, summarize_trajectories)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "results", "tb1_r3_sensitivity_scan.json")
OUT_PNG = os.path.join(HERE, "results", "tb1_r3_sensitivity_scan.png")
MIX_KNOBS = ("slide_alpha", "ema_mix")
DISCRETE_GATE = "sensor_jump_mult"
SELECT_THRESH_PCT = 1.5
FALLBACK_THRESH_PCT = 0.5
MAX_SELECTED = 4

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def evaluate(knobs: TB1R3Knobs, pool):
    recs = [run_axiomshift_r3(p["rows"], p["law"], knobs, p["spec"]) for p in pool]
    s = summarize_trajectories(recs)
    J = (s["mae_5s"]["mean"] + 0.5 * s["under_p99"]["mean"] + 6.0 * s["pooled_fs_rate"]
         + 2.0 * s["over_conservative_rate"]["mean"] + 6.0 * s["false_commit_rate"]
         + 5.0 * (1.0 - s["sensor_abstain_rate"]) + 10.0 * s["non_sensor_false_lock_rate"])
    return J, s


def perturb(name: str, val: float, pct: float) -> float:
    v = val * (1.0 + pct / 100.0)
    if name in MIX_KNOBS:
        return float(np.clip(v, 0.05, 0.95))
    return float(max(0.05, v))


def rel_pct(v0: float, vl: float, vh: float) -> float:
    d = max(abs(vl - v0), abs(vh - v0))
    return 100.0 * d / abs(v0) if abs(v0) > 1e-9 else 100.0 * d


def abs_delta(v0: float, vl: float, vh: float) -> float:
    return max(abs(vl - v0), abs(vh - v0))


def make_plot(rows):
    y = np.arange(len(rows))
    names = [r["knob"] for r in rows]
    j_vals = [r["rel_delta_J_pct"] for r in rows]
    colors = []
    for r in rows:
        if r["knob"] == DISCRETE_GATE:
            colors.append("#E9A23B")
        elif r["selection"] == "SELECTED_IMPORTANT":
            colors.append("#0F6E7A")
        else:
            colors.append("#94A3B8")

    fig, axes = plt.subplots(
        1, 4, figsize=(19.5, 8.6), dpi=150,
        gridspec_kw={"width_ratios": [1.65, 1.0, 1.0, 1.15]},
    )
    ax = axes[0]
    ax.barh(y, j_vals, 0.68, color=colors, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlim(0, max(j_vals) * 1.30 + 0.6)
    ax.axvline(SELECT_THRESH_PCT, color="#C0392B", ls="--", lw=1.2)
    ax.text(SELECT_THRESH_PCT + 0.05, -0.55, "1.5% 阈值", color="#C0392B", fontsize=8.2)
    ax.set_xlabel("ΔJ/J0 (%) ↑越敏感", fontsize=9.5)
    ax.set_title("复合目标 J 的 OAT 相对敏感度", fontsize=11.0, fontweight="bold")
    ax.grid(axis="x", alpha=0.22)
    for i, v in enumerate(j_vals):
        ax.text(v + max(j_vals) * 0.015, i, f"{v:.2f}%", va="center", ha="left", fontsize=8.2, fontweight="bold")

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color="#0F6E7A", label="Selected Important Knobs"),
        plt.Rectangle((0, 0), 1, 1, color="#94A3B8", label="Fixed-Insensitive Knobs"),
        plt.Rectangle((0, 0), 1, 1, color="#E9A23B", label="Discrete FSM Gate"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.0, framealpha=0.95)

    panels = [
        ("max |Δ5s MAE| (°C)", "d_mae_5s", "#2A9D8F", "{:.3f}"),
        ("max |ΔUnder P99| (°C)", "d_under_p99", "#1D4E89", "{:.3f}"),
        ("max |Δ(Over-Cons + False-Safe)| (%)", "d_over_plus_fs_pp", "#E76F51", "{:.2f}"),
    ]
    for ax_p, (title, key, color, fmt) in zip(axes[1:], panels):
        vals = [r[key] for r in rows]
        ax_p.barh(y, vals, 0.68, color=color, alpha=0.88, edgecolor="white", linewidth=0.6)
        ax_p.invert_yaxis()
        ax_p.set_xlim(0, max(vals) * 1.38 + 1e-6)
        ax_p.set_yticks(y)
        ax_p.set_yticklabels([])
        ax_p.set_xlabel(title, fontsize=9.0)
        ax_p.grid(axis="x", alpha=0.22)
        for i, v in enumerate(vals):
            ax_p.text(v + max(vals) * 0.025, i, fmt.format(v), va="center", ha="left", fontsize=7.6)

    fig.suptitle("TB1 Round 3 噪声相对引擎：±30% OAT 旋钮敏感度与稀疏筛选（17 条历史 dev 轨迹）",
                 fontsize=12.5, fontweight="bold", y=0.97)
    plt.subplots_adjust(left=0.115, right=0.985, bottom=0.12, top=0.88, wspace=0.30)
    plt.savefig(OUT_PNG, dpi=150)
    plt.close(fig)


def main():
    pool = load_historical_dev_pool()
    k0 = TB1R3Knobs()
    J0, s0 = evaluate(k0, pool)
    oc0 = s0["over_conservative_rate"]["mean"]
    fs0 = s0["pooled_fs_rate"]

    print("=" * 112)
    print(f"基线（17 条历史 dev）：J0 = {J0:.4f} | 5s MAE = {s0['mae_5s']['mean']:.3f}±{s0['mae_5s']['std']:.3f} "
          f"| Under P99 = {s0['under_p99']['mean']:.3f}±{s0['under_p99']['std']:.3f}")
    print(f"  pooled_fs_rate = {fs0:.4f} | over_cons = {oc0:.4f} | false_commit_rate = {s0['false_commit_rate']:.3f}")
    print(f"  FSM 核验：sensor_abstain_rate = {s0['sensor_abstain_rate']:.3f} "
          f"| non_sensor_false_lock_rate = {s0['non_sensor_false_lock_rate']:.3f}")
    print("=" * 112)

    rows = []
    for fd in fields(TB1R3Knobs):
        name = fd.name
        v0 = getattr(k0, name)
        vl, vh = perturb(name, v0, -30.0), perturb(name, v0, +30.0)
        Jl, sl = evaluate(replace(k0, **{name: vl}), pool)
        Jh, sh = evaluate(replace(k0, **{name: vh}), pool)
        m0 = s0["mae_5s"]["mean"]
        mL, mH = sl["mae_5s"]["mean"], sh["mae_5s"]["mean"]
        p0 = s0["under_p99"]["mean"]
        oc_l, oc_h = sl["over_conservative_rate"]["mean"], sh["over_conservative_rate"]["mean"]
        fs_l, fs_h = sl["pooled_fs_rate"], sh["pooled_fs_rate"]
        d_over_plus_fs = 100.0 * abs_delta(oc0 + fs0, oc_l + fs_l, oc_h + fs_h)
        rows.append({
            "knob": name,
            "differentiable_continuous": name != DISCRETE_GATE,
            "default_val": v0,
            "low_val": vl,
            "high_val": vh,
            "J_low": Jl,
            "J_high": Jh,
            "delta_J_max": max(abs(Jl - J0), abs(Jh - J0)),
            "rel_delta_J_pct": 100.0 * max(abs(Jl - J0), abs(Jh - J0)) / J0,
            "max_rel_mae_5s_pct": rel_pct(m0, mL, mH),
            "max_rel_under_p99_pct": rel_pct(p0, sl["under_p99"]["mean"], sh["under_p99"]["mean"]),
            "max_rel_pooled_fs_rate_pct": rel_pct(fs0, fs_l, fs_h),
            "max_rel_over_cons_pct": rel_pct(oc0, oc_l, oc_h),
            "d_mae_5s": abs_delta(m0, mL, mH),
            "d_under_p99": abs_delta(p0, sl["under_p99"]["mean"], sh["under_p99"]["mean"]),
            "d_over_plus_fs_pp": d_over_plus_fs,
            "sensor_abstain_low": sl["sensor_abstain_rate"],
            "sensor_abstain_high": sh["sensor_abstain_rate"],
            "non_sensor_false_lock_low": sl["non_sensor_false_lock_rate"],
            "non_sensor_false_lock_high": sh["non_sensor_false_lock_rate"],
        })

    rows.sort(key=lambda r: -r["rel_delta_J_pct"])
    cont = [r for r in rows if r["differentiable_continuous"]]
    selected = [r["knob"] for r in cont if r["rel_delta_J_pct"] >= SELECT_THRESH_PCT]
    if len(selected) < 3:
        for r in cont:
            if r["rel_delta_J_pct"] > FALLBACK_THRESH_PCT and r["knob"] not in selected:
                selected.append(r["knob"])
            if len(selected) >= 3:
                break
    selected = selected[:MAX_SELECTED]
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
        r["selection"] = "SELECTED_IMPORTANT" if r["knob"] in selected else "INSENSITIVE_FIXED_AT_DEFAULT"
        r["note"] = "离散 FSM 门控（测量但不参与可微元学习）" if r["knob"] == DISCRETE_GATE else ""

    print(f"\n{'Rank':>4s} {'Knob':24s} {'Default':>9s} {'Low':>8s} {'High':>8s} "
          f"{'ΔJ/J0%':>8s} {'dMAE5':>7s} {'dP99':>7s} {'dOC+FS%':>8s}  Status")
    print("-" * 112)
    for r in rows:
        print(f"{r['rank']:4d} {r['knob']:24s} {r['default_val']:9.4f} {r['low_val']:8.4f} {r['high_val']:8.4f} "
              f"{r['rel_delta_J_pct']:8.2f} {r['d_mae_5s']:7.3f} {r['d_under_p99']:7.3f} "
              f"{r['d_over_plus_fs_pp']:8.2f}  {r['selection']}"
              + (" [离散FSM]" if r["knob"] == DISCRETE_GATE else ""))
    print(f"\n稀疏选中 ({len(selected)}/10): {selected}")
    print("其余旋钮: INSENSITIVE_FIXED_AT_DEFAULT")

    payload = {
        "dev_pool_size": len(pool),
        "objective_formula": ("mae_5s_mean + 0.5*under_p99_mean + 6.0*pooled_fs_rate "
                              "+ 2.0*over_cons_mean + 6.0*false_commit_rate "
                              "+ 5.0*(1-sensor_abstain_rate) + 10.0*non_sensor_false_lock_rate"),
        "baseline": {"J0": J0, "summary": s0},
        "selection_rule": {
            "primary_threshold_pct": SELECT_THRESH_PCT,
            "fallback_top3_threshold_pct": FALLBACK_THRESH_PCT,
            "max_selected": MAX_SELECTED,
            "selected_knobs": selected,
            "excluded_discrete_gate": DISCRETE_GATE,
        },
        "rel_pct_note": "当基线值为 0 时退化为绝对变化量×100（比率类为百分点）",
        "knobs": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    make_plot(rows)
    print(f"\n已保存: {OUT_JSON}\n已保存: {OUT_PNG}")


if __name__ == "__main__":
    main()
