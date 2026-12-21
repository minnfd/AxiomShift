"""
export_v9_to_json.py
阶段 0a 第 1 步：将 axiomshift_v9_state.pt（pickle 格式）原样无损导出为纯 JSON + CSV。
此后所有评测与建模脚本均只读 JSON/CSV，彻底弃用不安全的 pickle（weights_only=False）。
"""

import csv
import json
import os
import sys
from dataclasses import asdict

import torch

ROOT_V9 = r"e:\antigravity\AxiomShift_GitHub\v9_real_rtx5070_stream"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, ROOT_V9)
import axiomshift_rtx5070_v9 as v9  # noqa: E402
from axiomshift_rtx5070_v9 import (  # noqa: E402, F401
    AxiomShiftV9Brain,
    ThermalLaw,
    ConsequenceMemory,
    ReflectiveThermalMentor,
)


def main():
    state_path = os.path.join(ROOT_V9, "axiomshift_v9_state.pt")
    brain: AxiomShiftV9Brain = torch.load(state_path, weights_only=False)
    hist = brain.history

    # 1. 导出逐帧真实硅片轨迹 CSV（去重字段名，保留原 step 为 orig_step，idx 从 0 连续编号）
    all_keys = []
    for h in hist:
        for k in h.keys():
            if k not in all_keys and k != "step":
                all_keys.append(k)

    csv_path = os.path.join(OUT_DIR, "v9_rtx5070_trace.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "orig_step", "time_s"] + all_keys)
        writer.writeheader()
        for i, h in enumerate(hist):
            row = {"step": i, "orig_step": h.get("step", i), "time_s": round(i * v9.CTRL_DT, 3)}
            for k in all_keys:
                val = h.get(k, "")
                row[k] = "" if val is None else val
            writer.writerow(row)

    # 2. 导出法典、导师先验、阶段事件与脚本化披露清单 JSON
    s2_start = next(i for i, h in enumerate(hist) if h["stage"] == "stage2")
    s3_start = next(i for i, h in enumerate(hist) if h["stage"] == "stage3")
    teach_step = next(i for i, h in enumerate(hist) if h.get("event") == "TEACH_MENTOR")

    mentor_default = ReflectiveThermalMentor().law
    meta = {
        "source_file": state_path,
        "format_version": "axiomshift_trace_v1.0",
        "note": "原样导出自 v9 真机 135s 轨迹，未修改任何物理数据或规律参数；仅用于阶段 0a 评测尺子对齐（n=1，不作统计显著性宣称）。",
        "constants": {
            "ctrl_dt": v9.CTRL_DT,
            "u_min": v9.U_MIN,
            "u_max": v9.U_MAX,
            "t_redline": v9.T_REDLINE,
            "t_hard_fuse": v9.T_HARD_FUSE,
        },
        "events": {
            "total_steps": len(hist),
            "s1_start": 0,
            "s2_start": s2_start,
            "s3_start": s3_start,
            "teach_step": teach_step,
            "stage_true_regime": {
                "stage1": "normal_cooling",
                "stage2": "silent_composite_G2a_and_kp_drop",
                "stage3": "normal_cooling",
            },
        },
        "codex": [asdict(law) for law in brain.codex],
        "mentor_init_law": asdict(mentor_default),
        "v9_memories_final": [asdict(m) for m in brain.memories],
        "v9_stats": {
            "l4_created": brain.l4_created,
            "l4_pruned": brain.l4_pruned,
            "final_trust": brain.get_trust(),
        },
        "scripted_disclosures": [
            "Stage 1 前 14 步探索占空比为硬编码脉冲序列 [0.05..0.55]",
            "Stage 2 开局手动设置 brain.trust_logit = 1.15 (trust ≈ 0.76)",
            "Stage 2 反教导师发生在固定步数 k >= 55（即全局 teach_step）",
            "Law#1 / Law#2 均在本轨迹内即时拟合生成，离线回放含半样本内性质",
        ],
    }

    json_path = os.path.join(OUT_DIR, "v9_rtx5070_meta.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"导出完成！")
    print(f"  - CSV 轨迹: {csv_path} ({len(hist)} 帧, 字段: {all_keys})")
    print(f"  - JSON 元数据: {json_path} ({len(brain.codex)} 条法典规律)")
    print(f"  - 关键事件: s2_start={s2_start}, s3_start={s3_start}, teach_step={teach_step}")
    for law in brain.codex:
        print(f"    · {law.summary()} (born_step={law.born_step}, fit_rmse={law.fit_rmse:.3f})")


if __name__ == "__main__":
    main()
