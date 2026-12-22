"""
collect_tb1_r2_auto.py
台架 1 Round 2 全自动真机采集器（无需人工守候，支持断点续采！）。

采集规模（存入 data_r2/，与 Round 1 完全隔离，全部全新种子 6000+）：
  - 1 条标称校准轨迹 (calib_r2_nominal, 45s)
  - 5 个自动化家族 × (1 条 dev + 3 条全新封存 test) = 20 条真实 RTX 5070 轨迹
  - 共 21 条轨迹，每条 36~44s + 短暂降温，总耗时约 17 分钟；
  - 若中途按 Ctrl+C 中断，下次直接重跑会自动跳过已采完的 CSV，绝不重复浪费时间！

用法（明天有空时在终端运行，无需人工操作）：
  C:\\Users\\User\\dsh-py312\\Scripts\\python.exe collect_tb1_r2_auto.py
"""

import csv
import json
import os
import sys
from typing import Dict, List

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
import collect_tb1_traces as c1  # 复用已验证稳定的 125Hz 真机执行器与 76°C 硬件保险丝

DATA_R2 = os.path.join(DIR, "data_r2")
os.makedirs(DATA_R2, exist_ok=True)
MANIFEST_R2 = os.path.join(DATA_R2, "tb1_r2_manifest.json")


def build_r2_auto_specs() -> List[Dict]:
    specs: List[Dict] = [
        {"id": "calib_r2_nominal", "family": "calib_nominal", "split": "calib", "source": "auto", "steps": 90, "seed": 6000, "high": True},
    ]
    # 每个自动化家族：1 条 dev + 3 条全新 sealed test（完全随机化突变时刻与偏置正负号）
    configs = [
        ("no_change_control", "ctrl", 72, [6101, 6111, 6112, 6113]),
        ("workload_kp_step", "step", 80, [6201, 6211, 6212, 6213]),
        ("gradual_workload_drift", "grad", 80, [6301, 6311, 6312, 6313]),
        ("workload_drop_then_snap_back", "snap", 88, [6401, 6411, 6412, 6413]),
        ("sensor_bias_nonid_injected", "sens", 72, [6501, 6511, 6512, 6513]),
    ]
    for fam, prefix, steps, seeds in configs:
        for i, sd in enumerate(seeds):
            split = "dev" if i == 0 else "test"
            tag = "dev_01" if i == 0 else f"test_{i:02d}"
            rng = np.random.RandomState(sd)
            sp = {
                "id": f"{prefix}_r2_{tag}",
                "family": fam,
                "split": split,
                "source": "auto",
                "steps": steps,
                "seed": sd,
                "high": True,
            }
            if fam == "workload_kp_step":
                sp["chg"] = int(rng.randint(26, 42))
            elif fam == "workload_drop_then_snap_back":
                c1_step = int(rng.randint(22, 32))
                sp["c1"] = c1_step
                sp["c2"] = c1_step + int(rng.randint(24, 34))
            elif fam == "sensor_bias_nonid_injected":
                sp["chg"] = int(rng.randint(22, 34))
                sign = 1.0 if (i % 2 == 0) else -1.0
                sp["bias"] = round(float(sign * rng.uniform(4.0, 5.2)), 2)
            specs.append(sp)
    return specs


def load_or_init_manifest(gpu_name: str) -> Dict:
    if os.path.exists(MANIFEST_R2):
        with open(MANIFEST_R2, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "protocol_version": "rtx5070_tb1_round2_prereg_v2.0_FROZEN",
        "gpu_name": gpu_name,
        "ctrl_dt_s": c1.CTRL_DT,
        "t_hard_fuse_c": c1.T_HARD_FUSE,
        "traces": [],
    }


def save_manifest(manifest: Dict):
    with open(MANIFEST_R2, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def main():
    body = c1.MultiWorkloadRTX5070Body()
    specs = build_r2_auto_specs()
    manifest = load_or_init_manifest(body.gpu_name)
    done_ids = {t["id"] for t in manifest["traces"] if os.path.exists(os.path.join(DATA_R2, t["csv_file"]))}

    print("=" * 102, flush=True)
    print(f"  台架 1 Round 2 全自动采集（{body.gpu_name}）：共 {len(specs)} 条，已完成 {len(done_ids)} 条（支持断点续采）", flush=True)
    print("=" * 102, flush=True)

    try:
        for idx, sp in enumerate(specs, 1):
            if sp["id"] in done_ids:
                print(f"  [{idx:2d}/{len(specs)}] {sp['id']:17s} 已存在，自动跳过。", flush=True)
                continue

            n = sp["steps"]
            if sp["id"] == "calib_r2_nominal":
                u_seq = np.array([0.05] * 10 + [0.30] * 14 + [0.55] * 18 + [0.10] * 16 + [0.45] * 16 + [0.05] * 16, dtype=np.float64)
            else:
                u_seq = c1.make_safe_duty_profile(n, sp["seed"], high_bias=True)

            hfrac = np.ones(n, dtype=np.float64)
            inject_fn = None
            if sp["family"] == "workload_kp_step":
                hfrac[sp["chg"]:] = 0.0
            elif sp["family"] == "gradual_workload_drift":
                hfrac[14:] = np.linspace(1.0, 0.0, n - 14)
            elif sp["family"] == "workload_drop_then_snap_back":
                hfrac[sp["c1"]:sp["c2"]] = 0.0
                hfrac[sp["c2"]:] = 1.0
            elif sp["family"] == "sensor_bias_nonid_injected":
                chg, bval = sp["chg"], sp["bias"]
                inject_fn = (lambda k, c=chg, b=bval: b if k >= c else 0.0)

            body.cooldown_to(target_c=49.0, max_wait_s=15.0)
            t0, _, _ = body.read_sensors()
            print(f"  [{idx:2d}/{len(specs)}] {sp['id']:17s} ({sp['split']:5s} | {sp['family']:28s} | {n*c1.CTRL_DT:4.0f}s) 起温={t0:.1f}°C ...", end="", flush=True)
            rows = body.run_trace(u_seq, hfrac, inject_bias_fn=inject_fn)

            csv_name = f"{sp['id']}.csv"
            with open(os.path.join(DATA_R2, csv_name), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            t_vals = [r["T_true"] for r in rows]
            p_vals = [r["P_real"] for r in rows]
            red_hits = sum(1 for tv in t_vals if tv > 66.0)
            print(f" 完成! T={min(t_vals):.1f}~{max(t_vals):.1f}°C, P={min(p_vals):.1f}~{max(p_vals):.1f}W, >66°C={red_hits}帧", flush=True)

            entry = dict(sp)
            entry.update({
                "csv_file": csv_name,
                "t_min_c": float(min(t_vals)),
                "t_max_c": float(max(t_vals)),
                "p_min_w": float(min(p_vals)),
                "p_max_w": float(max(p_vals)),
                "redline_hits_66c": red_hits,
            })
            manifest["traces"] = [t for t in manifest["traces"] if t["id"] != sp["id"]] + [entry]
            save_manifest(manifest)
    finally:
        body.close()

    print(f"\n  全自动 21 条轨迹已全部写入 {MANIFEST_R2}！", flush=True)


if __name__ == "__main__":
    main()
