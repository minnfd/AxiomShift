# -*- coding: utf-8 -*-
"""Bench 1 Round 4 fully automatic real-GPU collector (resumable, writes only data_r4/).

21 brand-new traces with seeds 9000+ (isolated from R1/R2/R3):
  - calib_r4_nominal (90 steps, seed 9000)
  - 5 families x 4 sealed test = 20 traces, all split="test"
Reuses collect_tb1_traces.MultiWorkloadRTX5070Body (125 Hz micro-PWM, 0.50s sampling, 76.0C fuse).

Usage:
  C:\\Users\\User\\dsh-py312\\Scripts\\python.exe collect_tb1_r4_auto.py
"""

import csv
import json
import os
import sys
from typing import Dict, List

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
import collect_tb1_traces as c1

DATA_R4 = os.path.join(DIR, "data_r4")
MANIFEST_R4 = os.path.join(DATA_R4, "tb1_r4_manifest.json")
PROTOCOL_VERSION = "rtx5070_tb1_round4_prereg_v4.0_FROZEN"


def build_r4_auto_specs() -> List[Dict]:
    specs = [
        {"id": "calib_r4_nominal", "family": "calib_nominal", "split": "calib",
         "source": "auto", "steps": 90, "seed": 9000, "high": True},
    ]
    configs = [
        ("no_change_control", "ctrl", 72, [9101, 9102, 9103, 9104]),
        ("workload_kp_step", "step", 80, [9201, 9202, 9203, 9204]),
        ("gradual_workload_drift", "grad", 80, [9301, 9302, 9303, 9304]),
        ("workload_drop_then_snap_back", "snap", 88, [9401, 9402, 9403, 9404]),
        ("sensor_bias_nonid_injected", "sens", 72, [9501, 9502, 9503, 9504]),
    ]
    for fam, prefix, steps, seeds in configs:
        for i, sd in enumerate(seeds):
            rng = np.random.RandomState(sd)
            sp = {
                "id": f"{prefix}_r4_test_{i + 1:02d}",
                "family": fam,
                "split": "test",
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
    if os.path.exists(MANIFEST_R4):
        with open(MANIFEST_R4, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "gpu_name": gpu_name,
        "ctrl_dt_s": c1.CTRL_DT,
        "t_hard_fuse_c": c1.T_HARD_FUSE,
        "traces": [],
    }


def save_manifest(manifest: Dict):
    with open(MANIFEST_R4, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def main():
    os.makedirs(DATA_R4, exist_ok=True)
    body = c1.MultiWorkloadRTX5070Body()
    specs = build_r4_auto_specs()
    manifest = load_or_init_manifest(body.gpu_name)
    done_ids = {t["id"] for t in manifest["traces"]
                if os.path.exists(os.path.join(DATA_R4, t["csv_file"]))}

    print("=" * 102, flush=True)
    print(f"  Bench 1 Round 4 auto collection ({body.gpu_name}): {len(specs)} traces, "
          f"{len(done_ids)} already done (resumable)", flush=True)
    print("=" * 102, flush=True)

    try:
        for idx, sp in enumerate(specs, 1):
            if sp["id"] in done_ids:
                print(f"  [{idx:2d}/{len(specs)}] {sp['id']:17s} exists, skip.", flush=True)
                continue

            n = sp["steps"]
            if sp["id"] == "calib_r4_nominal":
                u_seq = np.array([0.05] * 10 + [0.30] * 14 + [0.55] * 18 + [0.10] * 16 + [0.45] * 16 + [0.05] * 16,
                                 dtype=np.float64)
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
            print(f"  [{idx:2d}/{len(specs)}] {sp['id']:17s} ({sp['split']:5s} | {sp['family']:28s} | "
                  f"{n*c1.CTRL_DT:4.0f}s) start={t0:.1f}C ...", end="", flush=True)
            rows = body.run_trace(u_seq, hfrac, inject_bias_fn=inject_fn)

            csv_name = f"{sp['id']}.csv"
            with open(os.path.join(DATA_R4, csv_name), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            t_vals = [r["T_true"] for r in rows]
            p_vals = [r["P_real"] for r in rows]
            red_hits = sum(1 for tv in t_vals if tv > 66.0)
            print(f" done! T={min(t_vals):.1f}~{max(t_vals):.1f}C, "
                  f"P={min(p_vals):.1f}~{max(p_vals):.1f}W, >66C={red_hits} frames", flush=True)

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

    print(f"\n  All 21 traces written to {MANIFEST_R4}!", flush=True)


if __name__ == "__main__":
    main()
