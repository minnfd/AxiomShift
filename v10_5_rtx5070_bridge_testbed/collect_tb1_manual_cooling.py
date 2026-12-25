# -*- coding: utf-8 -*-
"""TB1 v4.1 交互式真实物理手动散热退化采集器（断点续采，随时按 q 安全退出）。

只写入独立目录 data_manual_cooling/，绝不触碰任何 R1/R2/R3/R4 冻结数据。
9 条全新真硅片轨迹（seeds 9600+，与 R1 1000+/R2 6000+/R3 8000+/R4 9000+ 完全隔离）：
  - calib_manual_nominal（calib, 90 步 = 45s, seed 9600, 全自动黄金阶跃，正常散热）
  - 8 条交替手动散热退化 sealed test（90 步 = 45s, u[chg:] 限幅 [0.25, 0.50]）：
      air_m_test_01..04  airflow_blocked_G2a     seeds 9611..9614  chg=[28,32,34,30]
      sil_m_test_01..04  silent_mode_composite    seeds 9711..9714  chg=[30,26,32,28]

安全兜底：76.0°C 硬件硬保险丝自动零载停机；每采完 1 条立刻存盘并更新 manifest。

Usage:
  C:\\Users\\User\\dsh-py312\\Scripts\\python.exe collect_tb1_manual_cooling.py
"""

import csv
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
import collect_tb1_traces as c1

DATA_DIR = os.path.join(DIR, "data_manual_cooling")
MANIFEST_JSON = os.path.join(DATA_DIR, "tb1_manual_cooling_manifest.json")
PROTOCOL_VERSION = "rtx5070_tb1_manual_cooling_prereg_v4.1_FROZEN"

GOLDEN_U_SEQ = np.array(
    [0.05] * 10 + [0.30] * 14 + [0.55] * 18 + [0.10] * 16 + [0.45] * 16 + [0.05] * 16,
    dtype=np.float64,
)


def build_manual_specs() -> List[Dict]:
    """1 条自动标称 + 8 条交替手动散热退化（两种家族交替防室温漂移混杂）。"""
    specs = [{
        "id": "calib_manual_nominal",
        "family": "calib_nominal",
        "split": "calib",
        "source": "auto",
        "steps": 90,
        "seed": 9600,
        "chg": None,
    }]
    plan = [
        ("airflow_blocked_G2a", "air_m_test_01", 9611, 28),
        ("silent_mode_composite", "sil_m_test_01", 9711, 30),
        ("airflow_blocked_G2a", "air_m_test_02", 9612, 32),
        ("silent_mode_composite", "sil_m_test_02", 9712, 26),
        ("airflow_blocked_G2a", "air_m_test_03", 9613, 34),
        ("silent_mode_composite", "sil_m_test_03", 9713, 32),
        ("airflow_blocked_G2a", "air_m_test_04", 9614, 30),
        ("silent_mode_composite", "sil_m_test_04", 9714, 28),
    ]
    for fam, tid, seed, chg in plan:
        specs.append({
            "id": tid,
            "family": fam,
            "split": "test",
            "source": "manual",
            "steps": 90,
            "seed": seed,
            "chg": chg,
        })
    return specs


def load_or_init_manifest(gpu_name: str) -> Dict:
    if os.path.exists(MANIFEST_JSON):
        with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        assert manifest["protocol_version"] == PROTOCOL_VERSION, "Manifest protocol mismatch!"
        return manifest
    return {
        "protocol_version": PROTOCOL_VERSION,
        "gpu_name": gpu_name,
        "ctrl_dt_s": c1.CTRL_DT,
        "t_hard_fuse_c": c1.T_HARD_FUSE,
        "traces": [],
    }


def save_manifest(manifest: Dict) -> None:
    with open(MANIFEST_JSON, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def run_guided_trace(body: c1.MultiWorkloadRTX5070Body, sp: Dict) -> List[Dict]:
    """手动散热退化引导采集：chg 步响铃提示动作，u[chg:] 限幅 [0.25, 0.50]。"""
    n, chg = sp["steps"], sp["chg"]
    u_seq = c1.make_safe_duty_profile(n, sp["seed"], high_bias=True)
    u_seq[chg:] = np.clip(u_seq[chg:], 0.25, 0.50)
    hint = (
        ">>> 请立刻【用书本/纸板轻轻遮住约一半出风口】，保持到本条结束！ <<<"
        if sp["family"] == "airflow_blocked_G2a"
        else ">>> 请立刻【将笔记本切换为静音模式】，保持到本条结束！ <<<"
    )

    rows: List[Dict] = []
    t0_wall = time.perf_counter()
    for k in range(n):
        if k == chg:
            print(f"\n  \a[第 {k*c1.CTRL_DT:4.1f}s 触发!] {hint}", flush=True)

        t_now, _, _ = body.read_sensors()
        eff_u = 0.0 if t_now >= c1.T_HARD_FUSE else float(np.clip(u_seq[k], c1.U_MIN, c1.U_MAX))
        body._duty = eff_u
        body._heavy_frac = 1.0

        next_wall = t0_wall + (k + 1) * c1.CTRL_DT
        sleep_s = next_wall - time.perf_counter()
        if sleep_s > 0.002:
            time.sleep(sleep_s)

        t_next, p_next, clk_next = body.read_sensors()
        rows.append({
            "step": k,
            "time_s": round((k + 1) * c1.CTRL_DT, 3),
            "u": round(eff_u, 4),
            "heavy_frac": 1.0,
            "P_real": round(p_next, 3),
            "clk_mhz": round(clk_next, 1),
            "T_true": round(t_next, 3),
            "T_meas": round(t_next, 3),
            "bias_injected_c": 0.0,
        })
        if (k + 1) % 10 == 0:
            print(f"    t={(k+1)*c1.CTRL_DT:4.1f}s | u={eff_u:.2f} | P={p_next:4.1f}W | T={t_next:5.2f}°C", flush=True)

    body._duty = 0.0
    print("  \a[本条结束!] 请立刻撤开遮挡 / 切回正常散热模式！", flush=True)
    return rows


def save_trace(manifest: Dict, sp: Dict, rows: List[Dict]) -> None:
    csv_name = f"{sp['id']}.csv"
    with open(os.path.join(DATA_DIR, csv_name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    t_vals = [r["T_true"] for r in rows]
    p_vals = [r["P_real"] for r in rows]
    red_hits = sum(1 for tv in t_vals if tv > 66.0)
    print(f"  -> 已存档 {csv_name} | T={min(t_vals):.1f}~{max(t_vals):.1f}°C, "
          f"P={min(p_vals):.1f}~{max(p_vals):.1f}W, >66°C={red_hits}帧", flush=True)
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


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    body = c1.MultiWorkloadRTX5070Body()
    specs = build_manual_specs()
    manifest = load_or_init_manifest(body.gpu_name)
    done_ids = {t["id"] for t in manifest["traces"]
                if os.path.exists(os.path.join(DATA_DIR, t["csv_file"]))}

    print("=" * 98, flush=True)
    print(f"  TB1 v4.1 真实物理手动散热退化引导采集（共 {len(specs)} 条，已完成 {len(done_ids)} 条，可续采）", flush=True)
    print("=" * 98, flush=True)

    try:
        for idx, sp in enumerate(specs, 1):
            if sp["id"] in done_ids:
                print(f"  [{idx}/{len(specs)}] {sp['id']} 已完成，跳过。", flush=True)
                continue

            body.cooldown_to(target_c=49.0, max_wait_s=15.0)
            t0, _, _ = body.read_sensors()

            if sp["split"] == "calib":
                print(f"\n  准备采集 [{idx}/{len(specs)}] {sp['id']} (calib | 全自动黄金阶跃 | "
                      f"当前 {t0:.1f}°C)，请保持正常散热。", flush=True)
                rows = body.run_trace(GOLDEN_U_SEQ, np.ones(sp["steps"], dtype=np.float64))
            else:
                kind_cn = ("部分遮挡出风口 (G2a↓)" if sp["family"] == "airflow_blocked_G2a"
                           else "切换静音模式 (G2a↓+k_p↓)")
                print(f"\n  准备采集 [{idx}/{len(specs)}] {sp['id']} (test) | 类型：{kind_cn} | 当前温度 {t0:.1f}°C", flush=True)
                print(f"  规则：先保持【正常散热】，跑到第 {sp['chg']*c1.CTRL_DT:.1f}s 屏幕会提示你动手操作。", flush=True)
                ans = input("  确认已处于正常散热状态？按回车开始（输入 q 退出下次再采）：").strip().lower()
                if ans == "q":
                    print("  已安全保存进度并退出，下次运行将自动续采剩余轨迹。", flush=True)
                    break
                rows = run_guided_trace(body, sp)

            save_trace(manifest, sp, rows)
    finally:
        body.close()

    print(f"\n  全部 {len(specs)} 条轨迹写入 {MANIFEST_JSON}！", flush=True)


if __name__ == "__main__":
    main()
