"""
collect_tb1_r2_manual.py
台架 1 Round 2 交互式「真实物理散热退化」引导采集器（支持断点续采，随时可停！）。

采集 2 类 100% 真实物理散热突变（共 8 条 × 45s，合计约 7 分钟，和自动采集共享 data_r2/tb1_r2_manifest.json）：
  1. airflow_blocked_G2a (1 dev + 3 sealed_test)：
     前 15 秒正常散热 -> 屏幕响铃提示你「用书本/手轻轻遮住约一半笔记本出风口」-> 持续 30 秒 -> 自动停止并提示撤开；
     物理真值：外部对流散热 G2a↓（绝不伪标为内部硅脂 G12）。
  2. silent_mode_composite (1 dev + 3 sealed_test)：
     前 15 秒正常模式 -> 屏幕响铃提示你「把笔记本切到静音模式」-> 持续 30 秒 -> 自动停止并提示切回正常模式；
     物理真值：散热 G2a↓ + EC 功耗斜率 k_p↓ 复合突变。

安全兜底：
  - 76.0°C 硬件硬保险丝自动零载停机，绝不伤电脑；
  - 每采完 1 条立刻存盘，随时按 q 退出，下次接着采剩下的！

用法（明天有空坐电脑前时运行）：
  C:\\Users\\User\\dsh-py312\\Scripts\\python.exe collect_tb1_r2_manual.py
"""

import csv
import os
import sys
import time
from typing import Dict, List

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
import collect_tb1_traces as c1
import collect_tb1_r2_auto as r2a

DATA_R2 = r2a.DATA_R2
os.makedirs(DATA_R2, exist_ok=True)


def build_manual_specs() -> List[Dict]:
    specs: List[Dict] = []
    # 交替随机排布两种物理散热退化，防止室温缓慢漂移与故障类型混杂！
    plan = [
        ("airflow_blocked_G2a", "air_r2_dev_01", "dev", 6601, 30),
        ("silent_mode_composite", "sil_r2_dev_01", "dev", 6701, 30),
        ("airflow_blocked_G2a", "air_r2_test_01", "test", 6611, 28),
        ("silent_mode_composite", "sil_r2_test_01", "test", 6711, 32),
        ("airflow_blocked_G2a", "air_r2_test_02", "test", 6612, 34),
        ("silent_mode_composite", "sil_r2_test_02", "test", 6712, 26),
        ("airflow_blocked_G2a", "air_r2_test_03", "test", 6613, 30),
        ("silent_mode_composite", "sil_r2_test_03", "test", 6713, 30),
    ]
    for fam, tid, split, sd, chg_step in plan:
        specs.append({
            "id": tid,
            "family": fam,
            "split": split,
            "source": "manual",
            "steps": 90,        # 45s
            "chg": chg_step,    # ~13-17s 处提示动作
            "seed": sd,
        })
    return specs


def run_guided_trace(body: c1.MultiWorkloadRTX5070Body, sp: Dict) -> List[Dict]:
    n = sp["steps"]
    chg = sp["chg"]
    u_seq = c1.make_safe_duty_profile(n, sp["seed"], high_bias=True)
    # 遮风道 / 静音段保持中等安全功率，既能激发清晰温升，又远离 76°C 保险丝
    u_seq[chg:] = np.clip(u_seq[chg:], 0.25, 0.50)

    action_hint = (
        ">>> 请立刻【用书本/纸板轻轻遮住约一半出风口】，保持到本条结束！ <<<"
        if sp["family"] == "airflow_blocked_G2a"
        else ">>> 请立刻【将笔记本切换为静音模式】，保持到本条结束！ <<<"
    )

    rows: List[Dict] = []
    t0_wall = time.perf_counter()
    for k in range(n):
        if k == chg:
            print(f"\n  \a[第 {k*c1.CTRL_DT:4.1f}s 触发!] {action_hint}", flush=True)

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


def main():
    body = c1.MultiWorkloadRTX5070Body()
    specs = build_manual_specs()
    manifest = r2a.load_or_init_manifest(body.gpu_name)
    done_ids = {t["id"] for t in manifest["traces"] if os.path.exists(os.path.join(DATA_R2, t["csv_file"]))}

    print("=" * 98)
    print(f"  台架 1 Round 2 真实物理散热退化引导采集（共 {len(specs)} 条，已完成 {len(done_ids)} 条）")
    print("=" * 98)

    try:
        for idx, sp in enumerate(specs, 1):
            if sp["id"] in done_ids:
                print(f"  [{idx}/{len(specs)}] {sp['id']} 已完成，跳过。")
                continue

            body.cooldown_to(target_c=50.0, max_wait_s=18.0)
            t0, _, _ = body.read_sensors()
            kind_cn = "部分遮挡出风口 (G2a↓)" if sp["family"] == "airflow_blocked_G2a" else "切换静音模式 (G2a↓+k_p↓)"
            print(f"\n  准备采集 [{idx}/{len(specs)}] {sp['id']} ({sp['split']}) | 类型：{kind_cn} | 当前温度 {t0:.1f}°C")
            print(f"  规则：先保持【正常散热】，跑到第 {sp['chg']*c1.CTRL_DT:.1f}s 屏幕会提示你动手操作。")
            ans = input("  确认已处于正常散热状态？按回车开始（输入 q 退出下次再采）：").strip().lower()
            if ans == "q":
                print("  已安全保存进度并退出，下次运行将自动续采剩余轨迹。")
                break

            rows = run_guided_trace(body, sp)
            csv_name = f"{sp['id']}.csv"
            with open(os.path.join(DATA_R2, csv_name), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            t_vals = [r["T_true"] for r in rows]
            p_vals = [r["P_real"] for r in rows]
            red_hits = sum(1 for tv in t_vals if tv > 66.0)
            print(f"  -> 已存档 {csv_name} | T={min(t_vals):.1f}~{max(t_vals):.1f}°C, P={min(p_vals):.1f}~{max(p_vals):.1f}W, >66°C={red_hits}帧")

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
            r2a.save_manifest(manifest)
    finally:
        body.close()


if __name__ == "__main__":
    main()
