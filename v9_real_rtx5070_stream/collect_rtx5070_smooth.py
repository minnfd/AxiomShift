"""
collect_rtx5070_smooth.py
平滑真实 RTX 5070 硅片数据采集器（解决第一轮的 2 个硬件采集问题）：
  1. 去掉剧烈开关锯齿：用小矩阵 1024x1024 + ~5ms 高频微切（200 Hz），比 nvidia-smi 内部功耗统计窗快 20 倍，
     让实测功耗 P(t) 像水龙头一样平稳连续，不再在 15W 和 120W 之间乱跳；
  2. 温和安全温度带：只跑到 ~68°C，不触发硬熔断锯齿（仍保留 76°C 保险丝兜底）。
"""

import csv
import os
import subprocess
import threading
import time
import torch

DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
OUT_CSV = os.path.join(DIR, "rtx5070_smooth_thermal_log.csv")

SAMPLE_DT = 0.25       # 严格 4 Hz 均匀采样
MICRO_PERIOD = 0.008   # 125 Hz 微周期控功，彻底消除功耗采样混叠
TEMP_KILL_C = 76.0     # 兜底保险丝（温和负载正常不会触碰到）
TEMP_RESUME_C = 70.0

# 100 秒平滑多台阶计划（前 60s 训练，后 40s 严格留出测试）
SCHEDULE = [
    # --- 训练段（60s：静置 -> 轻载 -> 中载 -> 回落 -> 缓坡冷却）---
    (6.0,  0.00, "train_idle0"),
    (12.0, 0.18, "train_low"),
    (10.0, 0.38, "train_mid1"),
    (8.0,  0.12, "train_step_down"),
    (12.0, 0.50, "train_mid2"),
    (12.0, 0.00, "train_cool"),
    # --- 留出测试段（40s：未见过的更高平滑台阶 -> 阶梯下降 -> 回升 -> 长冷却）---
    (14.0, 0.62, "test_hi"),
    (8.0,  0.28, "test_mid"),
    (6.0,  0.55, "test_rebound"),
    (12.0, 0.00, "test_cooldown"),
]


def query_gpu():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])


def get_target_duty(elapsed: float):
    acc = 0.0
    for dur, duty, phase in SCHEDULE:
        if elapsed < acc + dur:
            return duty, phase
        acc += dur
    return 0.0, "done"


def main():
    assert torch.cuda.is_available(), "需要 CUDA GPU"
    total_s = sum(d for d, _, _ in SCHEDULE)
    print(f"开始在 {torch.cuda.get_device_name(0)} 采集平滑 4Hz 热-功数据（总长 {total_s:.0f}s，保险丝 {TEMP_KILL_C}°C）")

    # 1024x1024 FP16 单次仅约 0.05~0.15ms，可实现高频平滑调功
    a = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
    b = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
    _ = torch.mm(a, b)
    torch.cuda.synchronize()

    rows = []
    shared = {"duty": 0.0, "stop": False, "throttled": False}
    t0 = time.perf_counter()

    def logger_loop():
        next_t = t0
        while not shared["stop"]:
            elapsed = time.perf_counter() - t0
            if elapsed >= total_s:
                shared["stop"] = True
                break
            temp_c, power_w, clk_mhz, util_pct = query_gpu()
            duty, phase = get_target_duty(elapsed)
            if temp_c >= TEMP_KILL_C:
                shared["throttled"] = True
            elif shared["throttled"] and temp_c <= TEMP_RESUME_C:
                shared["throttled"] = False
            eff_duty = 0.0 if shared["throttled"] else duty
            shared["duty"] = eff_duty

            rows.append([round(elapsed, 3), temp_c, power_w, clk_mhz, util_pct, eff_duty, phase])
            if len(rows) % 32 == 1:
                print(f"  t={elapsed:5.1f}s | {phase:16s} | T={temp_c:5.2f}°C | P={power_w:6.2f}W | duty={eff_duty:.2f}")

            next_t += SAMPLE_DT
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

    th = threading.Thread(target=logger_loop, daemon=True)
    th.start()

    # 高频 125Hz 微周期控功，避免功率大起大落
    while not shared["stop"]:
        duty = shared["duty"]
        if duty <= 0.01:
            time.sleep(0.015)
            continue
        busy = MICRO_PERIOD * duty
        idle = MICRO_PERIOD - busy
        t_end = time.perf_counter() + busy
        while time.perf_counter() < t_end:
            _ = torch.mm(a, b)
            torch.cuda.synchronize()
        if idle > 0.0005:
            time.sleep(idle)

    th.join(timeout=2.0)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "temp_c", "power_w", "clock_mhz", "util_pct", "target_duty", "phase"])
        w.writerows(rows)

    temps = [r[1] for r in rows]
    pwrs = [r[2] for r in rows]
    print(f"\n平滑采集完成：{len(rows)} 帧 -> {OUT_CSV}")
    print(f"  温度范围: {min(temps):.2f}°C ~ {max(temps):.2f}°C | 功耗范围: {min(pwrs):.2f}W ~ {max(pwrs):.2f}W")


if __name__ == "__main__":
    main()
