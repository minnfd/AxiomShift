"""
collect_tb1_traces.py
台架 1（RTX 5070 真硅片桥接台架）全自动安全多轨迹采集器（纯 JSON/CSV 输出，零 pickle）。

采集内容（共 12 条真实不可逆硅片轨迹，自动按家族与 split 存档到 data/）：
  1. 1 条标称校准轨迹（calib_nominal，50s，专用于离线拟合出厂基准 2-Node 物理灰箱 Law#0）
  2. 3 条无突变对照轨迹（no_change_control，1 dev + 2 sealed_test，各 40s）
  3. 3 条算子功耗斜率阶跃轨迹（workload_kp_step，1 dev + 2 sealed_test，各 45s，Heavy->Light）
  4. 2 条算子连续渐变轨迹（gradual_workload_drift，1 dev + 1 sealed_test，各 45s，Heavy~>Light）
  5. 2 条跌落并突跳恢复轨迹（workload_drop_then_snap_back，1 dev + 1 sealed_test，各 50s，H->L->H）
  6. 2 条传感器偏置/毛刺轨迹（sensor_bias_nonid_injected，1 dev + 1 sealed_test，各 40s；
     真实硬件温度/功耗底流 + 明确标注的软件注入高温计读数偏置/尖刺，功耗 P 保持真实）

硬件安全保护：
  - 硬保险丝 T_HARD_FUSE = 76.0°C（达到即立刻降载至 0.0）；
  - 轨迹间自动短暂散热回落，确保每条轨迹独立起跑、无严重热串扰；
  - 125 Hz 高频平稳微调功，0.50s 定时采样（避免 CUDA 异步队列混叠）。
"""

import csv
import json
import os
import subprocess
import threading
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

CTRL_DT = 0.50
MICRO_PERIOD = 0.008  # 125 Hz
T_HARD_FUSE = 76.0
U_MIN, U_MAX = 0.0, 0.68


class MultiWorkloadRTX5070Body:
    """支持 Heavy(FP16 GEMM) / Light(FP32 sin) 连续混合的真实 RTX 5070 不可逆执行器。"""

    def __init__(self):
        assert torch.cuda.is_available(), "需要 CUDA RTX 5070 GPU"
        self.gpu_name = torch.cuda.get_device_name(0)
        self.a_h = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        self.b_h = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        self.x_l = torch.randn((256, 256), device="cuda", dtype=torch.float32)
        _ = torch.mm(self.a_h, self.b_h)
        torch.cuda.synchronize()

        self._duty = 0.0
        self._heavy_frac = 1.0  # [0, 1]：1.0=全重算子GEMM, 0.0=全轻算子sin，支持连续渐变！
        self._stop = False
        self._worker = threading.Thread(target=self._pwm_loop, daemon=True)
        self._worker.start()

    def _pwm_loop(self):
        torch.cuda.set_device(0)
        cycle_idx = 0
        while not self._stop:
            duty = self._duty
            hfrac = self._heavy_frac
            if duty <= 0.01:
                time.sleep(0.012)
                continue
            busy = MICRO_PERIOD * duty
            idle = MICRO_PERIOD - busy
            # 在 125Hz 微周期上用确定性 PWM 抖动（10 拍窗口）连续控制 Heavy/Light 比例
            use_heavy = ((cycle_idx % 10) < round(hfrac * 10.0))
            cycle_idx += 1
            t_end = time.perf_counter() + busy
            while time.perf_counter() < t_end:
                if use_heavy:
                    _ = torch.mm(self.a_h, self.b_h)
                else:
                    _ = torch.sin(self.x_l)
                torch.cuda.synchronize()
            if idle > 0.0005:
                time.sleep(idle)

    def read_sensors(self) -> Tuple[float, float, float]:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return float(parts[0]), float(parts[1]), float(parts[2])

    def cooldown_to(self, target_c: float = 47.0, max_wait_s: float = 22.0):
        self._duty = 0.0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < max_wait_s:
            t_now, _, _ = self.read_sensors()
            if t_now <= target_c:
                break
            time.sleep(1.0)

    def run_trace(self, u_seq: np.ndarray, hfrac_seq: np.ndarray,
                  inject_bias_fn=None) -> List[Dict]:
        rows: List[Dict] = []
        t0_wall = time.perf_counter()
        for k in range(len(u_seq)):
            t_true_now, p_now, clk_now = self.read_sensors()
            eff_u = 0.0 if t_true_now >= T_HARD_FUSE else float(np.clip(u_seq[k], U_MIN, U_MAX))
            self._duty = eff_u
            self._heavy_frac = float(np.clip(hfrac_seq[k], 0.0, 1.0))

            # 精确对齐 0.50s 真实时钟节拍
            next_wall = t0_wall + (k + 1) * CTRL_DT
            sleep_s = next_wall - time.perf_counter()
            if sleep_s > 0.002:
                time.sleep(sleep_s)

            t_true_next, p_next, clk_next = self.read_sensors()
            bias_c = float(inject_bias_fn(k)) if inject_bias_fn is not None else 0.0
            rows.append({
                "step": k,
                "time_s": round((k + 1) * CTRL_DT, 3),
                "u": round(eff_u, 4),
                "heavy_frac": round(float(hfrac_seq[k]), 3),
                "P_real": round(p_next, 3),
                "clk_mhz": round(clk_next, 1),
                "T_true": round(t_true_next, 3),
                "T_meas": round(t_true_next + bias_c, 3),
                "bias_injected_c": round(bias_c, 3),
            })
        self._duty = 0.0
        return rows

    def close(self):
        self._duty = 0.0
        self._stop = True
        self._worker.join(timeout=1.5)


def make_safe_duty_profile(n_steps: int, seed: int, high_bias: bool = False) -> np.ndarray:
    """生成安全、激励充分、含升降温阶跃与平稳段的占空比序列（确保真硅片有充足热动态激发，并偶触 66°C 任务红线）。"""
    rng = np.random.RandomState(seed)
    u = np.zeros(n_steps, dtype=np.float64)
    k = 0
    while k < n_steps:
        seg_len = int(rng.randint(8, 16))
        if high_bias and rng.rand() < 0.45:
            val = float(rng.uniform(0.42, 0.56))
        else:
            val = float(rng.choice([0.08, 0.22, 0.34, 0.46, 0.56])) + float(rng.uniform(-0.04, 0.04))
        u[k:k + seg_len] = np.clip(val, 0.04, 0.60)
        k += seg_len
    return u


def build_trace_specs() -> List[Dict]:
    specs = [
        # 1. 标称校准轨迹（100 步 = 50s，激励最丰富的黄金阶跃序列，用于拟合标称 2-Node 物理灰箱）
        {"id": "calib_nominal", "family": "calib_nominal", "split": "calib", "steps": 90, "seed": 1000, "high": True},
        # 2. 无突变对照（1 dev + 2 sealed_test，各 72 步 = 36s）
        {"id": "ctrl_dev_01", "family": "no_change_control", "split": "dev", "steps": 72, "seed": 1101, "high": True},
        {"id": "ctrl_test_01", "family": "no_change_control", "split": "test", "steps": 72, "seed": 1201, "high": True},
        {"id": "ctrl_test_02", "family": "no_change_control", "split": "test", "steps": 72, "seed": 1202, "high": False},
        # 3. 算子功耗斜率阶跃（1 dev + 2 sealed_test，各 80 步 = 40s，Heavy -> Light）
        {"id": "step_dev_01", "family": "workload_kp_step", "split": "dev", "steps": 80, "seed": 2101, "high": True, "chg": 34},
        {"id": "step_test_01", "family": "workload_kp_step", "split": "test", "steps": 80, "seed": 2201, "high": True, "chg": 32},
        {"id": "step_test_02", "family": "workload_kp_step", "split": "test", "steps": 80, "seed": 2202, "high": True, "chg": 38},
        # 4. 算子连续缓漂（1 dev + 1 sealed_test，各 80 步 = 40s，Heavy 1.0 ~> Light 0.0）
        {"id": "grad_dev_01", "family": "gradual_workload_drift", "split": "dev", "steps": 80, "seed": 3101, "high": True},
        {"id": "grad_test_01", "family": "gradual_workload_drift", "split": "test", "steps": 80, "seed": 3201, "high": True},
        # 5. 跌落再突跳秒回（1 dev + 1 sealed_test，各 88 步 = 44s，Heavy -> Light -> Heavy）
        {"id": "snap_dev_01", "family": "workload_drop_then_snap_back", "split": "dev", "steps": 88, "seed": 4101, "high": True, "c1": 28, "c2": 58},
        {"id": "snap_test_01", "family": "workload_drop_then_snap_back", "split": "test", "steps": 88, "seed": 4201, "high": True, "c1": 26, "c2": 56},
        # 6. 传感器偏置/毛刺不可分注入（1 dev + 1 sealed_test，各 72 步 = 36s，真实底流 + 软件测温偏置）
        {"id": "sens_dev_01", "family": "sensor_bias_nonid_injected", "split": "dev", "steps": 72, "seed": 5101, "high": True, "chg": 28, "bias": 4.5},
        {"id": "sens_test_01", "family": "sensor_bias_nonid_injected", "split": "test", "steps": 72, "seed": 5201, "high": True, "chg": 26, "bias": -4.5},
    ]
    return specs


def main():
    body = MultiWorkloadRTX5070Body()
    specs = build_trace_specs()
    manifest = {
        "protocol_version": "rtx5070_tb1_prereg_v1.0_FROZEN",
        "gpu_name": body.gpu_name,
        "ctrl_dt_s": CTRL_DT,
        "t_hard_fuse_c": T_HARD_FUSE,
        "traces": [],
    }
    print("=" * 98, flush=True)
    print(f"  台架 1（真实 {body.gpu_name}）全自动多轨迹采集：{len(specs)} 条不可逆硅片轨迹", flush=True)
    print("=" * 98, flush=True)

    try:
        for idx, sp in enumerate(specs, 1):
            n = sp["steps"]
            if sp["id"] == "calib_nominal":
                # 标称黄金阶跃激励序列（低->高->低->中->高->冷却，充分辨识 C1/C2/G12/G2a/k_p）
                u_seq = np.array(
                    [0.05] * 10 + [0.30] * 14 + [0.55] * 18 + [0.10] * 16 + [0.45] * 16 + [0.05] * 16,
                    dtype=np.float64,
                )
            else:
                u_seq = make_safe_duty_profile(n, sp["seed"], high_bias=sp["high"])

            hfrac = np.ones(n, dtype=np.float64)
            inject_fn = None
            if sp["family"] == "workload_kp_step":
                hfrac[sp["chg"]:] = 0.0
            elif sp["family"] == "gradual_workload_drift":
                # 前 16 步稳态 Heavy，之后 64 步线性渐变至 Light
                hfrac[16:] = np.linspace(1.0, 0.0, n - 16)
            elif sp["family"] == "workload_drop_then_snap_back":
                hfrac[sp["c1"]:sp["c2"]] = 0.0
                hfrac[sp["c2"]:] = 1.0
            elif sp["family"] == "sensor_bias_nonid_injected":
                chg, bval = sp["chg"], sp["bias"]
                inject_fn = (lambda k, c=chg, b=bval: b if k >= c else 0.0)

            # 采集前短暂回落防跨轨迹串温
            body.cooldown_to(target_c=49.0, max_wait_s=14.0)
            t_start, _, _ = body.read_sensors()
            print(f"  [{idx:2d}/{len(specs)}] {sp['id']:13s} ({sp['split']:5s} | {sp['family']:28s} | {n*CTRL_DT:4.0f}s) 起温={t_start:.1f}°C ...", end="", flush=True)
            rows = body.run_trace(u_seq, hfrac, inject_bias_fn=inject_fn)
            csv_name = f"{sp['id']}.csv"
            csv_path = os.path.join(DATA_DIR, csv_name)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            t_vals = [r["T_true"] for r in rows]
            p_vals = [r["P_real"] for r in rows]
            red_hits = sum(1 for tv in t_vals if tv > 66.0)
            print(f" 完成! T={min(t_vals):.1f}~{max(t_vals):.1f}°C, P={min(p_vals):.1f}~{max(p_vals):.1f}W, >66°C={red_hits}帧", flush=True)

            entry = dict(sp)
            entry["csv_file"] = csv_name
            entry["t_min_c"] = float(min(t_vals))
            entry["t_max_c"] = float(max(t_vals))
            entry["p_min_w"] = float(min(p_vals))
            entry["p_max_w"] = float(max(p_vals))
            entry["redline_hits_66c"] = red_hits
            manifest["traces"].append(entry)
    finally:
        body.close()

    man_path = os.path.join(DATA_DIR, "tb1_manifest.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n  全部真实硅片轨迹采集完成！清单已保存: {man_path}", flush=True)


if __name__ == "__main__":
    main()
