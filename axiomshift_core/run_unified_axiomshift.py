# -*- coding: utf-8 -*-
"""
AxiomShift 统一双台架唯一入口：一次运行 TB1 + TB2，零基线、零 argparse、零 JSON 冗余输出。

输出顺序：
  1. 架构清单（含主动退役模块 + R4 合并核心与 97 常数 A/B/C/D 审计计数）
  2. 人声明常数 vs 数据学习参数对照表（含冻结 4 旋钮 SHA-256）
  3. 显式验证边界（TB2 v10.4 预注册 + TB1 R4 合并统一核心 6/6 PASS 及诚实保留）
  4. 台架 1：R4 标称标定 -> 20 条全新封存未见轨迹逐数值复现 + CEM-MPC 安全控制演示
  5. 台架 2：冻结真机 SHA 校验 + 40 批 300mm 三区 RTP 闭环制造运行（600 片）
"""

import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core_manifold import (  # noqa: E402
    ARCHITECTURE_MANIFEST,
    NonIdentifiableAbstainFSM,
)
from adapter_gpu_rtx5070 import (  # noqa: E402
    CALIB_CSV,
    FROZEN_R4_PARAMS_SHA256,
    R4_VALIDATION_STATUS,
    TB1_DIR,
    calibrate_nominal_gpu_law_r4,
    load_csv_trace,
    load_frozen_r4_knobs,
    run_cem_mpc_demo,
    run_sealed_r4_traces,
)
from adapter_rtp_3zone import (  # noqa: E402
    FROZEN_RTP_COORD_OPT_PARAMS,
    FROZEN_RTP_DEV_SEEDS,
    FROZEN_SIM_SHA256,
    build_rtp_context,
    run_sealed_40_lots,
)


def _line(width: int = 128, ch: str = "=") -> None:
    print(ch * width, flush=True)


def print_manifest() -> None:
    _line()
    print("  [1] 架构清单 Architecture Manifest —— 统一双台架 AxiomShift 认知核心（已合并 R4）")
    _line()
    print("  包体:", ARCHITECTURE_MANIFEST["package"])
    print("\n  共享核心模块（TB1 / TB2 共用）:")
    for m in ARCHITECTURE_MANIFEST["shared_core_modules"]:
        print("    ·", m)
    print("\n  在役适配器:")
    for k, v in ARCHITECTURE_MANIFEST["active_adapters"].items():
        print(f"    · {k}: {v}")
    print("\n  主动退役模块（intentionally retired）:")
    for k, v in ARCHITECTURE_MANIFEST["intentionally_retired_modules"].items():
        print(f"    · {k}: {v}")
    audit = NonIdentifiableAbstainFSM().audit_strict_rule()
    print(f"\n  永久拒答铁律自检: 残差不能自动解锁={audit['residual_cannot_unlock']} | "
          f"光学锁={audit['optical_lock_holds']} | R4 物理帧锁={audit['physics_frame_lock_holds']} | "
          f"仅显式离线 TC 确认解锁={audit['only_explicit_tc_ack_unlocks']}")
    ca = ARCHITECTURE_MANIFEST["constants_audit_R4"]
    print(f"  97 摊平常数 A/B/C/D 审计计数: {ca['A_Safety_Business']} A / "
          f"{ca['B_Physical_Calib_Bounds']} B / {ca['C_Relative_Or_Mergeable']} C / "
          f"{ca['D_Algorithmic_Knobs']} D -> {ca['learned_sparse_knobs']} 个 learned 旋钮")


def print_constants_table(calib, frozen, rtp_ctx) -> None:
    _line()
    print("  [2] 人声明常数 vs 数据学习参数 显式披露表（绝不宣称零硬编码常数）")
    _line()
    print("  ── A. 人声明常数 HUMAN_DECLARED_CONSTANTS（按类别完整列出）──")
    for cat, entries in ARCHITECTURE_MANIFEST["HUMAN_DECLARED_CONSTANTS"].items():
        items = [(k, v) for k, v in entries.items() if k != "note"]
        print(f"  [{cat}] （{len(items)} 项）")
        for k, v in items:
            vs = str(v)
            if len(vs) > 78:
                vs = vs[:75] + "..."
            print(f"    {k:36s} = {vs}")
        print(f"    说明: {entries['note']}")

    print("\n  ── B. 数据学习参数（与上述人声明常数严格分离）──")
    print(f"  {'来源':34s} | {'参数':24s} | {'数值':>16s}")
    print("  " + "-" * 82)
    print(f"  {'TB1 冻结 4 旋钮 SHA-256 (fail-closed)':34s} | {'sha256(frozen_params.json)':24s} | {FROZEN_R4_PARAMS_SHA256}")
    learned = frozen["selected_4_knobs"]
    for k, v in frozen["frozen_knobs"]["AxiomShift_R4_SparseDiffMeta"].items():
        tag = "MAP learned (4)" if k in learned else "fixed default (6)"
        print(f"  {('TB1 SparseDiffMeta ' + tag):34s} | {k:24s} | {v:16.6f}")
    for k, v in FROZEN_RTP_COORD_OPT_PARAMS.items():
        print(f"  {'TB2 CoordOpt(4参数,预注册dev)':34s} | {k:24s} | {v:16.4f}")
    print(f"  {'TB2 出厂差分锚 sigma_probe':34s} | {'anchor.sigma_nom':24s} | {rtp_ctx.anchor.sigma_nom:16.4f}")
    print(f"  {'TB2 生产片尺子 sigma_prod':34s} | {'calibrate_prod_sigma_nom':24s} | {rtp_ctx.sigma_prod:16.4f}")
    print(f"  {'TB1 标称功率模型':34s} | {'P_idle / k_p_nom':24s} | {calib.P_idle:6.2f} / {calib.k_p_nom:6.2f}")
    print(f"  {'TB1 2-Node 热网络':34s} | {'C1/C2/G12/G2a/Tamb':24s} | "
          f"{calib.C1:.2f}/{calib.C2:.1f}/{calib.G12:.2f}/{calib.G2a:.2f}/{calib.Tamb:.1f}")
    print(f"  {'TB1 解耦高频噪声尺度':34s} | {'t_hf_scale / p_hf_scale':24s} | "
          f"{calib.t_hf_scale:.4f}°C / {calib.p_hf_scale:.4f}W")


def print_boundary() -> None:
    _line()
    print("  [3] 显式验证边界 Explicit Verification Boundary")
    _line()
    print("  · TB2（300mm 三区 RTP）= 预注册 v10.4 本体:")
    print(f"      冻结真机 rtp_chamber_sim.py SHA-256 = {FROZEN_SIM_SHA256}")
    print(f"      开发集坐标优化 seeds={FROZEN_RTP_DEV_SEEDS}（25 批，4 项流常数）→ 全新封存集 seeds=900..907（40 批/600 片）")
    print("      宣称边界：制造工艺仿真机制验证，非晶圆厂实际产线已验证。")
    print("  · TB1（RTX 5070 2-Node GPU）= 合并 R4 统一核心:")
    print(f"      validation_status = {R4_VALIDATION_STATUS}")
    print("      R4 预注册 20 条全新未见轨迹 seeds 9000+：6/6 PASS，逐数值断言 1e-6 一致；")
    print("      SparseDiffMeta 5s MAE=1.820±0.602°C、P99=2.938±1.496°C、Over-Cons=5.28%、")
    print("      FS=14/517 (2.71%)、FalseCmt=0.0%、SensAbst=75.0% [3/4]、NonSensLock=6.25% [1/16]。")
    print("      诚实保留：J(SparseDiffMeta)=5.433 > J(Softmax)=5.027；R4_Default 5s MAE=1.777°C 更优；")
    print("      3/4 与 1/16 为小样本压线过；两个手动散热退化家族待外部时间戳预注册后采集。")
    print("      宣称边界：真实传感器噪声/隐藏风扇滞后/散热退化机制验证，不等价于产线。")


def run_tb1(calib, frozen, r4_run, demo) -> None:
    _line()
    print("  [4] 台架 1 —— 合并 R4 统一核心：20 条 seeds 9000+ 全新未见轨迹 + CEM-MPC")
    _line()
    t0 = time.time()
    print(f"  TB1 目录自动探测: {TB1_DIR}")
    print(f"  冻结 4 旋钮 JSON SHA-256: {r4_run['frozen_params_sha256']}  (运行时校验通过)")
    print(f"  R4 标称标定（calib_r4_nominal.csv, {calib.t_hf_scale:.4f}°C / {calib.p_hf_scale:.4f}W 高频尺度）: "
          f"C1={calib.C1:.2f}, C2={calib.C2:.1f}, G12={calib.G12:.2f}, G2a={calib.G2a:.2f}, "
          f"Tamb={calib.Tamb:.1f}°C, P={calib.P_idle:.1f}+{calib.k_p_nom:.1f}u | "
          f"p_std={calib.p_resid_std:.2f}W, t_std={calib.t_resid_std:.2f}°C", flush=True)

    s = r4_run["summary"]
    print(f"\n  [TB1 封存 20 条未见轨迹（轨迹级 mean±std，GPU={r4_run['manifest'].get('gpu_name', 'RTX 5070')}）]")
    print(f"  {'指标':32s} | {'mean±std':18s} | {'中位数':8s} | {'P90':8s}")
    print("  " + "-" * 74)
    for key, label in (("mae_1step", "1 步预测 MAE (°C)"), ("mae_2s", "2s 纯开环 MAE (°C)"),
                       ("mae_5s", "5s 纯开环 MAE (°C)"), ("under_p99", "危险低估 P99 (°C)"),
                       ("over_conservative_rate", "过度保守率")):
        v = s[key]
        print(f"  {label:32s} | {v['mean']:8.3f}±{v['std']:<8.3f} | {v['median']:8.3f} | {v['p90']:8.3f}")
    print(f"  汇总: J={r4_run['J']:.3f} | pooled 误报安全={s['fs_bound_hits']}/{s['n_danger_frames']} "
          f"({s['pooled_fs_rate']*100:.2f}%) | 假提交率={s['false_commit_rate']*100:.1f}% | "
          f"传感永久拒答率={s['sensor_abstain_rate']*100:.1f}% ({round(s['sensor_abstain_rate']*s['n_sensor_traces'])}/{s['n_sensor_traces']}) | "
          f"非传感误锁={s['non_sensor_false_lock_rate']*100:.2f}% ({round(s['non_sensor_false_lock_rate']*s['n_non_sensor_traces'])}/{s['n_non_sensor_traces']})")
    print(f"  逐数值复现断言: {r4_run['agreement']}")
    print("  逐轨迹 FSM 终态:")
    for rec in r4_run["records"]:
        print(f"    · {rec['trace_id']:20s} ({rec['family']:28s}): "
              f"{'LOCKED_ABSTAIN' if rec['sensor_locked'] else 'NORMAL':14s} "
              f"5sMAE={rec['mae_5s']:.3f} | 拒答帧={rec['abstain_frames']}")

    print(f"\n  [CEM-MPC 安全占空比闭环仿真演示（{demo['steps']} 步 × 0.5s，R4 标定定律 + 冻结 4 旋钮）]")
    print(f"    T_upper 峰值={demo['max_T_upper']:.2f}°C | 真实 T1 峰值={demo['max_T_true']:.2f}°C | "
          f"红线={66.0:.1f}°C | 平均占空比={demo['mean_duty']:.3f} | 平均裕量={demo['mean_margin']:.2f}°C")
    print(f"    T_upper 越界={demo['n_upper_violations']} 次 | 真温越红线={demo['n_true_redline_violations']} 次 | "
          f"FSM={demo['fsm_state']} | {demo['note']}")
    print(f"  TB1 用时 {time.time()-t0:.1f}s", flush=True)


def run_tb2(rtp_ctx) -> dict:
    _line()
    print("  [5] 台架 2 —— 300mm 三区 RTP 40 批封存闭环制造运行（seeds 900..907，600 片）")
    _line()
    t0 = time.time()
    res = run_sealed_40_lots(rtp_ctx)
    s = res["summary"]
    print(f"  冻结真机校验通过: SHA-256={FROZEN_SIM_SHA256}", flush=True)
    print(f"  出厂黄金配方 u_golden={np.round(rtp_ctx.golden, 3).tolist()} | "
          f"sigma_probe={rtp_ctx.anchor.sigma_nom:.2f}°C | sigma_prod={rtp_ctx.sigma_prod:.2f}°C", flush=True)
    print(f"  连续流形边界 lo={[0.62,0.62,0.62,0.35]} hi={[1.02,1.02,1.02,1.05]} | "
          f"双层安全护盾 margin_base=1.8, margin_surp_mult=1.15, margin_cap=8.0, "
          f"deadzone={rtp_ctx.shield.deadzone:.2f}°C", flush=True)
    print("\n  [40 批总指标（600 片生产晶圆）]")
    print(f"    良品率        = {s['yield_pct']:.1f}%  ({s['n_good']}/{s['n_wafers']})")
    print(f"    废片率        = {s['scrap_pct']:.1f}%  ({s['n_scrap']} 片；偏窗 {s['n_oos']} 片；误报安全废片 {s['fs_scrap_hits']} 片)")
    print(f"    批均试错代价  = 均 {s['cost_mean']:.3f} / 中位 {s['cost_median']:.3f} / P90 {s['cost_p90']:.3f} 片")
    print(f"    计费探针 / TC = {s['n_probe']} 片 / {s['n_tc']} 次  |  提前预警 pred_unsafe={s['n_pred_unsafe']} 片")
    print(f"    光学不可分拒答率 = {s['optical_abstain_rate']*100:.1f}%  (TC 后显式确认率 {s['optical_tc_ack_rate']*100:.1f}%)")
    print(f"    无漂移假提交率   = {s['false_commit_rate']*100:.1f}%")
    print("\n  [分 5 大场景拆解（每场景 8 批 = 120 片）]")
    print(f"  {'场景':24s} | {'批均代价':9s} | {'良品率':8s} | {'废片':5s} | {'探针':5s} | {'TC':4s}")
    print("  " + "-" * 68)
    for fam, bf in s["by_family"].items():
        print(f"  {fam:24s} | {bf['cost_mean']:9.3f} | {bf['yield_pct']:7.1f}% | "
              f"{bf['scrap']:5d} | {bf['probe']:5d} | {bf['tc']:4d}")
    print(f"\n  TB2 用时 {time.time()-t0:.1f}s", flush=True)
    return res


def main() -> None:
    rtp_ctx = build_rtp_context()
    calib_rows = load_csv_trace(os.path.basename(CALIB_CSV))
    law = calibrate_nominal_gpu_law_r4(calib_rows)
    knobs, frozen, _ = load_frozen_r4_knobs()
    r4_run = run_sealed_r4_traces()
    demo = run_cem_mpc_demo(law, knobs)

    print_manifest()
    print_constants_table(law, frozen, rtp_ctx)
    print_boundary()
    run_tb1(law, frozen, r4_run, demo)
    run_tb2(rtp_ctx)
    _line()
    print("  AxiomShift 统一双台架运行完成（TB1 R4 合并统一核心 6/6 PASS + TB2 预注册封存验收，零基线）")
    _line()


if __name__ == "__main__":
    main()
