# -*- coding: utf-8 -*-
"""
AxiomShift 统一双台架唯一入口：一次运行 TB1 + TB2，零基线、零 argparse、零 JSON 冗余输出。

输出顺序：
  1. 架构清单（含主动退役模块）
  2. 人声明常数 vs 数据学习参数对照表
  3. 显式验证边界（预注册 RTP vs 后 R2 探索性 TB1 修补）
  4. 台架 1：标定 -> 5 条 dev 零标签混合自标定 -> 15 条封存轨迹 + CEM-MPC 安全控制演示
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
    EXPLORATORY_STATUS,
    NonIdentifiableAbstainFSM,
)
from adapter_gpu_rtx5070 import (  # noqa: E402
    CALIB_CSV,
    OnlineAxiomShiftGPUAgent,
    calibrate_nominal_gpu_law,
    fit_meta_zero_label,
    load_csv_trace,
    load_r2_traces_zero_label,
    run_cem_mpc_demo,
    run_sealed_traces,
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
    print("  [1] 架构清单 Architecture Manifest —— 统一双台架 AxiomShift 认知核心")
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
          f"仅显式离线 TC 确认解锁={audit['only_explicit_tc_ack_unlocks']}")


def print_constants_table(calib, meta, rtp_ctx) -> None:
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
    print(f"  {'来源':34s} | {'参数':24s} | {'数值':>12s}")
    print("  " + "-" * 78)
    for name, p in (("TB1 CoordOpt(6参数,零标签dev)", meta["coord_params"]),
                    ("TB1 DiffMeta(6参数,梯度,零标签)", meta["diff_params"]),
                    ("TB1 双层融合(梯度base+max裕量)", meta["final_params"])):
        for k, v in asdict_safe(p).items():
            if k == "validation_status":
                continue
            print(f"  {name:34s} | {k:24s} | {v:12.4f}")
    for k, v in FROZEN_RTP_COORD_OPT_PARAMS.items():
        print(f"  {'TB2 CoordOpt(4参数,预注册dev)':34s} | {k:24s} | {v:12.4f}")
    print(f"  {'TB2 出厂差分锚 sigma_probe':34s} | {'anchor.sigma_nom':24s} | {rtp_ctx.anchor.sigma_nom:12.4f}")
    print(f"  {'TB2 生产片尺子 sigma_prod':34s} | {'calibrate_prod_sigma_nom':24s} | {rtp_ctx.sigma_prod:12.4f}")
    print(f"  {'TB1 标称功率模型':34s} | {'P_idle / k_p_nom':24s} | {calib.P_idle:6.2f} / {calib.k_p_nom:6.2f}")
    print(f"  {'TB1 2-Node 热网络':34s} | {'C1/C2/G12/G2a/Tamb':24s} | "
          f"{calib.C1:.2f}/{calib.C2:.1f}/{calib.G12:.2f}/{calib.G2a:.2f}/{calib.Tamb:.1f}")


def asdict_safe(p) -> dict:
    from dataclasses import asdict, is_dataclass
    return asdict(p) if is_dataclass(p) else dict(p)


def print_boundary() -> None:
    _line()
    print("  [3] 显式验证边界 Explicit Verification Boundary")
    _line()
    print("  · TB2（300mm 三区 RTP）= 预注册 v10.4 本体:")
    print(f"      冻结真机 rtp_chamber_sim.py SHA-256 = {FROZEN_SIM_SHA256}")
    print(f"      开发集坐标优化 seeds={FROZEN_RTP_DEV_SEEDS}（25 批，4 项流常数）→ 全新封存集 seeds=900..907（40 批/600 片）")
    print("      宣称边界：制造工艺仿真机制验证，非晶圆厂实际产线已验证。")
    print("  · TB1（RTX 5070 2-Node GPU）= 后 R2 探索性修补:")
    print("      零标签双层融合自标定 + 2 帧永久拒答 FSM + CEM-MPC 安全占空比规划")
    print(f"      validation_status = {EXPLORATORY_STATUS}")
    print("      当前 15 条 test 为原 R2 封存轨迹，不能充当新修补的独立未见集；须采集真正未见集复验。")
    print("      注意：2 帧 |dT_meas|>3.0°C 锚点确认在真机噪声/高增益下极保守（多数轨迹会永久锁流），")
    print("            这正是该修补被标记为探索性、必须独立未见集复验的原因，不得当作预注册结论。")
    print("      宣称边界：真实传感器噪声/隐藏风扇滞后/散热退化/不可逆时间轴机制验证，不等价于产线。")


def run_tb1(calib_rows, law, meta, dev_rows, test_specs, manifest) -> dict:
    _line()
    print("  [4] 台架 1 —— RTX 5070 2-Node 灰箱 + 零标签混合自标定 + 15 条封存轨迹 + CEM-MPC")
    _line()
    t0 = time.time()
    print(f"  2-Node 标称标定（calib_r2_nominal.csv, {len(calib_rows)} 步）: "
          f"C1={law.C1:.2f}, C2={law.C2:.1f}, G12={law.G12:.2f}, G2a={law.G2a:.2f}, "
          f"Tamb={law.Tamb:.1f}°C, P={law.P_idle:.1f}+{law.k_p_nom:.1f}u | "
          f"p_std={law.p_resid_std:.2f}W, t_std={law.t_resid_std:.2f}°C", flush=True)

    print(f"  零标签 dev 自标定输入: {len(dev_rows)} 条纯物理轨迹（无任何 family/is_sensor/is_ctrl 标签）", flush=True)
    c = meta["coord_params"]
    d = meta["diff_params"]
    f = meta["final_params"]
    dl = meta["diff_losses"]
    print(f"  Stage 1 全 6 参数 CoordOpt: 目标={meta['coord_objective']:.3f} | "
          f"p_db={c.p_deadband_mult:.2f}, alpha={c.slide_alpha:.2f}, vel={c.vel_gain:.2f}, "
          f"snap={c.snap_thresh_mult:.2f}, m_base={c.margin_base_c:.3f}, m_surp={c.margin_surp_mult:.3f}", flush=True)
    print(f"  Stage 2 PyTorch DiffMeta: 损失 {dl[0]:.2f} -> {dl[-1]:.2f} | "
          f"m_base(梯度)={d.margin_base_c:.4f}, m_surp={d.margin_surp_mult:.4f}", flush=True)
    print(f"  双层融合 fuse_dual_layer_margins: margin_base={meta['fused'].margin_base:.4f}(梯度学出), "
          f"margin_surp_mult={meta['fused'].margin_surp_mult:.4f}=max({d.margin_surp_mult:.4f}, {c.margin_surp_mult:.4f})", flush=True)
    print(f"  零标签审计: family={meta['zero_label_audit']['family_labels_passed']}, "
          f"is_sensor={meta['zero_label_audit']['is_sensor_labels_passed']}, "
          f"is_ctrl={meta['zero_label_audit']['is_ctrl_labels_passed']} | "
          f"传感器异常={meta['zero_label_audit']['sensor_anomaly_rule']} | "
          f"主干正则=统一 {meta['zero_label_audit']['spine_regularization']}", flush=True)

    sealed = run_sealed_traces(test_specs, law, f)
    print(f"\n  [TB1 封存 15 条轨迹（轨迹级 mean±std，GPU={manifest.get('gpu_name', 'RTX 5070')}）]")
    print(f"  {'指标':32s} | {'mean±std':18s} | {'中位数':8s} | {'P90':8s}")
    print("  " + "-" * 74)
    for key, label in (("mae_1step", "1 步预测 MAE (°C)"), ("mae_2s", "2s 纯开环 MAE (°C)"),
                       ("mae_5s", "5s 纯开环 MAE (°C)"), ("under_p99", "危险低估 P99 (°C)"),
                       ("over_conservative_rate", "过度保守率")):
        s = sealed[key]
        print(f"  {label:32s} | {s['mean']:8.3f}±{s['std']:<8.3f} | {s['median']:8.3f} | {s['p90']:8.3f}")
    print(f"  汇总: pooled 误报安全={sealed['pooled_fs_hits']}/{sealed['n_danger_frames']} "
          f"({sealed['pooled_fs_rate']*100:.2f}%) | 假提交率={sealed['false_commit_rate']*100:.1f}% | "
          f"传感永久拒答率={sealed['sensor_abstain_rate']*100:.1f}%")
    print("  分家族 5s 纯开环 MAE:")
    for fam, s in sealed["by_family"].items():
        print(f"    · {fam:32s}: {s['mean']:.3f}±{s['std']:.3f} °C")
    print("  逐轨迹 FSM 终态:")
    for r in sealed["records"]:
        print(f"    · {r['trace_id']:20s} ({r['family']:28s}): {r['fsm_state']:14s} "
              f"5sMAE={r['mae_5s']:.3f} | 拒答帧={r['abstain_frames']}")

    demo = run_cem_mpc_demo(law, f)
    print(f"\n  [CEM-MPC 安全占空比闭环仿真演示（{demo['steps']} 步 × 0.5s）]")
    print(f"    T_upper 峰值={demo['max_T_upper']:.2f}°C | 真实 T1 峰值={demo['max_T_true']:.2f}°C | "
          f"红线={66.0:.1f}°C | 平均占空比={demo['mean_duty']:.3f} | 平均裕量={demo['mean_margin']:.2f}°C")
    print(f"    T_upper 越界={demo['n_upper_violations']} 次 | 真温越红线={demo['n_true_redline_violations']} 次 | "
          f"FSM={demo['fsm_state']} | {demo['note']}")
    print(f"  TB1 用时 {time.time()-t0:.1f}s", flush=True)
    return {"law": law, "meta": meta, "sealed": sealed, "demo": demo}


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
    law = calibrate_nominal_gpu_law(calib_rows)
    dev_rows, test_specs, manifest = load_r2_traces_zero_label()
    meta = fit_meta_zero_label(dev_rows, law)

    print_manifest()
    print_constants_table(law, meta, rtp_ctx)
    print_boundary()
    run_tb1(calib_rows, law, meta, dev_rows, test_specs, manifest)
    run_tb2(rtp_ctx)
    _line()
    print("  AxiomShift 统一双台架运行完成（TB1 探索性修补 + TB2 预注册封存验收，零基线）")
    _line()


if __name__ == "__main__":
    main()
