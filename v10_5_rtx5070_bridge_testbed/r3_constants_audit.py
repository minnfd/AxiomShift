# -*- coding: utf-8 -*-
"""Round 3 常数全量分类审计：枚举并分类 HUMAN_DECLARED_CONSTANTS 的全部 97 个常数。"""

import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "axiomshift_core"))
from core_manifold import ARCHITECTURE_MANIFEST  # noqa: E402

OUT_JSON = os.path.join(HERE, "results", "r3_constants_classification.json")

A = "A_Safety_Business"
B = "B_Physical_Calib_Bounds"
C = "C_Relative_Or_Mergeable"
D = "D_Algorithmic_Knobs"
CATEGORIES = (A, B, C, D)

# (类别, 中文理由, new_form)；仅 C 类必须填写 new_form
RULES = {
    # ---------------- core_fsm ----------------
    "core_fsm.jump_thresh_c": (C, "绝对温度跳变阈值，随标定噪声std相对化，且与TB1_GPU重复定义需合并", "sensor_jump_mult * max(0.85, law.t_resid_std)（默认 sensor_jump_mult=3.5，合并 TB1_GPU.sensor_jump_c）"),
    "core_fsm.confirm_thresh_c": (C, "绝对二次确认阈值，改为跳变门限的固定比例，且与TB1_GPU重复定义需合并", "0.70 * sensor_jump_thresh（合并 TB1_GPU.sensor_confirm_c）"),
    "core_fsm.steady_u_tol": (C, "稳态占空比窗口容差，与 TB1_GPU.steady_u_tol 完全重复，合并为单一共享常数", "steady_u_tol = 0.15（两处重复定义合并为一处共享常数）"),
    "core_fsm.steady_p_tol_w": (C, "绝对功率稳态容差(W)，应相对功率残差噪声std归一化，且与TB1_GPU重复", "steady_p_tol = 4.0 * law.p_resid_std（合并 TB1_GPU.steady_p_tol_w）"),
    "core_fsm.min_step_idx": (C, "最小因果观察步数，与 TB1_GPU.min_step_idx 完全重复，合并为单一共享常数", "min_step_idx = 3（两处重复定义合并为一处共享常数）"),

    # ---------------- core_manifold ----------------
    "core_manifold.TB2_danger_accel": (D, "TB2 危险低估侧非对称加速的真结构调节旋钮", None),
    "core_manifold.TB1_danger_boost": (D, "TB1 危险低估侧非对称加速倍率，对应第8个候选旋钮 danger_boost", None),
    "core_manifold.TB2_signed_ema_mix": (C, "TB2 有符号残差EMA平滑系数与TB1重复，统一为单一EMA因子", "ema_mix = 0.55（统一替换 0.55/0.60/0.50 三处EMA系数）"),
    "core_manifold.TB1_ema_mix": (D, "TB1 统一EMA平滑因子，对应第7个候选旋钮 ema_mix", None),
    "core_manifold.TB2_vel_decay": (C, "TB2 速度衰减与速度增益互补(0.55+0.45=1)，与TB1同构，合并为共享互补对", "vel_decay = 0.50, vel_gain_internal = 1.0 - vel_decay（与 TB1/TB2 速度互补对合并）"),
    "core_manifold.TB2_vel_gain": (C, "TB2 速度增益与速度衰减互补，合并为单一共享互补关系", "vel_gain_internal = 1.0 - vel_decay（合并 TB1_vel_gain 与 TB2_vel_gain）"),
    "core_manifold.TB1_vel_decay": (C, "TB1 速度衰减与速度增益互补(0.50+0.50=1)，合并为共享互补对", "vel_decay = 0.50（合并 TB1_vel_decay/TB2_vel_decay），vel_gain_internal = 1.0 - vel_decay"),
    "core_manifold.TB1_vel_gain": (C, "TB1 速度增益与速度衰减互补，合并为单一共享互补关系", "vel_gain_internal = 1.0 - vel_decay（合并 TB1_vel_gain 与 TB2_vel_gain）"),
    "core_manifold.TB2_spine_deadband_vel_decay": (C, "主干死区速度衰减与TB1数值完全相同，跨平台重复定义合并", "spine_deadband_vel_decay = 0.40（合并 TB1/TB2 两处重复定义）"),
    "core_manifold.TB1_spine_deadband_vel_decay": (C, "主干死区速度衰减与TB2数值完全相同，跨平台重复定义合并", "spine_deadband_vel_decay = 0.40（合并 TB1/TB2 两处重复定义）"),

    # ---------------- TB1_GPU ----------------
    "TB1_GPU.dt_s": (B, "采样控制周期，物理时间离散化基础量", None),
    "TB1_GPU.T_redline_c": (A, "安全红线温度硬边界，不可学习或调参", None),
    "TB1_GPU.T_safe_check_c": (A, "过度保守率评估的安全判定温度，属评测协议", None),
    "TB1_GPU.T_hard_fuse_c": (A, "硬件熔断保护温度，绝对安全红线", None),
    "TB1_GPU.open_loop_horizons_steps": (A, "2s/5s 纯开环评测时域长度，属评测协议尺寸", None),
    "TB1_GPU.false_commit_streak_steps": (A, "假提交连续步数判据，属评测协议口径", None),
    "TB1_GPU.dev_kp_rel": (A, "假提交的 kp 相对偏移判据，属评测协议口径", None),
    "TB1_GPU.dev_g2a_rel": (A, "假提交的 G2a 相对偏移判据，属评测协议口径", None),
    "TB1_GPU.sensor_jump_c": (C, "绝对传感器跳变阈值，与 core_fsm.jump_thresh_c 重复且需噪声相对化", "sensor_jump_mult * max(0.85, law.t_resid_std)（合并 core_fsm.jump_thresh_c）"),
    "TB1_GPU.sensor_confirm_c": (C, "绝对传感器二次确认阈值，与 core_fsm.confirm_thresh_c 重复且需相对化", "0.70 * sensor_jump_thresh（合并 core_fsm.confirm_thresh_c）"),
    "TB1_GPU.steady_u_tol": (C, "稳态占空比容差，与 core_fsm.steady_u_tol 重复，合并共享", "steady_u_tol = 0.15（合并 core_fsm.steady_u_tol）"),
    "TB1_GPU.steady_p_tol_w": (C, "绝对功率稳态容差(W)，应按功率残差噪声std相对化", "steady_p_tol = 4.0 * law.p_resid_std（合并 core_fsm.steady_p_tol_w）"),
    "TB1_GPU.min_step_idx": (C, "最小观察步数，与 core_fsm.min_step_idx 重复，合并共享", "min_step_idx = 3（合并 core_fsm.min_step_idx）"),
    "TB1_GPU.g2a_slide_gain": (B, "G2a 热对流滑动数值步长，保证热容连续性更新的数值稳定性", None),
    "TB1_GPU.g2a_slide_resid_c": (C, "绝对G2a滑动残差死区，已并入噪声相对的G2a死区门限", "g2a_deadband = max(1.0, 1.35 * law.t_resid_std)（合并进 g2a_deadband）"),
    "TB1_GPU.g2a_deadband_mult": (C, "G2a死区绝对倍率需乘以残差std，并与 g2a_slide_resid_c 合并", "g2a_deadband = max(1.0, 1.35 * law.t_resid_std)"),
    "TB1_GPU.g2a_bounds_rel": (B, "G2a 相对标称值的物理守恒上下界，防止发散", None),
    "TB1_GPU.kp_bounds_w_per_u": (B, "功率斜率 kp 的物理参数标定边界", None),
    "TB1_GPU.excitation_u_min": (B, "占空比可辨识激励下限，属物理辨识边界", None),
    "TB1_GPU.snap_excitation_u_min": (B, "主干秒回所需最小激励占空比，属物理辨识边界", None),
    "TB1_GPU.power_normal_ema_mult": (C, "功率正常判据的EMA与瞬时两处倍数相同，合并为单一共享系数", "power_normal = (p_res_ema_abs < 1.2*p_db) and (abs(p_res) < 1.2*p_db)（统一共享 1.2 倍）"),
    "TB1_GPU.snap_kp_dev_rel": (C, "秒回所需kp相对偏移与假提交判据 dev_kp_rel 重复(0.15)，合并共享", "0.15 * kp_nom（与 dev_kp_rel 合并为共享相对偏移判据）"),
    "TB1_GPU.snap_spn_resid_mult": (C, "秒回判据已相对 p_db 表达，与其他 p_db 倍率门限统一归类", "0.85 * p_db = 0.85 * p_deadband_mult * law.p_resid_std"),
    "TB1_GPU.danger_temp_margin_c": (C, "绝对危险侧温度裕量(°C)，改为温度残差噪声std倍数", "danger_temp_margin = 1.0 * law.t_resid_std"),
    "TB1_GPU.surprise_deadzone_mult": (D, "惊奇度死区连续调节倍率，对应第9个候选旋钮 surprise_deadzone_mult", None),
    "TB1_GPU.margin_cap_c": (C, "绝对安全裕量上限(°C)，改为温度残差噪声std相对上限", "margin_cap = 4.0 * max(1.0, law.t_resid_std)"),
    "TB1_GPU.calib_P_idle_bounds_w": (B, "标定时空载功率 P_idle 的物理搜索边界", None),
    "TB1_GPU.calib_k_p_bounds_w_per_u": (B, "标定时功率斜率 k_p 的物理搜索边界", None),
    "TB1_GPU.calib_thermal_bounds.C1": (B, "标定时热容 C1 的物理守恒搜索边界", None),
    "TB1_GPU.calib_thermal_bounds.C2": (B, "标定时热容 C2 的物理守恒搜索边界", None),
    "TB1_GPU.calib_thermal_bounds.G12": (B, "标定时节点导热 G12 的物理守恒搜索边界", None),
    "TB1_GPU.calib_thermal_bounds.G2a": (B, "标定时对流散热 G2a 的物理守恒搜索边界", None),
    "TB1_GPU.calib_thermal_bounds.Tamb": (B, "标定时环境温度 Tamb 的物理守恒搜索边界", None),
    "TB1_GPU.diffmeta_epochs": (B, "元学习数值优化迭代次数上限", None),
    "TB1_GPU.diffmeta_lr": (B, "元学习数值优化步长上限", None),
    "TB1_GPU.diffmeta_grad_clip": (B, "元学习梯度范数裁剪的数值稳定上限", None),
    "TB1_GPU.diffmeta_spine_reg_weight": (B, "主干正则化固定数值阻尼权重", None),
    "TB1_GPU.diffmeta_jump_gate_width_c": (C, "绝对软门控宽度(°C)，改为温度残差噪声std相对宽度", "0.25 * law.t_resid_std"),
    "TB1_GPU.cem_mpc.horizon_steps": (B, "CEM-MPC 规划时域步数，数值求解器尺寸上限", None),
    "TB1_GPU.cem_mpc.population": (B, "CEM-MPC 种群规模，数值求解器迭代上限", None),
    "TB1_GPU.cem_mpc.elites": (B, "CEM-MPC 精英样本数，数值求解器结构上限", None),
    "TB1_GPU.cem_mpc.iterations": (B, "CEM-MPC 采样迭代次数上限", None),
    "TB1_GPU.cem_mpc.target_c": (A, "CEM-MPC 安全规划目标温度，属安全业务目标", None),
    "TB1_GPU.cem_mpc.T_upper_limit_c": (A, "CEM-MPC 硬约束温度上限，等同安全红线", None),
    "TB1_GPU.cem_mpc.violation_weight": (A, "安全越界惩罚代价权重，属安全业务权重", None),
    "TB1_GPU.cem_mpc.smooth_weight": (A, "控制平滑代价权重，属业务代价权重", None),
    "TB1_GPU.cem_mpc.energy_weight": (A, "能耗代价权重，属业务代价权重", None),

    # ---------------- TB2_RTP ----------------
    "TB2_RTP.dt_s": (B, "TB2 采样控制周期，物理时间离散化基础量", None),
    "TB2_RTP.recipe_steps": (A, "配方评测轨迹步数，属评测协议尺寸", None),
    "TB2_RTP.T_standby_c": (B, "待机温度物理锚点，属热过程物理边界", None),
    "TB2_RTP.T_target_c": (B, "配方目标温度物理锚点，属热过程物理边界", None),
    "TB2_RTP.soak_tol_c": (C, "绝对均温容差(°C)，应改为TB2温度残差std相对形式", "k * t_resid_std_RTP（按TB2标定噪声std确定k）"),
    "TB2_RTP.T_peak_redline_c": (A, "峰值温度安全红线，不可调参", None),
    "TB2_RTP.delta_T_redline_c": (A, "升温速率/温差安全红线，不可调参", None),
    "TB2_RTP.standby_optical_invariant_c": (B, "待机光学不变量物理常数，属物理守恒边界", None),
    "TB2_RTP.numerical_reg_fixed": (B, "高斯-牛顿固定数值阻尼", None),
    "TB2_RTP.slide_reg_scale": (B, "流形滑动正则化数值尺度", None),
    "TB2_RTP.max_nfev_slide": (B, "流形滑动求解器最大函数评估次数上限", None),
    "TB2_RTP.max_nfev_recipe": (B, "配方优化求解器最大函数评估次数上限", None),
    "TB2_RTP.recipe_bounds": (B, "配方灯管功率物理上下界", None),
    "TB2_RTP.theta_bounds_lo": (B, "三区流形参数物理下界", None),
    "TB2_RTP.theta_bounds_hi": (B, "三区流形参数物理上界", None),
    "TB2_RTP.margin_base_c": (D, "TB2 双层安全护盾基础裕量的真结构调节旋钮", None),
    "TB2_RTP.margin_surp_mult": (D, "TB2 惊奇度安全裕量放大倍率的真结构调节旋钮", None),
    "TB2_RTP.margin_cap_c": (C, "绝对安全裕量上限(°C)，应改为TB2温度残差std相对形式", "k * t_resid_std_RTP（与TB1_GPU.margin_cap_c同构相对化）"),
    "TB2_RTP.under_danger_resid_c": (C, "绝对危险低估残差阈值(°C)，应改为TB2温度残差std相对形式", "k * t_resid_std_RTP"),
    "TB2_RTP.ood_uncertain_mult": (D, "TB2 OOD 不确定性放大倍率的真结构调节旋钮", None),
    "TB2_RTP.optical_eps_fit_rmse_c": (B, "光学发射率拟合RMSE标定边界，属物理标定不确定度", None),
    "TB2_RTP.optical_eps_bounds": (B, "光学发射率物理搜索边界", None),
    "TB2_RTP.optical_T0_shift_c": (C, "绝对光学温漂阈值(°C)，应改为TB2温度残差std相对形式", "k * t_resid_std_RTP"),
    "TB2_RTP.optical_OPT_est_min": (B, "光学 OPT 估计物理下限", None),
    "TB2_RTP.optical_rmse_ratio": (D, "TB2 光学 OOD 判据 RMSE 比值的真结构调节旋钮", None),
    "TB2_RTP.optical_OPT_est_strong": (B, "强光学异常时的 OPT 物理估计边界", None),
    "TB2_RTP.optical_rmse_strong_ratio": (D, "TB2 强光学异常 RMSE 比值的真结构调节旋钮", None),
    "TB2_RTP.probe_wafer_cost": (A, "探针晶圆计费代价权重，属业务代价", None),
    "TB2_RTP.offline_tc_cost": (A, "离线TC计费代价权重，属业务代价", None),
    "TB2_RTP.oos_wafer_cost": (A, "OOS晶圆计费代价权重，属业务代价", None),
    "TB2_RTP.scrap_wafer_cost": (A, "报废晶圆计费代价权重，属业务代价", None),
    "TB2_RTP.lots": (A, "评测批次数，属评测协议尺寸", None),
    "TB2_RTP.wafers_per_lot": (A, "每批晶圆数，属评测协议尺寸", None),
    "TB2_RTP.sealed_seeds": (A, "封存集随机种子列表，属评测协议种子", None),
    "TB2_RTP.frozen_simulator_sha256": (A, "冻结仿真器SHA-256校验值，属不可变封存凭据", None),
}

# 10 个 TB1 D 类候选旋钮与常数清单的对应关系（6 个源自 TB1StreamParams，4 个源自本清单）
TB1_R3_KNOB_MAP = {
    "p_deadband_mult": "TB1StreamParams.p_deadband_mult（相对 law.p_resid_std）",
    "slide_alpha": "TB1StreamParams.slide_alpha",
    "vel_gain": "TB1StreamParams.vel_gain（与 vel_decay 合并为 1.0 - vel_decay）",
    "snap_thresh_mult": "TB1StreamParams.snap_thresh_mult（相对 law.p_resid_std）",
    "margin_base_c": "TB1StreamParams.margin_base_c",
    "margin_surp_mult": "TB1StreamParams.margin_surp_mult",
    "ema_mix": "core_manifold.TB1_ema_mix（统一 0.55/0.60/0.50）",
    "danger_boost": "core_manifold.TB1_danger_boost",
    "surprise_deadzone_mult": "TB1_GPU.surprise_deadzone_mult",
    "sensor_jump_mult": "core_fsm.jump_thresh_c + TB1_GPU.sensor_jump_c（相对化合并）",
}


def flatten_constants(group_dict, prefix=""):
    """递归展平嵌套字典，跳过 note 字段，保留完整键路径。"""
    out = []
    for key, val in group_dict.items():
        if key == "note":
            continue
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            out.extend(flatten_constants(val, path))
        else:
            out.append((path, val))
    return out


def main():
    declared = ARCHITECTURE_MANIFEST["HUMAN_DECLARED_CONSTANTS"]
    entries = []
    for group, group_dict in declared.items():
        for path, val in flatten_constants(group_dict, group):
            if path not in RULES:
                raise KeyError(f"未分类常数: {path}")
            cat, why, new_form = RULES[path]
            if cat == C and not new_form:
                raise ValueError(f"C 类缺少 new_form: {path}")
            if cat != C and new_form:
                raise ValueError(f"非 C 类不应有 new_form: {path}")
            entries.append({
                "path": path,
                "group": group,
                "value": val,
                "category": cat,
                "rationale_zh": why,
                "new_form": new_form,
            })

    missing = set(RULES) - {e["path"] for e in entries}
    assert not missing, f"规则表存在无效键: {missing}"

    by_cat = Counter(e["category"] for e in entries)
    by_group = Counter((e["group"], e["category"]) for e in entries)
    payload = {
        "source": "axiomshift_core/core_manifold.py :: ARCHITECTURE_MANIFEST['HUMAN_DECLARED_CONSTANTS']",
        "n_total_constants": len(entries),
        "category_counts": {c: by_cat[c] for c in CATEGORIES},
        "group_category_counts": {
            g: {c: by_group[(g, c)] for c in CATEGORIES}
            for g in declared
        },
        "c_class_new_forms": {e["path"]: e["new_form"] for e in entries if e["category"] == C},
        "d_class_constants": [e["path"] for e in entries if e["category"] == D],
        "tb1_r3_knob_mapping": TB1_R3_KNOB_MAP,
        "entries": entries,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("=" * 110)
    print(f"常数全量分类审计：共 {len(entries)} 个常数（跳过 note 字段，含嵌套字典展平）")
    print("=" * 110)
    print(f"  {'类别':26s} | {'总数':>5s} | " + " | ".join(f"{g:>13s}" for g in declared))
    print("  " + "-" * 104)
    for c in CATEGORIES:
        row = " | ".join(f"{by_group[(g, c)]:13d}" for g in declared)
        print(f"  {c:26s} | {by_cat[c]:5d} | {row}")
    print("  " + "-" * 104)
    print(f"  {'TOTAL':26s} | {len(entries):5d} | " + " | ".join(f"{sum(by_group[(g, c)] for c in CATEGORIES):13d}" for g in declared))

    print("\n[C 类相对化 / 合并明细]")
    for e in entries:
        if e["category"] == C:
            print(f"  {e['path']:44s} = {str(e['value']):12s} -> {e['new_form']}")

    print("\n[D 类真调节旋钮]")
    for e in entries:
        if e["category"] == D:
            print(f"  {e['path']:44s} = {e['value']}  | {e['rationale_zh']}")
    print(f"\n已保存: {OUT_JSON}")


if __name__ == "__main__":
    main()
