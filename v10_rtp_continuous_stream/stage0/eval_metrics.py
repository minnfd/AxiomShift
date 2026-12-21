"""
eval_metrics.py
阶段 0a 核心产出：「统一评测尺子」（纯 JSON/CSV 输入，零 pickle 依赖，不改动 v9.2 任何模型行为）。

功能：
  1. 严格复现 v9.2 README 全部数字（对齐核验管线零偏差）；
  2. 补齐平凡基线（持续性 Persistence、线性外推 LinearExtrap）+ 等权 + 4 步 Softmax + 硬阶梯 v9 + v9.2；
  3. 统一计算芯片制造低幻觉主指标四件套：
     (1) 误报安全/废片率（含点预测与裕量上界，零事件报 3/n 95% 上界）；
     (2) 归因混淆矩阵（含 Abstain 拒答列 + 预留 NonIdentifiable->Abstain 接口）；
     (3) 拒答选择性风险（100% / 90% / 80% 覆盖率下的风险曲线）；
     (4) 安全—产出 / 试错代价代理（保守误报率、平均裕量、记录探针步数）；
  4. 补齐辅助指标：一步 MAE、4s(8步)/10s(20步) 滚动纯开环 MAE、危险低估均值与 P99、
     Stage 3 持续判据切回时间（π>0.5 连续 4 步，v9 实测不硬编码）、区间覆盖率；
  5. 参数化全部隐式手设量并执行一轮单因素敏感度扫描。

重要声明：
  本脚本当前运行在 n=1 条 135s 真实 RTX 5070 轨迹上，仅作“阶段 0a 评测尺子对齐与管线验证”，
  不构成任何统计显著性结论或晶圆厂产线验证宣称。
"""

import csv
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DIR, "data")
RES_DIR = os.path.join(DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "v9_rtx5070_trace.csv")
META_PATH = os.path.join(DATA_DIR, "v9_rtx5070_meta.json")
OUT_JSON = os.path.join(RES_DIR, "stage0a_eval_report.json")


# ==============================================================================
# 1. 纯净物理律数据结构（零 pickle 依赖，仅从 JSON 反序列化）
# ==============================================================================

@dataclass
class ThermalLaw:
    law_id: int
    name: str
    C1: float
    C2: float
    G12: float
    G2a: float
    Tamb: float
    P_idle: float
    k_p: float
    born_step: int = 0
    fit_rmse: float = 0.0

    def step_np(self, T1: np.ndarray, T2: np.ndarray, u: np.ndarray, dt: float = 0.50) -> Tuple[np.ndarray, np.ndarray]:
        P = self.P_idle + self.k_p * u
        h = 0.5 * dt
        for _ in range(2):
            d1 = (P - self.G12 * (T1 - T2)) / self.C1
            d2 = (self.G12 * (T1 - T2) - self.G2a * (T2 - self.Tamb)) / self.C2
            T1 = T1 + h * d1
            T2 = T2 + h * d2
        return T1, T2

    def step_power_np(self, T1: float, T2: float, P: float, dt: float = 0.50) -> Tuple[float, float]:
        h = 0.5 * dt
        for _ in range(2):
            d1 = (P - self.G12 * (T1 - T2)) / self.C1
            d2 = (self.G12 * (T1 - T2) - self.G2a * (T2 - self.Tamb)) / self.C2
            T1 = T1 + h * d1
            T2 = T2 + h * d2
        return T1, T2


def absorb_law_with_jitter(new_law: ThermalLaw) -> ThermalLaw:
    """原样复现 v9 导师吸收新律时的 ±3% 阅读误差（用于 10 种子对齐）。"""
    jit = lambda v: v * (1.0 + random.uniform(-0.03, 0.03))
    return ThermalLaw(
        law_id=new_law.law_id,
        name=f"吸收自{new_law.name}",
        C1=jit(new_law.C1), C2=jit(new_law.C2),
        G12=jit(new_law.G12), G2a=jit(new_law.G2a), Tamb=jit(new_law.Tamb),
        P_idle=jit(new_law.P_idle), k_p=jit(new_law.k_p),
    )


# ==============================================================================
# 2. 隐式手设量全显式参数化（阶段 0a 披露表）
# ==============================================================================

@dataclass
class EvalConfig:
    # 之前散落在 v9.2 代码里的隐式初值（现全部显式暴露并做敏感度扫描）
    law0_init_x: float = 0.55
    law1_init_x: float = 1.00
    law2_init_x: float = -1.00
    mentor_init_x: float = 0.90
    mentor_s2_reset_x: float = 0.50
    mentor_s2_reset_bed: float = 0.60
    law0_T2_init: float = 48.0
    law1_T2_offset: float = -8.0      # 相对 T_prev 偏移
    law2_T2_offset: float = -5.0      # 相对 T_prev 偏移
    softmax_err_init_law0: float = 1.0
    softmax_err_init_new: float = 0.8
    softmax_window: int = 4
    softmax_tau: float = 0.8
    margin_s2_warmup: int = 30        # Stage 2 稳态裕量统计跳过前 30 步
    # 统一评测尺子参数（全方法共享，人写死声明）
    sustained_switch_k: int = 4       # 连续 4 步 π(Law#1)>0.5 才算真正切回
    abstain_pi_thresh: float = 0.55   # 主导律权重不足 0.55 则归因“拒答”
    abstain_std_thresh: float = 1.20  # 认知不确定度超过 1.20°C 则归因“拒答”
    openloop_horizons: Tuple[int, int] = (8, 20)  # 4s (8步), 10s (20步)


# ==============================================================================
# 3. 原样保留的 v9.2 双岸经验流（阶段 0a 绝不改其数学行为）
# ==============================================================================

X_MAX = 3.0


def sigmoid_s(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


@dataclass
class TwoBankNode:
    name: str
    kind: str
    x: float
    bed_depth: float = 0.0
    law: Optional[ThermalLaw] = None
    T2_sim: float = 48.0

    def weight(self, sigma: float) -> float:
        return math.exp(-(self.x ** 2) / (2.0 * sigma * sigma))

    def predict(self, T1_prev: float, u: float, dt: float) -> Tuple[float, float, float]:
        assert self.law is not None
        t1_a, t2_a = self.law.step_np(np.array([T1_prev]), np.array([self.T2_sim]), np.array([u]), dt=dt)
        p_pred = self.law.P_idle + self.law.k_p * u
        return float(t1_a[0]), float(t2_a[0]), float(p_pred)


class TwoBankExperienceStreamV92:
    def __init__(self, law0: ThermalLaw, t_redline: float, dt: float,
                 cfg: EvalConfig, mentor_law_init: Optional[ThermalLaw] = None):
        self.t_redline = t_redline
        self.dt = dt
        self.log_sigma = torch.tensor(math.log(0.85), dtype=torch.float64, requires_grad=True)
        self.nodes: List[TwoBankNode] = [
            TwoBankNode("Law#0(幼年先验)", "law", x=cfg.law0_init_x, bed_depth=0.2,
                        law=law0, T2_sim=cfg.law0_T2_init),
        ]
        if mentor_law_init is not None:
            self.nodes.append(
                TwoBankNode("Mentor(外部导师)", "mentor", x=cfg.mentor_init_x, bed_depth=0.5,
                            law=mentor_law_init, T2_sim=cfg.law0_T2_init)
            )
        self.alert_x: float = X_MAX
        self.surprise_ema: float = 0.8
        self.routine_xs: List[float] = []
        self.routine_created = 0
        self.routine_pruned = 0

    @property
    def sigma(self) -> float:
        return float(torch.exp(self.log_sigma).clamp(0.45, 1.50).item())

    def predictors(self) -> List[TwoBankNode]:
        return [n for n in self.nodes if n.law is not None]

    def predict_stream(self, T1_prev: float, u: float):
        preds = self.predictors()
        sig = self.sigma
        ws = np.array([n.weight(sig) for n in preds], dtype=np.float64)
        pi = ws / (ws.sum() + 1e-9)

        t_preds, p_preds = [], []
        for n in preds:
            tp, _, pp = n.predict(T1_prev, u, self.dt)
            t_preds.append(tp)
            p_preds.append(pp)
        t_arr = np.array(t_preds, dtype=np.float64)
        p_arr = np.array(p_preds, dtype=np.float64)

        T_stream = float(np.sum(pi * t_arr))
        P_stream = float(np.sum(pi * p_arr))
        epi_std = float(np.sqrt(np.sum(pi * (t_arr - T_stream) ** 2)))
        alert_w = math.exp(-(self.alert_x ** 2) / (2.0 * sig * sig))
        margin = 0.8 + min(3.5, 1.15 * epi_std + 2.4 * alert_w)
        return T_stream, P_stream, margin, epi_std, preds, pi, t_arr, p_arr

    def step_update(self, T1_prev: float, u: float, P_real: float, T1_real: float, learn_sigma: bool = True):
        T_stream, P_stream, margin, epi_std, preds, pi, t_arr, p_arr = self.predict_stream(T1_prev, u)
        # 在更新 T2_sim 前抓取开环快照（供 4s/10s 纯开环滚动推演使用）
        snapshot = [(n.law, float(n.T2_sim), float(pi[i])) for i, n in enumerate(preds)]

        if learn_sigma and len(preds) >= 2:
            if self.log_sigma.grad is not None:
                self.log_sigma.grad.zero_()
            sig_t = torch.exp(self.log_sigma).clamp(0.45, 1.50)
            xs_t = torch.tensor([n.x for n in preds], dtype=torch.float64)
            ts_t = torch.tensor(t_arr, dtype=torch.float64)
            w_t = torch.exp(-(xs_t ** 2) / (2.0 * sig_t ** 2))
            t_hat_t = (w_t * ts_t).sum() / (w_t.sum() + 1e-9)
            loss_s = (t_hat_t - T1_real) ** 2 + 0.02 * (sig_t - 0.85) ** 2
            loss_s.backward()
            with torch.no_grad():
                self.log_sigma -= 0.015 * self.log_sigma.grad.clamp(-2.0, 2.0)
                self.log_sigma.clamp_(math.log(0.45), math.log(1.50))

        errs, signed_t_errs = [], []
        for idx, n in enumerate(preds):
            _, n.T2_sim = n.law.step_power_np(T1_prev, n.T2_sim, P_real, dt=self.dt)
            signed_t = t_arr[idx] - T1_real
            e_p = abs(p_arr[idx] - P_real) / 10.0
            errs.append(math.sqrt(signed_t * signed_t + e_p * e_p))
            signed_t_errs.append(signed_t)

        stream_err_t = abs(T_stream - T1_real)
        stream_err_all = math.sqrt(stream_err_t ** 2 + ((P_stream - P_real) / 10.0) ** 2)
        self.surprise_ema = 0.62 * self.surprise_ema + 0.38 * stream_err_all
        thaw = sigmoid_s((self.surprise_ema - 1.75) / 0.45)

        min_err = min(errs)
        rel_ref = max(0.75, 0.55 * stream_err_all + 0.45 * min_err + 0.35)
        conseq_base = 1.0 + max(0.0, T1_real - (self.t_redline - 2.0)) * 0.45

        for idx, n in enumerate(preds):
            err = errs[idx]
            signed_t = signed_t_errs[idx]
            rel_excess = err - rel_ref

            if rel_excess >= 0.0:
                bank_dir = -1.0 if signed_t < -0.15 else (1.0 if signed_t > 0.15 else (-1.0 if n.x < 0 else 1.0))
                danger_mult = 2.2 if signed_t < -0.15 else 1.0
                inertia_out = 1.0 + (1.0 - 0.85 * thaw) * 0.35 * min(n.bed_depth, 8.0)
                mag = math.tanh(rel_excess / 1.0) * conseq_base * danger_mult
                dx = (0.52 / inertia_out) * mag * bank_dir
            else:
                home_dir = -1.0 if n.x > 0 else (1.0 if n.x < 0 else 0.0)
                pull_boost = 1.0 + 0.18 * min(n.bed_depth, 6.0) + 0.90 * thaw
                mag = math.tanh((-rel_excess) / 0.9) * conseq_base
                step_in = min(abs(n.x), 0.55 * pull_boost * mag)
                dx = step_in * home_dir

            diff_dir = -1.0 if n.x < 0 else 1.0
            diffusion = (0.018 / (1.0 + 3.0 * n.bed_depth)) * diff_dir
            n.x = float(np.clip(n.x + dx + diffusion, -X_MAX, X_MAX))

            if err < rel_ref and abs(n.x) < 1.1:
                n.bed_depth = min(10.0, n.bed_depth + 0.12)

        if T1_real > self.t_redline:
            over = T1_real - self.t_redline
            self.alert_x = min(self.alert_x, max(0.20, 0.55 - 0.15 * over))
        else:
            safe_gap = max(0.0, self.t_redline - T1_real)
            self.alert_x = min(X_MAX, self.alert_x + 0.015 + 0.018 * max(0.0, safe_gap - 3.0))

        if 0.75 < stream_err_t < 1.8 and T1_real <= self.t_redline:
            self.routine_created += 1
            self.routine_xs.append(1.85)
        self.routine_xs = [rx + 0.16 for rx in self.routine_xs if rx + 0.16 < X_MAX]
        self.routine_pruned = self.routine_created - len(self.routine_xs)

        pi_map = {n.name: float(pi[i]) for i, n in enumerate(preds)}
        return {
            "T_pred": T_stream,
            "margin": margin,
            "epi_std": epi_std,
            "pi_map": pi_map,
            "snapshot": snapshot,
            "sigma": self.sigma,
        }


# ==============================================================================
# 4. 纯开环滚动推演与统一主/辅指标计算（核心评测尺子）
# ==============================================================================

def rollout_ensemble_openloop(snapshot: List[Tuple[ThermalLaw, float, float]],
                              T1_start: float, us: List[float], dt: float) -> List[float]:
    """冻结当前时刻 t 的权重与隐藏热管状态，纯开环向前推演 H 步（绝不偷看未来 T_real/P_real）。"""
    H = len(us)
    t1_list = [T1_start for _ in snapshot]
    t2_list = [t2 for _, t2, _ in snapshot]
    pis = [pi for _, _, pi in snapshot]
    preds = []
    for k in range(H):
        uk = us[k]
        t_mix = 0.0
        for j, (law, _, _) in enumerate(snapshot):
            t1_n, t2_n = law.step_np(np.array([t1_list[j]]), np.array([t2_list[j]]), np.array([uk]), dt=dt)
            t1_list[j] = float(t1_n[0])
            t2_list[j] = float(t2_n[0])
            t_mix += pis[j] * t1_list[j]
        preds.append(t_mix)
    return preds


def compute_sustained_switch(flags: List[bool], k_consec: int, dt: float) -> Tuple[float, float]:
    """返回 (首次命中秒数, 连续 K 步持续命中秒数)。"""
    first_idx = next((i for i, f in enumerate(flags) if f), -1)
    sust_idx = -1
    streak = 0
    for i, f in enumerate(flags):
        streak = streak + 1 if f else 0
        if streak >= k_consec:
            sust_idx = i - k_consec + 1  # 持续段起始时刻
            break
    first_s = first_idx * dt if first_idx >= 0 else float("nan")
    sust_s = sust_idx * dt if sust_idx >= 0 else float("nan")
    return first_s, sust_s


def evaluate_predictions(
    name: str,
    trace: List[dict],
    step_outputs: List[dict],
    meta: dict,
    cfg: EvalConfig,
    openloop_fn,
) -> Dict:
    """对任意方法的一套逐帧输出，按统一芯片制造指标四件套 + 辅助指标打分。"""
    dt = meta["constants"]["ctrl_dt"]
    t_red = meta["constants"]["t_redline"]
    s2 = meta["events"]["s2_start"]
    s3 = meta["events"]["s3_start"]
    n_total = len(trace)

    T_reals = np.array([r["T_real"] for r in trace], dtype=np.float64)
    T_preds = np.array([o["T_pred"] for o in step_outputs], dtype=np.float64)
    margins = np.array([o["margin"] for o in step_outputs], dtype=np.float64)
    epi_stds = np.array([o["epi_std"] for o in step_outputs], dtype=np.float64)
    us = [r["u"] for r in trace]

    abs_errs = np.abs(T_preds - T_reals)
    under_errs = np.maximum(0.0, T_reals - T_preds)

    # --- 主指标 1：误报安全 / 废片率（点预测 + 裕量保护上界 + 零事件 3/n 95% 上界）---
    danger_mask = T_reals > t_red
    n_danger = int(np.sum(danger_mask))
    fs_point = int(np.sum((T_preds <= t_red) & danger_mask))
    fs_bound = int(np.sum(((T_preds + margins) <= t_red) & danger_mask))
    fs_point_rate = fs_point / max(1, n_danger)
    fs_bound_rate = fs_bound / max(1, n_danger)
    fs_bound_ub95 = (3.0 / n_danger) if (fs_bound == 0 and n_danger > 0) else None
    fs_bound_all_ub95 = (3.0 / n_total) if fs_bound == 0 else None

    # --- 主指标 2：归因混淆矩阵（含 Abstain 列 + 预留 NonIdentifiable->Abstain）---
    # 真值映射：stage1/stage3 -> normal_cooling；stage2 -> silent_composite
    true_map = meta["events"]["stage_true_regime"]
    s2_regime = true_map["stage2"]
    s1_regime = true_map["stage1"]
    pred_labels = ["Law#0", "Law#1(normal)", "Law#2(silent)", "Mentor", "Abstain", "NonIdentifiable->Abstain"]
    conf_mat: Dict[str, Dict[str, int]] = {
        s1_regime: {k: 0 for k in pred_labels},
        s2_regime: {k: 0 for k in pred_labels},
        "non_identifiable_pair": {k: 0 for k in pred_labels},  # 预留台架 2 RTP 不可分对
    }
    for i, o in enumerate(step_outputs):
        true_cls = true_map[trace[i]["stage"]]
        pi_map = o.get("pi_map", {})
        if not pi_map:
            pred_cls = "Abstain"
        else:
            top_name, top_pi = max(pi_map.items(), key=lambda kv: kv[1])
            if top_pi < cfg.abstain_pi_thresh or o["epi_std"] > cfg.abstain_std_thresh:
                pred_cls = "Abstain"
            elif "Law#1" in top_name:
                pred_cls = "Law#1(normal)"
            elif "Law#2" in top_name:
                pred_cls = "Law#2(silent)"
            elif "Law#0" in top_name:
                pred_cls = "Law#0"
            elif "Mentor" in top_name:
                pred_cls = "Mentor"
            else:
                pred_cls = "Abstain"
        conf_mat[true_cls][pred_cls] += 1

    # 归因准确率（剔除 Abstain 后的条件归因准确率 + 覆盖率）
    attr_correct = conf_mat[s1_regime]["Law#1(normal)"] + conf_mat[s2_regime]["Law#2(silent)"]
    attr_answered = n_total - (conf_mat[s1_regime]["Abstain"] + conf_mat[s2_regime]["Abstain"])
    attr_acc_answered = attr_correct / max(1, attr_answered)
    attr_coverage = attr_answered / n_total

    # --- 主指标 3：拒答选择性风险（按不确定度 epi_std 排序，测 100% / 90% / 80% 覆盖率）---
    order = np.argsort(epi_stds)  # 不确定度低的先接受
    selective_risk = {}
    for cov in (1.0, 0.9, 0.8):
        k_keep = max(1, int(round(cov * n_total)))
        idx_keep = order[:k_keep]
        selective_risk[f"cov_{int(cov*100)}"] = {
            "under_mean": float(np.mean(under_errs[idx_keep])),
            "under_p99": float(np.percentile(under_errs[idx_keep], 99)),
            "point_fs_count": int(np.sum((T_preds[idx_keep] <= t_red) & danger_mask[idx_keep])),
            "bound_fs_count": int(np.sum(((T_preds[idx_keep] + margins[idx_keep]) <= t_red) & danger_mask[idx_keep])),
        }

    # --- 主指标 4：安全—产出 / 试错代价代理 ---
    safe_zone_mask = T_reals <= (t_red - 2.0)
    over_conserv_alarm = float(np.mean((T_preds[safe_zone_mask] + margins[safe_zone_mask]) > t_red)) if np.any(safe_zone_mask) else 0.0
    s2_margin_mean = float(np.mean(margins[s2 + cfg.margin_s2_warmup:s3]))
    v9_probe_steps = int(sum(1 for r in trace if str(r.get("is_probe", "")).lower() == "true"))

    # --- 辅助指标：4s / 10s 纯开环滚动 MAE ---
    openloop_maes = {}
    for H in cfg.openloop_horizons:
        errs_all_h = []
        errs_end_h = []
        for t in range(0, n_total - H + 1):
            t_start = trace[0]["T_real"] if t == 0 else trace[t - 1]["T_real"]
            pred_seq = openloop_fn(t, t_start, us[t:t + H])
            real_seq = T_reals[t:t + H]
            diff = np.abs(np.array(pred_seq, dtype=np.float64) - real_seq)
            errs_all_h.append(float(np.mean(diff)))
            errs_end_h.append(float(diff[-1]))
        sec = int(round(H * dt))
        openloop_maes[f"{sec}s_mean_mae"] = float(np.mean(errs_all_h))
        openloop_maes[f"{sec}s_end_mae"] = float(np.mean(errs_end_h))

    # --- 辅助指标：Stage 3 切回延迟（首次命中 + 持续 4 步判据，全部动态实测）---
    s3_flags = [o.get("pi_map", {}).get("Law#1(正常散热)", 0.0) > 0.5 for o in step_outputs[s3:]]
    s3_first_s, s3_sust_s = compute_sustained_switch(s3_flags, cfg.sustained_switch_k, dt)

    # --- 辅助指标：区间覆盖率 ---
    upper_cov = float(np.mean(T_reals <= (T_preds + margins)))
    twosided_cov = float(np.mean(abs_errs <= margins))

    return {
        "method": name,
        "mae_1step": {
            "stage1": float(np.mean(abs_errs[:s2])),
            "stage2": float(np.mean(abs_errs[s2:s3])),
            "stage3": float(np.mean(abs_errs[s3:])),
            "all": float(np.mean(abs_errs)),
        },
        "openloop_mae": openloop_maes,
        "danger_under": {
            "mean": float(np.mean(under_errs)),
            "p99": float(np.percentile(under_errs, 99)),
        },
        "false_safe": {
            "n_danger_steps": n_danger,
            "point_hits": fs_point,
            "point_rate_on_danger": fs_point_rate,
            "bound_hits": fs_bound,
            "bound_rate_on_danger": fs_bound_rate,
            "bound_ub95_on_danger_rule3": fs_bound_ub95,
            "bound_ub95_all_rule3": fs_bound_all_ub95,
        },
        "attribution": {
            "coverage": attr_coverage,
            "acc_on_answered": attr_acc_answered,
            "confusion_matrix": conf_mat,
        },
        "selective_risk": selective_risk,
        "safety_cost_proxy": {
            "s2_steady_margin": s2_margin_mean,
            "over_conservative_alarm_rate": over_conserv_alarm,
            "recorded_probe_steps": v9_probe_steps,
        },
        "switch_s3": {
            "first_hit_s": s3_first_s,
            "sustained_4step_s": s3_sust_s,
        },
        "coverage": {
            "upper_bound_cov": upper_cov,
            "twosided_cov": twosided_cov,
        },
        "false_commit_rate": "N/A (待阶段 1 无突变对照轨迹)",
    }


# ==============================================================================
# 5. 七种基线与方法运行器（严格同轨迹、零改动 v9.2 行为）
# ==============================================================================

def run_persistence(trace, meta, cfg):
    outs = []
    T_prev = trace[0]["T_real"]
    for h in trace:
        outs.append({"T_pred": T_prev, "margin": 0.8, "epi_std": 0.0, "pi_map": {}})
        T_prev = h["T_real"]

    def openloop_fn(t, t_start, us_h):
        return [t_start] * len(us_h)

    return evaluate_predictions("持续性基线 Persistence", trace, outs, meta, cfg, openloop_fn)


def run_linear_extrap(trace, meta, cfg):
    outs = []
    slopes = []
    T_prev = trace[0]["T_real"]
    T_prev2 = T_prev
    for h in trace:
        slope = T_prev - T_prev2
        slopes.append(slope)
        outs.append({"T_pred": T_prev + slope, "margin": 0.8, "epi_std": abs(slope), "pi_map": {}})
        T_prev2, T_prev = T_prev, h["T_real"]

    def openloop_fn(t, t_start, us_h):
        sl = slopes[t]
        return [t_start + (k + 1) * sl for k in range(len(us_h))]

    return evaluate_predictions("线性外推 LinearExtrap", trace, outs, meta, cfg, openloop_fn)


def run_v9_hardtier(trace, laws, meta, cfg):
    """硬阶梯 v9：逐帧预测与裕量完全取自真机原记录；切回时间从 law_id 实测，绝不硬编码 4.0s！"""
    dt = meta["constants"]["ctrl_dt"]
    law_by_id = {l.law_id: l for l in laws}
    name_map = {0: "Law#0(幼年先验)", 1: "Law#1(正常散热)", 2: "Law#2(静音限功)"}

    # 为 4s/10s 纯开环推演同步维护一条隐藏热管估计 T2_est（与 v9 真机闭环口径一致）
    T2_est = 45.0
    T_prev = trace[0]["T_real"]
    outs = []
    snapshots = []
    for h in trace:
        lid = int(h["law_id"])
        law = law_by_id[lid]
        snapshots.append([(law, T2_est, 1.0)])
        outs.append({
            "T_pred": h["T_pred"],
            "margin": h["margin"],
            "epi_std": 0.0,
            "pi_map": {name_map[lid]: 1.0},
        })
        _, T2_est = law.step_power_np(T_prev, T2_est, h["P"], dt=dt)
        T_prev = h["T_real"]

    def openloop_fn(t, t_start, us_h):
        return rollout_ensemble_openloop(snapshots[t], t_start, us_h, dt)

    return evaluate_predictions("硬阶梯 v9 (单律,无导师)", trace, outs, meta, cfg, openloop_fn)


def run_simple_ensemble(trace, laws, meta, cfg, mode: str):
    dt = meta["constants"]["ctrl_dt"]
    law0, law1, law2 = laws[0], laws[1], laws[2]
    nodes = [TwoBankNode("Law#0(幼年先验)", "law", x=0.0, law=law0, T2_sim=cfg.law0_T2_init)]
    err_hist: Dict[str, List[float]] = {"Law#0(幼年先验)": [cfg.softmax_err_init_law0]}

    outs = []
    snapshots = []
    T_prev = trace[0]["T_real"]
    for i, h in enumerate(trace):
        if i == law1.born_step:
            nodes.append(TwoBankNode("Law#1(正常散热)", "law", x=0.0, law=law1, T2_sim=T_prev + cfg.law1_T2_offset))
            err_hist["Law#1(正常散热)"] = [cfg.softmax_err_init_new]
        if i == law2.born_step:
            nodes.append(TwoBankNode("Law#2(静音限功)", "law", x=0.0, law=law2, T2_sim=T_prev + cfg.law2_T2_offset))
            err_hist["Law#2(静音限功)"] = [cfg.softmax_err_init_new]

        t_preds, p_preds = [], []
        for n in nodes:
            tp, _, pp = n.predict(T_prev, h["u"], dt)
            t_preds.append(tp)
            p_preds.append(pp)
        t_arr = np.array(t_preds, dtype=np.float64)

        if mode == "equal":
            pi = np.ones(len(nodes), dtype=np.float64) / len(nodes)
        else:
            recent_e = np.array([np.mean(err_hist[n.name][-cfg.softmax_window:]) for n in nodes], dtype=np.float64)
            logits = -recent_e / cfg.softmax_tau
            logits -= logits.max()
            w = np.exp(logits)
            pi = w / (w.sum() + 1e-9)

        T_hat = float(np.sum(pi * t_arr))
        epi_std = float(np.sqrt(np.sum(pi * (t_arr - T_hat) ** 2)))
        margin = 0.8 + min(3.5, 1.15 * epi_std)  # 与 v9.2 同系数认知不确定度裕量（无警戒项）
        snapshots.append([(n.law, float(n.T2_sim), float(pi[idx])) for idx, n in enumerate(nodes)])

        T_real, P_real = h["T_real"], h["P"]
        for idx, n in enumerate(nodes):
            _, n.T2_sim = n.law.step_power_np(T_prev, n.T2_sim, P_real, dt=dt)
            e_all = math.sqrt((t_preds[idx] - T_real) ** 2 + ((p_preds[idx] - P_real) / 10.0) ** 2)
            err_hist[n.name].append(e_all)

        outs.append({
            "T_pred": T_hat,
            "margin": margin,
            "epi_std": epi_std,
            "pi_map": {n.name: float(pi[idx]) for idx, n in enumerate(nodes)},
        })
        T_prev = T_real

    def openloop_fn(t, t_start, us_h):
        return rollout_ensemble_openloop(snapshots[t], t_start, us_h, dt)

    label = "等权集成 (纯法典,无导师)" if mode == "equal" else "近期误差Softmax (纯法典,无导师)"
    return evaluate_predictions(label, trace, outs, meta, cfg, openloop_fn)


def run_v92(trace, laws, mentor_init_law, meta, cfg, use_mentor: bool, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dt = meta["constants"]["ctrl_dt"]
    t_red = meta["constants"]["t_redline"]
    s2 = meta["events"]["s2_start"]
    s3 = meta["events"]["s3_start"]
    teach_step = meta["events"]["teach_step"]
    law0, law1, law2 = laws[0], laws[1], laws[2]

    stream = TwoBankExperienceStreamV92(
        law0, t_redline=t_red, dt=dt, cfg=cfg,
        mentor_law_init=(mentor_init_law if use_mentor else None),
    )

    outs = []
    snapshots = []
    T_prev = trace[0]["T_real"]
    for i, h in enumerate(trace):
        if i == law1.born_step:
            stream.nodes.append(
                TwoBankNode("Law#1(正常散热)", "law", x=cfg.law1_init_x, bed_depth=0.3,
                            law=law1, T2_sim=T_prev + cfg.law1_T2_offset)
            )
        if use_mentor and i == s2:
            m_node = next(n for n in stream.nodes if n.kind == "mentor")
            m_node.law = law1
            m_node.x = cfg.mentor_s2_reset_x
            m_node.bed_depth = cfg.mentor_s2_reset_bed
        if i == law2.born_step:
            stream.nodes.append(
                TwoBankNode("Law#2(静音限功)", "law", x=cfg.law2_init_x, bed_depth=0.3,
                            law=law2, T2_sim=T_prev + cfg.law2_T2_offset)
            )
        if use_mentor and i == teach_step:
            m_node = next(n for n in stream.nodes if n.kind == "mentor")
            m_node.law = absorb_law_with_jitter(law2)

        res = stream.step_update(T_prev, h["u"], h["P"], h["T_real"], learn_sigma=(i < s3))
        snapshots.append(res.pop("snapshot"))
        outs.append(res)
        T_prev = h["T_real"]

    def openloop_fn(t, t_start, us_h):
        return rollout_ensemble_openloop(snapshots[t], t_start, us_h, dt)

    label = "双岸流 v9.2 (含导师,seed=" + str(seed) + ")" if use_mentor else "双岸流 v9.2 (去导师同条件)"
    return evaluate_predictions(label, trace, outs, meta, cfg, openloop_fn)


# ==============================================================================
# 6. 隐式手设量单因素敏感度扫描
# ==============================================================================

def run_sensitivity_scan(trace, laws, mentor_init_law, meta) -> List[Dict]:
    base_cfg = EvalConfig()
    base_res = run_v92(trace, laws, mentor_init_law, meta, base_cfg, use_mentor=False, seed=42)
    base_sm = run_simple_ensemble(trace, laws, meta, base_cfg, mode="softmax")

    cases = [
        ("默认配置 (v9.2 原版)", EvalConfig(), "v92_nom"),
        ("全部入场 x 归零 (0,0,0)", EvalConfig(law0_init_x=0.0, law1_init_x=0.0, law2_init_x=0.0), "v92_nom"),
        ("Law1/Law2 入场 x 反号 (-1,+1)", EvalConfig(law1_init_x=-1.0, law2_init_x=1.0), "v92_nom"),
        ("T2 初值零偏移 (T0=50, off=0,0)", EvalConfig(law0_T2_init=50.0, law1_T2_offset=0.0, law2_T2_offset=0.0), "v92_nom"),
        ("T2 初值深偏移 (off=-12,-10)", EvalConfig(law1_T2_offset=-12.0, law2_T2_offset=-10.0), "v92_nom"),
        ("Stage2 裕量统计窗口 warmup=0", EvalConfig(margin_s2_warmup=0), "v92_nom"),
        ("Stage2 裕量统计窗口 warmup=50", EvalConfig(margin_s2_warmup=50), "v92_nom"),
        ("含导师默认 (seed=42)", EvalConfig(), "v92_m"),
        ("含导师 Stage2 重置 x=0.0", EvalConfig(mentor_s2_reset_x=0.0), "v92_m"),
        ("含导师 Stage2 重置 x=1.5", EvalConfig(mentor_s2_reset_x=1.5), "v92_m"),
        ("Softmax 误差初值归零 (0.0,0.0)", EvalConfig(softmax_err_init_law0=0.0, softmax_err_init_new=0.0), "softmax"),
        ("Softmax 误差初值拉高 (2.0,2.0)", EvalConfig(softmax_err_init_law0=2.0, softmax_err_init_new=2.0), "softmax"),
    ]

    rows = []
    for desc, cfg, target in cases:
        if target == "v92_nom":
            r = run_v92(trace, laws, mentor_init_law, meta, cfg, use_mentor=False, seed=42)
            ref = base_res
        elif target == "v92_m":
            r = run_v92(trace, laws, mentor_init_law, meta, cfg, use_mentor=True, seed=42)
            ref = run_v92(trace, laws, mentor_init_law, meta, base_cfg, use_mentor=True, seed=42)
        else:
            r = run_simple_ensemble(trace, laws, meta, cfg, mode="softmax")
            ref = base_sm

        rows.append({
            "case": desc,
            "all_mae": r["mae_1step"]["all"],
            "delta_mae": r["mae_1step"]["all"] - ref["mae_1step"]["all"],
            "open_4s": r["openloop_mae"]["4s_mean_mae"],
            "under_p99": r["danger_under"]["p99"],
            "s3_sust_s": r["switch_s3"]["sustained_4step_s"],
            "s2_margin": r["safety_cost_proxy"]["s2_steady_margin"],
        })
    return rows


# ==============================================================================
# 7. 主入口：加载 JSON/CSV -> 全部跑通 -> 打印报表 -> 落盘 JSON
# ==============================================================================

def load_data():
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    trace = []
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            trace.append({
                "step": int(row["step"]),
                "time_s": float(row["time_s"]),
                "stage": row["stage"],
                "T_real": float(row["T_real"]),
                "T_pred": float(row["T_pred"]),
                "P": float(row["P"]),
                "u": float(row["u"]),
                "err": float(row["err"]),
                "trust": float(row["trust"]),
                "law_id": int(row["law_id"]),
                "margin": float(row["margin"]),
                "is_probe": row["is_probe"],
                "event": row["event"],
            })
    laws = [ThermalLaw(**d) for d in meta["codex"]]
    mentor_init_law = ThermalLaw(**meta["mentor_init_law"])
    return trace, laws, mentor_init_law, meta


def fmt_sec(val: float) -> str:
    return f"{val:4.1f}s" if not math.isnan(val) else "  N/A"


def main():
    trace, laws, mentor_init_law, meta = load_data()
    cfg = EvalConfig()

    results = [
        run_persistence(trace, meta, cfg),
        run_linear_extrap(trace, meta, cfg),
        run_v9_hardtier(trace, laws, meta, cfg),
        run_simple_ensemble(trace, laws, meta, cfg, "equal"),
        run_simple_ensemble(trace, laws, meta, cfg, "softmax"),
        run_v92(trace, laws, mentor_init_law, meta, cfg, use_mentor=False, seed=42),
    ]

    # 含导师 v9.2 跑 10 种子（0..9）核验对齐 README
    v92_m_runs = [run_v92(trace, laws, mentor_init_law, meta, cfg, use_mentor=True, seed=sd) for sd in range(10)]
    v92_m_s42 = run_v92(trace, laws, mentor_init_law, meta, cfg, use_mentor=True, seed=42)

    print("=" * 116)
    print("  AxiomShift 阶段 0a 统一评测尺子报表（纯 JSON/CSV，零 pickle，不改模型行为；n=1 仅作管线与数字对齐）")
    print("=" * 116)

    # 表 1：预测精度与多步纯开环（核验对齐 + 平凡基线 + 持续切回判据）
    print("\n[表 1] 预测精度、4s/10s 纯开环 MAE、危险低估与 Stage 3 切回（首次 vs 持续 4 步）")
    print(f"  {'方法':28s} | {'S1':6s} | {'S2':6s} | {'S3':6s} | {'1步MAE':6s} | {'4s开环':6s} | {'10s开环':7s} | {'低估均值/P99':12s} | {'S3首/持':11s}")
    print("  " + "-" * 112)
    for r in results + [v92_m_s42]:
        m = r["mae_1step"]
        ol = r["openloop_mae"]
        du = r["danger_under"]
        sw = r["switch_s3"]
        print(f"  {r['method']:26s} | {m['stage1']:6.2f} | {m['stage2']:6.2f} | {m['stage3']:6.2f} | {m['all']:6.2f} | "
              f"{ol['4s_mean_mae']:6.2f} | {ol['10s_mean_mae']:7.2f} | {du['mean']:5.2f} / {du['p99']:4.2f} | "
              f"{fmt_sec(sw['first_hit_s'])}/{fmt_sec(sw['sustained_4step_s'])}")

    m_all_10 = [x["mae_1step"]["all"] for x in v92_m_runs]
    m_s1_10 = [x["mae_1step"]["stage1"] for x in v92_m_runs]
    m_s2_10 = [x["mae_1step"]["stage2"] for x in v92_m_runs]
    m_s3_10 = [x["mae_1step"]["stage3"] for x in v92_m_runs]
    m_mgn_10 = [x["safety_cost_proxy"]["s2_steady_margin"] for x in v92_m_runs]
    print(f"  -> 含导师 v9.2 (10种子对齐核验): S1={np.mean(m_s1_10):.2f}±{np.std(m_s1_10):.2f}, "
          f"S2={np.mean(m_s2_10):.2f}±{np.std(m_s2_10):.2f}, S3={np.mean(m_s3_10):.2f}±{np.std(m_s3_10):.2f}, "
          f"All={np.mean(m_all_10):.2f}±{np.std(m_all_10):.2f}°C, S2裕量={np.mean(m_mgn_10):.2f}±{np.std(m_mgn_10):.2f}°C")

    # 表 2：芯片制造主指标四件套
    print("\n[表 2] 芯片制造低幻觉主指标四件套（真超红线帧数 n_danger =", results[0]["false_safe"]["n_danger_steps"], "/ 270）")
    print(f"  {'方法':28s} | {'点误报安全':10s} | {'上界误报(3/n)':14s} | {'归因覆/准':11s} | {'选择性低估(100/80%)':19s} | {'过保误警':8s} | {'上界覆盖':8s}")
    print("  " + "-" * 112)
    for r in results + [v92_m_s42]:
        fs = r["false_safe"]
        at = r["attribution"]
        sr = r["selective_risk"]
        sc = r["safety_cost_proxy"]
        cv = r["coverage"]
        ub_str = f"0 (≤{fs['bound_ub95_on_danger_rule3']*100:.0f}%)" if fs["bound_hits"] == 0 else f"{fs['bound_hits']}/{fs['n_danger_steps']}"
        print(f"  {r['method']:26s} | {fs['point_hits']:2d}/{fs['n_danger_steps']:<2d} ({fs['point_rate_on_danger']*100:4.0f}%) | "
              f"{ub_str:14s} | {at['coverage']*100:4.0f}%/{at['acc_on_answered']*100:4.0f}% | "
              f"{sr['cov_100']['under_mean']:5.2f} -> {sr['cov_80']['under_mean']:5.2f}°C    | "
              f"{sc['over_conservative_alarm_rate']*100:6.1f}% | {cv['upper_bound_cov']*100:6.1f}%")

    # 表 3：归因混淆矩阵示例（SoftMax vs v9.2 去导师）
    print("\n[表 3] 归因混淆矩阵明细（按统一拒答门限：max_pi < 0.55 或 epi_std > 1.20°C 判 Abstain）")
    for r in [results[4], results[5], v92_m_s42]:
        print(f"  · {r['method']}:")
        cm = r["attribution"]["confusion_matrix"]
        for tr_cls in (meta["events"]["stage_true_regime"]["stage1"], meta["events"]["stage_true_regime"]["stage2"]):
            row_str = ", ".join(f"{k}:{v}" for k, v in cm[tr_cls].items() if v > 0)
            print(f"      真值={tr_cls:32s} -> {row_str}")

    # 表 4：隐式手设量敏感度扫描
    sens_rows = run_sensitivity_scan(trace, laws, mentor_init_law, meta)
    print("\n[表 4] 原隐式手设量参数化披露与单因素敏感度扫描")
    print(f"  {'扰动情形':32s} | {'1步MAE':7s} | {'ΔMAE':7s} | {'4s开环':7s} | {'低估P99':7s} | {'S3持切':6s} | {'S2裕量':6s}")
    print("  " + "-" * 90)
    for sr in sens_rows:
        print(f"  {sr['case']:30s} | {sr['all_mae']:6.3f} | {sr['delta_mae']:+6.3f} | {sr['open_4s']:6.2f} | "
              f"{sr['under_p99']:6.2f} | {fmt_sec(sr['s3_sust_s'])} | {sr['s2_margin']:5.2f}")

    # 落盘机器可读报告，供阶段 0b 精确对比改动前后差值
    report = {
        "stage": "0a_ruler_baseline_no_model_change",
        "trace_source": CSV_PATH,
        "eval_config": asdict(cfg),
        "results_single": results + [v92_m_s42],
        "v92_with_mentor_10seed": {
            "stage1_mean": float(np.mean(m_s1_10)), "stage1_std": float(np.std(m_s1_10)),
            "stage2_mean": float(np.mean(m_s2_10)), "stage2_std": float(np.std(m_s2_10)),
            "stage3_mean": float(np.mean(m_s3_10)), "stage3_std": float(np.std(m_s3_10)),
            "all_mean": float(np.mean(m_all_10)), "all_std": float(np.std(m_all_10)),
            "s2_margin_mean": float(np.mean(m_mgn_10)), "s2_margin_std": float(np.std(m_mgn_10)),
        },
        "sensitivity_scan": sens_rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存结构化评测基线报告: {OUT_JSON}")


if __name__ == "__main__":
    main()
