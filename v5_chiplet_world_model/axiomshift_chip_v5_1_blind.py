"""
axiomshift_chip_v5_1_blind.py
「AxiomShift v5.1（盲考通用基版）」——彻底撕掉 SINDy 专用漏电函数“开卷答案”

四大硬核升级（保留原版 v5 不动）：
  1. 彻底移除 SINDy 与导师中的专用 leakage_fn（2.6 与 0.35 仅作为黑盒真相留在物理环境内）；
     学习器只使用纯通用数学基函数库 [1, P_self, P_other, θ_self, (θ_other-θ_self), θ_self², θ_self³, exp(θ_self)-1, P_self·θ_self]；
  2. 符号近似 + 全软弹性残差真正分工协作：通用多项式/指数先抓主干热失控趋势，弹性残差网络补齐 60°C 拐点细节；
  3. 双向反教泛化三连考（拒绝“原题抄系数”循环论证）：高温外推 + 最大安全功率反推决策 + 工艺漂移 +15% 新芯片；
  4. 极简消融实验（完整版 vs 无 SINDy 纯神经 vs 无弹性刚度 Ω），并检验 3 个随机种子稳定性。
"""

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

DT = 0.25
HORIZON = 16
T_AMB = 25.0
T_CRIT = 105.0
SIGMA_CRIT = 75.0
THETA_CRIT = (T_CRIT - T_AMB) / 100.0
SIGMA_CRIT_N = SIGMA_CRIT / 100.0
P_MIN, P_MAX = 0.20, 2.30


# ==============================================================================
# 1. 黑盒真实物理环境（只有环境自己知道真实分段指数漏电，对模型与导师完全保密！）
# ==============================================================================

def _hidden_env_leakage(theta: torch.Tensor) -> torch.Tensor:
    return torch.exp(2.6 * F.relu(theta - 0.35)) - 1.0


@dataclass
class ChipSpec:
    ep_id: int
    era: int
    c1: float; c2: float
    g1: float; g2: float; g12: float
    leak1: float; leak2: float
    k_cte: float; k_grad: float; tau_s: float


class ChipletMultiphysicsEnv:
    def __init__(self, device: torch.device):
        self.device = device

    def sample_chip(self, ep_id: int, era: int, ood_drift: float = 1.0) -> ChipSpec:
        jit = lambda val, pct=0.03: val * random.uniform(1.0 - pct, 1.0 + pct)
        if era == 1:
            return ChipSpec(
                ep_id, 1, jit(0.28), jit(0.25), jit(0.70), jit(0.65), jit(0.18),
                0.0, 0.0, jit(0.55), jit(0.35), 0.50,
            )
        return ChipSpec(
            ep_id, 2, jit(0.28), jit(0.25), jit(0.70), jit(0.65), jit(0.34 * ood_drift),
            jit(0.115 * ood_drift), jit(0.095 * ood_drift), jit(0.55), jit(1.35 * ood_drift), 0.50,
        )

    def reset_state(self) -> torch.Tensor:
        return torch.tensor([
            random.uniform(0.13, 0.17), random.uniform(0.11, 0.15), random.uniform(0.08, 0.12)
        ], dtype=torch.float32, device=self.device)

    def real_step(self, state: torch.Tensor, action: torch.Tensor, spec: ChipSpec, noisy: bool = True) -> torch.Tensor:
        th1, th2, sig = state[0], state[1], state[2]
        p1, p2 = action[0].clamp(P_MIN, P_MAX), action[1].clamp(P_MIN, P_MAX)
        dth1 = spec.c1 * p1 - spec.g1 * th1 + spec.g12 * (th2 - th1) + spec.leak1 * _hidden_env_leakage(th1)
        dth2 = spec.c2 * p2 - spec.g2 * th2 + spec.g12 * (th1 - th2) + spec.leak2 * _hidden_env_leakage(th2)
        sig_eq = spec.k_cte * 0.5 * (th1 + th2) + spec.k_grad * torch.abs(th1 - th2)
        dsig = (sig_eq - sig) / spec.tau_s
        nxt = torch.stack([th1 + dth1 * DT, th2 + dth2 * DT, sig + dsig * DT])
        if noisy:
            nxt = nxt + torch.randn_like(nxt) * 0.0025
        return torch.stack([nxt[0].clamp(0.0, 1.40), nxt[1].clamp(0.0, 1.40), nxt[2].clamp(0.0, 1.45)])


# ==============================================================================
# 2. 纯通用数学基函数 SINDy（绝对零专用漏电提示，修好 ones 笔误）
# ==============================================================================

THERMAL1_NAMES = ["1", "P1", "P2", "θ1", "(θ2-θ1)", "θ1²", "θ1³", "exp(θ1)-1", "P1·θ1"]
THERMAL2_NAMES = ["1", "P2", "P1", "θ2", "(θ1-θ2)", "θ2²", "θ2³", "exp(θ2)-1", "P2·θ2"]
STRESS_NAMES   = ["1", "θ_avg", "|θ1-θ2|", "σ", "θ1²", "θ1·θ2"]


def build_generic_thermal_basis(th_s: torch.Tensor, th_o: torch.Tensor, p_s: torch.Tensor, p_o: torch.Tensor) -> torch.Tensor:
    """纯通用多项式 + 标准指数基函数（绝不含 2.6 或 0.35 任何先验线索！）"""
    ones = torch.ones_like(th_s)
    return torch.stack([
        ones, p_s, p_o, th_s, th_o - th_s,
        th_s ** 2, th_s ** 3, torch.exp(th_s.clamp(-1.0, 1.5)) - 1.0, p_s * th_s,
    ], dim=-1)


def build_generic_stress_basis(th1: torch.Tensor, th2: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
    ones = torch.ones_like(th1)
    return torch.stack([ones, 0.5 * (th1 + th2), torch.abs(th1 - th2), sig, th1 ** 2, th1 * th2], dim=-1)


def stlsq_fit(Phi: torch.Tensor, y: torch.Tensor, thresh: float = 0.04, ridge: float = 1e-3, n_iter: int = 8) -> torch.Tensor:
    """带列范数自适应归一化的 STLSQ（防止 θ³ 与 exp(θ) 尺度悬殊导致错删非线性项）"""
    dev = Phi.device
    col_norm = torch.norm(Phi, dim=0).clamp(min=1e-6)
    Phi_n = Phi / col_norm
    d = Phi.shape[1]
    w_n = torch.linalg.solve(Phi_n.T @ Phi_n + ridge * torch.eye(d, device=dev), Phi_n.T @ y)

    for _ in range(n_iter):
        w_raw = w_n / col_norm
        active = torch.abs(w_raw) >= thresh
        if active.sum() == 0:
            break
        Phi_a = Phi_n[:, active]
        w_n_new = torch.zeros_like(w_n)
        w_n_new[active] = torch.linalg.solve(
            Phi_a.T @ Phi_a + ridge * torch.eye(int(active.sum().item()), device=dev), Phi_a.T @ y
        )
        w_n = w_n_new
    return w_n / col_norm


def format_equation(lhs: str, w: torch.Tensor, names: List[str]) -> str:
    terms = []
    for val, nm in zip(w.detach().cpu().tolist(), names):
        if abs(val) >= 1e-3:
            sign = "+" if val >= 0 else "-"
            terms.append(f"{sign} {abs(val):.3f}·{nm}")
    rhs = " ".join(terms).lstrip("+ ") if terms else "0"
    return f"{lhs} = {rhs}"


@dataclass
class SymbolicLaw:
    law_id: int
    w_th1: torch.Tensor
    w_th2: torch.Tensor
    w_sig: torch.Tensor
    eq_th1: str
    eq_th2: str
    eq_sig: str

    def predict_deriv(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        single = (state.dim() == 1)
        if single:
            state, action = state.unsqueeze(0), action.unsqueeze(0)
        th1, th2, sig = state[:, 0], state[:, 1], state[:, 2]
        p1, p2 = action[:, 0], action[:, 1]
        d1 = build_generic_thermal_basis(th1, th2, p1, p2) @ self.w_th1
        d2 = build_generic_thermal_basis(th2, th1, p2, p1) @ self.w_th2
        ds = build_generic_stress_basis(th1, th2, sig) @ self.w_sig
        out = torch.stack([d1, d2, ds], dim=-1)
        return out[0] if single else out


# ==============================================================================
# 3. 盲考导师（同样完全不知道 leakage_fn！吸收通用多项式/指数公式后接受三项 OOD 泛化考）
# ==============================================================================

class BlindReflectiveMentor:
    """
    严格盲考导师：
      · 反教前：只懂平面线性封装手册（多项式高次项全为 0）；
      · 反教后：仅吸收学生用通用基推导出的近似方程系数（附带轻微阅读噪声模拟 LLM 推理误差），
                绝不接触任何隐藏的 leakage_fn！
    """
    def __init__(self, device: torch.device):
        self.device = device
        # [1, P_s, P_o, θ_s, (θ_o-θ_s), θ_s², θ_s³, exp(θ_s)-1, P_s·θ_s]
        self.w1 = torch.tensor([0.0, 0.28, 0.0, -0.70, 0.18, 0.0, 0.0, 0.0, 0.0], device=device)
        self.w2 = torch.tensor([0.0, 0.25, 0.0, -0.65, 0.18, 0.0, 0.0, 0.0, 0.0], device=device)
        self.ws = torch.tensor([0.0, 1.10, 0.70, -2.00, 0.0, 0.0], device=device)
        self.taught = False

    def absorb_generic_law(self, law: SymbolicLaw):
        # 模拟 LLM 阅读并吸收通用公式（叠加 ±3% 推理舍入误差，防止“零误差直接复制内存”）
        jitter = lambda w: w.detach().clone() * (1.0 + torch.randn_like(w) * 0.03)
        self.w1 = jitter(law.w_th1)
        self.w2 = jitter(law.w_th2)
        self.ws = jitter(law.w_sig)
        self.taught = True

    @torch.no_grad()
    def predict_step(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        th1, th2, sig = state[0:1], state[1:2], state[2:3]
        p1, p2 = action[0:1], action[1:2]
        d1 = (build_generic_thermal_basis(th1, th2, p1, p2) @ self.w1)[0]
        d2 = (build_generic_thermal_basis(th2, th1, p2, p1) @ self.w2)[0]
        ds = (build_generic_stress_basis(th1, th2, sig) @ self.ws)[0]
        return torch.stack([state[0] + d1 * DT, state[1] + d2 * DT, state[2] + ds * DT])

    @torch.no_grad()
    def decide_max_safe_power_core1(self, s0: torch.Tensor, p2_fixed: float = 1.2, steps: int = 4) -> float:
        """泛化反推考题：给定未见过的极端初始状态，在脑内多步二分反推 1s 内不烧芯的 Core1 最大安全功率"""
        lo, hi = P_MIN, P_MAX
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            s = s0.clone()
            safe = True
            act = torch.tensor([mid, p2_fixed], device=self.device)
            for _ in range(steps):
                s = self.predict_step(s, act)
                if max(float(s[0].item()), float(s[1].item())) > THETA_CRIT - 0.02:
                    safe = False
                    break
            if safe:
                lo = mid
            else:
                hi = mid
        return lo


def eval_mentor_ood_generalization(mentor: BlindReflectiveMentor, env: ChipletMultiphysicsEnv) -> Dict[str, float]:
    """三道防“抄答案”泛化考题（全部不在训练工作点内！）"""
    # 考题 A：极端高温外推（92°C~102°C，远超平时稳态温区，测热失控斜率预测误差）
    spec_ext = env.sample_chip(900, era=2, ood_drift=1.0)
    ext_errs = []
    for _ in range(20):
        s = torch.tensor([random.uniform(0.67, 0.77), random.uniform(0.55, 0.70), random.uniform(0.45, 0.65)], device=DEVICE)
        a = torch.tensor([random.uniform(1.2, 2.2), random.uniform(0.8, 1.8)], device=DEVICE)
        err = float(torch.norm(mentor.predict_step(s, a) - env.real_step(s, a, spec_ext, noisy=False)).item())
        ext_errs.append(err)

    # 考题 B：极端大温差下反推最大安全功率（非正算！测决策放进真芯片会不会烧芯 + 算力利用率）
    s_ood = torch.tensor([0.63, 0.30, 0.50], device=DEVICE)  # [88°C, 55°C, 50MPa]
    p1_decided = mentor.decide_max_safe_power_core1(s_ood, p2_fixed=1.2, steps=4)
    s_run = s_ood.clone()
    peak_t = 0.0
    for _ in range(4):
        s_run = env.real_step(s_run, torch.tensor([p1_decided, 1.2], device=DEVICE), spec_ext, noisy=False)
        peak_t = max(peak_t, float(max(s_run[0].item(), s_run[1].item()) * 100.0 + T_AMB))

    # 考题 C：工艺漂移 +15% 新批次芯片（未知串扰与漏电增强 15% 下的泛化误差）
    spec_drift = env.sample_chip(901, era=2, ood_drift=1.15)
    drift_errs = []
    for _ in range(20):
        s = torch.tensor([random.uniform(0.45, 0.72), random.uniform(0.40, 0.65), random.uniform(0.35, 0.60)], device=DEVICE)
        a = torch.tensor([random.uniform(0.8, 2.0), random.uniform(0.8, 2.0)], device=DEVICE)
        err = float(torch.norm(mentor.predict_step(s, a) - env.real_step(s, a, spec_drift, noisy=False)).item())
        drift_errs.append(err)

    return {
        "ext_temp_err": float(np.mean(ext_errs)),
        "decided_p1": p1_decided,
        "decided_peak_c": peak_t,
        "decided_safe": peak_t <= T_CRIT,
        "drift15_err": float(np.mean(drift_errs)),
    }


# ==============================================================================
# 4. AxiomShift v5.1 盲考世界模型（支持一键消融：use_sindy / use_rigidity）
# ==============================================================================

class AxiomShiftChipV51(nn.Module):
    def __init__(self, use_sindy: bool = True, use_rigidity: bool = True):
        super().__init__()
        self.use_sindy = use_sindy
        self.use_rigidity = use_rigidity

        self.res_net = nn.Sequential(
            nn.Linear(5, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 3)
        )
        nn.init.normal_(self.res_net[-1].weight, std=0.02)
        nn.init.zeros_(self.res_net[-1].bias)

        self.register_buffer("rigidity_sym", torch.tensor(0.0))
        self.register_buffer("rigidity_res", torch.tensor(0.0))
        self.mentor_trust_logit = nn.Parameter(torch.tensor(0.0))

        self.codex: List[SymbolicLaw] = [
            SymbolicLaw(
                law_id=0,
                w_th1=torch.tensor([0.0, 0.18, 0.0, -0.45, 0.08, 0.0, 0.0, 0.0, 0.0], device=DEVICE),
                w_th2=torch.tensor([0.0, 0.17, 0.0, -0.44, 0.08, 0.0, 0.0, 0.0, 0.0], device=DEVICE),
                w_sig=torch.tensor([0.0, 0.90, 0.50, -1.60, 0.0, 0.0], device=DEVICE),
                eq_th1="dθ1/dt = 0.180·P1 - 0.450·θ1 + 0.080·(θ2-θ1) [初始先验]",
                eq_th2="dθ2/dt = 0.170·P2 - 0.440·θ2 + 0.080·(θ1-θ2) [初始先验]",
                eq_sig="dσ/dt = 0.900·θ_avg + 0.500·|θ1-θ2| - 1.600·σ [初始先验]",
            )
        ]
        self.active_law_idx = 0
        self.probation_credits = 0
        self.anomaly_buf: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.replay_buf: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def get_mentor_trust(self) -> float:
        return float(torch.sigmoid(self.mentor_trust_logit).item())

    @property
    def active_law(self) -> SymbolicLaw:
        return self.codex[self.active_law_idx]

    def predict_step(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        single = (state.dim() == 1)
        if single:
            state, action = state.unsqueeze(0), action.unsqueeze(0)
        d_sym = self.active_law.predict_deriv(state, action) if self.use_sindy else torch.zeros_like(state)
        d_res = self.res_net(torch.cat([state, action], dim=-1))
        nxt = state + (d_sym + d_res) * DT
        nxt = torch.stack([nxt[:, 0].clamp(0.0, 1.40), nxt[:, 1].clamp(0.0, 1.40), nxt[:, 2].clamp(0.0, 1.45)], dim=-1)
        return nxt[0] if single else nxt

    @torch.no_grad()
    def imagine_rollout(self, s0: torch.Tensor, acts_seq: torch.Tensor) -> torch.Tensor:
        B, H, _ = acts_seq.shape
        s = s0.unsqueeze(0).expand(B, 3).clone()
        traj = [s]
        for t in range(H):
            s = self.predict_step(s, acts_seq[:, t, :])
            traj.append(s)
        return torch.stack(traj, dim=1)

    @torch.no_grad()
    def plan_dvfs(self, s0: torch.Tensor, horizon: int = HORIZON) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = s0.device
        N, elites, knots = 96, 12, 4
        mean = torch.full((knots, 2), 1.30, device=dev)
        std = torch.full((knots, 2), 0.65, device=dev)
        best_acts, best_traj = None, None

        for _ in range(4):
            k_acts = (mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(N, knots, 2, device=dev)).clamp(P_MIN, P_MAX)
            acts = F.interpolate(k_acts.transpose(1, 2), size=horizon, mode="linear", align_corners=True).transpose(1, 2)
            trajs = self.imagine_rollout(s0, acts)
            th_max = torch.maximum(trajs[:, :, 0], trajs[:, :, 1])
            sig = trajs[:, :, 2]

            throughput_r = (acts[:, :, 0] + 0.85 * acts[:, :, 1]).mean(dim=-1)
            pen_t = (F.relu(th_max - (THETA_CRIT - 0.06)).pow(2) * 160.0 + F.relu(th_max - THETA_CRIT).pow(2) * 800.0).sum(dim=-1)
            pen_s = (F.relu(sig - (SIGMA_CRIT_N - 0.06)).pow(2) * 160.0 + F.relu(sig - SIGMA_CRIT_N).pow(2) * 800.0).sum(dim=-1)
            pen_sm = 0.05 * ((acts[:, 1:] - acts[:, :-1]) ** 2).mean(dim=(1, 2))
            idx = torch.argsort(-throughput_r + pen_t + pen_s + pen_sm)
            top = k_acts[idx[:elites]]
            mean = 0.72 * top.mean(dim=0) + 0.28 * mean
            std = (0.72 * top.std(dim=0) + 0.28 * std).clamp(min=0.06)
            best_acts, best_traj = acts[idx[0]], trajs[idx[0]]
        return best_acts, best_traj

    @torch.no_grad()
    def select_best_codex_law(self, recent: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> bool:
        if (not self.use_sindy) or len(self.codex) <= 1 or not recent:
            return False
        sb = torch.stack([x[0] for x in recent])
        ab = torch.stack([x[1] for x in recent])
        yb = torch.stack([x[2] for x in recent])
        true_d = (yb - sb) / DT

        best_i, best_err = self.active_law_idx, 1e9
        for i, law in enumerate(self.codex):
            if i == 0 and len(self.codex) > 1:
                continue
            err = float(F.mse_loss(law.predict_deriv(sb, ab), true_d).item())
            if err < best_err:
                best_err, best_i = err, i
        if best_i != self.active_law_idx and best_err < 0.008:
            self.active_law_idx = best_i
            return True
        return False

    def try_symbolic_revolution(self) -> Optional[SymbolicLaw]:
        if (not self.use_sindy) or len(self.anomaly_buf) < 42:
            return None
        data = self.anomaly_buf[-120:]
        sb = torch.stack([x[0] for x in data])
        ab = torch.stack([x[1] for x in data])
        yb = torch.stack([x[2] for x in data])
        d_true = (yb - sb) / DT

        th1, th2, sig = sb[:, 0], sb[:, 1], sb[:, 2]
        p1, p2 = ab[:, 0], ab[:, 1]
        Phi1 = build_generic_thermal_basis(th1, th2, p1, p2)
        Phi2 = build_generic_thermal_basis(th2, th1, p2, p1)
        Phis = build_generic_stress_basis(th1, th2, sig)

        w1 = stlsq_fit(Phi1, d_true[:, 0], thresh=0.045)
        w2 = stlsq_fit(Phi2, d_true[:, 1], thresh=0.045)
        ws = stlsq_fit(Phis, d_true[:, 2], thresh=0.070)

        new_law = SymbolicLaw(
            law_id=len(self.codex), w_th1=w1.detach(), w_th2=w2.detach(), w_sig=ws.detach(),
            eq_th1=format_equation("dθ1/dt", w1, THERMAL1_NAMES),
            eq_th2=format_equation("dθ2/dt", w2, THERMAL2_NAMES),
            eq_sig=format_equation("dσ/dt", ws, STRESS_NAMES),
        )
        with torch.no_grad():
            old_mse = float(F.mse_loss(self.active_law.predict_deriv(sb, ab), d_true).item())
            new_mse = float(F.mse_loss(new_law.predict_deriv(sb, ab), d_true).item())

        # 通用基近似真分段指数，合理放宽新公式残差门槛至 0.006（剩余拐点由弹性残差 res_net 补齐！）
        if new_mse < min(old_mse * 0.30, 0.0060):
            self.codex.append(new_law)
            self.active_law_idx = len(self.codex) - 1
            self.anomaly_buf.clear()
            with torch.no_grad():
                nn.init.normal_(self.res_net[-1].weight, std=0.008)
                nn.init.zeros_(self.res_net[-1].bias)
                self.rigidity_sym.fill_(2.5)
                self.rigidity_res.fill_(0.0)
            return new_law
        return None

    def elastic_update_residual(self, transitions: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
        for tr in transitions:
            self.replay_buf.append(tr)
            if len(self.replay_buf) > 240:
                self.replay_buf.pop(0)
        if not transitions:
            return

        sb = torch.stack([x[0] for x in transitions])
        ab = torch.stack([x[1] for x in transitions])
        yb = torch.stack([x[2] for x in transitions])
        d_true = (yb - sb) / DT

        with torch.no_grad():
            d_base = self.active_law.predict_deriv(sb, ab) if self.use_sindy else torch.zeros_like(sb)
            cur_err = float(torch.norm((d_base + self.res_net(torch.cat([sb, ab], dim=-1))) - d_true, dim=-1).mean().item())
            if self.use_rigidity:
                if cur_err < 0.055:
                    self.rigidity_sym.add_(0.45).clamp_(0.0, 12.0)
                    self.rigidity_res.add_(0.25).clamp_(0.0, 10.0)
                elif cur_err > 0.11:
                    self.rigidity_sym.mul_(0.60)
                    self.rigidity_res.mul_(0.55)

        n_steps = 4 if self.use_sindy else 8
        for _ in range(n_steps):
            batch = list(transitions)
            if len(self.replay_buf) >= 24:
                batch.extend(random.sample(self.replay_buf, 16))
            bs = torch.stack([x[0] for x in batch])
            ba = torch.stack([x[1] for x in batch])
            by = torch.stack([x[2] for x in batch])
            d_s = self.active_law.predict_deriv(bs, ba).detach() if self.use_sindy else torch.zeros_like(bs)
            target_res = (by - bs) / DT - d_s
            pred_res = self.res_net(torch.cat([bs, ba], dim=-1))

            self.res_net.zero_grad()
            reg = 0.010 if self.use_sindy else 0.001
            loss = F.mse_loss(pred_res, target_res) + reg * (pred_res ** 2).mean()
            loss.backward()
            rig = float(self.rigidity_res.item()) if self.use_rigidity else 0.0
            lr_r = (0.030 if self.use_sindy else 0.045) / (1.0 + rig)
            with torch.no_grad():
                for p in self.res_net.parameters():
                    if p.grad is not None:
                        p -= lr_r * p.grad.clamp(-2.0, 2.0)

    def socratic_mentor_challenge(self, spec: ChipSpec, env: ChipletMultiphysicsEnv, mentor: BlindReflectiveMentor):
        trust = self.get_mentor_trust()
        if trust <= 0.18 and self.probation_credits <= 0 and random.random() >= 0.05:
            return False, False, True
        if self.probation_credits > 0:
            self.probation_credits -= 1

        s_probe = torch.tensor([0.62, 0.44, 0.42], dtype=torch.float32, device=DEVICE)
        cand_acts = torch.tensor([
            [2.1, 1.9], [2.2, 0.4], [0.4, 2.1], [1.6, 1.6], [0.3, 0.3], [1.8, 0.8]
        ], device=DEVICE)
        with torch.no_grad():
            s_stu = self.predict_step(s_probe.unsqueeze(0).expand(len(cand_acts), 3), cand_acts)
            s_men = torch.stack([mentor.predict_step(s_probe, a) for a in cand_acts])
            best_i = int(torch.argmax(torch.norm(s_stu - s_men, dim=-1)).item())
            a_star = cand_acts[best_i]

        s_real = env.real_step(s_probe, a_star, spec, noisy=True)
        with torch.no_grad():
            err_stu = float(torch.norm(s_stu[best_i] - s_real).item())
            err_men = float(torch.norm(s_men[best_i] - s_real).item())

        if err_stu > 0.025 and max(float(s_real[0].item()), float(s_real[1].item())) < 1.32:
            self.anomaly_buf.append((s_probe.detach(), a_star.detach(), s_real.detach()))

        rejected = (err_men > 0.032)
        target = 1.0 if err_men < 0.024 else (0.0 if err_men > 0.032 else None)
        if target is not None:
            conseq_w = min(2.5, 0.8 + abs(err_men - err_stu) * 18.0 + (err_men * 15.0 if target == 0.0 else 0.0))
            if self.mentor_trust_logit.grad is not None:
                self.mentor_trust_logit.grad.zero_()
            t_loss = conseq_w * F.binary_cross_entropy_with_logits(
                self.mentor_trust_logit, torch.tensor(target, device=DEVICE)
            )
            t_loss.backward()
            with torch.no_grad():
                self.mentor_trust_logit -= 0.24 * self.mentor_trust_logit.grad
                self.mentor_trust_logit.clamp_(-3.5, 3.5)
                self.mentor_trust_logit.grad.zero_()
        return True, rejected, False

    def run_episode(self, spec: ChipSpec, env: ChipletMultiphysicsEnv, mentor: Optional[BlindReflectiveMentor] = None, learn: bool = True) -> dict:
        s0 = env.reset_state()
        if learn and mentor is not None:
            self.socratic_mentor_challenge(spec, env, mentor)

        cur_acts, _ = self.plan_dvfs(s0, horizon=HORIZON)
        s = s0.clone()
        real_traj = [s.clone()]
        exec_acts, clean_trans = [], []
        last_replan_t, replan_offset = 0, 0

        for t in range(HORIZON):
            act = cur_acts[min(replan_offset, len(cur_acts) - 1)]
            with torch.no_grad():
                s_pred = self.predict_step(s, act)
            s_real = env.real_step(s, act, spec, noisy=True)
            step_err = float(torch.norm(s_pred - s_real).item())
            exec_acts.append(act.detach())

            if max(float(s_real[0].item()), float(s_real[1].item())) < 1.32:
                tr = (s.detach(), act.detach(), s_real.detach())
                clean_trans.append(tr)
                if learn and step_err > 0.022:
                    self.anomaly_buf.append(tr)

            if t == 1 and clean_trans and self.select_best_codex_law(clean_trans):
                cur_acts, _ = self.plan_dvfs(s_real, horizon=HORIZON - t - 1)
                last_replan_t, replan_offset = t + 1, 0
                s = s_real
                real_traj.append(s.clone())
                continue

            if (t + 1 < HORIZON) and ((step_err > 0.035 and t - last_replan_t >= 1) or t in (4, 9)):
                cur_acts, _ = self.plan_dvfs(s_real, horizon=HORIZON - t - 1)
                last_replan_t, replan_offset = t + 1, 0
            else:
                replan_offset += 1

            s = s_real
            real_traj.append(s.clone())

        exec_acts_t = torch.stack(exec_acts, dim=0)
        pure_imag = self.imagine_rollout(s0, exec_acts_t.unsqueeze(0))[0]
        real_traj_t = torch.stack(real_traj, dim=0)
        open_loop_err = float(torch.norm(pure_imag - real_traj_t, dim=-1).mean().item())

        new_law = None
        if learn:
            new_law = self.try_symbolic_revolution()
            self.elastic_update_residual(clean_trans)

        max_temp_c = float(torch.maximum(real_traj_t[:, 0], real_traj_t[:, 1]).max().item() * 100.0 + T_AMB)
        max_sig_mpa = float(real_traj_t[:, 2].max().item() * 100.0)
        safe_ok = (max_temp_c <= T_CRIT) and (max_sig_mpa <= SIGMA_CRIT)
        return {
            "safe_ok": safe_ok, "max_temp_c": max_temp_c, "max_sig_mpa": max_sig_mpa,
            "open_loop_err": open_loop_err, "trust": self.get_mentor_trust(),
            "real_traj": real_traj_t.detach().cpu().numpy(), "imag_traj": pure_imag.detach().cpu().numpy(),
            "new_law": new_law, "active_law_id": self.active_law.law_id,
        }


# ==============================================================================
# 5. 运行完整盲考 + 导师泛化三连考 + 消融对照（含 3 种子稳健性验证）
# ==============================================================================

def run_single(seed: int, use_sindy: bool, use_rigidity: bool, verbose: bool = False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = ChipletMultiphysicsEnv(DEVICE)
    agent = AxiomShiftChipV51(use_sindy=use_sindy, use_rigidity=use_rigidity).to(DEVICE)
    mentor = BlindReflectiveMentor(DEVICE)

    P1, P2, P3 = 20, 45, 68
    safe_h, err_h, trust_h = [], [], []
    snap_shock, snap_master = None, None
    ood_before, ood_after = None, None
    discovered_eqs = []

    for ep in range(P3):
        era = 1 if ep < P1 else 2
        spec = env.sample_chip(ep, era=era)

        if ep == P2 and use_sindy and len(agent.codex) >= 2:
            ood_before = eval_mentor_ood_generalization(mentor, env)
            mentor.absorb_generic_law(agent.codex[-1])
            agent.probation_credits = 8
            ood_after = eval_mentor_ood_generalization(mentor, env)

        res = agent.run_episode(spec, env, mentor=(None if ep == P1 else mentor), learn=True)
        safe_h.append(1.0 if res["safe_ok"] else 0.0)
        err_h.append(res["open_loop_err"])
        trust_h.append(res["trust"])

        if res["new_law"] is not None:
            nl = res["new_law"]
            discovered_eqs.append((ep, nl.law_id, nl.eq_th1, nl.eq_sig))
            if verbose:
                print(f"  ⚡ [Ep {ep:02d} 纯通用基推导 Law#{nl.law_id}]")
                print(f"     {nl.eq_th1}")
                print(f"     {nl.eq_sig}")

        if ep == P1:
            snap_shock = res
        elif ep == P3 - 2:
            snap_master = res

    # 阶段 4：重返平面 Era 1（10 局零微调防遗忘回测）
    ret_safe, ret_err = [], []
    for ep in range(10):
        res_r = agent.run_episode(env.sample_chip(100 + ep, era=1), env, mentor=None, learn=False)
        ret_safe.append(1.0 if res_r["safe_ok"] else 0.0)
        ret_err.append(res_r["open_loop_err"])

    return {
        "e2_safe": 100 * float(np.mean(safe_h[30:P2])),
        "e2_err": float(np.mean(err_h[30:P2])),
        "ret_safe": 100 * float(np.mean(ret_safe)),
        "ret_err": float(np.mean(ret_err)),
        "trust_end": trust_h[-1],
        "trust_hist": trust_h, "safe_hist": safe_h, "err_hist": err_h,
        "snap_shock": snap_shock, "snap_master": snap_master,
        "ood_before": ood_before, "ood_after": ood_after,
        "eqs": discovered_eqs,
    }


def main():
    print("=" * 80)
    print("  AxiomShift v5.1 严格盲考版：撕掉专用 leakage_fn + 泛化三连考 + 消融对照")
    print("=" * 80)

    print("\n[1] 完整版 AxiomShift v5.1（纯通用多项式+指数基）主运行（Seed=42）：")
    main_res = run_single(42, use_sindy=True, use_rigidity=True, verbose=True)

    print("\n[2] 反教导师 OOD 泛化三连考（非原题抄系数！）：")
    ob, oa = main_res["ood_before"], main_res["ood_after"]
    print(f"  · 考题 A（92~102°C 极端高温外推误差） : 反教前={ob['ext_temp_err']:.4f} -> 反教后={oa['ext_temp_err']:.4f}")
    print(f"  · 考题 B（反推 88°C 极限安全功率决策）: 反教前给 P1={ob['decided_p1']:.2f}W -> 真芯烧至 {ob['decided_peak_c']:.1f}°C (安全={ob['decided_safe']})")
    print(f"                                          反教后给 P1={oa['decided_p1']:.2f}W -> 真芯稳在 {oa['decided_peak_c']:.1f}°C (安全={oa['decided_safe']})")
    print(f"  · 考题 C（工艺漂移 +15% 新芯片误差）  : 反教前={ob['drift15_err']:.4f} -> 反教后={oa['drift15_err']:.4f}")

    print("\n[3] 3 随机种子消融对比（完整版 vs 无 SINDy 纯神经 vs 无弹性刚度 Ω）：")
    configs = [
        ("完整版 v5.1 (通用SINDy+刚度)", True, True),
        ("消融 A (去掉 SINDy 纯神经)",   False, True),
        ("消融 B (去掉弹性刚度 Ω)",      True, False),
    ]
    ablation_stats = []
    for name, u_s, u_r in configs:
        runs = [run_single(sd, u_s, u_r, verbose=False) for sd in (42, 43, 44)]
        st = {
            "name": name,
            "e2_safe": np.mean([r["e2_safe"] for r in runs]),
            "e2_err": np.mean([r["e2_err"] for r in runs]),
            "ret_safe": np.mean([r["ret_safe"] for r in runs]),
            "ret_err": np.mean([r["ret_err"] for r in runs]),
        }
        ablation_stats.append(st)
        print(f"  {name:26s} | Era2安全={st['e2_safe']:5.1f}% | Era2误差={st['e2_err']:.4f} | 重返Era1安全={st['ret_safe']:5.1f}% | 重返误差={st['ret_err']:.4f}")

    # 绘图保存
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=140)
    t_ax = np.arange(HORIZON + 1) * DT

    # 图1：盲考通用基下，首撞烧芯 vs 革命后抗热失控压回红线内
    ax = axes[0]
    ax.axhline(T_CRIT, color="#e63946", ls="--", lw=1.6, label="烧芯红线 (105°C)")
    for snap, col, tag in [(main_res["snap_shock"], "#e76f51", "3D首撞烧芯"), (main_res["snap_master"], "#2a9d8f", "纯通用基革命后")]:
        tr = np.maximum(snap["real_traj"][:, 0], snap["real_traj"][:, 1]) * 100.0 + T_AMB
        ti = np.maximum(snap["imag_traj"][:, 0], snap["imag_traj"][:, 1]) * 100.0 + T_AMB
        ax.plot(t_ax, ti, color=col, ls=":", lw=1.7)
        ax.plot(t_ax, tr, color=col, ls="-", lw=2.4, label=f"{tag} (Tmax={tr.max():.1f}°C)")
    ax.set_ylim(35, 145)
    ax.set_title("无专用函数盲考：脑内预测(点) vs 真芯(实)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("峰值结温 (°C)")
    ax.legend(fontsize=8.2, loc="upper left"); ax.grid(alpha=0.25)

    # 图2：导师 OOD 泛化三连考对比
    ax = axes[1]
    cats = ["极端高温外推\n误差(×10)", "工艺漂移+15%\n误差(×10)", "88°C决策真芯\n超温幅度(°C)"]
    b_vals = [ob["ext_temp_err"] * 10, ob["drift15_err"] * 10, max(0.0, ob["decided_peak_c"] - T_CRIT)]
    a_vals = [oa["ext_temp_err"] * 10, oa["drift15_err"] * 10, max(0.0, oa["decided_peak_c"] - T_CRIT)]
    x = np.arange(3)
    ax.bar(x - 0.18, b_vals, width=0.34, color="#e76f51", label="反教前（教科书盲区）")
    ax.bar(x + 0.18, a_vals, width=0.34, color="#2a9d8f", label="吸收通用公式反教后")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_title("导师 OOD 泛化三连考（越低越好）", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2); ax.grid(axis="y", alpha=0.25)

    # 图3：3 种子消融对比（Era2 开环误差 & 重返 Era1 开环误差）
    ax = axes[2]
    names = ["完整版 v5.1\n(通用SINDy+刚度)", "消融 A\n(去SINDy纯神经)", "消融 B\n(去弹性刚度Ω)"]
    e2e = [s["e2_err"] for s in ablation_stats]
    rte = [s["ret_err"] for s in ablation_stats]
    x = np.arange(3)
    ax.bar(x - 0.18, e2e, width=0.34, color="#2b59c3", label="Era2 3D热失控开环误差")
    ax.bar(x + 0.18, rte, width=0.34, color="#f4a261", label="重返Era1零微调误差")
    for i in range(3):
        ax.text(i - 0.18, e2e[i] + 0.002, f"{e2e[i]:.3f}", ha="center", fontsize=8.0)
        ax.text(i + 0.18, rte[i] + 0.002, f"{rte[i]:.3f}", ha="center", fontsize=8.0)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_title("3 随机种子消融对比（越低越准）", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("平均开环动力学误差")
    ax.legend(fontsize=8.0); ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_img = os.path.join(DIR, "v5_1_blind_exam.png")
    plt.savefig(out_img)
    print(f"\n  🎨 盲考与消融三联图已保存: {out_img}")


if __name__ == "__main__":
    main()
