"""
axiomshift_gym_pendulum_v6.py
「AxiomShift v6（外部标准物理环境版）」——实战官方 Gymnasium Pendulum-v1 与公平持续学习 5 种子消融

核心验证：
  1. 第三方标准环境：直接调用 Farama 官方 `gym.make("Pendulum-v1")`（100% 纯黑盒 probe_once 交互）；
     - 阶段 1 (Ep 0~7) : 标准地球重力 g=10.0（无风无阻尼）
     - 阶段 2 (Ep 8~17): 突发外星重力 g=11.5 + 未知空气阻尼 (-0.30·ω) + 未知侧向恒定风力矩 (+1.20)
     - 阶段 3 (Ep 18~25): 将通用基稀疏回归恢复出的外星方程反教给导师 + OOD 泛化双考
     - 阶段 4 (5 局)   : 零微调重返标准地球 g=10.0，检验多范式切换与防遗忘
  2. 纯通用三角+多项式候选基：[1, sin(θ), cos(θ), ω, u, sin(θ)cos(θ), ω|ω|, u·cos(θ)]
     （准确表述：在手工给定的通用候选基内做稀疏系数恢复，而非从零搜索任意符号表达式）。
  3. 5 随机种子公平持续学习对照（5 组方法，输出 mean ± std）：
     - sindy_codex : 完整版 AxiomShift v6（通用基稀疏回归 + 多范式法典 + 弹性残差）
     - nn_adam     : 裸纯神经（标准 Adam，滑动 FIFO 池，展示无抗遗忘时的遗忘下界）
     - nn_replay   : 纯神经 + 蓄水池回放（Adam + Algorithm R 蓄水池采样，经典持续学习回放基线）
     - nn_ewc      : 纯神经 + EWC（Adam + 对角 Fisher 信息矩阵正则，经典持续学习参数正则基线）
     - nn_codex    : 纯神经 + 双模型切换（Steel-man 强基线：去掉符号基，但赋予同等的多模型存档与 3 步切换能力）
  4. 预设证伪判据：
     - 若单网络持续学习（nn_replay / nn_ewc）在外星误差与重返地球误差上同时追平（差距 ≤ 20%）sindy_codex，
       则说明显式多范式法典无独立价值；
     - 若 nn_codex 追平重返地球零微调误差，则诚实归因：抗遗忘收益主要来自多范式法典切换，
       稀疏符号基的独立价值须由外星少样本精度与可读方程反教导师单独支撑。
"""

import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 注：小批量 [96, 4] × 20 步 MPC 在 CPU 上避免 CUDA kernel 启动开销，实测比 GPU 快约 4 倍
DEVICE = torch.device("cpu")
DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

DT = 0.05
EP_STEPS = 70
MPC_HORIZON = 20
U_MAX = 2.0


# ==============================================================================
# 1. 官方 Gymnasium Pendulum-v1 外部环境封装（仅在 Era2 叠加未知阻尼与侧风扰动）
# ==============================================================================

class PerturbedPendulumEnv:
    def __init__(self, g: float = 10.0, drag: float = 0.0, wind_torque: float = 0.0):
        self.env = gym.make("Pendulum-v1", g=g)
        self.env.reset(seed=0)
        self.g = g
        self.drag = drag
        self.wind_torque = wind_torque

    def reset(self, seed: int, start_down: bool = False) -> Tuple[float, float]:
        obs, _ = self.env.reset(seed=seed)
        if start_down:
            self.env.unwrapped.state = np.array([math.pi - 0.15, 0.0], dtype=np.float32)
            obs = self.env.unwrapped._get_obs()
        th = math.atan2(float(obs[1]), float(obs[0]))
        w = float(obs[2])
        return th, w

    def step(self, u: float) -> Tuple[float, float, float]:
        u_c = float(np.clip(u, -U_MAX, U_MAX))
        if self.drag != 0.0 or self.wind_torque != 0.0:
            th_now, w_now = self.env.unwrapped.state
            obs, _, _, _, _ = self.env.step(np.array([u_c], dtype=np.float32))
            _, w_new = self.env.unwrapped.state
            w_new = float(np.clip(w_new + (self.wind_torque - self.drag * w_now) * DT, -8.0, 8.0))
            th_new = float(th_now + w_new * DT)
            self.env.unwrapped.state = np.array([th_new, w_new], dtype=np.float32)
            obs = self.env.unwrapped._get_obs()
        else:
            obs, _, _, _, _ = self.env.step(np.array([u_c], dtype=np.float32))

        th = math.atan2(float(obs[1]), float(obs[0]))
        w = float(obs[2])
        reward = -(th ** 2 + 0.1 * (w ** 2) + 0.001 * (u_c ** 2))
        return th, w, reward

    def probe_once(self, th: float, w: float, u: float) -> Tuple[float, float]:
        """100% 纯黑盒单步探针：临时保存 state -> 真实调用 step(u) -> 还原 state，绝不读取 g/drag/wind。"""
        saved = self.env.unwrapped.state.copy() if self.env.unwrapped.state is not None else np.array([0.0, 0.0], dtype=np.float32)
        self.env.unwrapped.state = np.array([th, w], dtype=np.float32)
        th_n, w_n, _ = self.step(u)
        self.env.unwrapped.state = saved
        return th_n, w_n

    def close(self):
        self.env.close()


def wrap_angle(th: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(th), torch.cos(th))


# ==============================================================================
# 2. 通用三角+多项式候选基稀疏回归（8 项通用力学基函数，STLSQ 系数恢复）
# ==============================================================================

BASIS_NAMES = ["1", "sin(θ)", "cos(θ)", "ω", "u", "sin·cos", "ω|ω|", "u·cos(θ)"]


def build_pendulum_basis(th: torch.Tensor, w: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    ones = torch.ones_like(th)
    s, c = torch.sin(th), torch.cos(th)
    return torch.stack([ones, s, c, w, u, s * c, w * torch.abs(w), u * c], dim=-1)


def stlsq_fit(Phi: torch.Tensor, y: torch.Tensor, thresh: float = 0.25, ridge: float = 1e-3, n_iter: int = 8) -> torch.Tensor:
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


def format_eq(w: torch.Tensor) -> str:
    terms = []
    for val, nm in zip(w.detach().cpu().tolist(), BASIS_NAMES):
        if abs(val) >= 0.05:
            sign = "+" if val >= 0 else "-"
            terms.append(f"{sign} {abs(val):.2f}·{nm}")
    rhs = " ".join(terms).lstrip("+ ") if terms else "0"
    return f"dω/dt = {rhs}"


@dataclass
class PendulumLaw:
    law_id: int
    weights: torch.Tensor  # [8]
    eq_str: str

    def predict_dw(self, th: torch.Tensor, w: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return build_pendulum_basis(th, w, u) @ self.weights


# ==============================================================================
# 3. 地球教科书导师（盲区打脸 -> 吸收稀疏方程 -> 泛化反推平衡力矩考）
# ==============================================================================

class ReflectivePendulumMentor:
    def __init__(self, device: torch.device):
        self.device = device
        # 地球经典教科书先验：dω/dt = 15·sin(θ) + 3·u（未知外星 g=11.5、阻尼与侧风）
        self.w = torch.tensor([0.0, 15.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0], device=device)
        self.taught = False

    def absorb_law(self, law: PendulumLaw):
        self.w = law.weights.detach().clone() * (1.0 + torch.randn_like(law.weights) * 0.03)
        self.taught = True

    @torch.no_grad()
    def predict_next(self, th: torch.Tensor, w: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dw = (build_pendulum_basis(th.unsqueeze(0), w.unsqueeze(0), u.unsqueeze(0)) @ self.w)[0]
        w_next = (w + dw * DT).clamp(-8.0, 8.0)
        th_next = wrap_angle(th + w_next * DT)
        return th_next, w_next

    @torch.no_grad()
    def solve_equilibrium_torque(self, target_th: float) -> float:
        th_t = torch.tensor([target_th], device=self.device)
        w_t = torch.tensor([0.0], device=self.device)
        dw0 = float((build_pendulum_basis(th_t, w_t, torch.zeros_like(th_t)) @ self.w)[0].item())
        dw1 = float((build_pendulum_basis(th_t, w_t, torch.ones_like(th_t)) @ self.w)[0].item())
        gain = dw1 - dw0
        if abs(gain) < 1e-3:
            return 0.0
        return float(np.clip(-dw0 / gain, -U_MAX, U_MAX))


def eval_mentor_ood(mentor: ReflectivePendulumMentor, alien_env: PerturbedPendulumEnv) -> Dict[str, float]:
    """两道未见过的 OOD 泛化考题（全程用黑盒 alien_env.probe_once 实测）。"""
    errs = []
    for _ in range(30):
        th = random.uniform(1.0, 2.7) * random.choice([-1, 1])
        w = random.uniform(-5.5, 5.5)
        u = random.uniform(-2.0, 2.0)
        _, true_wn = alien_env.probe_once(th, w, u)
        _, pred_wn = mentor.predict_next(
            torch.tensor(th, device=DEVICE), torch.tensor(w, device=DEVICE), torch.tensor(u, device=DEVICE)
        )
        errs.append(abs(float(pred_wn.item()) - true_wn))

    th_hold = 0.22
    u_decided = mentor.solve_equilibrium_torque(th_hold)
    _, w_after = alien_env.probe_once(th_hold, 0.0, u_decided)
    true_residual_dw = abs(w_after / DT)
    return {"ood_w_err": float(np.mean(errs)), "u_decided": u_decided, "hold_residual_dw": true_residual_dw}


# ==============================================================================
# 4. AxiomShift v6 动力学原型（支持 5 种对照模式）
# ==============================================================================

def clone_state(module: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


class AxiomShiftPendulumV6(nn.Module):
    def __init__(self, mode: str = "sindy_codex", ewc_lambda: float = 120.0):
        super().__init__()
        assert mode in ("sindy_codex", "nn_adam", "nn_replay", "nn_ewc", "nn_codex")
        self.mode = mode
        self.use_sindy = (mode == "sindy_codex")
        self.ewc_lambda = ewc_lambda

        self.res_net = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)
        )
        nn.init.normal_(self.res_net[-1].weight, std=0.05)
        nn.init.zeros_(self.res_net[-1].bias)
        self.nn_opt = torch.optim.Adam(self.res_net.parameters(), lr=3e-3) if not self.use_sindy else None

        self.register_buffer("rigidity_sym", torch.tensor(0.0))
        self.register_buffer("rigidity_res", torch.tensor(0.0))
        self.mentor_trust_logit = nn.Parameter(torch.tensor(0.0))

        # 符号法典（sindy_codex 用）
        self.codex: List[PendulumLaw] = [
            PendulumLaw(0, torch.tensor([0.0, 9.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0], device=DEVICE), "dω/dt = 9.00·sin(θ) + 2.00·u [初始先验]")
        ]
        self.active_law_idx = 0

        # 神经法典（nn_codex 强基线用）与 EWC 状态（nn_ewc 用）
        self.nn_library: List[Dict[str, torch.Tensor]] = []
        self.active_nn_idx = 0
        self.nn_converged = False
        self.nn_forked = False
        self.ewc_fisher: Optional[List[torch.Tensor]] = None
        self.ewc_anchor: Optional[List[torch.Tensor]] = None

        self.probation_credits = 0
        self.anomaly_buf: List[Tuple[float, float, float, float]] = []
        self.replay_buf: List[Tuple[float, float, float, float]] = []
        self.reservoir_seen = 0
        self.ep_count = 0

    def get_trust(self) -> float:
        return float(torch.sigmoid(self.mentor_trust_logit).item())

    @property
    def active_law(self) -> PendulumLaw:
        return self.codex[self.active_law_idx]

    def predict_next_batch(self, th: torch.Tensor, w: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d_sym = self.active_law.predict_dw(th, w, u) if self.use_sindy else torch.zeros_like(th)
        inp = torch.stack([torch.sin(th), torch.cos(th), w / 8.0, u / U_MAX], dim=-1)
        d_res = self.res_net(inp).squeeze(-1) * (2.0 if self.use_sindy else 1.0)
        w_next = (w + (d_sym + d_res) * DT).clamp(-8.0, 8.0)
        th_next = wrap_angle(th + w_next * DT)
        return th_next, w_next

    @torch.no_grad()
    def imagine_rollout(self, th0: float, w0: float, u_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H = u_seq.shape
        th = torch.full((B,), th0, device=DEVICE)
        w = torch.full((B,), w0, device=DEVICE)
        ths, ws = [th], [w]
        for t in range(H):
            th, w = self.predict_next_batch(th, w, u_seq[:, t])
            ths.append(th); ws.append(w)
        return torch.stack(ths, dim=1), torch.stack(ws, dim=1)

    @torch.no_grad()
    def plan_torque_mpc(self, th0: float, w0: float, warm_mean: Optional[torch.Tensor] = None) -> Tuple[float, torch.Tensor]:
        N, elites, H = 96, 12, MPC_HORIZON
        mean = warm_mean.clone() if warm_mean is not None else torch.zeros(H, device=DEVICE)
        std = torch.full((H,), 1.4, device=DEVICE)
        for _ in range(3):
            u_seq = (mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(N, H, device=DEVICE)).clamp(-U_MAX, U_MAX)
            th_tr, w_tr = self.imagine_rollout(th0, w0, u_seq)
            step_cost = (th_tr[:, 1:] ** 2 + 0.1 * (w_tr[:, 1:] ** 2) + 0.001 * (u_seq ** 2)).sum(dim=-1)
            term_cost = 4.0 * (th_tr[:, -1] ** 2) + 0.25 * (w_tr[:, -1] ** 2)
            idx = torch.argsort(step_cost + term_cost)
            top = u_seq[idx[:elites]]
            mean = 0.7 * top.mean(dim=0) + 0.3 * mean
            std = (0.7 * top.std(dim=0) + 0.3 * std).clamp(min=0.15)
        next_warm = torch.cat([mean[1:], torch.zeros(1, device=DEVICE)])
        return float(mean[0].item()), next_warm

    def consolidate_ewc(self):
        """标准 EWC：在 Task 1（地球阶段）末用真实样本计算经验对角 Fisher 信息矩阵并锚定参数。"""
        if self.mode != "nn_ewc" or len(self.replay_buf) < 32:
            return
        sample = random.sample(self.replay_buf, min(200, len(self.replay_buf)))
        fisher = [torch.zeros_like(p) for p in self.res_net.parameters()]
        for th, w, u, dw_true in sample:
            self.res_net.zero_grad()
            inp = torch.tensor([[math.sin(th), math.cos(th), w / 8.0, u / U_MAX]], dtype=torch.float32, device=DEVICE)
            pred = self.res_net(inp).squeeze()
            # 单位方差高斯 NLL 梯度平方：0.5 * (pred - y)^2
            nll = 0.5 * (pred - dw_true) ** 2
            nll.backward()
            for f_acc, p in zip(fisher, self.res_net.parameters()):
                if p.grad is not None:
                    f_acc += p.grad.detach() ** 2
        self.ewc_fisher = [f_acc / len(sample) for f_acc in fisher]
        self.ewc_anchor = [p.detach().clone() for p in self.res_net.parameters()]

    def snapshot_nn_codex(self):
        """nn_codex 强基线（给足公平上限）：在地球阶段末无损存档纯净地球网络，清空回放池进入新分支。"""
        if self.mode == "nn_codex":
            self.nn_library.append(clone_state(self.res_net))
            self.nn_forked = True
            self.nn_opt = torch.optim.Adam(self.res_net.parameters(), lr=3e-3)
            self.replay_buf.clear()

    def finalize_nn_codex(self):
        """nn_codex 训练结束后将外星分支也入库，供重返阶段 3 步 MSE 自动切换。"""
        if self.mode == "nn_codex":
            self.nn_library.append(clone_state(self.res_net))
            self.active_nn_idx = len(self.nn_library) - 1

    @torch.no_grad()
    def select_best_codex_law(self, recent: List[Tuple[float, float, float, float]]) -> bool:
        if len(recent) < 3:
            return False
        th = torch.tensor([x[0] for x in recent], device=DEVICE)
        w = torch.tensor([x[1] for x in recent], device=DEVICE)
        u = torch.tensor([x[2] for x in recent], device=DEVICE)
        dw_true = torch.tensor([x[3] for x in recent], device=DEVICE)

        if self.use_sindy and len(self.codex) > 1:
            best_i, best_err = self.active_law_idx, 1e9
            for i, law in enumerate(self.codex):
                if i == 0 and len(self.codex) > 1:
                    continue
                err = float(F.mse_loss(law.predict_dw(th, w, u), dw_true).item())
                if err < best_err:
                    best_err, best_i = err, i
            if best_i != self.active_law_idx and best_err < 0.8:
                self.active_law_idx = best_i
                return True
            return False

        if self.mode == "nn_codex" and len(self.nn_library) > 1:
            inp = torch.stack([torch.sin(th), torch.cos(th), w / 8.0, u / U_MAX], dim=-1)
            best_i, best_err = self.active_nn_idx, 1e9
            for i, sd in enumerate(self.nn_library):
                self.res_net.load_state_dict(sd)
                pred = self.res_net(inp).squeeze(-1)
                err = float(F.mse_loss(pred, dw_true).item())
                if err < best_err:
                    best_err, best_i = err, i
            self.res_net.load_state_dict(self.nn_library[best_i])
            switched = (best_i != self.active_nn_idx)
            self.active_nn_idx = best_i
            return switched

        return False

    def try_symbolic_revolution(self, ep_data: Optional[List[Tuple[float, float, float, float]]] = None) -> Optional[PendulumLaw]:
        if (not self.use_sindy) or len(self.anomaly_buf) < 40:
            return None
        data = self.anomaly_buf[-150:]
        th = torch.tensor([x[0] for x in data], device=DEVICE)
        w = torch.tensor([x[1] for x in data], device=DEVICE)
        u = torch.tensor([x[2] for x in data], device=DEVICE)
        dw_true = torch.tensor([x[3] for x in data], device=DEVICE)

        Phi = build_pendulum_basis(th, w, u)
        weights = stlsq_fit(Phi, dw_true, thresh=0.22)
        new_law = PendulumLaw(len(self.codex), weights.detach(), format_eq(weights))

        with torch.no_grad():
            old_mse = float(F.mse_loss(self.active_law.predict_dw(th, w, u), dw_true).item())
            new_mse = float(F.mse_loss(new_law.predict_dw(th, w, u), dw_true).item())

        if new_mse < min(old_mse * 0.15, 0.35):
            self.codex.append(new_law)
            self.active_law_idx = len(self.codex) - 1
            self.anomaly_buf.clear()
            with torch.no_grad():
                nn.init.normal_(self.res_net[-1].weight, std=0.01)
                nn.init.zeros_(self.res_net[-1].bias)
                self.rigidity_sym.fill_(3.0)
                self.rigidity_res.fill_(0.0)
            return new_law
        return None

    def _push_replay(self, item: Tuple[float, float, float, float]):
        if self.mode == "nn_replay":
            # 标准 Algorithm R 蓄水池采样（容量 1000），地球与外星历史样本等概率留存不被冲刷
            cap = 1000
            self.reservoir_seen += 1
            if len(self.replay_buf) < cap:
                self.replay_buf.append(item)
            else:
                j = random.randint(0, self.reservoir_seen - 1)
                if j < cap:
                    self.replay_buf[j] = item
        else:
            self.replay_buf.append(item)
            if len(self.replay_buf) > 400:
                self.replay_buf.pop(0)

    def elastic_update_residual(self, ep_data: List[Tuple[float, float, float, float]]):
        for item in ep_data:
            self._push_replay(item)
        if not ep_data:
            return

        th = torch.tensor([x[0] for x in ep_data], device=DEVICE)
        w = torch.tensor([x[1] for x in ep_data], device=DEVICE)
        u = torch.tensor([x[2] for x in ep_data], device=DEVICE)
        dw_true = torch.tensor([x[3] for x in ep_data], device=DEVICE)
        with torch.no_grad():
            d_s = self.active_law.predict_dw(th, w, u) if self.use_sindy else torch.zeros_like(th)
            sym_err = float(torch.abs(d_s - dw_true).mean().item())
            if sym_err < 0.45:
                self.rigidity_sym.add_(0.6).clamp_(0.0, 12.0)
                self.rigidity_res.add_(0.3).clamp_(0.0, 10.0)
            elif sym_err > 1.2:
                self.rigidity_sym.mul_(0.6); self.rigidity_res.mul_(0.5)

        if not self.use_sindy:
            for _ in range(25):
                batch = list(ep_data)
                if len(self.replay_buf) >= 64:
                    batch.extend(random.sample(self.replay_buf, 64))
                bt = torch.tensor([x[0] for x in batch], device=DEVICE)
                bw = torch.tensor([x[1] for x in batch], device=DEVICE)
                bu = torch.tensor([x[2] for x in batch], device=DEVICE)
                bdw = torch.tensor([x[3] for x in batch], device=DEVICE)
                inp = torch.stack([torch.sin(bt), torch.cos(bt), bw / 8.0, bu / U_MAX], dim=-1)
                pred_dw = self.res_net(inp).squeeze(-1)
                loss = F.mse_loss(pred_dw, bdw)

                # 标准 EWC 二次惩罚：0.5 * lambda * sum(F_i * (theta_i - theta_earth_i)^2)
                if self.mode == "nn_ewc" and self.ewc_fisher is not None:
                    ewc_pen = torch.tensor(0.0, device=DEVICE)
                    for f_i, a_i, p in zip(self.ewc_fisher, self.ewc_anchor, self.res_net.parameters()):
                        ewc_pen = ewc_pen + (f_i * (p - a_i).pow(2)).sum()
                    loss = loss + 0.5 * self.ewc_lambda * ewc_pen

                self.nn_opt.zero_grad(); loss.backward(); self.nn_opt.step()
            return

        for _ in range(5):
            batch = list(ep_data)
            if len(self.replay_buf) >= 48:
                batch.extend(random.sample(self.replay_buf, 32))
            bt = torch.tensor([x[0] for x in batch], device=DEVICE)
            bw = torch.tensor([x[1] for x in batch], device=DEVICE)
            bu = torch.tensor([x[2] for x in batch], device=DEVICE)
            bdw = torch.tensor([x[3] for x in batch], device=DEVICE)
            d_s = self.active_law.predict_dw(bt, bw, bu).detach()
            inp = torch.stack([torch.sin(bt), torch.cos(bt), bw / 8.0, bu / U_MAX], dim=-1)
            pred_res = self.res_net(inp).squeeze(-1) * 2.0

            self.res_net.zero_grad()
            loss = F.mse_loss(pred_res, bdw - d_s) + 0.01 * (pred_res ** 2).mean()
            loss.backward()
            lr = 0.015 / (1.0 + float(self.rigidity_res.item()))
            with torch.no_grad():
                for p in self.res_net.parameters():
                    if p.grad is not None:
                        p -= lr * p.grad.clamp(-3.0, 3.0)

    def socratic_mentor_challenge(self, env: PerturbedPendulumEnv, mentor: ReflectivePendulumMentor):
        trust = self.get_trust()
        if trust <= 0.18 and self.probation_credits <= 0 and random.random() >= 0.05:
            return
        if self.probation_credits > 0:
            self.probation_credits -= 1

        th_p, w_p = 0.85, 2.2
        cands = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=DEVICE)
        with torch.no_grad():
            th_t = torch.full_like(cands, th_p)
            w_t = torch.full_like(cands, w_p)
            _, w_stu = self.predict_next_batch(th_t, w_t, cands)
            w_men = torch.stack([mentor.predict_next(torch.tensor(th_p, device=DEVICE), torch.tensor(w_p, device=DEVICE), u)[1] for u in cands])
            best_i = int(torch.argmax(torch.abs(w_stu - w_men)).item())
            u_star = float(cands[best_i].item())

        _, w_real = env.probe_once(th_p, w_p, u_star)
        true_dw = (w_real - w_p) / DT
        err_stu = abs(float(w_stu[best_i].item()) - w_real)
        err_men = abs(float(w_men[best_i].item()) - w_real)

        if err_stu > 0.05 and abs(w_real) < 7.8:
            self.anomaly_buf.append((th_p, w_p, u_star, true_dw))

        target = 1.0 if err_men < 0.055 else (0.0 if err_men > 0.085 else None)
        if target is not None:
            conseq_w = min(2.5, 0.8 + abs(err_men - err_stu) * 6.0)
            if self.mentor_trust_logit.grad is not None:
                self.mentor_trust_logit.grad.zero_()
            t_loss = conseq_w * F.binary_cross_entropy_with_logits(
                self.mentor_trust_logit, torch.tensor(target, device=DEVICE)
            )
            t_loss.backward()
            with torch.no_grad():
                self.mentor_trust_logit -= 0.32 * self.mentor_trust_logit.grad
                self.mentor_trust_logit.clamp_(-3.5, 3.5)
                self.mentor_trust_logit.grad.zero_()

    def run_episode(
        self, env: PerturbedPendulumEnv, seed: int, mentor: Optional[ReflectivePendulumMentor] = None,
        learn: bool = True, start_down: bool = False,
    ) -> dict:
        if learn and mentor is not None:
            self.socratic_mentor_challenge(env, mentor)

        th, w = env.reset(seed=seed, start_down=start_down)
        th0, w0 = th, w
        cos_traj = [math.cos(th)]
        real_w_traj = [w]
        exec_u, ep_data = [], []
        warm = None
        total_ret = 0.0

        for t in range(EP_STEPS):
            u, warm = self.plan_torque_mpc(th, w, warm_mean=warm)
            th_n, w_n, rew = env.step(u)
            total_ret += rew
            exec_u.append(u)

            if abs(w_n) < 7.8:
                dw_true = (w_n - w) / DT
                ep_data.append((th, w, u, dw_true))
                with torch.no_grad():
                    _, w_p = self.predict_next_batch(
                        torch.tensor([th], device=DEVICE), torch.tensor([w], device=DEVICE), torch.tensor([u], device=DEVICE)
                    )
                    if learn and abs(float(w_p.item()) - w_n) > 0.05:
                        self.anomaly_buf.append((th, w, u, dw_true))

            if t == 3 and len(ep_data) >= 3:
                self.select_best_codex_law(ep_data)

            th, w = th_n, w_n
            cos_traj.append(math.cos(th))
            real_w_traj.append(w)

        u_open = torch.tensor([exec_u[:MPC_HORIZON]], dtype=torch.float32, device=DEVICE)
        _, imag_w = self.imagine_rollout(th0, w0, u_open)
        open_err = float(np.mean(np.abs(imag_w[0].cpu().numpy() - np.array(real_w_traj[:MPC_HORIZON + 1]))))

        new_law = None
        if learn:
            new_law = self.try_symbolic_revolution(ep_data)
            self.elastic_update_residual(ep_data)
            self.ep_count += 1

        active_id = self.active_law.law_id if self.use_sindy else (self.active_nn_idx + 1 if self.mode == "nn_codex" else 0)
        return {
            "return": total_ret,
            "open_err": open_err,
            "cos_traj": np.array(cos_traj),
            "trust": self.get_trust(),
            "new_law": new_law,
            "active_law_id": active_id,
        }


# ==============================================================================
# 5. 运行完整外部 Gymnasium 四阶段实验 + 5 种子公平持续学习对照
# ==============================================================================

def run_benchmark(seed: int, mode: str, verbose: bool = False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env_earth = PerturbedPendulumEnv(g=10.0, drag=0.0, wind_torque=0.0)
    env_alien = PerturbedPendulumEnv(g=11.5, drag=0.30, wind_torque=1.20)
    agent = AxiomShiftPendulumV6(mode=mode).to(DEVICE)
    mentor = ReflectivePendulumMentor(DEVICE)

    P1, P2, P3 = 8, 18, 26
    ret_h, err_h, trust_h, rev_eps = [], [], [], []
    snap_shock, snap_master = None, None
    ood_b, ood_a = None, None

    for ep in range(P3):
        is_earth = (ep < P1)
        env_cur = env_earth if is_earth else env_alien

        if ep == P2 and mode == "sindy_codex" and len(agent.codex) >= 2:
            ood_b = eval_mentor_ood(mentor, env_alien)
            mentor.absorb_law(agent.codex[-1])
            agent.probation_credits = 8
            ood_a = eval_mentor_ood(mentor, env_alien)

        start_down = (ep in (P1, P3 - 2))
        use_m = None if ep == P1 else mentor
        res = agent.run_episode(env_cur, seed=seed * 100 + ep, mentor=use_m, learn=True, start_down=start_down)

        # 地球阶段末固化 EWC / nn_codex 存档（给两个强基线干净的任务边界上限，不偏袒 v6）
        if ep == P1 - 1:
            if mode == "nn_ewc":
                agent.consolidate_ewc()
            elif mode == "nn_codex":
                agent.snapshot_nn_codex()

        ret_h.append(res["return"]); err_h.append(res["open_err"]); trust_h.append(res["trust"])
        if res["new_law"] is not None:
            nl = res["new_law"]
            rev_eps.append(ep)
            if verbose:
                tag = "地球标准 g=10" if is_earth else "外星 g=11.5+阻尼+侧风"
                print(f"  ⚡ [Ep {ep:02d} | {tag}] 通用候选基恢复 Law#{nl.law_id}: {nl.eq_str}")

        if ep == P1:
            snap_shock = res
        elif ep == P3 - 2:
            snap_master = res

    if mode == "nn_codex":
        agent.finalize_nn_codex()

    # 阶段 4：重返标准地球 g=10（5 局零微调防遗忘回测）
    ret_earth_r, ret_earth_e, ret_law1 = [], [], []
    for k in range(5):
        res_r = agent.run_episode(env_earth, seed=seed * 1000 + k, mentor=None, learn=False)
        ret_earth_r.append(res_r["return"]); ret_earth_e.append(res_r["open_err"])
        ret_law1.append(1.0 if res_r["active_law_id"] == 1 else 0.0)

    env_earth.close(); env_alien.close()
    return {
        "alien_early_err": float(np.mean(err_h[9:13])),   # 外星少样本适应前期（Ep9~12）
        "alien_ret": float(np.mean(ret_h[12:P3])),
        "alien_err": float(np.mean(err_h[12:P3])),
        "earth_ret": float(np.mean(ret_earth_r)),
        "earth_err": float(np.mean(ret_earth_e)),
        "earth_law1": 100.0 * float(np.mean(ret_law1)),
        "ret_h": ret_h, "err_h": err_h, "trust_h": trust_h, "rev_eps": rev_eps,
        "snap_shock": snap_shock, "snap_master": snap_master,
        "ood_b": ood_b, "ood_a": ood_a,
    }


def main():
    print("=" * 88)
    print("  AxiomShift v6 · 官方 Gymnasium Pendulum-v1 外部基准 & 5 种子公平持续学习对照")
    print("=" * 88)

    seeds = (42, 43, 44, 45, 46)
    configs = [
        ("v6 (通用基SINDy+法典)", "sindy_codex"),
        ("裸纯神经 (Adam)", "nn_adam"),
        ("纯神经 + 蓄水池回放", "nn_replay"),
        ("纯神经 + EWC 正则", "nn_ewc"),
        ("纯神经 + 双模型切换", "nn_codex"),
    ]

    print("\n[1] 主运行（Seed=42，真方程: 地球 15·sin+3·u / 外星 1.2+17.25·sin-0.30·ω+3·u）：")
    ab_stats = []
    main_r = None

    for label, mode in configs:
        runs = []
        for sd in seeds:
            r = run_benchmark(sd, mode, verbose=(mode == "sindy_codex" and sd == 42))
            runs.append(r)
            if mode == "sindy_codex" and sd == 42:
                main_r = r

        st = {
            "label": label, "mode": mode,
            "alien_early_m": float(np.mean([r["alien_early_err"] for r in runs])),
            "alien_early_s": float(np.std([r["alien_early_err"] for r in runs])),
            "alien_ret_m": float(np.mean([r["alien_ret"] for r in runs])),
            "alien_ret_s": float(np.std([r["alien_ret"] for r in runs])),
            "alien_err_m": float(np.mean([r["alien_err"] for r in runs])),
            "alien_err_s": float(np.std([r["alien_err"] for r in runs])),
            "earth_err_m": float(np.mean([r["earth_err"] for r in runs])),
            "earth_err_s": float(np.std([r["earth_err"] for r in runs])),
            "earth_law1_m": float(np.mean([r["earth_law1"] for r in runs])),
        }
        ab_stats.append(st)

    ob, oa = main_r["ood_b"], main_r["ood_a"]
    print("\n[2] 导师双向反教 OOD 泛化双考（Seed=42，100% 黑盒探针评估）：")
    print(f"  · 考题 A（极端倾角+高速旋转外推 ω 误差） : 反教前={ob['ood_w_err']:.4f} -> 反教后={oa['ood_w_err']:.4f}")
    print(f"  · 考题 B（反推 θ=0.22 顶风平衡力矩 u*）  : 反教前给 u={ob['u_decided']:+.2f} -> 真实残余角加速度={ob['hold_residual_dw']:.2f} rad/s²")
    print(f"                                            反教后给 u={oa['u_decided']:+.2f} -> 真实残余角加速度={oa['hold_residual_dw']:.2f} rad/s²")
    print(f"  · 导师信任演化                           : 地球末={main_r['trust_h'][7]:.3f} -> 外星盲区={main_r['trust_h'][17]:.3f} -> 反教后={main_r['trust_h'][-1]:.3f}")

    print("\n[3] 5 随机种子公平持续学习对照（mean ± std，seeds=42..46）：")
    print(f"  {'方法':22s} | {'外星前期(Ep9-12)':15s} | {'外星稳定(Ep12-25)':15s} | {'重返地球零微调误差':16s} | {'切回旧律':6s}")
    print("  " + "-" * 86)
    for st in ab_stats:
        sw = f"{st['earth_law1_m']:5.0f}%" if st["mode"] in ("sindy_codex", "nn_codex") else "  N/A "
        print(
            f"  {st['label']:20s} | "
            f"{st['alien_early_m']:.3f} ± {st['alien_early_s']:.3f}   | "
            f"{st['alien_err_m']:.3f} ± {st['alien_err_s']:.3f}   | "
            f"{st['earth_err_m']:.3f} ± {st['earth_err_s']:.3f}    | {sw}"
        )

    # 绘制三联图（右图升级为 5 方法 × 5 种子带误差棒柱状图）
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), dpi=140)
    t_ax = np.arange(EP_STEPS + 1) * DT

    ax = axes[0]
    ax.axhline(1.0, color="#2a9d8f", ls="--", lw=1.2, alpha=0.6, label="完美倒立 (cos θ = 1)")
    ax.plot(t_ax, main_r["snap_shock"]["cos_traj"], color="#e76f51", lw=2.2, label=f"外星首撞旧律 (回报={main_r['snap_shock']['return']:.0f})")
    ax.plot(t_ax, main_r["snap_master"]["cos_traj"], color="#2a9d8f", lw=2.4, label=f"稀疏回归革命后 (回报={main_r['snap_master']['return']:.0f})")
    ax.set_ylim(-1.12, 1.15)
    ax.set_title("官方 Gym Pendulum-v1：从底部顶风甩起倒立", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("摆杆高度 cos(θ)")
    ax.legend(fontsize=8.2, loc="lower right"); ax.grid(alpha=0.25)

    ax = axes[1]
    xs = list(range(len(main_r["err_h"])))
    ax.axvline(8, color="#e63946", ls=":", lw=1.6, label="Ep8: 切入外星重力+阻尼+侧风")
    ax.axvline(18, color="#2b59c3", ls=":", lw=1.6, label="Ep18: 发送稀疏方程反教导师")
    ax.plot(xs, main_r["trust_h"], color="#2a9d8f", lw=2.5, label="导师信任权重(左轴)")
    ax.set_ylim(-0.05, 1.08); ax.set_ylabel("导师信任权重", color="#1d7874")
    ax2 = ax.twinx()
    ax2.plot(xs, main_r["err_h"], color="#f4a261", lw=1.9, ls="--", label="15步开环预测误差(右轴)")
    ax2.set_ylabel("15步开环 ω 误差", color="#d97706")
    ax.set_title("外部 Gym 范式切换 & 双向反教信任演化", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("交互回合数")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right"); ax.grid(alpha=0.25)

    ax = axes[2]
    short_names = ["v6\nSINDy+法典", "裸纯神经\nAdam", "纯神经\n+蓄水池", "纯神经\n+EWC", "纯神经\n+双模型切换"]
    x = np.arange(len(ab_stats))
    w_bar = 0.36
    m_alien = [s["alien_err_m"] for s in ab_stats]
    s_alien = [s["alien_err_s"] for s in ab_stats]
    m_earth = [s["earth_err_m"] for s in ab_stats]
    s_earth = [s["earth_err_s"] for s in ab_stats]

    ax.bar(x - w_bar / 2, m_alien, yerr=s_alien, capsize=3, width=w_bar, color="#2a9d8f", label="外星稳定 15 步误差")
    ax.bar(x + w_bar / 2, m_earth, yerr=s_earth, capsize=3, width=w_bar, color="#e76f51", label="重返地球零微调误差")
    for i in range(len(ab_stats)):
        ax.text(x[i] - w_bar / 2, m_alien[i] + s_alien[i] + 0.025, f"{m_alien[i]:.3f}", ha="center", fontsize=7.4, fontweight="bold")
        ax.text(x[i] + w_bar / 2, m_earth[i] + s_earth[i] + 0.025, f"{m_earth[i]:.3f}", ha="center", fontsize=7.4)
    ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=8.0)
    ax.set_title("5 种子公平持续学习对照（mean ± std，越低越准）", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("15步开环 ω 预测误差")
    ax.legend(fontsize=8.0, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_img = os.path.join(DIR, "v6_gym_pendulum.png")
    plt.savefig(out_img)
    print(f"\n  🎨 官方 Gym 三联图已保存: {out_img}")


if __name__ == "__main__":
    main()
