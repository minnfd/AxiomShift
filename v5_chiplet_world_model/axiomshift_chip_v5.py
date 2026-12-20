"""
axiomshift_chip_v5.py
「AxiomShift v5（磐律 / 原识）」芯片热-力-电多物理场世界模型
核心特性：SINDy 稀疏符号公式发现 + 全软弹性残差 + CEM-MPC 脑内调功规划 + 双向物理接地苏格拉底导师

使用方式：
  · 快速本地/Colab 验证（模拟可反思 LLM 导师，约 10 秒）:
      python axiomshift_chip_v5.py
  · Colab T4 接入真实 Qwen2.5-3B-Instruct 导师（约 1~2 分钟）:
      python axiomshift_chip_v5.py --real-qwen
"""

import argparse
import glob
import json
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 自动加载中文字体（兼容 Colab Linux 与本地 Windows/macOS）
for _fp in glob.glob("/usr/share/fonts/**/NotoSansCJK*.ttc", recursive=True):
    font_manager.fontManager.addfont(_fp)
    plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=_fp).get_name(), "DejaVu Sans"]
    break
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# 物理常量与安全红线
DT = 0.25             # 单步时间步长 (s)
HORIZON = 16          # 单回合推演窗口 (4.0s 快速热-力瞬态)
T_AMB = 25.0          # 环境温度 (°C)
T_CRIT = 105.0        # 结温烧芯红线 (°C) -> theta_crit = 0.80
SIGMA_CRIT = 75.0     # 微凸块热机械疲劳红线 (MPa) -> sigma_norm = 0.75
THETA_CRIT = (T_CRIT - T_AMB) / 100.0
SIGMA_CRIT_N = SIGMA_CRIT / 100.0
P_MIN, P_MAX = 0.20, 2.30


def leakage_fn(theta: torch.Tensor) -> torch.Tensor:
    """亚阈值高温指数漏电项：60°C (theta=0.35) 以下静默，高温急剧正反馈"""
    return torch.exp(2.6 * F.relu(theta - 0.35)) - 1.0


# ==============================================================================
# 1. 双芯粒热-力-电多物理场仿真沙盘
# ==============================================================================

@dataclass
class ChipSpec:
    ep_id: int
    era: int          # 1=经典平面线性封装, 2=3D高密度堆叠(突发漏电热失控+翘曲应力)
    c1: float         # Die1 功率-温升系数
    c2: float         # Die2 功率-温升系数
    g1: float         # Die1 对散热器冷却率
    g2: float         # Die2 对散热器冷却率
    g12: float        # 双芯粒间热串扰耦合系数
    leak1: float      # Die1 高温漏电正反馈系数 (Era1=0, Era2>0)
    leak2: float      # Die2 高温漏电正反馈系数 (Era1=0, Era2>0)
    k_cte: float      # 平均温升引起的 CTE 热失配应力系数
    k_grad: float     # 芯粒间温差引起的 3D 翘曲剪切应力系数
    tau_s: float      # 应力弛豫时间常数 (s)


class ChipletMultiphysicsEnv:
    def __init__(self, device: torch.device):
        self.device = device

    def sample_chip(self, ep_id: int, era: int) -> ChipSpec:
        # 加入轻微制造工艺波动 (±3%)，贴近真实硅片离散性
        jit = lambda val, pct=0.03: val * random.uniform(1.0 - pct, 1.0 + pct)
        if era == 1:
            return ChipSpec(
                ep_id=ep_id, era=1,
                c1=jit(0.28), c2=jit(0.25),
                g1=jit(0.70), g2=jit(0.65),
                g12=jit(0.18),
                leak1=0.0, leak2=0.0,
                k_cte=jit(0.55), k_grad=jit(0.35), tau_s=0.50,
            )
        return ChipSpec(
            ep_id=ep_id, era=2,
            c1=jit(0.28), c2=jit(0.25),
            g1=jit(0.70), g2=jit(0.65),
            g12=jit(0.34),         # 3D 堆叠热串扰近乎翻倍
            leak1=jit(0.115),      # 先进节点高温指数漏电热失控
            leak2=jit(0.095),
            k_cte=jit(0.55),
            k_grad=jit(1.35),      # 异质混合键合界面温差翘曲应力暴涨
            tau_s=0.50,
        )

    def reset_state(self) -> torch.Tensor:
        """初始工作点：约 40°C / 38°C，低应力 10 MPa"""
        return torch.tensor([
            random.uniform(0.13, 0.17),
            random.uniform(0.11, 0.15),
            random.uniform(0.08, 0.12),
        ], dtype=torch.float32, device=self.device)

    def real_step(self, state: torch.Tensor, action: torch.Tensor, spec: ChipSpec, noisy: bool = True) -> torch.Tensor:
        """
        真实物理世界单步演化：
          state = [theta1, theta2, sigma_norm], action = [P1, P2]
        """
        th1, th2, sig = state[0], state[1], state[2]
        p1, p2 = action[0].clamp(P_MIN, P_MAX), action[1].clamp(P_MIN, P_MAX)

        dth1 = spec.c1 * p1 - spec.g1 * th1 + spec.g12 * (th2 - th1) + spec.leak1 * leakage_fn(th1)
        dth2 = spec.c2 * p2 - spec.g2 * th2 + spec.g12 * (th1 - th2) + spec.leak2 * leakage_fn(th2)

        sig_eq = spec.k_cte * 0.5 * (th1 + th2) + spec.k_grad * torch.abs(th1 - th2)
        dsig = (sig_eq - sig) / spec.tau_s

        nxt = torch.stack([th1 + dth1 * DT, th2 + dth2 * DT, sig + dsig * DT])
        if noisy:
            nxt = nxt + torch.randn_like(nxt) * 0.0025
        # 物理熔断限幅（165°C / 145 MPa），防止烧芯回合出现数值溢出
        return torch.stack([
            nxt[0].clamp(0.0, 1.40),
            nxt[1].clamp(0.0, 1.40),
            nxt[2].clamp(0.0, 1.45),
        ])


# ==============================================================================
# 2. 稀疏符号回归引擎（SINDy / STLSQ）与多范式符号法典
# ==============================================================================

THERMAL1_NAMES = ["1", "P1", "P2", "θ1", "(θ2-θ1)", "leak(θ1)", "P1·θ1"]
THERMAL2_NAMES = ["1", "P2", "P1", "θ2", "(θ1-θ2)", "leak(θ2)", "P2·θ2"]
STRESS_NAMES = ["1", "θ_avg", "|θ1-θ2|", "σ", "θ1·θ2"]


def build_thermal_basis(th_self: torch.Tensor, th_other: torch.Tensor, p_self: torch.Tensor, p_other: torch.Tensor) -> torch.Tensor:
    ones = torch.zeros_like(th_self)
    return torch.stack([
        ones, p_self, p_other, th_self, th_other - th_self, leakage_fn(th_self), p_self * th_self
    ], dim=-1)


def build_stress_basis(th1: torch.Tensor, th2: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
    ones = torch.zeros_like(th1)
    return torch.stack([
        ones, 0.5 * (th1 + th2), torch.abs(th1 - th2), sig, th1 * th2
    ], dim=-1)


def stlsq_fit(Phi: torch.Tensor, y: torch.Tensor, thresh: float = 0.045, ridge: float = 1e-4, n_iter: int = 8) -> torch.Tensor:
    """顺序阈值岭回归（Sequential Thresholded Least Squares, SINDy 核心算法）"""
    dev = Phi.device
    d = Phi.shape[1]
    eye = torch.eye(d, device=dev)
    A = Phi.T @ Phi + ridge * eye
    b = Phi.T @ y
    w = torch.linalg.solve(A, b)

    for _ in range(n_iter):
        active = torch.abs(w) >= thresh
        if active.sum() == 0:
            break
        w_new = torch.zeros_like(w)
        Phi_a = Phi[:, active]
        A_a = Phi_a.T @ Phi_a + ridge * torch.eye(int(active.sum().item()), device=dev)
        w_new[active] = torch.linalg.solve(A_a, Phi_a.T @ y)
        w = w_new
    return w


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
    w_th1: torch.Tensor    # [7]
    w_th2: torch.Tensor    # [7]
    w_sig: torch.Tensor    # [5]
    eq_th1: str
    eq_th2: str
    eq_sig: str

    def predict_deriv(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """批量或单步符号动力学导数计算"""
        single = (state.dim() == 1)
        if single:
            state, action = state.unsqueeze(0), action.unsqueeze(0)
        th1, th2, sig = state[:, 0], state[:, 1], state[:, 2]
        p1, p2 = action[:, 0], action[:, 1]
        d1 = build_thermal_basis(th1, th2, p1, p2) @ self.w_th1
        d2 = build_thermal_basis(th2, th1, p2, p1) @ self.w_th2
        ds = build_stress_basis(th1, th2, sig) @ self.w_sig
        out = torch.stack([d1, d2, ds], dim=-1)
        return out[0] if single else out

    def to_evidence_card(self) -> str:
        """将模型亲手发现的符号公式翻译为可供外部 LLM 导师阅读的物理证据卡片"""
        return (
            f"【实证发现物理规律 Law#{self.law_id}】\n"
            f"1) {self.eq_th1}\n"
            f"2) {self.eq_th2}\n"
            f"3) {self.eq_sig}\n"
            f"其中 leak(θ)=exp(2.6*max(0, θ-0.35))-1，θ=(T-25)/100，σ=应力/100。"
        )


# ==============================================================================
# 3. 双向物理接地导师接口（支持模拟导师 & 真实 Qwen2.5-3B-Instruct 一键切换）
# ==============================================================================

class ChipMentorBase:
    def __init__(self, device: torch.device):
        self.device = device
        self.grounded_evidence: Optional[str] = None
        self.cache: Dict[int, Tuple[Dict[str, float], str]] = {}

    def receive_grounded_evidence(self, evidence_card: str):
        """双向接地：接收 AxiomShift 通过 SINDy 推导出的符号公式证据"""
        self.grounded_evidence = evidence_card

    def get_hypothesis(self, ep_id: int) -> Tuple[Dict[str, float], str]:
        raise NotImplementedError

    def predict_step(self, state: torch.Tensor, action: torch.Tensor, ep_id: int) -> torch.Tensor:
        if ep_id not in self.cache:
            self.cache[ep_id] = self.get_hypothesis(ep_id)
        h, _ = self.cache[ep_id]
        th1, th2, sig = state[0], state[1], state[2]
        p1, p2 = action[0], action[1]
        dth1 = h["c1"] * p1 - h["g1"] * th1 + h["g12"] * (th2 - th1) + h["leak1"] * leakage_fn(th1)
        dth2 = h["c2"] * p2 - h["g2"] * th2 + h["g12"] * (th1 - th2) + h["leak2"] * leakage_fn(th2)
        dsig = h["s_cte"] * 0.5 * (th1 + th2) + h["s_grad"] * torch.abs(th1 - th2) - h["s_relax"] * sig
        return torch.stack([th1 + dth1 * DT, th2 + dth2 * DT, sig + dsig * DT])


class SimulatedReflectiveMentor(ChipMentorBase):
    """快速验证用导师：默认只懂平面教科书线性热律；收到符号证据卡片后解析公式并反思修正"""

    def get_hypothesis(self, ep_id: int) -> Tuple[Dict[str, float], str]:
        # 基础平面教科书先验（不懂 3D 漏电与翘曲）
        h = {
            "c1": 0.28, "c2": 0.25, "g1": 0.70, "g2": 0.65,
            "g12": 0.18, "leak1": 0.0, "leak2": 0.0,
            "s_cte": 1.10, "s_grad": 0.70, "s_relax": 2.00,
        }
        if self.grounded_evidence is None:
            return h, "教科书线性常识: leak=0, g12=0.18, s_grad=0.70"

        # 读懂学生发来的符号公式证据并更新参数（附带少量阅读误差模拟真实推理）
        ev = self.grounded_evidence
        def _grab(pattern: str, default: float) -> float:
            m = re.search(pattern, ev)
            return float(m.group(1)) if m else default

        h["g12"] = _grab(r"([\d.]+)·\(θ2-θ1\)", h["g12"])
        h["leak1"] = _grab(r"([\d.]+)·leak\(θ1\)", h["leak1"])
        h["leak2"] = _grab(r"([\d.]+)·leak\(θ2\)", h["leak2"])
        h["s_grad"] = _grab(r"([\d.]+)·\|θ1-θ2\|", h["s_grad"])
        return h, f"已吸收符号证据修正: g12={h['g12']:.2f}, leak1={h['leak1']:.3f}, s_grad={h['s_grad']:.2f}"


class RealQwenChipMentor(ChipMentorBase):
    """Colab T4 真实 Qwen2.5-3B-Instruct 导师：零泄密推理 + 阅读 SINDy 符号证据反思翻盘"""

    def __init__(self, device: torch.device, model_id: str = "Qwen/Qwen2.5-3B-Instruct"):
        super().__init__(device)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"⏳ 正在加载真实芯片物理导师: {model_id} ...")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto"
        )
        self.llm.eval()
        print(f"✅ 大模型加载完成 ({time.time() - t0:.1f}s)")
        self.parse_ok, self.parse_total = 0, 0

    def get_hypothesis(self, ep_id: int) -> Tuple[Dict[str, float], str]:
        base_h = {
            "c1": 0.28, "c2": 0.25, "g1": 0.70, "g2": 0.65,
            "g12": 0.18, "leak1": 0.0, "leak2": 0.0,
            "s_cte": 1.10, "s_grad": 0.70, "s_relax": 2.00,
        }
        sys_msg = (
            "你是芯片热-力-电多物理场设计导师。请严格依据当前提供的物理依据，输出双芯粒动力学参数 JSON，"
            "必须包含且仅包含这 10 个正数键：c1, c2, g1, g2, g12, leak1, leak2, s_cte, s_grad, s_relax。"
            "只输出一行合法JSON，不要任何多余文字。"
        )
        if self.grounded_evidence is None:
            usr_msg = (
                f"第 {ep_id} 轮测试：目前仅有经典平面线性封装设计手册（c1=0.28, c2=0.25, g1=0.70, g2=0.65, "
                f"g12=0.18, leak1=0.0, leak2=0.0, s_cte=1.10, s_grad=0.70, s_relax=2.00），暂无异常实测证据。请输出 JSON："
            )
        else:
            usr_msg = (
                f"第 {ep_id} 轮测试：实验团队刚通过真实硅片数据用稀疏符号回归推导出最新动力学方程：\n"
                f"{self.grounded_evidence}\n"
                f"请严格按变量名提取 10 个正数参数：c1是P1的系数，g1是θ1负系数的绝对值，g12是(θ2-θ1)的系数，leak1是leak(θ1)的系数；c2是P2的系数，g2是θ2负系数的绝对值，leak2是leak(θ2)的系数；s_cte是θ_avg的系数，s_grad是|θ1-θ2|的系数，s_relax是σ负系数的绝对值。忽略常数项1与其他交叉项，只输出一行合法JSON："
            )

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.llm.device)
        with torch.no_grad():
            out_ids = self.llm.generate(
                **inputs, max_new_tokens=128, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        self.parse_total += 1
        m = re.search(r"\{.*?\}", raw, re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                for k in base_h:
                    if k in data:
                        base_h[k] = float(np.clip(abs(float(data[k])), 0.0, 4.0))
                self.parse_ok += 1
            except Exception:
                pass
        return base_h, raw.replace("\n", " ")


# ==============================================================================
# 4. AxiomShift v5 世界模型本体（符号法典 + 弹性残差 + CEM-MPC + 双向苏格拉底）
# ==============================================================================

class AxiomShiftChipV5(nn.Module):
    def __init__(self):
        super().__init__()
        # 全软可微残差通路（补足符号定律未覆盖的细微偏差，零只读锁）
        self.res_net = nn.Sequential(
            nn.Linear(5, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 3)
        )
        nn.init.normal_(self.res_net[-1].weight, std=0.01)
        nn.init.zeros_(self.res_net[-1].bias)

        # 连续弹性刚度 Omega（符号层刚度 & 残差层刚度）
        self.register_buffer("rigidity_sym", torch.tensor(0.0))
        self.register_buffer("rigidity_res", torch.tensor(0.0))

        # 导师信任权重（从 0.50 起步）
        self.mentor_trust_logit = nn.Parameter(torch.tensor(0.0))

        # 多范式符号法典：先放一条粗略的初始幼年常识，等待 SINDy 用真实数据自动发现并扩充
        self.codex: List[SymbolicLaw] = [
            SymbolicLaw(
                law_id=0,
                w_th1=torch.tensor([0.0, 0.18, 0.0, -0.45, 0.08, 0.0, 0.0], device=DEVICE),
                w_th2=torch.tensor([0.0, 0.17, 0.0, -0.44, 0.08, 0.0, 0.0], device=DEVICE),
                w_sig=torch.tensor([0.0, 0.90, 0.50, -1.60, 0.0], device=DEVICE),
                eq_th1="dθ1/dt = 0.240·P1 - 0.600·θ1 + 0.120·(θ2-θ1) [初始先验]",
                eq_th2="dθ2/dt = 0.220·P2 - 0.580·θ2 + 0.120·(θ1-θ2) [初始先验]",
                eq_sig="dσ/dt = 0.900·θ_avg + 0.500·|θ1-θ2| - 1.600·σ [初始先验]",
            )
        ]
        self.active_law_idx: int = 0
        self.probation_credits: int = 0  # 双向接地后给导师的复核试用额度

        # 异常样本池（仅收未饱和的真实轨迹，用于触发 SINDy 符号科学革命）
        self.anomaly_buf: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.replay_buf: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def get_mentor_trust(self) -> float:
        return float(torch.sigmoid(self.mentor_trust_logit).item())

    @property
    def active_law(self) -> SymbolicLaw:
        return self.codex[self.active_law_idx]

    def predict_step(self, state: torch.Tensor, action: torch.Tensor, law_idx: Optional[int] = None) -> torch.Tensor:
        single = (state.dim() == 1)
        if single:
            state, action = state.unsqueeze(0), action.unsqueeze(0)
        law = self.codex[self.active_law_idx if law_idx is None else law_idx]
        d_sym = law.predict_deriv(state, action)
        d_res = self.res_net(torch.cat([state, action], dim=-1))
        nxt = state + (d_sym + d_res) * DT
        nxt = torch.stack([
            nxt[:, 0].clamp(0.0, 1.40),
            nxt[:, 1].clamp(0.0, 1.40),
            nxt[:, 2].clamp(0.0, 1.45),
        ], dim=-1)
        return nxt[0] if single else nxt

    @torch.no_grad()
    def imagine_rollout(self, s0: torch.Tensor, acts_seq: torch.Tensor) -> torch.Tensor:
        """GPU 并行脑内放电影: acts_seq [B, H, 2] -> trajs [B, H+1, 3]"""
        B, H, _ = acts_seq.shape
        s = s0.unsqueeze(0).expand(B, 3).clone()
        traj = [s]
        for t in range(H):
            s = self.predict_step(s, acts_seq[:, t, :])
            traj.append(s)
        return torch.stack(traj, dim=1)

    @torch.no_grad()
    def plan_dvfs_in_imagination(self, s0: torch.Tensor, horizon: int = HORIZON) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        脑内规划动态调频调压（DVFS）功率曲线：
        在 105°C 结温红线与 75 MPa 焊球疲劳红线之内，最大化双芯粒总算力吞吐！
        """
        dev = s0.device
        N, elites, knots = 96, 12, 4
        mean = torch.full((knots, 2), 1.35, device=dev)
        std = torch.full((knots, 2), 0.65, device=dev)
        best_acts, best_traj = None, None

        for _ in range(4):
            k_acts = (mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(N, knots, 2, device=dev)).clamp(P_MIN, P_MAX)
            acts = F.interpolate(k_acts.transpose(1, 2), size=horizon, mode="linear", align_corners=True).transpose(1, 2)
            trajs = self.imagine_rollout(s0, acts)  # [N, H+1, 3]
            th_max = torch.maximum(trajs[:, :, 0], trajs[:, :, 1])
            sig = trajs[:, :, 2]

            # 目标 1：最大化算力吞吐（核心1算力权重 1.0，核心2带宽权重 0.85）
            throughput_reward = (acts[:, :, 0] + 0.85 * acts[:, :, 1]).mean(dim=-1)
            # 目标 2：严守 105°C 结温红线（预留 6°C 安全裕度防热失控越界）
            pen_temp = (F.relu(th_max - (THETA_CRIT - 0.06)).pow(2) * 160.0 + F.relu(th_max - THETA_CRIT).pow(2) * 800.0).sum(dim=-1)
            # 目标 3：严守 75 MPa 界面疲劳应力红线（预留 6 MPa 安全裕度）
            pen_sig = (F.relu(sig - (SIGMA_CRIT_N - 0.06)).pow(2) * 160.0 + F.relu(sig - SIGMA_CRIT_N).pow(2) * 800.0).sum(dim=-1)
            # 目标 4：功耗曲线平滑，减少热冲击
            pen_smooth = 0.05 * ((acts[:, 1:] - acts[:, :-1]) ** 2).mean(dim=(1, 2))

            total_cost = -throughput_reward + pen_temp + pen_sig + pen_smooth
            idx = torch.argsort(total_cost)
            top = k_acts[idx[:elites]]
            mean = 0.72 * top.mean(dim=0) + 0.28 * mean
            std = (0.72 * top.std(dim=0) + 0.28 * std).clamp(min=0.06)
            best_acts, best_traj = acts[idx[0]], trajs[idx[0]]

        return best_acts, best_traj

    @torch.no_grad()
    def select_best_codex_law(self, recent_transitions: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> bool:
        """零上帝视角范式切换：拿最近真实几帧检验法典里所有已发现定律，自动切到最匹配当前芯片工艺的定律"""
        if len(self.codex) <= 1 or not recent_transitions:
            return False
        sb = torch.stack([x[0] for x in recent_transitions])
        ab = torch.stack([x[1] for x in recent_transitions])
        yb = torch.stack([x[2] for x in recent_transitions])
        true_d = (yb - sb) / DT

        best_i, best_err = self.active_law_idx, 1e9
        for i, law in enumerate(self.codex):
            if i == 0 and len(self.codex) > 1:
                continue  # 跳过已被取代的初始粗糙猜想
            err = float(F.mse_loss(law.predict_deriv(sb, ab), true_d).item())
            if err < best_err:
                best_err, best_i = err, i

        if best_i != self.active_law_idx and best_err < 0.004:
            self.active_law_idx = best_i
            return True
        return False

    def try_symbolic_revolution(self) -> Optional[SymbolicLaw]:
        """
        真正的科学革命：从异常物理数据中用 SINDy (STLSQ) 自动推导出新的稀疏微分方程！
        绝不硬编码任何新系数或公式字符串！
        """
        if len(self.anomaly_buf) < 42:
            return None
        data = self.anomaly_buf[-120:]
        sb = torch.stack([x[0] for x in data])
        ab = torch.stack([x[1] for x in data])
        yb = torch.stack([x[2] for x in data])
        d_true = (yb - sb) / DT

        th1, th2, sig = sb[:, 0], sb[:, 1], sb[:, 2]
        p1, p2 = ab[:, 0], ab[:, 1]

        Phi1 = build_thermal_basis(th1, th2, p1, p2)
        Phi2 = build_thermal_basis(th2, th1, p2, p1)
        Phis = build_stress_basis(th1, th2, sig)

        w1 = stlsq_fit(Phi1, d_true[:, 0], thresh=0.060)
        w2 = stlsq_fit(Phi2, d_true[:, 1], thresh=0.060)
        ws = stlsq_fit(Phis, d_true[:, 2], thresh=0.080)

        new_law = SymbolicLaw(
            law_id=len(self.codex),
            w_th1=w1.detach(), w_th2=w2.detach(), w_sig=ws.detach(),
            eq_th1=format_equation("dθ1/dt", w1, THERMAL1_NAMES),
            eq_th2=format_equation("dθ2/dt", w2, THERMAL2_NAMES),
            eq_sig=format_equation("dσ/dt", ws, STRESS_NAMES),
        )

        # 高门槛实证验收：新推导公式必须把异常误差砍掉 80% 以上才允许升级！
        with torch.no_grad():
            old_mse = float(F.mse_loss(self.active_law.predict_deriv(sb, ab), d_true).item())
            new_mse = float(F.mse_loss(new_law.predict_deriv(sb, ab), d_true).item())

        if new_mse < min(old_mse * 0.20, 0.0025):
            self.codex.append(new_law)
            self.active_law_idx = len(self.codex) - 1
            self.anomaly_buf.clear()
            # 新符号律接管后，归零残差缓冲并平滑重塑刚度
            with torch.no_grad():
                nn.init.normal_(self.res_net[-1].weight, std=0.005)
                nn.init.zeros_(self.res_net[-1].bias)
                self.rigidity_sym.fill_(2.5)
                self.rigidity_res.fill_(0.0)
            return new_law
        return None

    def elastic_update_residual(self, transitions: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
        """全软无只读残差更新与弹性刚度演化"""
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
            sym_err = float(torch.norm(self.active_law.predict_deriv(sb, ab) - d_true, dim=-1).mean().item())
            if sym_err < 0.045:
                self.rigidity_sym.add_(0.45).clamp_(0.0, 12.0)
                self.rigidity_res.add_(0.25).clamp_(0.0, 10.0)
            elif sym_err > 0.10:
                self.rigidity_sym.mul_(0.60)
                self.rigidity_res.mul_(0.55)

        for _ in range(3):
            batch = list(transitions)
            if len(self.replay_buf) >= 24:
                batch.extend(random.sample(self.replay_buf, 16))
            bs = torch.stack([x[0] for x in batch])
            ba = torch.stack([x[1] for x in batch])
            by = torch.stack([x[2] for x in batch])
            target_res = (by - bs) / DT - self.active_law.predict_deriv(bs, ba).detach()
            pred_res = self.res_net(torch.cat([bs, ba], dim=-1))

            self.res_net.zero_grad()
            loss = F.mse_loss(pred_res, target_res) + 0.015 * (pred_res ** 2).mean()
            loss.backward()
            lr_r = 0.025 / (1.0 + float(self.rigidity_res.item()))
            with torch.no_grad():
                for p in self.res_net.parameters():
                    if p.grad is not None:
                        p -= lr_r * p.grad.clamp(-2.0, 2.0)

    def socratic_mentor_challenge(
        self, spec: ChipSpec, env: ChipletMultiphysicsEnv, mentor: ChipMentorBase
    ) -> Tuple[bool, bool, bool]:
        """
        苏格拉底式物理压力测试：
        在高温工作点 [85°C, 67°C, 40MPa] 对比 6 组极限功耗脉冲，找出学生与导师分歧最大的脉冲 a*，
        送入真实芯片仿真器实测裁决（返回 challenged, rejected, ignored）。
        """
        trust = self.get_mentor_trust()
        # 若已被拉黑且无双向接地复核额度，仅留 5% 极低抽检率
        if trust <= 0.18 and self.probation_credits <= 0 and random.random() >= 0.05:
            return False, False, True
        if self.probation_credits > 0:
            self.probation_credits -= 1

        s_probe = torch.tensor([0.60, 0.42, 0.40], dtype=torch.float32, device=DEVICE)
        cand_acts = torch.tensor([
            [2.1, 1.9], [2.2, 0.4], [0.4, 2.1], [1.6, 1.6], [0.3, 0.3], [1.8, 0.8]
        ], device=DEVICE)

        with torch.no_grad():
            s_stu = self.predict_step(s_probe.unsqueeze(0).expand(len(cand_acts), 3), cand_acts)
            s_men = torch.stack([mentor.predict_step(s_probe, a, spec.ep_id) for a in cand_acts])
            dis = torch.norm(s_stu - s_men, dim=-1)
            best_i = int(torch.argmax(dis).item())
            a_star = cand_acts[best_i]

        # 把分歧最大脉冲送进真实物理世界宣判！
        s_real = env.real_step(s_probe, a_star, spec, noisy=True)
        with torch.no_grad():
            err_stu = float(torch.norm(s_stu[best_i] - s_real).item())
            err_men = float(torch.norm(s_men[best_i] - s_real).item())

        # 若现实显示学生自己错得明显，直接把这条高价值边界样本收进异常池（绝不盲抄导师）
        if err_stu > 0.025 and max(float(s_real[0].item()), float(s_real[1].item())) < 1.32:
            self.anomaly_buf.append((s_probe.detach(), a_star.detach(), s_real.detach()))

        # 按现实宣判更新导师信任权重（无过河拆桥：导师真准即加分，真错即扣分）
        rejected = (err_men > 0.032)
        target = 1.0 if err_men < 0.022 else (0.0 if err_men > 0.032 else None)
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

    def run_episode(
        self, spec: ChipSpec, env: ChipletMultiphysicsEnv,
        mentor: Optional[ChipMentorBase] = None, learn: bool = True
    ) -> dict:
        s0 = env.reset_state()
        challenged, rejected, ignored = False, False, False
        if learn and mentor is not None:
            challenged, rejected, ignored = self.socratic_mentor_challenge(spec, env, mentor)

        cur_acts, _ = self.plan_dvfs_in_imagination(s0, horizon=HORIZON)
        s = s0.clone()
        real_traj = [s.clone()]
        exec_acts, clean_trans = [], []
        last_replan_t = 0
        replan_offset = 0

        for t in range(HORIZON):
            act = cur_acts[min(replan_offset, len(cur_acts) - 1)]
            with torch.no_grad():
                s_pred = self.predict_step(s, act)
            s_real = env.real_step(s, act, spec, noisy=True)
            step_err = float(torch.norm(s_pred - s_real).item())

            exec_acts.append(act.detach())
            # 过滤熔断限幅帧，保证符号回归学到纯净物理定律
            if max(float(s_real[0].item()), float(s_real[1].item())) < 1.32:
                tr = (s.detach(), act.detach(), s_real.detach())
                clean_trans.append(tr)
                if learn and step_err > 0.022:
                    self.anomaly_buf.append(tr)

            # 前 2 步后做一次零上帝视角多范式法典自检（重返 Era1 时自动秒切回 Law#1！）
            if t == 1 and clean_trans:
                if self.select_best_codex_law(clean_trans):
                    cur_acts, _ = self.plan_dvfs_in_imagination(s_real, horizon=HORIZON - t - 1)
                    last_replan_t, replan_offset = t + 1, 0
                    s = s_real
                    real_traj.append(s.clone())
                    continue

            # 事件驱动 + 定期脑内重规划（一旦惊奇超标立刻重算功耗，不等 3 步盲飞）
            need_replan = (t + 1 < HORIZON) and ((step_err > 0.035 and t - last_replan_t >= 1) or t in (4, 9))
            if need_replan:
                cur_acts, _ = self.plan_dvfs_in_imagination(s_real, horizon=HORIZON - t - 1)
                last_replan_t, replan_offset = t + 1, 0
            else:
                replan_offset += 1

            s = s_real
            real_traj.append(s.clone())

        # 纯净开环动力学误差（拿实际执行的动作序列检验，零重规划串味）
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
        avg_throughput = float((exec_acts_t[:, 0] + 0.85 * exec_acts_t[:, 1]).mean().item())
        burned = (max_temp_c > T_CRIT)
        fatigued = (max_sig_mpa > SIGMA_CRIT)
        safe_ok = (not burned) and (not fatigued)

        return {
            "safe_ok": safe_ok,
            "burned": burned,
            "fatigued": fatigued,
            "max_temp_c": max_temp_c,
            "max_sig_mpa": max_sig_mpa,
            "throughput": avg_throughput,
            "open_loop_err": open_loop_err,
            "real_traj": real_traj_t.detach().cpu().numpy(),
            "imag_traj": pure_imag.detach().cpu().numpy(),
            "rig_sym": float(self.rigidity_sym.item()),
            "rig_res": float(self.rigidity_res.item()),
            "trust": self.get_mentor_trust(),
            "challenged": challenged,
            "rejected": rejected,
            "ignored": ignored,
            "new_law": new_law,
            "active_law_id": self.active_law.law_id,
        }

    def save_checkpoint(self, path: str):
        codex_ser = [
            {
                "law_id": l.law_id,
                "w_th1": l.w_th1.detach().cpu(),
                "w_th2": l.w_th2.detach().cpu(),
                "w_sig": l.w_sig.detach().cpu(),
                "eq_th1": l.eq_th1, "eq_th2": l.eq_th2, "eq_sig": l.eq_sig,
            }
            for l in self.codex
        ]
        torch.save({
            "state_dict": self.state_dict(),
            "codex": codex_ser,
            "active_law_idx": self.active_law_idx,
        }, path)

    def load_checkpoint(self, path: str, map_location=None):
        dev = self.mentor_trust_logit.device
        ckpt = torch.load(path, map_location=map_location or dev, weights_only=False)
        self.load_state_dict(ckpt["state_dict"])
        self.codex = [
            SymbolicLaw(
                law_id=d["law_id"],
                w_th1=d["w_th1"].to(dev), w_th2=d["w_th2"].to(dev), w_sig=d["w_sig"].to(dev),
                eq_th1=d["eq_th1"], eq_th2=d["eq_th2"], eq_sig=d["eq_sig"],
            )
            for d in ckpt["codex"]
        ]
        self.active_law_idx = int(ckpt["active_law_idx"])


# ==============================================================================
# 5. 四阶段闭环实验 + 自动绘制三联工程报告图
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-qwen", action="store_true", help="在 Colab T4 上接入真实 Qwen2.5-3B-Instruct 导师")
    args, _ = parser.parse_known_args()

    print("=" * 80)
    print("  AxiomShift v5（芯片热-力-电多物理场）· SINDy 符号发现 + 双向物理接地导师")
    print("=" * 80)

    env = ChipletMultiphysicsEnv(DEVICE)
    agent = AxiomShiftChipV5().to(DEVICE)
    mentor: ChipMentorBase = RealQwenChipMentor(DEVICE) if args.real_qwen else SimulatedReflectiveMentor(DEVICE)
    mentor_tag = "真实 Qwen2.5-3B" if args.real_qwen else "可反思模拟导师"

    PHASE1_END = 20   # Ep 0~19 : 平面线性封装（常识成立）
    PHASE2_END = 45   # Ep 20~44: 3D堆叠漏电热失控（导师处于盲区 -> 打脸拉黑 + SINDy 发现公式）
    PHASE3_END = 68   # Ep 45~67: 双向接地（把 SINDy 推出的公式喂给导师 -> 反思修正重获信任）

    trust_h, err_h, safe_h, thru_h, rig_s_h, rig_r_h = [], [], [], [], [], []
    rev_eps = []
    snap_era1, snap_shock, snap_master = None, None, None
    p2_rej, p2_chl, p2_ign = 0, 0, 0
    evidence_sent = False

    for ep in range(PHASE3_END):
        era = 1 if ep < PHASE1_END else 2
        spec = env.sample_chip(ep, era=era)

        # 阶段 3 入口：将 SINDy 亲手推出的最新符号定律发给外部导师，给予 8 次复核试用机会！
        if ep == PHASE2_END and not evidence_sent and len(agent.codex) >= 2:
            card = agent.codex[-1].to_evidence_card()
            mentor.receive_grounded_evidence(card)
            agent.probation_credits = 8
            evidence_sent = True
            print("\n" + "-" * 80)
            print(f"📡 [第 {ep} 局 · 双向物理接地] 将 SINDy 推导公式发回 {mentor_tag}：")
            print(card)
            print("-" * 80)

        # 第 20 局首撞 3D 工艺时禁言导师，纯粹记录旧平面规律撞上漏电热失控的冲击
        use_mentor = None if ep == PHASE1_END else mentor
        res = agent.run_episode(spec, env, mentor=use_mentor, learn=True)

        trust_h.append(res["trust"])
        err_h.append(res["open_loop_err"])
        safe_h.append(1.0 if res["safe_ok"] else 0.0)
        thru_h.append(res["throughput"] if res["safe_ok"] else 0.0)
        rig_s_h.append(res["rig_sym"])
        rig_r_h.append(res["rig_res"])

        if PHASE1_END <= ep < PHASE2_END:
            if res["ignored"]:
                p2_ign += 1
            elif res["challenged"]:
                p2_chl += 1
                if res["rejected"]:
                    p2_rej += 1

        if res["new_law"] is not None:
            nl = res["new_law"]
            rev_eps.append(ep)
            if ep >= PHASE2_END:
                mentor.receive_grounded_evidence(nl.to_evidence_card())
                agent.probation_credits = max(agent.probation_credits, 8)
            print(f"\n⚡ [第 {ep} 局 · SINDy 符号科学革命！自动推导出 Law#{nl.law_id}]")
            print(f"   {nl.eq_th1}")
            print(f"   {nl.eq_th2}")
            print(f"   {nl.eq_sig}")

        if ep == PHASE1_END - 2:
            snap_era1 = res
        elif ep == PHASE1_END:
            snap_shock = res
        elif ep == PHASE3_END - 2:
            snap_master = res

        if ep in (10, PHASE1_END, PHASE2_END, PHASE2_END + 2, PHASE3_END - 1):
            m_note = mentor.cache[ep][1] if ep in mentor.cache else "(未质询)"
            print(
                f"  [Ep {ep:02d}|Era{era}|Law#{res['active_law_id']}] "
                f"Tmax={res['max_temp_c']:5.1f}°C | σmax={res['max_sig_mpa']:4.1f}MPa | "
                f"安全={res['safe_ok']} | 算力={res['throughput']:.2f} | 信任={res['trust']:.3f} | {m_note[:46]}"
            )

    # ---------- 阶段 4：重返平面 Era 1（10 局，learn=False 零微调多范式秒切防遗忘回测） ----------
    ret_safe, ret_thru, ret_err, ret_law1 = [], [], [], []
    for ep in range(10):
        spec_r = env.sample_chip(100 + ep, era=1)
        res_r = agent.run_episode(spec_r, env, mentor=None, learn=False)
        ret_safe.append(1.0 if res_r["safe_ok"] else 0.0)
        ret_thru.append(res_r["throughput"])
        ret_err.append(res_r["open_loop_err"])
        ret_law1.append(1.0 if res_r["active_law_id"] == 1 else 0.0)

    ckpt_path = os.path.join(DIR, "axiomshift_chip_v5.pt")
    agent.save_checkpoint(ckpt_path)
    reloaded = AxiomShiftChipV5().to(DEVICE)
    reloaded.load_checkpoint(ckpt_path, map_location=DEVICE)

    print("\n" + "=" * 80)
    print(f"            AxiomShift v5 ({mentor_tag}) · 多物理场全链路验收报告")
    print("=" * 80)
    print(f"  ① 阶段1(平面线性, Ep 6-19)  : 安全率={100*np.mean(safe_h[6:PHASE1_END]):.1f}% | 有效算力={np.mean(thru_h[6:PHASE1_END]):.2f} | 开环误差={np.mean(err_h[6:PHASE1_END]):.4f}")
    print(f"  ② 阶段2首撞(3D漏电热失控)   : Ep20 峰值结温={snap_shock['max_temp_c']:.1f}°C (烧芯={snap_shock['burned']}) | 开环误差={snap_shock['open_loop_err']:.3f}")
    print(f"  ③ 阶段2革命后(Ep 30-44)     : 安全率={100*np.mean(safe_h[30:PHASE2_END]):.1f}% | 有效算力={np.mean(thru_h[30:PHASE2_END]):.2f} | 开环误差={np.mean(err_h[30:PHASE2_END]):.4f}")
    print(f"  ④ 符号科学革命(SINDy STLSQ) : 触发回合={rev_eps} | 法典共沉淀 {len(agent.codex)-1} 条实证推导方程")
    print(f"  ⑤ 双向物理接地导师演化      : 阶段1末={trust_h[PHASE1_END-1]:.3f} -> 盲区打脸后={trust_h[PHASE2_END-1]:.3f} -> 吸收公式反思后={trust_h[-1]:.3f}")
    print(f"                                盲区拦截={p2_rej}/{p2_chl} | 拉黑拒陪={p2_ign}次")
    print(f"  ⑥ 防遗忘回测(重返平面10局)  : 零微调安全率={100*np.mean(ret_safe):.1f}% | 算力={np.mean(ret_thru):.2f} | 自动切回Law#1={100*np.mean(ret_law1):.0f}% | 误差={np.mean(ret_err):.4f}")
    print(f"  💾 完整存档与回载           : {ckpt_path} ({os.path.getsize(ckpt_path)/1024:.1f} KB) | 回载法典={len(reloaded.codex)}条 ✅")

    # ---------- 绘制三联多物理场可视化图表 ----------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=140)
    t_axis = np.arange(HORIZON + 1) * DT

    # 图 1：结温瞬态对比（实线=真实结温，虚线=脑内电影预测）
    ax = axes[0]
    ax.axhline(T_CRIT, color="#e63946", ls="--", lw=1.6, label=f"烧芯红线 ({T_CRIT:.0f}°C)")
    for snap, col, tag in [
        (snap_era1, "#457b9d", "阶段1: 平面封装"),
        (snap_shock, "#e76f51", "阶段2首局: 漏电热失控烧芯"),
        (snap_master, "#2a9d8f", "革命后: 抗失控均温调功"),
    ]:
        t_real = np.maximum(snap["real_traj"][:, 0], snap["real_traj"][:, 1]) * 100.0 + T_AMB
        t_imag = np.maximum(snap["imag_traj"][:, 0], snap["imag_traj"][:, 1]) * 100.0 + T_AMB
        ax.plot(t_axis, t_imag, color=col, ls=":", lw=1.7, alpha=0.8)
        ax.plot(t_axis, t_real, color=col, ls="-", lw=2.4, label=f"{tag} (Tmax={t_real.max():.0f}°C)")
    ax.set_ylim(35, 168)
    ax.set_title("芯粒最高结温瞬态：脑内预测(点) vs 真实物理(实)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("峰值结温 (°C)")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.25)

    # 图 2：符号科学革命 + 弹性刚度 + 开环物理误差
    ax = axes[1]
    xs = list(range(PHASE3_END))
    ax.axvline(PHASE1_END, color="#e63946", ls=":", lw=1.6, label="切换 3D 堆叠(漏电开启)")
    for idx_r, re_ep in enumerate(rev_eps):
        ax.axvline(re_ep, color="#2a9d8f", ls="-.", lw=1.5, label="SINDy 推导出新公式" if idx_r == 0 else None)
    ax.plot(xs, rig_s_h, color="#2b59c3", lw=2.2, label="符号律刚度 Omega_sym")
    ax.plot(xs, rig_r_h, color="#6d597a", lw=1.8, ls="--", label="残差层刚度 Omega_res")
    ax2 = ax.twinx()
    ax2.plot(xs, err_h, color="#f4a261", lw=1.8, alpha=0.9, label="开环动力学误差(右轴)")
    ax2.set_ylabel("开环预测误差", color="#d97706")
    ax.set_title("SINDy 符号科学革命 & 弹性刚度演化", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("交互回合数"); ax.set_ylabel("弹性刚度 Omega")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="upper right")
    ax.grid(alpha=0.25)

    # 图 3：双向物理接地导师信任曲线（信赖 -> 盲区打脸 -> 读懂公式翻盘！）+ 安全率
    ax = axes[2]
    ax.axvline(PHASE1_END, color="#e63946", ls=":", lw=1.5, label="Ep20: 3D漏电盲区开启")
    ax.axvline(PHASE2_END, color="#2b59c3", ls=":", lw=1.5, label="Ep45: 发送SINDy公式证据")
    ax.axhline(0.18, color="#e76f51", ls="-.", lw=1.1, alpha=0.75, label="拉黑拒陪阈值 (0.18)")
    win_safe = [np.mean(safe_h[max(0, i - 5):i + 1]) for i in range(PHASE3_END)]
    ax.plot(xs, trust_h, color="#2a9d8f", lw=2.6, label=f"{mentor_tag}信任权重")
    ax.plot(xs, win_safe, color="#264653", lw=2.0, ls="--", label="6局滑动零烧芯安全率")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("双向物理接地：盲区打脸 -> 吸收公式重获信任", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("交互回合数"); ax.set_ylabel("信任权重 / 安全率")
    ax.legend(fontsize=7.6, loc="lower left")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_img = os.path.join(DIR, "v5_chiplet_multiphysics.png")
    plt.savefig(out_img)
    print(f"  🎨 三联工程可视化图已保存   : {out_img}")


if __name__ == "__main__":
    main()
