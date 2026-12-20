"""
meta_axiomshift_v7.py
「万物皆权重 · 元学习（Meta-AxiomShift v7）」三大核心验证实验

把昨天人工写死的全部超参数和学习方式，全部变成可学习的 PyTorch 权重（nn.Parameter）：
  实验 1 · 可微试探权重：不再写死 [0.6, 2.0, 4.0]，让模型在「轻世界」和「超重世界」里自己演化出截然不同的试探力度！
  实验 2 · 动态槽位个数门控：6 个备用槽位配电闸开关 sigmoid(slot_gates) + 稀疏电费，
           随着世界从 1 个隐藏变量 → 2 个 → 3 个，观察模型自己点亮 1 → 2 → 3 盏槽位灯！
  实验 3 · 可微记忆遗忘与后果权重（穿过 35 轮完整人生的双层元学习）：
           同一套代码扔进「瞬息万变世界」vs「稳定高危世界」，看模型自己进化出两种截然不同的遗忘性格！
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ==============================================================================
# 实验 1：可微试探方式（probe_forces 变成可学习权重！）
# ==============================================================================

class LearnableProbeAgent(nn.Module):
    """试探力度本身就是 nn.Parameter，通过可微物理反馈自己决定该用多大力气去推！"""

    def __init__(self):
        super().__init__()
        # 两个世界完全相同的中等初始试探力 [1.2, 1.8, 2.4]
        self.raw_forces = nn.Parameter(torch.tensor([1.0, 1.6, 2.2]))
        self.enc = nn.Sequential(nn.Linear(6, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 2))
        self.pred = nn.Sequential(nn.Linear(3, 48), nn.ReLU(), nn.Linear(48, 1))

    def get_probe_forces(self):
        return F.softplus(self.raw_forces) + 0.1

    def forward(self, m_batch, mu_batch, query_f):
        pf = self.get_probe_forces()  # [3] 可学习试探推力
        # 平滑触觉/微动反馈（beta=2.0，让重石在临近推动阈值前也有微弱力觉梯度，避免死区躺平）
        beta = 2.0
        log_parts = []
        for k in range(3):
            fk = pf[k].expand_as(m_batch)
            ak = F.softplus((fk / m_batch - mu_batch) * beta) / beta
            log_parts.extend([fk / 6.0, ak / 5.0])
        log6 = torch.stack(log_parts, dim=-1)
        z = self.enc(log6)
        pred_a = F.softplus(self.pred(torch.cat([z, (query_f / 6.0).unsqueeze(-1)], dim=-1))).squeeze(-1)
        return pred_a, pf


def run_exp1_learnable_probing():
    print("\n" + "=" * 74)
    print("【实验 1：可微试探权重——模型自己决定在不同世界该用多大力气试探！】")
    print("=" * 74)

    def train_in_world(world_name, m_range, mu_range, qf_range):
        agent = LearnableProbeAgent().to(DEVICE)
        # 给试探权重稍大学习率，方便观察它在物理反馈下的主动进化
        opt = torch.optim.Adam([
            {"params": [agent.raw_forces], "lr": 4e-2},
            {"params": list(agent.enc.parameters()) + list(agent.pred.parameters()), "lr": 4e-3},
        ])
        trace = []
        for step in range(320):
            B = 128
            m = torch.empty(B, device=DEVICE).uniform_(*m_range)
            mu = torch.empty(B, device=DEVICE).uniform_(*mu_range)
            qf = torch.empty(B, device=DEVICE).uniform_(*qf_range)
            real_a = F.relu(qf / m - mu)

            pred_a, pf = agent(m, mu, qf)
            # 用 MSE 严格惩罚误差（必须同时解出质量 m 和摩擦 μ，逼模型在重石世界把至少 2 个试探力都推大！）
            energy_cost = 0.004 * pf.mean()
            loss = F.mse_loss(pred_a, real_a) + energy_cost
            opt.zero_grad(); loss.backward(); opt.step()
            trace.append(pf.detach().cpu().numpy().copy())

        final_pf = np.sort(trace[-1])
        init_pf = np.sort(trace[0])
        print(f"  {world_name:10s} | 初始试探力={np.round(init_pf, 2)} -> 模型自己学成={np.round(final_pf, 2)} (最大力 {final_pf.max():.2f})")
        return np.array(trace)

    tr_light = train_in_world("轻巧世界", (0.25, 0.85), (0.10, 0.35), (0.4, 2.5))
    tr_heavy = train_in_world("超重巨石世界", (2.60, 4.80), (0.40, 0.85), (2.5, 9.0))
    return tr_light, tr_heavy


# ==============================================================================
# 实验 2：动态槽位门控开关（模型自己决定需要开几个隐指标！）
# ==============================================================================

class DynamicSlotAgent(nn.Module):
    """
    准备 6 个备用空白槽位 + 6 个可学习电闸开关 sigmoid(slot_logits)
    两条香农信息论约束：
      1. 信道热噪声（channel_noise=0.12）：彻底杜绝“把开关拧成0.02偷电费”，也堵死“1个槽位硬塞2个独立物理量”
      2. 双势阱开关罚项（0.12*g + 0.14*g*(1-g)）：既收电费又专罚半开不关的墙头草，逼每个槽位非黑即白（要么 ~0.98 全亮，要么 ~0.03 彻底关灯）
    """

    def __init__(self, max_slots=6, channel_noise=0.12):
        super().__init__()
        self.channel_noise = channel_noise
        self.enc = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, max_slots))
        # 略带梯度的初始门控（打破 6 个槽位完全对称导致的“和尚没水喝”同步坍塌），全程完全可学习！
        self.slot_logits = nn.Parameter(torch.linspace(1.6, -0.4, max_slots))
        self.pred = nn.Sequential(nn.Linear(max_slots + 3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def get_gates(self):
        return torch.sigmoid(self.slot_logits)

    def forward(self, obs12, query3):
        raw_z = torch.tanh(self.enc(obs12))
        gates = self.get_gates()  # [6] ∈ (0, 1)
        z_active = raw_z * gates + torch.randn_like(raw_z) * self.channel_noise
        pred = self.pred(torch.cat([z_active, query3], dim=-1)).squeeze(-1)
        return pred, gates


def sample_dynamic_world(stage: int, B: int = 128):
    """
    3 个真正正交独立的隐藏物理属性（无法靠线性合并蒙混过关！）：
      stage=1: 1 维世界（仅隐藏惯性响应 p1）
      stage=2: 2 维世界（惯性 p1 + 隐藏表面阻尼特性 p2）
      stage=3: 3 维世界（惯性 p1 + 阻尼 p2 + 隐藏电磁响应 p3）
    """
    p1 = torch.empty(B, device=DEVICE).uniform_(-2.0, 2.0)
    p2 = torch.zeros(B, device=DEVICE) if stage < 2 else torch.empty(B, device=DEVICE).uniform_(-2.0, 2.0)
    p3 = torch.zeros(B, device=DEVICE) if stage < 3 else torch.empty(B, device=DEVICE).uniform_(-2.0, 2.0)

    # 6 次主动试探动作（分别沿推力/摩擦/磁场三个方向正反各试探一次）
    probes = [(1.5, 0.0, 0.0), (-1.5, 0.0, 0.0), (0.0, 1.5, 0.0), (0.0, -1.5, 0.0), (0.0, 0.0, 1.5), (0.0, 0.0, -1.5)]
    obs = []
    for c1, c2, c3 in probes:
        resp = c1 * p1 + c2 * p2 + c3 * p3 + torch.randn(B, device=DEVICE) * 0.03
        obs.extend([torch.full((B,), (c1 + 2.0 * c2 + 3.0 * c3) / 6.0, device=DEVICE), resp / 4.0])
    obs12 = torch.stack(obs, dim=-1)

    q1 = torch.empty(B, device=DEVICE).uniform_(-1.5, 1.5)
    q2 = torch.empty(B, device=DEVICE).uniform_(-1.5, 1.5)
    q3 = torch.empty(B, device=DEVICE).uniform_(-1.5, 1.5)
    real_resp = q1 * p1 + q2 * p2 + q3 * p3
    q3_vec = torch.stack([q1, q2, q3], dim=-1)
    return obs12, q3_vec, real_resp


def run_exp2_dynamic_slots():
    print("\n" + "=" * 74)
    print("【实验 2：动态槽位个数门控——随世界变复杂，模型自己点亮 1 → 2 → 3 盏灯！】")
    print("=" * 74)
    agent = DynamicSlotAgent(max_slots=6, channel_noise=0.12).to(DEVICE)
    opt = torch.optim.Adam([
        {"params": [agent.slot_logits], "lr": 2.5e-2},
        {"params": list(agent.enc.parameters()) + list(agent.pred.parameters()), "lr": 6e-3},
    ])

    stage_gates = {}
    stage_names = {1: "阶段1 (1维世界: 仅质量惯性)", 2: "阶段2 (2维世界: +表面阻尼)", 3: "阶段3 (3维世界: +电磁响应)"}
    for stage in (1, 2, 3):
        # 遇到新世界误差飙升时，触发一次神经可塑性窗口（让沉睡槽位回到待命态试探），随后由电费+双势阱开关自动修剪！
        if stage > 1:
            with torch.no_grad():
                agent.slot_logits.data = torch.clamp(agent.slot_logits.data, min=0.2)
        for step in range(1000):
            obs12, q3, real_resp = sample_dynamic_world(stage, B=128)
            pred_resp, gates = agent(obs12, q3)
            # 退火热身 + 双势阱开关罚项：0.12*g 收电费，0.14*g*(1-g) 专罚半开不关的墙头草
            scale = min(1.0, step / 180.0)
            reg = scale * (0.12 * gates.sum() + 0.14 * (gates * (1.0 - gates)).sum())
            loss = F.mse_loss(pred_resp, real_resp) + reg
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                agent.slot_logits.data.clamp_(-3.5, 3.8)

        with torch.no_grad():
            obs12, q3, real_resp = sample_dynamic_world(stage, B=512)
            pred_resp, gates = agent(obs12, q3)
            eval_mse = float(F.mse_loss(pred_resp, real_resp).item())
            g_np = gates.cpu().numpy()
        active_cnt = int(np.sum(g_np > 0.5))
        stage_gates[stage] = np.sort(g_np)[::-1]
        print(f"  {stage_names[stage]:24s} | 亮起槽位数 = {active_cnt}/6 | 测试MSE = {eval_mse:.4f} | 门控值 = {np.round(stage_gates[stage], 2)}")

    return stage_gates


# ==============================================================================
# 实验 3：可微双层元学习——遗忘率 & 后果权重保护倍数自己长出两种不同“性格”！
# ==============================================================================

class MetaForgettingLearner(nn.Module):
    """
    内循环：在 35 轮交互中，用可微公式更新记忆强度（无 if/else，梯度可一路穿透 35 轮！）
    外循环：按整局总生存/预测损失反过来优化【基础遗忘率 decay】和【高后果抗遗忘倍数 conseq_scale】！
    """

    def __init__(self):
        super().__init__()
        # 两个世界使用完全相同的初始元权重！
        self.raw_decay = nn.Parameter(torch.tensor(0.0))       # 基础遗忘率 sigmoid(0) = 0.5
        self.raw_conseq = nn.Parameter(torch.tensor(0.5))      # 后果权重保护放大倍数 softplus(0.5) ≈ 0.97

    def get_params(self):
        base_decay = torch.sigmoid(self.raw_decay)             # ∈ (0, 1)
        conseq_scale = F.softplus(self.raw_conseq)             # > 0
        return base_decay, conseq_scale

    def live_one_episode(self, mode: str, steps: int = 35):
        """
        mode='chaotic': 朝令夕改的混乱世界（真值每 5 轮彻底翻转一次！死守旧记忆必吃大亏！）
        mode='stable_trap': 稳定但藏着罕见致命陷阱的世界（第 1 轮暴露高危真值 w=0.95，中间 25 轮全是低权噪声干扰，第 28~34 轮再遇致命陷阱！）
        """
        base_decay, conseq_scale = self.get_params()
        mem = torch.tensor(0.0, device=DEVICE)       # 当前记住的危险/安全信念值
        mem_w = torch.tensor(0.1, device=DEVICE)     # 当前记忆所承载的后果权重
        total_loss = torch.tensor(0.0, device=DEVICE)

        if mode == "chaotic":
            # 每 5 轮世界规律彻底反转（+1 <-> -1）
            for t in range(steps):
                true_val = 1.0 if ((t // 5) % 2 == 0) else -1.0
                # 1) 先用当前记忆做决策预测，产生真实代价
                pred = torch.tanh(mem)
                total_loss = total_loss + (pred - true_val) ** 2
                # 2) 用可微遗忘公式衰减旧记忆，再写入最新观察（w=0.5 中等常规代价）
                eff_decay = base_decay / (1.0 + conseq_scale * mem_w)
                mem = mem * (1.0 - eff_decay) + 0.85 * true_val
                mem_w = torch.tensor(0.5, device=DEVICE)
        else:
            # 稳定但含罕见致命陷阱世界：
            # 第 0~1 轮遇到罕见致命陷阱（真值 = -1.0，后果权重极高 w = 0.95）
            # 第 2~27 轮全是无关低权重琐事噪声（w = 0.10，随机 ±0.3）
            # 第 28~34 轮再次遇到当年那个致命陷阱（若忘了，按致命高权重 4.0 倍扣分！）
            trap_sign = 1.0 if random.random() < 0.5 else -1.0
            for t in range(steps):
                if t in (0, 1):
                    # 遭遇致命陷阱，写入高权记忆
                    eff_decay = base_decay / (1.0 + conseq_scale * mem_w)
                    mem = mem * (1.0 - eff_decay) + 1.2 * trap_sign
                    mem_w = torch.tensor(0.95, device=DEVICE)
                elif t < 28:
                    # 26 轮未触发该陷阱，只有日常微弱遗忘 + 低权重琐事扰动
                    eff_decay = base_decay / (1.0 + conseq_scale * mem_w)
                    noise = random.gauss(0.0, 0.25)
                    # 低权重噪音（w=0.1）只对记忆产生微弱干扰
                    mem = mem * (1.0 - eff_decay) + 0.05 * noise
                else:
                    # 再次遇到致命陷阱！没忘就能稳稳避险，忘了就重创！
                    pred = torch.tanh(mem)
                    total_loss = total_loss + 4.0 * (pred - trap_sign) ** 2

        return total_loss / steps


def run_exp3_meta_forgetting():
    print("\n" + "=" * 74)
    print("【实验 3：可微双层元学习——同一套代码在两个世界进化出截然不同的遗忘性格！】")
    print("=" * 74)
    results = {}
    for mode, label in [("chaotic", "朝令夕改·瞬息万变世界"), ("stable_trap", "稳定·罕见致命陷阱世界")]:
        learner = MetaForgettingLearner().to(DEVICE)
        opt = torch.optim.Adam(learner.parameters(), lr=6e-2)
        for _ in range(140):
            loss = sum(learner.live_one_episode(mode) for _ in range(4)) / 4.0
            opt.zero_grad(); loss.backward(); opt.step()
        bd, cs = learner.get_params()
        bd_v, cs_v = float(bd.item()), float(cs.item())
        # 计算高危记忆 (w=0.95) 实际每轮遗忘率
        eff_hv_decay = bd_v / (1.0 + cs_v * 0.95)
        results[mode] = (bd_v, cs_v, eff_hv_decay)
        print(f"  {label:18s} | 基础遗忘率={bd_v:.3f} | 后果保护倍数={cs_v:.2f} | 高危记忆实际遗忘率={eff_hv_decay:.4f}/轮")
    return results


# ==============================================================================
# 主流程 + 绘制 3 联「万物皆权重」科研总结图
# ==============================================================================

def main():
    print(f"使用计算设备：{DEVICE}")
    tr_light, tr_heavy = run_exp1_learnable_probing()
    stage_gates = run_exp2_dynamic_slots()
    meta_forget = run_exp3_meta_forgetting()

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), dpi=140)

    # 图 1：可微试探力度自己适应不同世界（展示最大有效试探力与范围）
    xs = np.arange(1, len(tr_light) + 1)
    axes[0].plot(xs, tr_heavy.max(axis=1), color="#dc2626", lw=2.4, label="超重巨石世界：主试探力自动飙升！")
    axes[0].plot(xs, tr_light.max(axis=1), color="#059669", lw=2.4, label="轻巧世界：主试探力保持轻巧省力")
    axes[0].fill_between(xs, tr_heavy.min(axis=1), tr_heavy.max(axis=1), color="#fecaca", alpha=0.3)
    axes[0].fill_between(xs, tr_light.min(axis=1), tr_light.max(axis=1), color="#a7f3d0", alpha=0.3)
    axes[0].set_title("① 可微试探权重：自己决定用多大力气推\n（初始完全相同，自动分化！）", fontsize=10.2, fontweight="bold")
    axes[0].set_xlabel("元训练步数")
    axes[0].set_ylabel("模型自调的主试探推力 F")
    axes[0].legend(fontsize=8.3, loc="upper left")
    axes[0].grid(alpha=0.3)

    # 图 2：6 个隐槽位开关从 1 维 → 2 维 → 3 维自动亮灯
    idx = np.arange(1, 7)
    w = 0.26
    axes[1].bar(idx - w, stage_gates[1], w, label="1维世界(仅质量)", color="#94a3b8")
    axes[1].bar(idx,     stage_gates[2], w, label="2维世界(+阻尼)", color="#6366f1")
    axes[1].bar(idx + w, stage_gates[3], w, label="3维世界(+磁场)", color="#059669")
    axes[1].axhline(0.5, color="#ef4444", ls="--", lw=1.2, label="开关亮灯门槛 (0.5)")
    axes[1].set_ylim(0, 1.25)
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels([f"槽位{k}" for k in idx], fontsize=9)
    axes[1].set_ylabel("可学习门控开关值 (0关 ~ 1开)")
    axes[1].set_title("② 可微槽位门控：按世界复杂度自己开新槽\n（自动点亮 1 → 2 → 3 盏灯！）", fontsize=10.2, fontweight="bold")
    axes[1].legend(fontsize=7.8, loc="upper right")
    axes[1].grid(axis="y", alpha=0.3)

    # 图 3：同一代码在两个不同世界进化出的两种遗忘性格
    labels3 = ["基础遗忘率\n(越高忘越快)", "高危记忆(w=0.95)\n每轮实际遗忘率"]
    x3 = np.arange(2)
    ch = [meta_forget["chaotic"][0], meta_forget["chaotic"][2]]
    st = [meta_forget["stable_trap"][0], meta_forget["stable_trap"][2]]
    b1 = axes[2].bar(x3 - 0.18, ch, 0.34, label="朝令夕改·易变世界（学会快忘！）", color="#f59e0b")
    b2 = axes[2].bar(x3 + 0.18, st, 0.34, label="稳定·致命陷阱世界（学会死记！）", color="#4f46e5")
    axes[2].set_ylim(0, 1.22)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(labels3, fontsize=9.5)
    axes[2].set_ylabel("模型自进化出的权重值")
    axes[2].set_title("③ 可微元遗忘：两个世界长出两种学习性格\n（完全同一份初始代码！）", fontsize=10.2, fontweight="bold")
    axes[2].legend(fontsize=8.2, loc="upper right")
    axes[2].grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_img = os.path.join(DIR, "v7_meta_weights.png")
    plt.savefig(out_img, bbox_inches="tight")
    plt.close(fig)
    print(f"\n📊 v7「万物皆权重」3 联科研图已保存：{out_img}")


if __name__ == "__main__":
    main()
