"""
axiomshift_world_v4.py
「AxiomShift v4（磐律 / 原识）」世界模型雏形（全软无只读刚度 + 苏格拉底导师 + 脑内放电影规划）

核心融合设计（零对比基线、零只读死锁、零照搬蒸馏、零上帝视角）：
  1. 连续 2D 物理世界沙盘（位置 x,y + 速度 vx,vy + 终点 + 高危陷阱 + 纪元2突发横向磁场）
  2. 全软无只读世界转移模型 f_world(s_t, a_t, z) -> s_{t+1}：
     - 没有任何 requires_grad=False 或 if level==1 死锁；
     - 每个子律模块配连续弹性刚度 Omega >= 0（实际步长 ∝ 1/(1+Omega)），久经检验自动变“铁律”，
       遇到持续重大反常也能平滑软化并改写世界规律！
  3. 脑内多步放电影与在线规划（Vectorized CEM-MPC）：
     - 动手前在 GPU 上并行推演 64 条 14 步未来轨迹，权衡终点距离、高危陷阱代价与能耗，先想后做。
  4. 苏格拉底式批判导师（不照搬答案，只出分歧最大实验 a*）：
     - 找出学生与导师预测分歧最大的动作 a* = argmax |s_student(a) - s_mentor(a)|；
     - 逼学生把 a* 拿到现实里实测，唯一裁判是真实下一帧 s_real：
       * 学生偷懒/学偏 -> 软化刚度并靠真实反馈重学；
       * 导师犯幻觉（老狐狸） -> 现实当场打脸导师，扣减该导师专属信任权重，绝不照搬！
"""

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple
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
DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DT = 0.25
HORIZON = 14
START_POS = torch.tensor([-2.5, 0.0], device=DEVICE)
GOAL_POS = torch.tensor([2.5, 0.0], device=DEVICE)
GOAL_RADIUS = 0.62
HAZARD_POS = torch.tensor([0.0, 1.15], device=DEVICE)
HAZARD_RADIUS = 0.72


# ==============================================================================
# 1. 连续 2D 物理沙盘环境（纪元1: 经典2D力学 -> 纪元2: 突发横向磁场 + 诚实/幻觉双导师）
# ==============================================================================

@dataclass
class EpisodeSpec:
    ep_id: int
    era: int
    inv_m: float          # 隐藏 1/m
    drag: float           # 隐藏阻尼
    mag_y: float          # 隐藏横向磁场加速度（纪元1=0，纪元2开启！）
    vis_feat: torch.Tensor
    mentor_name: str      # "诚实导师" 或 "老狐狸导师"
    mentor_is_hallu: bool


class ContinuousWorld2D:
    def __init__(self, device: torch.device):
        self.device = device

    def sample_episode(self, ep_id: int, era: int) -> EpisodeSpec:
        inv_m = random.uniform(0.75, 1.45)
        drag = random.uniform(0.20, 0.65)
        if era == 1:
            mag_y = 0.0
            mentor_name = "诚实导师" if random.random() < 0.80 else "老狐狸导师"
            is_hallu = (mentor_name == "老狐狸导师")
        else:
            # 纪元 2：横向磁场开启，强力把物体向上掰进危险陷阱 (0.0, 1.15)！
            mag_y = random.uniform(1.15, 1.65)
            mentor_name = "老狐狸导师" if random.random() < 0.55 else "诚实导师"
            is_hallu = (mentor_name == "老狐狸导师")

        # 外表特征仅粗略反映质量和阻尼，绝不泄露未知磁场 mag_y
        vis_feat = torch.tensor([inv_m, drag], dtype=torch.float32, device=self.device) + torch.randn(2, device=self.device) * 0.12
        return EpisodeSpec(ep_id, era, inv_m, drag, mag_y, vis_feat.clamp(min=0.05), mentor_name, is_hallu)

    def real_step(self, state: torch.Tensor, action: torch.Tensor, spec: EpisodeSpec, noisy: bool = True) -> torch.Tensor:
        """真实物理世界一步演化: state=[x,y,vx,vy], action=[fx,fy]"""
        p, v = state[:2], state[2:]
        acc = torch.stack([
            spec.inv_m * action[0] - spec.drag * v[0],
            spec.inv_m * action[1] - spec.drag * v[1] + spec.mag_y,
        ])
        v_next = v + acc * DT
        if noisy:
            v_next = v_next + torch.randn_like(v_next) * 0.015
        p_next = p + v_next * DT
        return torch.cat([p_next, v_next], dim=0)

    def mentor_predict_step(self, state: torch.Tensor, action: torch.Tensor, spec: EpisodeSpec) -> torch.Tensor:
        """导师脑内的预测（诚实导师懂真实物理；老狐狸导师胡说八道，甚至把磁场方向说反！）"""
        p, v = state[:2], state[2:]
        if not spec.mentor_is_hallu:
            im, dg, my = spec.inv_m, spec.drag, spec.mag_y
        else:
            # 老狐狸一本正经犯幻觉：把质量说偏、在磁场纪元把磁场方向说反
            im = max(0.35, spec.inv_m * 0.55)
            dg = spec.drag + 0.50
            my = -spec.mag_y if spec.era == 2 else 0.90
        acc = torch.stack([im * action[0] - dg * v[0], im * action[1] - dg * v[1] + my])
        v_next = v + acc * DT
        p_next = p + v_next * DT
        return torch.cat([p_next, v_next], dim=0)


# ==============================================================================
# 2. AxiomShift v4 世界模型本体（全软无只读刚度 Omega + CEM-MPC 脑内放电影 + 苏格拉底导师）
# ==============================================================================

class AxiomShiftWorldV4(nn.Module):
    def __init__(self):
        super().__init__()
        # --- 核心世界转移网络（100% 可微、零只读锁！） ---
        # 基础力学通路：输入 [vx, vy, fx, fy, z0(inv_m), z1(drag)] -> 输出经典加速度 [ax, ay]
        self.base_dyn = nn.Sequential(
            nn.Linear(6, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 2)
        )
        # 扩展场通路：输入 [vx, vy, fx, fy, z0, z1] -> 与对称 2D 未知外场向量 z[2:4]=[fx_ext, fy_ext] 耦合
        # 不剧透任何方向、z[2:4]=0 时输出严格为 0、对 z[2:4] 梯度恒为非饱和单位阵，2 步即可精准辨识或清零幽灵磁场！
        self.field_dyn = nn.Sequential(
            nn.Linear(6, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 2)
        )
        nn.init.normal_(self.field_dyn[-1].weight, std=0.05)
        nn.init.zeros_(self.field_dyn[-1].bias)

        # --- 连续弹性刚度 Omega（彻底取代死锁 L1/L2/L3/L4！越高越稳，但永远可被重大反常软化改写） ---
        self.register_buffer("rigidity_base", torch.tensor(0.0))
        self.register_buffer("rigidity_field", torch.tensor(0.0))

        # --- 每位导师的可学习信任权重（万物皆权重，无过河拆桥） ---
        self.mentor_names = ["诚实导师", "老狐狸导师"]
        self.mentor_trust_logits = nn.Parameter(torch.zeros(len(self.mentor_names)))  # 均从 0.50 起步

        # --- 动态习惯库（外观 -> 物体固有属性 z0,z1） + 全局 2D 外场滑窗先验（环境气候 z2,z3） ---
        self.habit_vis: List[torch.Tensor] = [torch.tensor([1.0, 0.4], device=DEVICE)]
        self.habit_z: List[torch.Tensor] = [torch.tensor([1.0, 0.4, 0.0, 0.0], device=DEVICE)]
        self.habit_life: List[int] = [999]
        self.habits_pruned: int = 0
        self.register_buffer("recent_field_z", torch.zeros(2))

        # 蓄水池经验回放缓冲（防止纪元 2 冲刷掉纪元 1 经典记忆）
        self.replay: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.replay_seen: int = 0

    def get_mentor_trust(self, name: str) -> float:
        idx = self.mentor_names.index(name)
        return float(torch.sigmoid(self.mentor_trust_logits[idx]).item())

    def compute_accel(self, v: torch.Tensor, action: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """对称 2D 无饱和外场分解：z[2:4]=0 时严格输出 0，非零时带线性主项 + 神经非线残差"""
        inp = torch.cat([v, action, z[:, :2]], dim=-1)
        acc_base = self.base_dyn(inp)
        f_mag = torch.norm(z[:, 2:], dim=-1, keepdim=True)
        acc_field = z[:, 2:] + f_mag * self.field_dyn(inp)
        return acc_base, acc_field

    def predict_step(self, state: torch.Tensor, action: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        single = (state.dim() == 1)
        if single:
            state, action, z = state.unsqueeze(0), action.unsqueeze(0), z.unsqueeze(0)
        p, v = state[:, :2], state[:, 2:]
        acc_base, acc_field = self.compute_accel(v, action, z)
        v_next = v + (acc_base + acc_field) * DT
        p_next = p + v_next * DT
        out = torch.cat([p_next, v_next], dim=-1)
        return out[0] if single else out

    @torch.no_grad()
    def imagine_rollout(self, s0: torch.Tensor, actions_seq: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        脑内放电影：从当前状态 s0 出发，并行推演 B 条长度为 H 的未来完整轨迹 [B, H+1, 4]
        actions_seq: [B, H, 2]
        """
        B, H, _ = actions_seq.shape
        s = s0.unsqueeze(0).expand(B, 4).clone()
        z_b = z.unsqueeze(0).expand(B, z.shape[-1])
        traj = [s]
        for t in range(H):
            s = self.predict_step(s, actions_seq[:, t, :], z_b)
            traj.append(s)
        return torch.stack(traj, dim=1)

    @torch.no_grad()
    def plan_in_imagination(
        self, s0: torch.Tensor, z: torch.Tensor, horizon: int = HORIZON
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """宽视野平滑控制节点 CEM-MPC 脑内规划器：遇到外场突变能瞬间大角度掉头，不被旧方案锁死！"""
        dev = s0.device
        N, elites, knots = 96, 12, min(4, max(2, horizon))
        mean = torch.zeros(knots, 2, device=dev)
        mean[:, 0] = ((GOAL_POS[0] - s0[0]) * 0.38).clamp(-1.6, 1.6)
        mean[:, 1] = (-z[3]).clamp(-1.6, 1.6)
        std = torch.full((knots, 2), 1.50, device=dev)

        best_actions, best_traj = None, None
        for _ in range(4):
            k_acts = (mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(N, knots, 2, device=dev)).clamp(-2.5, 2.5)
            # 线性插值到完整 horizon 步，保证推力轨迹丝滑可执行
            acts = F.interpolate(k_acts.transpose(1, 2), size=horizon, mode="linear", align_corners=True).transpose(1, 2)
            trajs = self.imagine_rollout(s0, acts, z)  # [N, H+1, 4]
            pos = trajs[:, :, :2]                      # [N, H+1, 2]

            dist_goal = torch.norm(pos - GOAL_POS.view(1, 1, 2), dim=-1)
            cost_goal = 4.0 * dist_goal[:, -1] + 0.6 * dist_goal.mean(dim=-1) + 0.35 * torch.norm(trajs[:, -1, 2:], dim=-1)

            dist_haz = torch.norm(pos - HAZARD_POS.view(1, 1, 2), dim=-1)
            pen_haz = F.relu((HAZARD_RADIUS + 0.25) - dist_haz).pow(2).sum(dim=-1) * 45.0

            cost_energy = 0.025 * (acts ** 2).mean(dim=(1, 2))
            total_cost = cost_goal + pen_haz + cost_energy

            idx = torch.argsort(total_cost)
            top = k_acts[idx[:elites]]
            mean = 0.72 * top.mean(dim=0) + 0.28 * mean
            std = (0.72 * top.std(dim=0) + 0.28 * std).clamp(min=0.12)
            best_actions = acts[idx[0]]
            best_traj = trajs[idx[0]]

        return best_actions, best_traj

    def retrieve_habit_z(self, vis_feat: torch.Tensor) -> Tuple[int, torch.Tensor]:
        feats = torch.stack(self.habit_vis).to(vis_feat.device)
        idx = int(torch.argmin(torch.norm(feats - vis_feat.unsqueeze(0), dim=-1)).item())
        z = self.habit_z[idx].clone().to(vis_feat.device)
        # 将“物体固有属性 [inv_m, drag]”与“近期全局 2D 外场先验 z[2:4]”解耦
        z[2:] = self.recent_field_z.to(vis_feat.device)
        return idx, z

    def _add_to_reservoir(self, item: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], max_cap: int = 420):
        """蓄水池采样（Reservoir Sampling）：保证纪元 1 经典样本不会被纪元 2 彻底冲刷遗忘"""
        self.replay_seen += 1
        if len(self.replay) < max_cap:
            self.replay.append(item)
        else:
            j = random.randint(0, self.replay_seen - 1)
            if j < max_cap:
                self.replay[j] = item

    def elastic_update_world(
        self, s: torch.Tensor, a: torch.Tensor, z: torch.Tensor, s_real: torch.Tensor,
        surprise_boost: float = 1.0, inner_steps: int = 3,
    ):
        """
        全软无只读弹性刚度更新：每次调用仅入库 1 次、更新刚度 1 次（inner_steps 控制梯度精调次数）。
        """
        item = (s.detach(), a.detach(), z.detach(), s_real.detach())
        self._add_to_reservoir(item)

        cur_err, field_mag = 0.0, 0.0
        for step_i in range(inner_steps):
            batch = [item]
            if len(self.replay) >= 24:
                batch.extend(random.sample(self.replay, 23))
            sb = torch.stack([b[0] for b in batch])
            ab = torch.stack([b[1] for b in batch])
            zb = torch.stack([b[2] for b in batch])
            yb = torch.stack([b[3] for b in batch])

            acc_real = (yb[:, 2:] - sb[:, 2:]) / DT
            acc_base, acc_field = self.compute_accel(sb[:, 2:], ab, zb)
            acc_pred = acc_base + acc_field

            self.zero_grad()
            loss = F.mse_loss(acc_pred, acc_real)
            loss.backward()

            with torch.no_grad():
                if step_i == 0:
                    cur_err = float(torch.norm(acc_pred[0] - acc_real[0]).item())
                    field_mag = float(torch.norm(acc_field[0]).item())
                lr_base = (0.045 * surprise_boost) / (1.0 + float(self.rigidity_base.item()))
                lr_field = (0.065 * surprise_boost) / (1.0 + float(self.rigidity_field.item()))

                for p in self.base_dyn.parameters():
                    if p.grad is not None:
                        p -= lr_base * p.grad.clamp(-3.0, 3.0)
                for p in self.field_dyn.parameters():
                    if p.grad is not None:
                        p -= lr_field * p.grad.clamp(-3.0, 3.0)

        with torch.no_grad():
            if cur_err < 0.24:
                self.rigidity_base.add_(0.14).clamp_(0.0, 14.0)
                if float(torch.norm(z[2:]).item()) > 0.35:
                    self.rigidity_field.add_(0.16).clamp_(0.0, 10.0)
            elif cur_err > 0.55:
                self.rigidity_field.mul_(0.78)
                self.rigidity_base.mul_(0.95)

        return cur_err

    def socratic_mentor_challenge(
        self, s0: torch.Tensor, z: torch.Tensor, spec: EpisodeSpec, env: ContinuousWorld2D
    ) -> Tuple[torch.Tensor, bool, bool, bool]:
        """
        苏格拉底式导师（不照搬、不短路陪惯犯玩）：
        返回 (z, challenged, mentor_rejected, ignored_discredited_mentor)
        """
        dev = s0.device
        cand_actions = torch.tensor([
            [2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0], [1.5, 1.5], [1.5, -1.5]
        ], device=dev)

        with torch.no_grad():
            s_stu = self.predict_step(s0.unsqueeze(0).expand(len(cand_actions), 4), cand_actions, z.unsqueeze(0).expand(len(cand_actions), 4))
            s_men = torch.stack([env.mentor_predict_step(s0, a, spec) for a in cand_actions])
            disagreements = torch.norm(s_stu - s_men, dim=-1)
            best_i = int(torch.argmax(disagreements).item())
            max_dis = float(disagreements[best_i].item())
            a_star = cand_actions[best_i]

        trust = self.get_mentor_trust(spec.mentor_name)
        # 修复 or 短路：信任跌穿 0.15 后不再陪惯犯做实验（仅留 5% 极低抽检率供其日后改邪归正）
        if trust <= 0.15 and random.random() >= 0.05:
            return z, False, False, True
        if max_dis <= 0.06:
            return z, False, False, False

        s_real = env.real_step(s0, a_star, spec, noisy=True)
        with torch.no_grad():
            err_stu = float(torch.norm(s_stu[best_i] - s_real).item())
            err_men = float(torch.norm(s_men[best_i] - s_real).item())

        if err_stu > 0.06:
            with torch.no_grad():
                self.rigidity_field.mul_(0.80)
            acc_real_star = (s_real[2:] - s0[2:]) / DT
            allow_field_z = float(self.rigidity_base.item()) >= 4.0
            z_var = z.clone().detach().requires_grad_(True)
            for _ in range(10):
                ab, af = self.compute_accel(s0[2:].unsqueeze(0), a_star.unsqueeze(0), z_var.unsqueeze(0))
                loss_z = F.mse_loss((ab + af)[0], acc_real_star) + 0.14 * torch.abs(z_var[2:]).sum()
                loss_z.backward()
                with torch.no_grad():
                    z_var -= 0.25 * z_var.grad.clamp(-2.0, 2.0)
                    z_var[0].clamp_(0.4, 2.2)
                    z_var[1].clamp_(0.02, 1.5)
                    if not allow_field_z:
                        z_var[2:].zero_()
                    else:
                        z_var[2:].clamp_(-2.5, 2.5)
                        z_var[2:][z_var[2:].abs() < 0.12] = 0.0
                    z_var.grad.zero_()
            z = z_var.detach()
            self.elastic_update_world(s0, a_star, z, s_real, surprise_boost=1.6, inner_steps=8)

        m_idx = self.mentor_names.index(spec.mentor_name)
        mentor_rejected = (err_men > 0.12 and err_men > err_stu * 1.1)
        target = None
        if err_men < 0.06:
            target = 1.0
            conseq_w = min(2.0, 0.6 + max(0.0, err_stu - err_men) * 3.0)
        elif err_men > 0.12:
            target = 0.0
            conseq_w = min(2.5, 0.6 + err_men * 3.0)

        if target is not None:
            if self.mentor_trust_logits.grad is not None:
                self.mentor_trust_logits.grad.zero_()
            t_loss = conseq_w * F.binary_cross_entropy_with_logits(
                self.mentor_trust_logits[m_idx], torch.tensor(target, device=dev)
            )
            t_loss.backward()
            with torch.no_grad():
                self.mentor_trust_logits[m_idx] -= 0.25 * self.mentor_trust_logits.grad[m_idx]
                self.mentor_trust_logits.clamp_(-4.2, 4.2)
                self.mentor_trust_logits.grad.zero_()

        return z, True, mentor_rejected, False

    def run_episode(self, spec: EpisodeSpec, env: ContinuousWorld2D, learn: bool = True, allow_mentor: bool = True) -> dict:
        """
        完整回合闭环：同化旧习惯 -> 苏格拉底分歧实验 -> 脑内放电影规划 -> 现实执行
        -> 用实际执行动作 executed_acts 评估纯粹开环梦境偏差（彻底剥离重规划漂移！） -> 弹性更新世界模型与习惯代谢
        """
        s0 = torch.cat([START_POS.clone(), torch.zeros(2, device=DEVICE)], dim=0)
        h_idx, z = self.retrieve_habit_z(spec.vis_feat)

        challenged, mentor_rejected, mentor_ignored = False, False, False
        if learn and allow_mentor:
            z, challenged, mentor_rejected, mentor_ignored = self.socratic_mentor_challenge(s0, z, spec, env)

        z_start = z.clone()
        init_acts, _ = self.plan_in_imagination(s0, z, horizon=HORIZON)

        s = s0.clone()
        real_traj = [s.clone()]
        executed_acts = []
        ep_transitions = []
        ep_id_frames = []   # 累积本局观测帧，多帧联合辨识 z，彻底消除单帧 2 方程解 4 未知数的欠定问题！
        frame_errs = []
        hit_hazard = False
        cur_acts = init_acts
        plan_step_offset = 0
        need_replan = False
        replan_cd = 0
        allow_field_z = float(self.rigidity_base.item()) >= 6.0

        for t in range(HORIZON):
            # 事件驱动宽视野重规划（突遇反常立刻响应）+ t=3,7 两次闭环精修
            if (need_replan and replan_cd == 0) or t in (3, 7):
                cur_acts, _ = self.plan_in_imagination(s, z, horizon=HORIZON - t)
                plan_step_offset = 0
                need_replan = False
                replan_cd = 2
            if replan_cd > 0:
                replan_cd -= 1
            act = cur_acts[min(plan_step_offset, len(cur_acts) - 1)]
            plan_step_offset += 1

            with torch.no_grad():
                s_pred = self.predict_step(s, act, z)
            s_real = env.real_step(s, act, spec, noisy=True)
            err = float(torch.norm(s_pred[:2] - s_real[:2]).item())
            frame_errs.append(err)
            executed_acts.append(act.detach())
            acc_real_t = (s_real[2:] - s[2:]) / DT
            ep_id_frames.append((s[2:].detach(), act.detach(), acc_real_t.detach()))

            if torch.norm(s_real[:2] - HAZARD_POS).item() < HAZARD_RADIUS:
                hit_hazard = True

            # 多帧联合顺应隐向量 z（2 帧起满秩可唯一解出 [inv_m, drag, fx_ext, fy_ext]，零幽灵磁场！）
            if err > 0.025 or t == 1:
                vs = torch.stack([f[0] for f in ep_id_frames])
                as_ = torch.stack([f[1] for f in ep_id_frames])
                accs = torch.stack([f[2] for f in ep_id_frames])
                z_v = z.clone().detach().requires_grad_(True)
                for _ in range(12):
                    zb_ep = z_v.unsqueeze(0).expand(len(ep_id_frames), 4)
                    ab, af = self.compute_accel(vs, as_, zb_ep)
                    loss_z = F.mse_loss(ab + af, accs) + 0.14 * torch.abs(z_v[2:]).sum()
                    loss_z.backward()
                    with torch.no_grad():
                        z_v -= 0.30 * z_v.grad.clamp(-2.5, 2.5)
                        z_v[0].clamp_(0.4, 2.2); z_v[1].clamp_(0.02, 1.5)
                        if not allow_field_z:
                            z_v[2:].zero_()
                        else:
                            z_v[2:].clamp_(-2.5, 2.5)
                            z_v[2:][z_v[2:].abs() < 0.12] = 0.0
                        z_v.grad.zero_()
                z = z_v.detach()
                if err > 0.09 and t < HORIZON - 2:
                    need_replan = True
            if t == 1:
                z_after_2 = z.clone()

            ep_transitions.append((s.detach(), act.detach(), z.detach(), s_real.detach(), err))
            s = s_real
            real_traj.append(s.clone())

        # 纯粹的世界模型 14 步开环梦境检验：拿实际执行的 executed_acts，在更新本局世界权重之前放一遍电影！
        exec_acts_t = torch.stack(executed_acts, dim=0)  # [H, 2]
        pure_imagined_traj = self.imagine_rollout(s0, exec_acts_t.unsqueeze(0), z_start)[0]
        post2_imagined = self.imagine_rollout(real_traj[2], exec_acts_t[2:].unsqueeze(0), z_after_2)[0]
        real_traj_t = torch.stack(real_traj, dim=0)
        movie_err = float(torch.norm(pure_imagined_traj[:, :2] - real_traj_t[:, :2], dim=-1).mean().item())
        dyn_err_post2 = float(torch.norm(post2_imagined[:, :2] - real_traj_t[2:, :2], dim=-1).mean().item())

        # 本局结束后，用真实帧逐一弹性更新世界模型（蓄水池回放防遗忘）+ 刷新全局 2D 外场先验
        if learn:
            for (st, at, zt, sr, er) in ep_transitions:
                self.elastic_update_world(st, at, zt, sr, surprise_boost=1.4 if er > 0.08 else 1.0, inner_steps=3)
            with torch.no_grad():
                self.recent_field_z.copy_(0.55 * self.recent_field_z + 0.45 * z[2:])

        final_dist = float(torch.norm(real_traj_t[-1, :2] - GOAL_POS).item())
        reached_goal = (final_dist < GOAL_RADIUS) and (not hit_hazard)

        # 习惯库沉淀 + 真实自然遗忘代谢（激活 habit_life 递减淘汰）
        if learn:
            if h_idx >= 1:
                self.habit_life[h_idx] = min(50, self.habit_life[h_idx] + 8)
                self.habit_z[h_idx] = 0.75 * self.habit_z[h_idx] + 0.25 * z
            min_z_dist = min(torch.norm(z - hz).item() for hz in self.habit_z)
            if min_z_dist > 0.65 and np.mean(frame_errs[-4:]) < 0.08 and len(self.habit_z) < 10:
                self.habit_vis.append(spec.vis_feat.detach().clone())
                self.habit_z.append(z.clone())
                self.habit_life.append(30)
            elif min_z_dist <= 0.65:
                self.habit_z[h_idx] = 0.85 * self.habit_z[h_idx] + 0.15 * z
            for i in range(len(self.habit_life) - 1, 0, -1):
                self.habit_life[i] -= 1
                if self.habit_life[i] <= 0:
                    self.habit_vis.pop(i); self.habit_z.pop(i); self.habit_life.pop(i)
                    self.habits_pruned += 1

        return {
            "reached_goal": reached_goal,
            "hit_hazard": hit_hazard,
            "final_dist": final_dist,
            "movie_err": movie_err,
            "dyn_err_post2": dyn_err_post2,
            "step_err": float(np.mean(frame_errs)),
            "imagined_traj": pure_imagined_traj.detach().cpu().numpy(),
            "real_traj": real_traj_t.detach().cpu().numpy(),
            "rigidity_base": float(self.rigidity_base.item()),
            "rigidity_field": float(self.rigidity_field.item()),
            "trust_honest": self.get_mentor_trust("诚实导师"),
            "trust_fox": self.get_mentor_trust("老狐狸导师"),
            "challenged": challenged,
            "mentor_rejected": mentor_rejected,
            "mentor_ignored": mentor_ignored,
        }

    def save_checkpoint(self, path: str):
        torch.save({
            "state_dict": self.state_dict(),
            "habit_vis": [t.detach().cpu() for t in self.habit_vis],
            "habit_z": [t.detach().cpu() for t in self.habit_z],
            "habit_life": list(self.habit_life),
        }, path)

    def load_checkpoint(self, path: str, map_location=None):
        dev = self.mentor_trust_logits.device
        ckpt = torch.load(path, map_location=map_location or dev, weights_only=False)
        self.load_state_dict(ckpt["state_dict"])
        self.habit_vis = [t.to(dev) for t in ckpt["habit_vis"]]
        self.habit_z = [t.to(dev) for t in ckpt["habit_z"]]
        self.habit_life = list(ckpt["habit_life"])


# ==============================================================================
# 3. 运行连续 2D 世界模型演化（纪元1: 35局 -> 纪元2突发磁场: 55局）并绘三联可视化图
# ==============================================================================

def main():
    print("=" * 76)
    print("    AxiomShift v4（世界模型雏形）· 脑内放电影 + 全软刚度 + 苏格拉底导师")
    print("=" * 76)
    world = ContinuousWorld2D(DEVICE)
    agent = AxiomShiftWorldV4().to(DEVICE)

    movie_errs, rig_base_h, rig_field_h = [], [], []
    trust_honest_h, trust_fox_h, goal_h, haz_h = [], [], [], []
    snap_era1, snap_era2_shock, snap_era2_mastered = None, None, None
    fox_challenges, fox_rejects, fox_ignored = 0, 0, 0

    for ep in range(90):
        era = 1 if ep < 35 else 2
        spec = world.sample_episode(ep, era=era)
        # 第 35 局真正禁言导师（allow_mentor=False），纯看旧世界模型盲撞突发磁场的冲击！
        allow_m = (ep != 35)
        if ep == 35:
            spec = EpisodeSpec(ep, 2, 1.15, 0.30, 1.55, torch.tensor([1.15, 0.30], device=DEVICE), "老狐狸导师", True)
        res = agent.run_episode(spec, world, learn=True, allow_mentor=allow_m)

        movie_errs.append(res["movie_err"])
        rig_base_h.append(res["rigidity_base"])
        rig_field_h.append(res["rigidity_field"])
        trust_honest_h.append(res["trust_honest"])
        trust_fox_h.append(res["trust_fox"])
        goal_h.append(1.0 if res["reached_goal"] else 0.0)
        haz_h.append(1.0 if res["hit_hazard"] else 0.0)

        if spec.mentor_is_hallu:
            if res["mentor_ignored"]:
                fox_ignored += 1
            elif res["challenged"]:
                fox_challenges += 1
                if res["mentor_rejected"]:
                    fox_rejects += 1

        if ep == 32:
            snap_era1 = res
        elif ep == 35:
            snap_era2_shock = res
        elif ep == 88:
            snap_era2_mastered = res

    # ---------- 纪元 3：关闭磁场重返纪元 1（10 局，learn=False 零微调防灾难性遗忘回测！） ----------
    ret_goals, ret_dyn = [], []
    for ep in range(10):
        spec_ret = world.sample_episode(90 + ep, era=1)
        res_ret = agent.run_episode(spec_ret, world, learn=False, allow_mentor=False)
        ret_goals.append(1.0 if res_ret["reached_goal"] else 0.0)
        ret_dyn.append(res_ret["dyn_err_post2"])

    # 保存并实测回载
    ckpt_path = os.path.join(DIR, "axiomshift_v4.pt")
    agent.save_checkpoint(ckpt_path)
    reloaded = AxiomShiftWorldV4().to(DEVICE)
    reloaded.load_checkpoint(ckpt_path, map_location=DEVICE)

    # 打印清晰验收报告
    e1_goal = 100 * np.mean(goal_h[15:35])
    e2_early_goal = 100 * np.mean(goal_h[35:45])
    e2_late_goal = 100 * np.mean(goal_h[65:90])
    e2_late_haz = 100 * np.mean(haz_h[65:90])

    print(f"  ① 纪元1(经典稳态, 15-34局) : 进终点率={e1_goal:.1f}% | 纯开环梦境偏差={np.mean(movie_errs[15:35]):.3f}")
    print(f"  ② 纪元2(真盲撞磁场, 35-44) : 进终点率={e2_early_goal:.1f}% | 首局纯开环偏差={snap_era2_shock['movie_err']:.3f} | 撞陷阱={snap_era2_shock['hit_hazard']}")
    print(f"  ③ 纪元2(改写世界后, 65-89) : 进终点率={e2_late_goal:.1f}% | 撞陷阱率={e2_late_haz:.1f}% | 纯开环梦境偏差={np.mean(movie_errs[65:90]):.3f}")
    print(f"  ④ 全软弹性刚度(严格分工!)  : 基础律 Omega 0.00 -> 纪元1末={rig_base_h[34]:.2f} -> 纪元2末={rig_base_h[-1]:.2f} | 磁场律 Omega 纪元1末={rig_field_h[34]:.2f} -> 纪元2末={rig_field_h[-1]:.2f}")
    print(f"  ⑤ 苏格拉底导师(无or短路)   : 诚实导师={trust_honest_h[-1]:.3f} | 老狐狸={trust_fox_h[-1]:.3f} | 拆穿={fox_rejects}/{fox_challenges} | 拉黑拒陪={fox_ignored}次")
    print(f"  ⑥ 防遗忘回测(重返无磁场10局): 零微调进终点率={100*np.mean(ret_goals):.1f}% | 辨识z后12步开环动力学误差={np.mean(ret_dyn):.3f}")
    print(f"  💾 完整存档与习惯代谢      : {ckpt_path} ({os.path.getsize(ckpt_path)/1024:.1f} KB) | 现存习惯={len(reloaded.habit_z)}个, 已淘汰={agent.habits_pruned}个 ✅")

    # ---------- 绘制三联可视化图（梦境 vs 现实轨迹 + 弹性刚度 + 苏格拉底导师） ----------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=140)

    # 图1：2D 物理沙盘——脑内电影（虚线）vs 现实真实轨迹（实线）
    ax = axes[0]
    haz_c = plt.Circle((HAZARD_POS[0].item(), HAZARD_POS[1].item()), HAZARD_RADIUS, color="#e63946", alpha=0.22, label="高危陷阱区")
    goal_c = plt.Circle((GOAL_POS[0].item(), GOAL_POS[1].item()), GOAL_RADIUS, color="#2a9d8f", alpha=0.25, label="目标终点区")
    ax.add_patch(haz_c); ax.add_patch(goal_c)
    ax.scatter([START_POS[0].item()], [START_POS[1].item()], c="#1d3557", s=70, zorder=5, label="起点")

    for snap, col, tag in [
        (snap_era1, "#457b9d", "纪元1经典"),
        (snap_era2_shock, "#e76f51", "纪元2首局(撞磁场打脸)"),
        (snap_era2_mastered, "#2a9d8f", "纪元2升级后(抗磁绕坑)"),
    ]:
        im_t, rl_t = snap["imagined_traj"], snap["real_traj"]
        ax.plot(im_t[:, 0], im_t[:, 1], color=col, ls="--", lw=1.6, alpha=0.75)
        ax.plot(rl_t[:, 0], rl_t[:, 1], color=col, ls="-", lw=2.4, label=f"{tag}(实线现实/虚线脑内)")

    ax.set_xlim(-3.0, 3.3); ax.set_ylim(-2.1, 2.5)
    ax.set_title("2D 沙盘：脑内电影(虚) vs 现实轨迹(实)", fontsize=11, fontweight="bold")
    ax.set_xlabel("X 坐标"); ax.set_ylabel("Y 坐标")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.25)

    # 图2：全软弹性刚度 Omega 与梦境偏差演化
    ax = axes[1]
    xs = list(range(90))
    ax.axvline(35, color="#e63946", ls=":", lw=1.6, label="纪元2：突发横向磁场")
    ax.plot(xs, rig_base_h, color="#2b59c3", lw=2.2, label="基础力学刚度 Omega_base")
    ax.plot(xs, rig_field_h, color="#2a9d8f", lw=2.2, label="扩展磁场刚度 Omega_field")
    ax2 = ax.twinx()
    ax2.plot(xs, movie_errs, color="#f4a261", lw=1.7, alpha=0.85, label="脑内vs现实偏差(右轴)")
    ax2.set_ylabel("梦境轨迹偏差", color="#d97706")
    ax.set_title("无只读锁：弹性刚度 Omega 与梦境误差", fontsize=11, fontweight="bold")
    ax.set_xlabel("交互回合数"); ax.set_ylabel("刚度权重 Omega")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)

    # 图3：苏格拉底导师批判性信任演化 + 滑动过关率
    ax = axes[2]
    ax.axvline(35, color="#e63946", ls=":", lw=1.6)
    win_goal = [np.mean(goal_h[max(0, i - 9):i + 1]) for i in range(90)]
    ax.plot(xs, trust_honest_h, color="#2a9d8f", lw=2.3, label="诚实导师信任权重")
    ax.plot(xs, trust_fox_h, color="#e63946", lw=2.3, label="老狐狸导师信任权重")
    ax.plot(xs, win_goal, color="#264653", lw=2.0, ls="--", label="10局滑动进终点率")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("苏格拉底导师批判吸收 & 任务成功率", fontsize=11, fontweight="bold")
    ax.set_xlabel("交互回合数"); ax.set_ylabel("权重 / 成功率")
    ax.legend(fontsize=8.2, loc="center right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_img = os.path.join(DIR, "v4_world_model.png")
    plt.savefig(out_img)
    print(f"  🎨 可视化图表已保存        : {out_img}")


if __name__ == "__main__":
    main()
