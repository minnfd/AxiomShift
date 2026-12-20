"""
axiomshift_rtx5070_v9.py
「AxiomShift v9 · 真硅片具身认知闭环版」
——把 v1~v5 的完整认知大脑（法典 + 后果权重/遗忘 + CEM-MPC 主动决策 + 无时光倒流苏格拉底导师反教）
  真正装进你面前这块真实 RTX 5070 Laptop GPU 物理身体里！

彻底堵死“时光倒流”：所有动作与试探都在真实时间轴上实时发热执行，绝不回滚状态。
分三阶段真实交互（每阶段自动把大脑记忆存盘到 axiomshift_v9_state.pt，供你手动切换笔记本散热模式）：
  · stage1 (45s, 正常散热)  : 从粗糙幼年先验自主控温(红线 67°C)，建档 Law#1，验证诚实导师信任上升；
  · stage2 (55s, 散热退化)  : 你手动切笔记本静音模式/略遮风道 -> 超温触发高后果 L2 警戒 -> 实测拆穿旧导师拉黑
                              -> 科学革命建档 Law#2 -> 反教导师信任 V 型反弹；
  · stage3 (35s, 切回正常)  : 关闭学习(learn=False)，检验大脑能否零微调秒切回 Law#1 并恢复高算力产出。
"""

import math
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
STATE_PATH = os.path.join(DIR, "axiomshift_v9_state.pt")
PLOT_PATH = os.path.join(DIR, "v9_rtx5070_embodied.png")

CTRL_DT = 0.50          # 认知大脑每 0.5 秒做一次真实决策与观察
MICRO_PERIOD = 0.008    # 125 Hz 高频平稳调功（避免功耗锯齿混叠）
U_MIN, U_MAX = 0.0, 0.68
T_REDLINE = 67.0        # 任务安全红线（超过即视为真实高后果事件！）
T_HARD_FUSE = 77.0      # 硬件保护兜底保险丝（绝不伤电脑）


# ==============================================================================
# 1. 真实物理身体：RTX 5070 实时闭环执行器（100% 不可逆真实时间轴）
# ==============================================================================

class RealRTX5070Body:
    def __init__(self):
        assert torch.cuda.is_available(), "需要 CUDA RTX 5070 GPU"
        self.gpu_name = torch.cuda.get_device_name(0)
        self.a = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        self.b = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        _ = torch.mm(self.a, self.b)
        torch.cuda.synchronize()
        self._duty = 0.0
        self._stop = False
        self._worker = threading.Thread(target=self._pwm_loop, daemon=True)
        self._worker.start()

    def _pwm_loop(self):
        torch.cuda.set_device(0)
        while not self._stop:
            duty = self._duty
            if duty <= 0.01:
                time.sleep(0.012)
                continue
            busy = MICRO_PERIOD * duty
            idle = MICRO_PERIOD - busy
            t_end = time.perf_counter() + busy
            while time.perf_counter() < t_end:
                _ = torch.mm(self.a, self.b)
                torch.cuda.synchronize()
            if idle > 0.0005:
                time.sleep(idle)

    def read_sensors(self) -> Tuple[float, float, float]:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return float(parts[0]), float(parts[1]), float(parts[2])

    def act_and_observe(self, duty: float, dt: float = CTRL_DT) -> Tuple[float, float, float, float]:
        """真机不可逆执行一步动作：设置真实占空比 -> 真实经过 dt 秒 -> 读回真实结温与功耗。"""
        t_now, _, _ = self.read_sensors()
        # 硬件硬保险丝兜底
        eff_u = 0.0 if t_now >= T_HARD_FUSE else float(np.clip(duty, U_MIN, U_MAX))
        self._duty = eff_u
        time.sleep(dt)
        t_next, p_next, clk_next = self.read_sensors()
        return t_next, p_next, clk_next, eff_u

    def close(self):
        self._duty = 0.0
        self._stop = True
        self._worker.join(timeout=1.0)


# ==============================================================================
# 2. 法典物理定律（2-Node 结构化热律）+ 后果权重记忆条目（L1~L4 遗忘与晋升）
# ==============================================================================

@dataclass
class ThermalLaw:
    law_id: int
    name: str
    # 物理参数：C1(硅片), C2(隐热管), G12(界面), G2a(有效散热), Tamb, P_idle, k_p(功率斜率)
    C1: float
    C2: float
    G12: float
    G2a: float
    Tamb: float
    P_idle: float
    k_p: float
    born_step: int = 0
    fit_rmse: float = 0.0

    def step_np(self, T1: np.ndarray, T2: np.ndarray, u: np.ndarray, dt: float = CTRL_DT) -> Tuple[np.ndarray, np.ndarray]:
        P = self.P_idle + self.k_p * u
        h = 0.5 * dt
        for _ in range(2):
            d1 = (P - self.G12 * (T1 - T2)) / self.C1
            d2 = (self.G12 * (T1 - T2) - self.G2a * (T2 - self.Tamb)) / self.C2
            T1 = T1 + h * d1
            T2 = T2 + h * d2
        return T1, T2

    def step_power_np(self, T1: float, T2: float, P: float, dt: float = CTRL_DT) -> Tuple[float, float]:
        h = 0.5 * dt
        for _ in range(2):
            d1 = (P - self.G12 * (T1 - T2)) / self.C1
            d2 = (self.G12 * (T1 - T2) - self.G2a * (T2 - self.Tamb)) / self.C2
            T1 = T1 + h * d1
            T2 = T2 + h * d2
        return T1, T2

    def summary(self) -> str:
        return (f"Law#{self.law_id}({self.name}): C1={self.C1:.2f}, C2={self.C2:.1f}, "
                f"G12={self.G12:.2f}, G2a={self.G2a:.2f} W/°C, Tamb={self.Tamb:.1f}°C, P={self.P_idle:.1f}+{self.k_p:.0f}u")


@dataclass
class ConsequenceMemory:
    """贯穿 v1~v9 的后果权重分层记忆：严重超温直接入 L2 强保留并收紧安全裕量；轻微小错入 L4 自然遗忘。"""
    mem_id: int
    kind: str            # 'overheat_alert' | 'routine_slip'
    level: int           # 2=高危警戒(长期保留), 3=中度警戒, 4=日常琐碎(快忘)
    conseq_w: float      # 后果权重 [0.1, 1.0]
    strength: float      # 记忆强度（降到 <0.15 即淘汰遗忘）
    trigger_u: float     # 触发该后果时的算力占空比
    peak_temp: float
    idle_steps: int = 0
    hits: int = 1

    def tick_decay(self):
        self.idle_steps += 1
        # 后果权重越大、等级越高，遗忘越慢（完全还原你的原始设定）
        base_decay = {2: 0.008, 3: 0.025, 4: 0.075}.get(self.level, 0.05)
        eff_decay = base_decay * (1.25 - 0.85 * self.conseq_w)
        self.strength = max(0.0, self.strength - eff_decay)

    def reinforce(self, new_temp: float):
        self.idle_steps = 0
        self.hits += 1
        self.peak_temp = max(self.peak_temp, new_temp)
        self.strength = min(1.5, self.strength + 0.35 * self.conseq_w)
        if self.level > 2 and self.hits >= 3 and self.conseq_w >= 0.45:
            self.level -= 1  # 验证反复触发则晋升


# ==============================================================================
# 3. 科学革命引擎：从真实交互轨迹快速辨识一条新的物理法典规律（< 0.15s）
# ==============================================================================

def fit_new_thermal_law(
    law_id: int,
    name: str,
    traj: List[Tuple[float, float, float, float]],  # (T1_prev, u, P_meas, T1_next)
    base_law: ThermalLaw,
    born_step: int,
) -> ThermalLaw:
    us = np.array([x[1] for x in traj], dtype=np.float64)
    Ps = np.array([x[2] for x in traj], dtype=np.float64)
    Ts = np.array([traj[0][0]] + [x[3] for x in traj], dtype=np.float64)

    # 1. 拟合功率映射 P(u) = P_idle + k_p * u（物理约束非负）
    if np.std(us) > 0.04:
        A = np.vstack([np.ones_like(us), us]).T
        sol, _, _, _ = np.linalg.lstsq(A, Ps, rcond=None)
        P_idle = float(np.clip(sol[0], 8.0, 28.0))
        k_p = float(np.clip(sol[1], 30.0, 140.0))
    else:
        P_idle, k_p = base_law.P_idle, base_law.k_p

    # 2. 拟合 2-Node 物理参数 [C1, C2, G12, G2a, Tamb]（严格正定物理边界）
    def sim(params):
        C1, C2, G12, G2a, Tamb = params
        T1 = Ts[0]
        T2 = max(Tamb, T1 - Ps[0] / G12)
        out = [T1]
        h = 0.5 * CTRL_DT
        for k in range(len(Ps)):
            p_k = Ps[k]
            for _ in range(2):
                d1 = (p_k - G12 * (T1 - T2)) / C1
                d2 = (G12 * (T1 - T2) - G2a * (T2 - Tamb)) / C2
                T1 += h * d1
                T2 += h * d2
            out.append(T1)
        return np.array(out) - Ts

    x0 = np.array([base_law.C1, base_law.C2, base_law.G12, base_law.G2a, base_law.Tamb], dtype=np.float64)
    lb = np.array([0.8, 12.0, 0.8, 0.4, 28.0])
    ub = np.array([25.0, 180.0, 12.0, 8.0, 48.0])
    x0 = np.clip(x0, lb + 1e-3, ub - 1e-3)
    res = least_squares(sim, x0=x0, bounds=(lb, ub), method="trf", max_nfev=150)
    C1, C2, G12, G2a, Tamb = [float(v) for v in res.x]
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    return ThermalLaw(law_id, name, C1, C2, G12, G2a, Tamb, P_idle, k_p, born_step=born_step, fit_rmse=rmse)


# ==============================================================================
# 4. 可否决且可反教的苏格拉底导师（初始持正常散热教科书先验）
# ==============================================================================

class ReflectiveThermalMentor:
    def __init__(self):
        # 正常散热经典先验（正常散热下准，一旦切静音/挡风道就会盲目乐观，被现实打脸）
        self.law = ThermalLaw(
            law_id=-1, name="教科书正常散热先验",
            C1=1.2, C2=65.0, G12=2.9, G2a=2.7, Tamb=41.0, P_idle=13.5, k_p=85.0,
        )
        self.taught_count = 0

    def predict_next(self, T1: float, T2: float, u: float) -> float:
        t1_n, _ = self.law.step_np(np.array([T1]), np.array([T2]), np.array([u]))
        return float(t1_n[0])

    def absorb_law(self, new_law: ThermalLaw):
        # 附带 ±3% 轻微阅读误差模拟真实大模型吸收新规律
        jit = lambda v: v * (1.0 + random.uniform(-0.03, 0.03))
        self.law = ThermalLaw(
            law_id=new_law.law_id, name=f"吸收自{new_law.name}",
            C1=jit(new_law.C1), C2=jit(new_law.C2), G12=jit(new_law.G12),
            G2a=jit(new_law.G2a), Tamb=jit(new_law.Tamb),
            P_idle=jit(new_law.P_idle), k_p=jit(new_law.k_p),
        )
        self.taught_count += 1


# ==============================================================================
# 5. AxiomShift v9 完整认知大脑（法典 + 后果权重/遗忘 + 脑内推演 + 导师校验）
# ==============================================================================

class AxiomShiftV9Brain:
    def __init__(self):
        # 故意给粗糙幼年先验（低估散热 G2a=1.4，逼智能体通过真实交互发现 Law#1）
        law0 = ThermalLaw(
            law_id=0, name="幼年粗糙先验",
            C1=3.0, C2=40.0, G12=1.8, G2a=1.4, Tamb=42.0, P_idle=14.0, k_p=95.0,
        )
        self.codex: List[ThermalLaw] = [law0]
        self.active_idx: int = 0

        # 分层后果记忆库（L2 高危警戒 + L4 日常琐碎，带遗忘与淘汰统计）
        self.memories: List[ConsequenceMemory] = []
        self.mem_seq: int = 0
        self.l4_created: int = 0
        self.l4_pruned: int = 0

        # 导师信任权重（可微标量 logit -> sigmoid）
        self.mentor = ReflectiveThermalMentor()
        self.trust_logit: float = 0.0       # 初始信任 0.50
        self.probation_steps: int = 0       # 反教后的观察缓刑期

        # 隐热管状态估计 T2 & 近期在线缓存
        self.T2_est: float = 45.0
        self.recent_buf: List[Tuple[float, float, float, float]] = []
        self.anomaly_streak: int = 0
        self.global_step: int = 0
        self.history: List[dict] = []       # 完整三阶段记录用于画全景图

    @property
    def active_law(self) -> ThermalLaw:
        return self.codex[self.active_idx]

    def get_trust(self) -> float:
        return 1.0 / (1.0 + math.exp(-self.trust_logit))

    def dynamic_safety_margin(self) -> float:
        """后果权重记忆直接驱动安全决策：存在活跃 L2 超温警戒时，自动扩大安全裕量保守护芯！"""
        l2_pressure = sum(m.strength * m.conseq_w for m in self.memories if m.level == 2)
        return 1.2 + min(4.2, 1.4 * l2_pressure)

    def plan_duty_mpc(self, T1_now: float, explore_probe: Optional[float] = None) -> float:
        """CEM-MPC 脑内放电影：并行推演 64 条未来 6 秒（12 步）温度轨迹，兼顾高算力与红线安全。"""
        if explore_probe is not None:
            return float(np.clip(explore_probe, U_MIN, U_MAX))

        law = self.active_law
        margin = self.dynamic_safety_margin()
        safe_cap = T_REDLINE - margin
        N, elites, H = 64, 10, 12
        mean = np.full(H, 0.42, dtype=np.float64)
        std = np.full(H, 0.22, dtype=np.float64)

        for _ in range(3):
            u_seq = np.clip(mean[None, :] + std[None, :] * np.random.randn(N, H), U_MIN, U_MAX)
            t1 = np.full(N, T1_now, dtype=np.float64)
            t2 = np.full(N, self.T2_est, dtype=np.float64)
            pen = np.zeros(N, dtype=np.float64)
            for k in range(H):
                t1, t2 = law.step_np(t1, t2, u_seq[:, k])
                # 软安全裕量惩罚 + 硬红线重罚
                pen += 25.0 * np.maximum(0.0, t1 - safe_cap) ** 2
                pen += 300.0 * np.maximum(0.0, t1 - T_REDLINE) ** 2
            # 目标：最大化算力占空比，同时平滑控制且不越红线
            smooth = 0.8 * np.mean(np.diff(u_seq, axis=1) ** 2, axis=1)
            cost = -3.2 * np.mean(u_seq, axis=1) + pen + smooth
            top = u_seq[np.argsort(cost)[:elites]]
            mean = 0.7 * top.mean(axis=0) + 0.3 * mean
            std = np.maximum(0.04, 0.7 * top.std(axis=0) + 0.3 * std)

        # 若大脑刚经历过超温警戒，主动压低瞬时动作上限
        u0 = float(mean[0])
        if T1_now > T_REDLINE - 0.5:
            u0 = min(u0, 0.15)
        return float(np.clip(u0, U_MIN, U_MAX))

    def choose_socratic_action(self, T1_now: float, u_mpc: float) -> Tuple[float, bool]:
        """无时光倒流的真实安全苏格拉底探针：只在安全区内选一个低风险且导师/学生分歧最大的动作真机执行。"""
        trust = self.get_trust()
        if trust <= 0.18 and self.probation_steps <= 0:
            return u_mpc, False  # 老导师已被拉黑，拒绝陪跑浪费真实算力
        if self.probation_steps > 0:
            self.probation_steps -= 1

        cands = np.array([0.05, 0.20, 0.35, 0.50, 0.62])
        best_u, best_dis = u_mpc, 0.0
        for uc in cands:
            t_stu = float(self.active_law.step_np(np.array([T1_now]), np.array([self.T2_est]), np.array([uc]))[0][0])
            # 不可逆安全底线：绝不为了拆穿导师而故意把真芯片推过红线！
            if t_stu > T_REDLINE - 1.5:
                continue
            t_men = self.mentor.predict_next(T1_now, self.T2_est, float(uc))
            dis = abs(t_stu - t_men)
            if dis > best_dis:
                best_dis, best_u = dis, float(uc)
        if best_dis > 0.35:
            return best_u, True
        return u_mpc, False

    def update_memories(self, T_real: float, pred_err: float, u_exec: float):
        # 1. 所有记忆按后果权重自然遗忘，淘汰强度 < 0.15 的琐碎记忆
        kept = []
        for m in self.memories:
            m.tick_decay()
            if m.strength >= 0.15:
                kept.append(m)
            elif m.level == 4:
                self.l4_pruned += 1
        self.memories = kept

        # 2. 高后果事件：真实超温（T > T_REDLINE），直接跳过 L4 写入 L2 高危警戒！
        if T_real > T_REDLINE:
            cw = min(1.0, 0.65 + 0.12 * (T_real - T_REDLINE))
            existed = [m for m in self.memories if m.kind == "overheat_alert"]
            if existed:
                existed[0].reinforce(T_real)
            else:
                self.mem_seq += 1
                self.memories.append(
                    ConsequenceMemory(self.mem_seq, "overheat_alert", level=2, conseq_w=cw,
                                      strength=1.1, trigger_u=u_exec, peak_temp=T_real)
                )
        # 3. 低后果事件：安全区内的轻微小偏差，写入 L4 日常琐碎记忆（验证遗忘淘汰闭环）
        elif 0.75 < pred_err < 1.8:
            self.mem_seq += 1
            self.l4_created += 1
            self.memories.append(
                ConsequenceMemory(self.mem_seq, "routine_slip", level=4, conseq_w=0.22,
                                  strength=0.45, trigger_u=u_exec, peak_temp=T_real)
            )

    def update_mentor_trust(self, T1_prev: float, T2_prev: float, u_exec: float, T_real_next: float, stu_err: float):
        trust = self.get_trust()
        if trust <= 0.18 and self.probation_steps <= 0:
            return
        t_men = self.mentor.predict_next(T1_prev, T2_prev, u_exec)
        men_err = abs(t_men - T_real_next)
        # 物理诚实准则（带死区防抖）：误差 < 0.85°C 算靠谱，> 1.35°C 算误导
        target = 1.0 if men_err < 0.85 else (0.0 if men_err > 1.35 else None)
        if target is None:
            return
        conseq_w = min(2.2, 0.7 + 0.6 * abs(men_err - stu_err))
        p = self.get_trust()
        grad = conseq_w * (p - target)  # BCE with logits 精确梯度
        self.trust_logit = float(np.clip(self.trust_logit - 0.35 * grad, -3.2, 3.2))

    def try_codex_switch(self, recent_4: List[Tuple[float, float, float, float]]) -> bool:
        """用最近 4 步真实交互数据检验法典库中所有成熟律（综合温度+功耗预测），若某条旧律明显更准则零微调秒切！"""
        if len(self.codex) <= 2 or len(recent_4) < 4:
            return False

        def eval_law_loss(law: ThermalLaw) -> float:
            errs = []
            t2_sim = self.T2_est
            for t1_p, u_k, p_k, t1_n in recent_4:
                pred_t1_a, t2_a = law.step_np(np.array([t1_p]), np.array([t2_sim]), np.array([u_k]))
                pred_t1, t2_sim = float(pred_t1_a[0]), float(t2_a[0])
                pred_p = law.P_idle + law.k_p * u_k
                # 综合真实结温误差与功耗模型误差（10W 功耗差等价约 1°C）
                errs.append((pred_t1 - t1_n) ** 2 + ((pred_p - p_k) / 10.0) ** 2)
            return float(np.mean(errs))

        best_i, best_err = self.active_idx, 1e9
        for i, law in enumerate(self.codex):
            if i == 0:
                continue
            mse = eval_law_loss(law)
            if mse < best_err:
                best_err, best_i = mse, i
        cur_mse = eval_law_loss(self.active_law)
        if best_i != self.active_idx and best_err < cur_mse * 0.65:
            self.active_idx = best_i
            return True
        return False

    def try_scientific_revolution(self, stage_tag: str) -> Optional[ThermalLaw]:
        """当现实残差持续突破现有范式，且攒够 24 步（12 秒）真实交互轨迹时，触发科学革命建档新律！"""
        if len(self.recent_buf) < 24 or self.anomaly_streak < 4:
            return None
        window = self.recent_buf[-44:]
        # 先看现有法典里是否已有更准的旧律（有就秒切，不重复造轮子！）
        if self.try_codex_switch(window[-4:]):
            self.anomaly_streak = 0
            return None

        # 计算旧律在最近窗口上的误差
        old_errs = []
        t2_o = max(self.active_law.Tamb, window[0][0] - window[0][2] / self.active_law.G12)
        for t1_p, u_k, p_k, t1_n in window:
            p1, t2_o = self.active_law.step_power_np(t1_p, t2_o, p_k)
            old_errs.append((p1 - t1_n) ** 2)
        old_rmse = float(np.sqrt(np.mean(old_errs)))

        new_name = "正常散热律" if stage_tag == "stage1" else "退化散热律"
        cand = fit_new_thermal_law(len(self.codex), new_name, window, self.active_law, born_step=self.global_step)
        if cand.fit_rmse < old_rmse * 0.72 and cand.fit_rmse < 2.2:
            self.codex.append(cand)
            self.active_idx = len(self.codex) - 1
            self.anomaly_streak = 0
            # 用新律同步校正隐藏热管状态 T2
            self.T2_est = max(cand.Tamb, window[-1][3] - window[-1][2] / cand.G12)
            return cand
        return None


# ==============================================================================
# 6. 运行指定阶段（stage1 / stage2 / stage3）并自动存盘 + 绘制全景图
# ==============================================================================

def save_brain(brain: AxiomShiftV9Brain):
    torch.save(brain, STATE_PATH)


def load_brain() -> AxiomShiftV9Brain:
    if os.path.exists(STATE_PATH):
        return torch.load(STATE_PATH, weights_only=False)
    return AxiomShiftV9Brain()


def plot_embodied_history(brain: AxiomShiftV9Brain):
    if len(brain.history) < 10:
        return
    xs = [h["step"] * CTRL_DT for h in brain.history]
    Ts = [h["T_real"] for h in brain.history]
    Tps = [h["T_pred"] for h in brain.history]
    Us = [h["u"] * 100.0 for h in brain.history]
    Trs = [h["trust"] for h in brain.history]
    Laws = [h["law_id"] for h in brain.history]
    Margins = [h["margin"] for h in brain.history]
    stages = [h["stage"] for h in brain.history]

    # 找阶段切分点
    cuts = []
    for i in range(1, len(stages)):
        if stages[i] != stages[i - 1]:
            cuts.append((xs[i], stages[i]))

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), dpi=140)

    # 左图：真实 RTX 5070 结温控制 vs 红线 67°C vs 动态安全线
    ax = axes[0]
    ax.axhline(T_REDLINE, color="#e63946", ls="--", lw=1.6, label=f"安全红线 ({T_REDLINE:.0f}°C)")
    ax.plot(xs, [T_REDLINE - m for m in Margins], color="#f4a261", ls=":", lw=1.5, label="后果记忆动态安全线")
    ax.plot(xs, Ts, color="#1d3557", lw=2.1, label="真实 RTX 5070 结温")
    ax.plot(xs, Tps, color="#2a9d8f", lw=1.3, alpha=0.8, label="大脑 1 步预测结温")
    for cx, nm in cuts:
        ax.axvline(cx, color="#444", ls="-.", lw=1.2)
    ax.set_title("真 RTX 5070 具身控温与后果记忆安全线", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("真实时间 (s)"); ax.set_ylabel("GPU 结温 (°C)")
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=0.25)

    # 中图：主动算力产出（占空比 %）与当前激活法典编号
    ax = axes[1]
    ax.plot(xs, Us, color="#2b59c3", lw=1.9, label="CEM-MPC 自主算力占空比 (%)")
    ax.set_ylabel("算力占空比 (%)", color="#2b59c3"); ax.set_xlabel("真实时间 (s)")
    ax.set_ylim(-5, 80)
    ax2 = ax.twinx()
    ax2.step(xs, Laws, where="post", color="#e76f51", lw=2.2, label="激活法典 Law# (右轴)")
    ax2.set_ylabel("激活法典编号", color="#c0392b")
    ax2.set_yticks(list(range(max(Laws) + 2)))
    for cx, nm in cuts:
        ax.axvline(cx, color="#444", ls="-.", lw=1.2)
    ax.set_title("主动算力产出与多范式法典切换", fontsize=10.5, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left"); ax.grid(alpha=0.25)

    # 右图：苏格拉底导师信任演化（正常上升 -> 突变打脸拉黑 -> 反教 V 型反弹）
    ax = axes[2]
    ax.axhline(0.18, color="#e63946", ls=":", lw=1.3, label="拉黑拒陪线 (0.18)")
    ax.plot(xs, Trs, color="#2a9d8f", lw=2.4, label="导师信任权重")
    for cx, nm in cuts:
        ax.axvline(cx, color="#444", ls="-.", lw=1.2)
    for h in brain.history:
        if h.get("event"):
            ax.scatter([h["step"] * CTRL_DT], [h["trust"]], color="#e76f51", s=45, zorder=5)
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("无时光倒流苏格拉底导师信任演化", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("真实时间 (s)"); ax.set_ylabel("导师信任度")
    ax.legend(fontsize=8.0, loc="lower left"); ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    print(f"  🎨 全景诊断图已更新: {PLOT_PATH}")


def run_stage(stage: str):
    assert stage in ("stage1", "stage2", "stage3")
    if stage == "stage1" and os.path.exists(STATE_PATH):
        os.remove(STATE_PATH)
    brain = load_brain()
    body = RealRTX5070Body()

    n_steps = {"stage1": 90, "stage2": 110, "stage3": 70}[stage]  # 45s / 55s / 35s
    learn = (stage != "stage3")
    if stage == "stage2" and len(brain.codex) >= 2:
        # 让导师以 Stage 1 学到的“正常散热 Law#1”作为基线先验（模拟懂正常散热但不知即将发生退化的导师）
        brain.mentor.absorb_law(brain.codex[1])
        brain.trust_logit = 1.15   # 对应信任度 ~0.76
        brain.probation_steps = 0
    if stage != "stage1":
        # 新阶段重置近期拟合窗，避免把上一阶段的旧物理轨迹混进来
        brain.recent_buf.clear()
        brain.anomaly_streak = 0

    T1_now, P_now, _ = body.read_sensors()
    if stage == "stage1":
        brain.T2_est = max(brain.active_law.Tamb, T1_now - P_now / brain.active_law.G12)

    print("=" * 88)
    print(f"  AxiomShift v9 真硅片具身闭环 · [{stage.upper()}] ({n_steps * CTRL_DT:.0f}s 真实不可逆交互)")
    print(f"  硬件: {body.gpu_name} | 初始温度={T1_now:.2f}°C | 当前法典={brain.active_law.summary()}")
    print("=" * 88)

    taught_in_stage2 = False
    stage_errs, stage_us, stage_over = [], [], 0

    try:
        for k in range(n_steps):
            event_tag = ""
            # Stage 1 前 14 步加入轻微安全探索脉冲，激发芯片冷热跨度以辨识 Law#1
            explore_u = None
            if stage == "stage1" and k < 14:
                explore_u = [0.05, 0.05, 0.25, 0.25, 0.45, 0.45, 0.55, 0.55, 0.35, 0.35, 0.10, 0.10, 0.50, 0.50][k]

            u_mpc = brain.plan_duty_mpc(T1_now, explore_probe=explore_u)
            is_probe = False
            if learn and explore_u is None and (k % 3 == 0):
                u_cmd, is_probe = brain.choose_socratic_action(T1_now, u_mpc)
            else:
                u_cmd = u_mpc

            # 预测下一帧（基于当前激活法典）
            T1_pred_arr, T2_pred_arr = brain.active_law.step_np(
                np.array([T1_now]), np.array([brain.T2_est]), np.array([u_cmd])
            )
            T1_pred = float(T1_pred_arr[0])

            # 真实 RTX 5070 不可逆执行 0.5 秒！
            T1_next, P_next, _, u_eff = body.act_and_observe(u_cmd, CTRL_DT)
            # 用真实观测功耗递推隐热管 T2（微校正防漂移）
            _, T2_next = brain.active_law.step_power_np(T1_now, brain.T2_est, P_next)
            err = abs(T1_pred - T1_next)
            stage_errs.append(err); stage_us.append(u_eff)
            if T1_next > T_REDLINE:
                stage_over += 1

            # 后果权重记忆更新 + 遗忘
            brain.update_memories(T1_next, err, u_eff)

            # 导师校验（仅学习阶段，真实不可逆结果判定）
            if learn and (k % 2 == 0):
                brain.update_mentor_trust(T1_now, brain.T2_est, u_eff, T1_next, err)

            # 记录交互转移
            brain.recent_buf.append((T1_now, u_eff, P_next, T1_next))
            if len(brain.recent_buf) > 80:
                brain.recent_buf.pop(0)

            if err > 1.15:
                brain.anomaly_streak += 1
            else:
                brain.anomaly_streak = max(0, brain.anomaly_streak - 1)

            # Stage 3（零微调重返）：只做多范式法典秒切，绝不改参数！
            if not learn and len(brain.recent_buf) >= 4 and (k % 2 == 0):
                if brain.try_codex_switch(brain.recent_buf[-4:]):
                    event_tag = f"SWITCH->Law#{brain.active_law.law_id}"
                    print(f"  🔄 [Step {k:03d}] 零微调自动秒切 -> {brain.active_law.summary()}")

            # Stage 1 / Stage 2：残差超标触发科学革命建档新法典
            if learn:
                new_law = brain.try_scientific_revolution(stage)
                if new_law is not None:
                    event_tag = f"REV->Law#{new_law.law_id}"
                    print(f"  ⚡ [Step {k:03d}] 科学革命建档！{new_law.summary()} (RMSE={new_law.fit_rmse:.2f}°C)")

            # Stage 2 后半段（已建档 Law#2 且过半）：把新发现的物理规律反教给导师！
            if stage == "stage2" and (not taught_in_stage2) and k >= 55 and len(brain.codex) >= 3:
                brain.mentor.absorb_law(brain.codex[-1])
                brain.probation_steps = 16
                taught_in_stage2 = True
                event_tag = "TEACH_MENTOR"
                print(f"  🎓 [Step {k:03d}] 将新发现的 {brain.codex[-1].name}(G2a={brain.codex[-1].G2a:.2f}) 反教给导师，开启观察缓刑期！")

            brain.history.append(dict(
                step=brain.global_step, stage=stage, T_real=T1_next, T_pred=T1_pred,
                P=P_next, u=u_eff, err=err, trust=brain.get_trust(),
                law_id=brain.active_law.law_id, margin=brain.dynamic_safety_margin(),
                is_probe=is_probe, event=event_tag,
            ))

            if k % 15 == 0 or k == n_steps - 1:
                l2_n = sum(1 for m in brain.memories if m.level == 2)
                print(
                    f"  t={k*CTRL_DT:4.1f}s | T={T1_next:5.2f}°C(预{T1_pred:5.2f}) | P={P_next:5.1f}W | "
                    f"u={u_eff*100:4.1f}% | Law#{brain.active_law.law_id} | 信任={brain.get_trust():.2f} | "
                    f"L2警戒={l2_n} 裕量={brain.dynamic_safety_margin():.1f}°C"
                )

            T1_now = T1_next
            brain.T2_est = T2_next
            brain.global_step += 1
    finally:
        body.close()

    save_brain(brain)
    plot_embodied_history(brain)
    print(f"\n[{stage.upper()} 小结] 平均算力={np.mean(stage_us)*100:.1f}% | 1步预测MAE={np.mean(stage_errs):.2f}°C | "
          f"超67°C红线步数={stage_over}/{n_steps} | 期末信任={brain.get_trust():.2f} | "
          f"法典数={len(brain.codex)} | L4记忆生成={brain.l4_created}/自然遗忘淘汰={brain.l4_pruned}")
    for lw in brain.codex:
        print(f"    · {lw.summary()}")


if __name__ == "__main__":
    stage_arg = sys.argv[1] if len(sys.argv) > 1 else "stage1"
    run_stage(stage_arg)
