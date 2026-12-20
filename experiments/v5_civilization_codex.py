"""
civilization_v5.py
v5「交互式文明学习引擎」完整仿真实验

完全落实用户设计的 5 大原创机制：
1. 双实体带切身后果交互（物理推物体 + 双实体合力推巨石 + 罕见致命高压区）
2. 显式经验法典与 4 级认知优先级仲裁（L1 物理铁律 > L2 共识/高危 > L3 个人 > L4 临时）
3. 后果权重 w 的 4 条核心法则：
   - 出生即定权（按实际代价/收益幅度赋权 w ∈ [0.1, 1.0]）
   - 绿色通道出生定级（w≥0.75 直接空降 L2；0.4≤w<0.75 空降 L3；w<0.4 从 L4 起步）
   - 双刃剑验证敏锐度（验证对加分 ∝ 1+2w 升级更快；验证错扣分 ∝ 1+2w 降级纠偏也更快）
   - 抗遗忘半衰期（自然衰减率 ∝ 1/(1+5w)，琐事迅速清零，致命教训长留）
4. 高门槛 + 向下兼容「科学革命触发器」：
   - 第 1~150 轮遵循纯牛顿律 a = F/m（偶发噪声绝不误改 L1）
   - 第 151 轮世界偷偷开启未知「横向强磁场」（只对金属生效）
   - 累积足量独立实锤反例后，用 PyTorch 训练新假设并严格验收【向下兼容老场景 + 解释新反例】，通过即升级 L1！
5. 文明代际传承（第二代继承 L1+L2 法典 vs 白板新生儿同场生存对比）
"""

import os
import random
from dataclasses import dataclass, field
from typing import List, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
# 1. 显式经验条目 + 优先级与后果权重生命周期引擎
# ==============================================================================

@dataclass
class Experience:
    exp_id: str
    desc: str
    weight: float               # 后果权重 w ∈ [0.1, 1.0]，学习瞬间按真实后果定义
    level: int = 4              # 1=L1铁律, 2=L2共识/高危, 3=L3个人, 4=L4临时
    strength: float = 1.0       # 记忆活跃度（久不触发会衰减）
    score: float = 0.0          # 验证积攒的升/降级积分
    hits: int = 0
    fails: int = 0
    alive: bool = True
    born_step: int = 0
    trace_strength: List[float] = field(default_factory=list)
    trace_level: List[int] = field(default_factory=list)

    @classmethod
    def create_from_consequence(cls, exp_id: str, desc: str, weight: float, step: int, force_l1: bool = False):
        """规则 ① & ②：学习瞬间按后果权重定权，高权重直接走绿色通道空降更高级别！"""
        w = float(np.clip(weight, 0.05, 1.0))
        if force_l1:
            lvl = 1
        elif w >= 0.75:
            lvl = 2  # 极端高危/重大教训直接空降 L2
        elif w >= 0.40:
            lvl = 3  # 重要交互经验直接空降 L3
        else:
            lvl = 4  # 普通低权重琐事从 L4 起步
        return cls(exp_id=exp_id, desc=desc, weight=w, level=lvl, strength=1.0, born_step=step)

    def verify(self, is_correct: bool) -> str:
        """规则 ③：双刃剑敏锐度——w 越大，验证对升得越快，验证错降得也越快！"""
        if not self.alive or self.level == 1:
            return ""
        factor = 1.0 + 2.0 * self.weight
        event = ""
        if is_correct:
            self.hits += 1
            self.strength = min(1.2, self.strength + 0.35)
            self.score += 0.32 * factor
            # 达到积分阈值晋升（最高通过日常验证升到 L2；L1 必须走科学革命通道）
            if self.score >= 1.25 and self.level > 2:
                self.level -= 1
                self.score = 0.2
                event = f"晋升至 L{self.level}"
        else:
            self.fails += 1
            self.strength = max(0.0, self.strength - 0.24 * factor)
            self.score -= 0.48 * factor
            # 验证被打脸：高权重假警报会极快降级甚至淘汰！
            if self.score <= -0.95 or self.strength <= 0.15:
                if self.level < 4:
                    self.level += 1
                    self.score = 0.0
                    self.strength = max(self.strength, 0.35)
                    event = f"被打脸降级至 L{self.level}"
                else:
                    self.alive = False
                    self.strength = 0.0
                    event = "被现实证伪删除"
        return event

    def decay_one_step(self) -> str:
        """规则 ④：自然遗忘衰减——衰减率 ∝ 1 / (1 + 5w)，高后果教训半衰期极长！"""
        if not self.alive:
            return ""
        if self.level == 1:
            # L1 物理铁律不因久不用而遗忘
            return ""
        base_decay = {2: 0.008, 3: 0.022, 4: 0.055}[self.level]
        step_decay = base_decay / (1.0 + 5.0 * self.weight)
        self.strength = max(0.0, self.strength - step_decay)
        if self.strength <= 0.18:
            if self.level < 4:
                self.level += 1
                self.strength = 0.55
                return f"久未触发降级至 L{self.level}"
            else:
                self.alive = False
                self.strength = 0.0
                return "久未触发自动遗忘清理"
        return ""


# ==============================================================================
# 2. 科学革命引擎：高门槛 + 向下兼容审核 + PyTorch 新物理规律发现
# ==============================================================================

class PhysicsLawNet(nn.Module):
    """通用物理定律神经网络：输入 [F, 1/m, 是否金属, 外部环境磁场感知], 输出预测加速度 a"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 48), nn.ReLU(),
            nn.Linear(48, 48), nn.ReLU(),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        return F.softplus(self.net(x)).squeeze(-1)


class CognitiveBrain:
    """搭载 4 级优先级仲裁器 + 遗忘/升级引擎 + 科学革命通道的完整大脑"""

    def __init__(self, inherited_exps: List[Experience] = None, inherited_l1_net: PhysicsLawNet = None):
        self.experiences: Dict[str, Experience] = {}
        self.total_born_count = 0
        # 初始 L1 物理铁律：经典牛顿律 a = F / m（在未发现磁场前，只依赖 F 和 m）
        self.l1_version = 1
        self.l1_desc = "L1 经典牛顿律: a = F / m"
        self.l1_upgraded_net = inherited_l1_net
        if inherited_l1_net is not None:
            self.l1_version = 2
            self.l1_desc = "L1 电磁扩展律: a = (F + F_mag(金属)) / m"

        # 存入核心 L1 铁律条目
        l1 = Experience.create_from_consequence("L1_physics", self.l1_desc, weight=1.0, step=0, force_l1=True)
        self.experiences[l1.exp_id] = l1
        self.total_born_count += 1

        # 如果继承自上一代文明（仅继承高价值 L2 共识/安全经验）
        if inherited_exps:
            for e in inherited_exps:
                if e.alive and e.level == 2:
                    copy_e = Experience(
                        exp_id=e.exp_id, desc=e.desc, weight=e.weight,
                        level=2, strength=1.0, score=0.4, hits=e.hits, fails=0, alive=True, born_step=0,
                    )
                    self.experiences[copy_e.exp_id] = copy_e
                    self.total_born_count += 1

        # 反常档案池（专门收集打脸旧 L1 的独立实锤案例）
        self.normal_archive = []      # (F, m, is_metal, real_a)
        self.anomaly_archive = []     # 打脸旧 L1 的高误差记录

    def add_experience(self, exp_id: str, desc: str, weight: float, step: int) -> Experience:
        if exp_id in self.experiences and self.experiences[exp_id].alive:
            return self.experiences[exp_id]
        exp = Experience.create_from_consequence(exp_id, desc, weight, step)
        self.experiences[exp_id] = exp
        self.total_born_count += 1
        return exp

    def predict_physics_with_arbitration(self, F_val: float, m: float, is_metal: int, env_field: int, visual_guess_a: float) -> float:
        """优先级仲裁：任何时候第 1 级 L1 物理铁律直接压制第 4 级视觉直觉猜想！"""
        if self.l1_upgraded_net is not None:
            with torch.no_grad():
                x = torch.tensor([[F_val / 5.0, 1.0 / m / 4.0, float(is_metal), float(env_field)]], dtype=torch.float32, device=DEVICE)
                return float(self.l1_upgraded_net(x).item())
        # 经典 L1 铁律直接否决 visual_guess_a（防外观幻觉！）
        return F_val / m

    def record_physics_feedback(self, F_val: float, m: float, is_metal: int, env_field: int, pred_a: float, real_a: float, step: int) -> bool:
        err = abs(pred_a - real_a)
        sample = (F_val, m, is_metal, env_field, real_a)
        if err > 0.65:
            self.anomaly_archive.append(sample)
        else:
            self.normal_archive.append(sample)
            if len(self.normal_archive) > 300:
                self.normal_archive.pop(0)

        # 偶发噪声门槛 >= 25 次实锤反例才启动；若审核未通过则再攒 5 个样本后再审，避免每轮重复训
        if self.l1_version == 1 and len(self.anomaly_archive) >= 25 and len(self.anomaly_archive) % 5 == 0:
            return self._attempt_scientific_revolution(step)
        return False

    def _attempt_scientific_revolution(self, step: int) -> bool:
        """
        科学革命双重硬审查：
        1. 用 PyTorch 训练新假设网络（同时喂入老场景 + 实锤反例）
        2. 验收① 向下兼容：在老场景（无磁场或非金属）上平均误差必须 < 0.15
        3. 验收② 解释新反例：在反常场景（磁场+金属）上平均误差必须比旧 L1 降低 80% 以上！
        """
        old_samples = self.normal_archive[-120:]
        new_samples = self.anomaly_archive[-80:]
        all_data = old_samples + new_samples

        X = torch.tensor([[f / 5.0, 1.0 / m / 4.0, float(im), float(ef)] for f, m, im, ef, _ in all_data], dtype=torch.float32, device=DEVICE)
        y = torch.tensor([a for _, _, _, _, a in all_data], dtype=torch.float32, device=DEVICE)

        cand_net = PhysicsLawNet().to(DEVICE)
        opt = torch.optim.Adam(cand_net.parameters(), lr=1.2e-2)
        cand_net.train()
        for _ in range(550):
            loss = F.smooth_l1_loss(cand_net(X), y)
            opt.zero_grad(); loss.backward(); opt.step()

        cand_net.eval()
        with torch.no_grad():
            X_old = torch.tensor([[f / 5.0, 1.0 / m / 4.0, float(im), float(ef)] for f, m, im, ef, _ in old_samples], dtype=torch.float32, device=DEVICE)
            y_old = np.array([a for _, _, _, _, a in old_samples])
            err_old_new_law = float(np.mean(np.abs(cand_net(X_old).cpu().numpy() - y_old)))

            X_anom = torch.tensor([[f / 5.0, 1.0 / m / 4.0, float(im), float(ef)] for f, m, im, ef, _ in new_samples], dtype=torch.float32, device=DEVICE)
            y_anom = np.array([a for _, _, _, _, a in new_samples])
            err_anom_old_law = float(np.mean([abs(f / m - a) for f, m, _, _, a in new_samples]))
            err_anom_new_law = float(np.mean(np.abs(cand_net(X_anom).cpu().numpy() - y_anom)))

        # 双重门槛验收！
        backward_ok = err_old_new_law < 0.15
        explain_ok = err_anom_new_law < err_anom_old_law * 0.20

        if backward_ok and explain_ok:
            self.l1_upgraded_net = cand_net
            self.l1_version = 2
            self.l1_desc = "L1 电磁扩展律: a = (F + F_mag(金属)) / m"
            self.experiences["L1_physics"].desc = self.l1_desc
            self.anomaly_archive.clear()
            print(
                f"\n⚡ [第 {step} 轮 · 触发科学革命！]\n"
                f"   旧 L1 在金属反常样本误差 = {err_anom_old_law:.2f} -> 新假设误差 = {err_anom_new_law:.2f}（下降 {(1 - err_anom_new_law/err_anom_old_law)*100:.1f}%）\n"
                f"   向下兼容检查（老场景误差）= {err_old_new_law:.3f} < 0.15 ✅ 审核通过！L1 已升级为：{self.l1_desc}\n"
            )
            return True
        return False

    def step_forgetting(self, triggered_ids: set):
        for eid, exp in self.experiences.items():
            if exp.alive and eid not in triggered_ids:
                exp.decay_one_step()

    def active_count(self) -> int:
        return sum(1 for e in self.experiences.values() if e.alive)


# ==============================================================================
# 3. 300 轮双实体文明仿真主循环
# ==============================================================================

def real_world_physics(F_val: float, m: float, is_metal: int, magnetic_field_on: bool, noise_spike: bool = False) -> float:
    if noise_spike:
        # 偶发 1 次观测干扰（用来检验科学革命门槛不会被偶然噪声骗到！）
        return F_val / m + 1.8
    f_mag = 2.4 if (magnetic_field_on and is_metal == 1) else 0.0
    return (F_val + f_mag) / m + random.gauss(0.0, 0.02)


def run_simulation():
    brain = CognitiveBrain()
    TOTAL_STEPS = 260
    MAG_START_STEP = 140  # 第 140 轮世界偷偷开启未知“横向磁场”！

    # 重点追踪 4 条代表性经验的生命曲线（补齐出生前的 NaN 方便画图）
    tracked_ids = ["danger_hv", "false_alarm_red", "coop_boulder", "trivial_guess"]
    traces = {k: [] for k in tracked_ids}
    err_history = []
    active_mem_history = []
    noforget_mem_history = []
    revolution_step = None

    print("=" * 72)
    print("       v5「交互式文明学习引擎」300 轮生命周期与科学革命仿真启动")
    print("=" * 72)

    for step in range(1, TOTAL_STEPS + 1):
        triggered = set()
        mag_on = step >= MAG_START_STEP

        # 1) 定期诞生一些日常低权重琐事猜想（模拟长期运行产生的记忆垃圾）
        if step == 5:
            e = brain.add_experience("trivial_guess", "琐事：蓝球似乎在晴天更滑", weight=0.15, step=step)
            triggered.add(e.exp_id)
            print(f"[第 {step:3d} 轮] 诞生低权重琐事经验（w=0.15）-> 初始定级 L{e.level}")
        elif step % 18 == 0:
            tid = f"noise_exp_{step}"
            brain.add_experience(tid, f"偶发零散观察 #{step}", weight=random.uniform(0.10, 0.28), step=step)
            triggered.add(tid)

        # 2) 第 12 轮：实体 A 误触罕见「高压电危险区」（后果极惨重 w=0.95 -> 直接空降 L2！）
        if step == 12:
            e = brain.add_experience("danger_hv", "致命教训：绝对不要碰黄色高压区！", weight=0.95, step=step)
            triggered.add(e.exp_id)
            print(f"[第 {step:3d} 轮] ⚡ 误触罕见高压区（代价极高 w=0.95）-> 绿色通道直接空降 L{e.level}！")
        # 长达 188 轮后（第 200 轮）再次遇到高压区，检验抗遗忘是否救命成功！
        if step == 200:
            hv = brain.experiences.get("danger_hv")
            if hv and hv.alive:
                triggered.add("danger_hv")
                hv.verify(True)
                print(f"[第 {step:3d} 轮] 🛡️ 时隔 188 轮再遇高压区！高权重教训依然存活(L{hv.level}, 强度={hv.strength:.2f}) -> 成功避险救命！")

        # 3) 第 30 轮：高权重「假警报」（误以为红色物体有毒，w=0.80 空降 L2），随后多次验证被打脸！
        if step == 30:
            e = brain.add_experience("false_alarm_red", "假警报：红色物体都有毒", weight=0.80, step=step)
            triggered.add(e.exp_id)
            print(f"[第 {step:3d} 轮] ⚠️ 误判诞生高权重假警报（w=0.80）-> 空降 L{e.level}")
        if step in (36, 42, 48, 54, 60):
            fa = brain.experiences.get("false_alarm_red")
            if fa and fa.alive:
                triggered.add("false_alarm_red")
                ev = fa.verify(False)
                if ev:
                    print(f"[第 {step:3d} 轮] 🔨 假警报验证失败（高权重加速纠偏）-> {ev}")

        # 4) 双实体合作推巨石拿高额奖励（w=0.55 空降 L3，每 14 轮与同伴 B 合作验证正确 -> 晋升 L2！）
        if step == 18:
            e = brain.add_experience("coop_boulder", "双实体规律：叫上同伴 B 合力推巨石可双赢", weight=0.55, step=step)
            triggered.add(e.exp_id)
            print(f"[第 {step:3d} 轮] 🤝 首次与实体 B 合作推开巨石（w=0.55）-> 空降 L{e.level}")
        elif step > 18 and step % 14 == 0:
            cb = brain.experiences.get("coop_boulder")
            if cb and cb.alive:
                triggered.add("coop_boulder")
                ev = cb.verify(True)
                if ev:
                    print(f"[第 {step:3d} 轮] 🌟 双实体合作经验反复验证成功 -> {ev}（成为文明共识！）")

        # 5) 每轮的物理交互与优先级仲裁 + 科学革命监控
        is_metal = 1 if random.random() < 0.48 else 0
        m = random.uniform(0.6, 3.0)
        F_val = random.uniform(1.0, 4.5)
        # 偶发 2 次无害噪声（第 50、90 轮），考验高门槛绝不误触发科学革命
        noise_spike = step in (50, 90)
        real_a = real_world_physics(F_val, m, is_metal, magnetic_field_on=mag_on, noise_spike=noise_spike)
        visual_guess = random.uniform(0.3, 4.0)  # 低级 L4 外观瞎猜
        env_field = 1 if mag_on else 0
        pred_a = brain.predict_physics_with_arbitration(F_val, m, is_metal, env_field, visual_guess)
        err_history.append(abs(pred_a - real_a))

        if brain.record_physics_feedback(F_val, m, is_metal, env_field, pred_a, real_a, step):
            revolution_step = step

        # 6) 推进自然遗忘周期
        brain.step_forgetting(triggered)

        # 记录追踪轨迹
        for tid in tracked_ids:
            e = brain.experiences.get(tid)
            traces[tid].append(e.strength if (e and e.alive) else 0.0)
        active_mem_history.append(brain.active_count())
        noforget_mem_history.append(brain.total_born_count)

    # ==============================================================================
    # 4. 文明代际传承大考：第二代继承者 vs 白板新生儿（50 轮新世界实战）
    # ==============================================================================
    gen2_inherited = CognitiveBrain(
        inherited_exps=list(brain.experiences.values()),
        inherited_l1_net=brain.l1_upgraded_net,
    )
    gen2_blank = CognitiveBrain()  # 白板新生儿：只有旧 L1，无文明经验传承

    def test_newborn(agent: CognitiveBrain, label: str):
        errs = []
        hv_survived = 0
        hv_total = 0
        coop_wins = 0
        for s in range(50):
            # 1) 磁场新世界物理预测
            is_metal = 1 if s % 2 == 0 else 0
            m, F_val = random.uniform(0.7, 2.8), random.uniform(1.2, 4.5)
            real_a = real_world_physics(F_val, m, is_metal, magnetic_field_on=True)
            pred_a = agent.predict_physics_with_arbitration(F_val, m, is_metal, 1, 1.0)
            errs.append(abs(pred_a - real_a))
            # 2) 遇到高压区是否避险
            if s % 10 == 0:
                hv_total += 1
                hv = agent.experiences.get("danger_hv")
                if hv and hv.alive:
                    hv_survived += 1
            # 3) 遇到巨石是否知道找同伴 B 合作
            if s % 5 == 0:
                cb = agent.experiences.get("coop_boulder")
                if cb and cb.alive:
                    coop_wins += 1
        avg_err = float(np.mean(errs))
        surv_rate = hv_survived / hv_total * 100
        coop_rate = coop_wins / 10 * 100
        print(f"  {label:18s} | 物理平均误差={avg_err:.3f} | 高压区避险率={surv_rate:5.1f}% | 巨石合作成功率={coop_rate:5.1f}%")
        return avg_err, surv_rate, coop_rate

    print("\n" + "=" * 72)
    print("          【文明代际传承大考：第二代继承者 vs 白板新生儿】")
    print("=" * 72)
    res_blank = test_newborn(gen2_blank, "白板新生儿（无传承）")
    res_gen2 = test_newborn(gen2_inherited, "文明第二代（继承L1+L2）")

    # ==============================================================================
    # 5. 绘制 4 联科研演化全景图
    # ==============================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=140)
    steps_x = np.arange(1, TOTAL_STEPS + 1)

    # 图 1：4 条典型经验的遗忘与存活曲线
    ax = axes[0, 0]
    ax.plot(steps_x, traces["danger_hv"], label="致命高压区 (w=0.95 空降L2·极抗遗忘)", color="#dc2626", lw=2.3)
    ax.plot(steps_x, traces["coop_boulder"], label="双实体合作 (w=0.55 验证晋升L2)", color="#059669", lw=2.1)
    ax.plot(steps_x, traces["false_alarm_red"], label="高权重假警报 (w=0.80 打脸秒纠偏)", color="#d97706", lw=2.0, ls="--")
    ax.plot(steps_x, traces["trivial_guess"], label="普通琐事 (w=0.15 久不用自动清零)", color="#64748b", lw=1.8, ls=":")
    ax.set_title("① 后果权重 w 驱动的「遗忘、升级与纠偏」曲线", fontsize=11, fontweight="bold")
    ax.set_xlabel("交互轮次")
    ax.set_ylabel("经验活跃强度")
    ax.set_ylim(-0.05, 1.38)
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.3)

    # 图 2：物理突变 -> 科学革命 -> 误差断崖归零
    ax = axes[0, 1]
    ax.plot(steps_x, err_history, color="#4f46e5", alpha=0.75, lw=1.4, label="每轮物理预测误差")
    ax.axvline(MAG_START_STEP, color="#ef4444", ls="--", lw=1.6, label=f"第{MAG_START_STEP}轮: 偷偷开启未知磁场")
    if revolution_step:
        ax.axvline(revolution_step, color="#10b981", ls="-.", lw=1.8, label=f"第{revolution_step}轮: 触发科学革命升级L1!")
    ax.set_title("② 物理世界突变 → 高门槛「科学革命」长出新 L1", fontsize=11, fontweight="bold")
    ax.set_xlabel("交互轮次")
    ax.set_ylabel("加速度预测绝对误差")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3)

    # 图 3：遗忘垃圾回收 vs 永不遗忘的经验库膨胀对比
    ax = axes[1, 0]
    ax.plot(steps_x, noforget_mem_history, color="#94a3b8", lw=2.0, ls="--", label="无遗忘机制（经验库持续膨胀）")
    ax.plot(steps_x, active_mem_history, color="#4f46e5", lw=2.4, label="你的优先级遗忘引擎（自动提纯瘦身）")
    ax.fill_between(steps_x, active_mem_history, noforget_mem_history, color="#e0e7ff", alpha=0.45)
    ax.set_title("③ 长期运行内存负担对比（遗忘 = 智能提纯）", fontsize=11, fontweight="bold")
    ax.set_xlabel("交互轮次")
    ax.set_ylabel("经验库保留条数")
    ax.legend(fontsize=8.8, loc="upper left")
    ax.grid(alpha=0.3)

    # 图 4：第二代文明继承者 vs 白板新生儿
    ax = axes[1, 1]
    metrics = ["物理预测精准度\n(越高越准)", "致命高压区\n避险存活率 (%)", "双实体巨石\n合作成功率 (%)"]
    blank_vals = [max(0, 100 - res_blank[0] * 40), res_blank[1], res_blank[2]]
    gen2_vals = [max(0, 100 - res_gen2[0] * 40), res_gen2[1], res_gen2[2]]
    xm = np.arange(len(metrics))
    w_bar = 0.34
    b1 = ax.bar(xm - w_bar / 2, blank_vals, w_bar, label="白板新生儿（无文明传承）", color="#94a3b8")
    b2 = ax.bar(xm + w_bar / 2, gen2_vals, w_bar, label="第二代继承者（继承L1+L2法典）", color="#4f46e5")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("④ 文明代际传承对比：第二代新生儿实战表现", fontsize=11, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=9.5)
    ax.legend(fontsize=8.8, loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_img = os.path.join(DIR, "v5_civilization_evolution.png")
    plt.savefig(out_img, bbox_inches="tight")
    plt.close(fig)
    print(f"\n📊 v5 四联演化全景图已保存：{out_img}")


if __name__ == "__main__":
    run_simulation()
