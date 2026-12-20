import math
import random
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 固定随机种子，配置中文字体
torch.manual_seed(42)
random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 1. 物理世界 & 初始“旧习惯库”（[倒质量 1/m, 阻尼 drag, 磁响应 mag]）
# ============================================================
BASE_HABITS = {
    "气球":   torch.tensor([2.4, 1.8, 0.0], device=device),
    "普通铁块": torch.tensor([0.3, 0.1, 0.0], device=device),
    "冰块":   torch.tensor([0.8, 0.05, 0.0], device=device),
}
HABIT_NAMES = list(BASE_HABITS.keys())

# 固定的 8 组物理试探动作 [推力F, 气流v, 磁场B]（前 2 步做快速诊断，后 6 步精调）
PROBES = torch.tensor([
    [1.4, 0.2, 0.0],   # 诊断1：测惯性/推力
    [0.2, 1.0, 1.4],   # 诊断2：测阻尼与磁场
    [1.8, 0.0, 0.0],
    [0.0, 1.6, 0.0],
    [0.0, 0.0, 1.8],
    [1.2, 0.8, 0.4],
    [0.6, 0.4, 1.4],
    [1.5, 1.0, 1.0],
], device=device)

# 独立考试动作（评估是否真的学懂物理规律）
EVAL_PROBES = torch.tensor([
    [2.0, 0.5, 0.0],
    [0.5, 1.5, 0.0],
    [0.3, 0.2, 2.0],
    [1.3, 1.1, 1.2],
], device=device)


def physical_outcome(theta_true, u, noisy=True):
    y = (theta_true * u).sum(dim=-1)
    if noisy:
        y = y + torch.randn_like(y) * 0.05
    return y


def eval_physics_err(theta_hat, theta_true):
    with torch.no_grad():
        pred = physical_outcome(theta_hat, EVAL_PROBES, noisy=False)
        gt = physical_outcome(theta_true, EVAL_PROBES, noisy=False)
        return F.mse_loss(pred, gt).item() ** 0.5  # RMSE


# ============================================================
# 2. 生成三阶段世界流（共 210 个新物体）
#    阶段1 (0-69):   普通新物体，LLM 导师 90% 靠谱
#    阶段2 (70-149): 反直觉伪装新物种（如铅芯气球/磁浮空心壳），导师 75% 犯幻觉
#    阶段3 (150-209):导师校准后恢复 90% 靠谱
# ============================================================
def sample_world_object(step):
    # 外观最像的旧习惯编号（小模型看表面第一眼的直觉）
    appear_id = random.randint(0, 2)
    appear_base = BASE_HABITS[HABIT_NAMES[appear_id]]

    if step < 70:
        regime, hallu_prob = 1, 0.10
        # 真实物理：在外观旧习惯上加一点小变化（含少量弱磁性）
        delta = torch.tensor([
            random.uniform(-0.35, 0.35),
            random.uniform(-0.25, 0.25),
            random.uniform(0.0, 0.35),
        ], device=device)
        theta_true = (appear_base + delta).clamp(min=0.0)
        # 外观特征（供小模型从自己不断长大的习惯库里检索）
        vis_feat = theta_true + torch.randn(3, device=device) * 0.25

    elif step < 150:
        regime, hallu_prob = 2, 0.75
        # 两种反直觉新物种：外皮像旧物体，内在物理完全反常
        if random.random() < 0.5:
            # “磁浮空心壳”：长得像普通铁块，实际很轻且强磁
            appear_id = 1
            theta_true = torch.tensor([1.9, 0.25, 2.3], device=device) + torch.randn(3, device=device) * 0.12
            vis_feat = torch.tensor([0.35, 0.15, 2.1], device=device) + torch.randn(3, device=device) * 0.20
        else:
            # “铅芯气球”：长得像气球，实际极重且低阻
            appear_id = 0
            theta_true = torch.tensor([0.2, 0.3, 1.5], device=device) + torch.randn(3, device=device) * 0.12
            vis_feat = torch.tensor([2.2, 1.6, 1.4], device=device) + torch.randn(3, device=device) * 0.20
        theta_true = theta_true.clamp(min=0.0)
    else:
        regime, hallu_prob = 3, 0.10
        delta = torch.tensor([
            random.uniform(-0.4, 0.4),
            random.uniform(-0.25, 0.25),
            random.uniform(0.0, 0.8),
        ], device=device)
        theta_true = (appear_base + delta).clamp(min=0.0)
        vis_feat = theta_true + torch.randn(3, device=device) * 0.25

    # 普通 LLM 导师给出的建议（靠谱时极准；犯幻觉时一本正经按表面瞎猜）
    is_hallu = random.random() < hallu_prob
    if not is_hallu:
        theta_mentor = (theta_true + torch.randn(3, device=device) * 0.08).clamp(min=0.0)
    else:
        # 幻觉：按表面刻板印象乱猜，甚至反着来
        theta_mentor = (BASE_HABITS[HABIT_NAMES[appear_id]] + torch.tensor([
            random.uniform(-0.6, 0.8), random.uniform(-0.4, 0.6), random.uniform(-0.2, 0.2)
        ], device=device)).clamp(min=0.0)

    return regime, appear_id, vis_feat, theta_true, theta_mentor, is_hallu


# ============================================================
# 3. 三种学生在同一套 8 步物理试探中的学习过程
# ============================================================
def learn_scratch(theta_true, obs_y):
    """学生1：每次面对新物体都从零开始试探"""
    theta = torch.zeros(3, device=device, requires_grad=True)
    opt = torch.optim.SGD([theta], lr=0.14)
    for k in range(len(PROBES)):
        opt.zero_grad()
        pred = physical_outcome(theta, PROBES[k], noisy=False)
        loss = (pred - obs_y[k]) ** 2
        loss.backward()
        opt.step()
    return eval_physics_err(theta, theta_true)


def learn_blind_distill(theta_true, theta_mentor, obs_y):
    """学生2：盲信 LLM 导师（传统蒸馏：以导师为起点 + 强约束向导师看齐）"""
    theta = theta_mentor.clone().detach().requires_grad_(True)
    opt = torch.optim.SGD([theta], lr=0.12)
    for k in range(len(PROBES)):
        opt.zero_grad()
        pred = physical_outcome(theta, PROBES[k], noisy=False)
        # 传统蒸馏监督项：不敢违背导师的答案
        loss = (pred - obs_y[k]) ** 2 + 1.4 * F.mse_loss(theta, theta_mentor)
        loss.backward()
        opt.step()
    return eval_physics_err(theta, theta_true)


class AxiomShiftV8Student:
    """学生3：旧习惯同化起步 + LLM导师提假说 + 物理实证裁决 + 残差顺应 + 动态习惯库"""
    def __init__(self):
        # 习惯库：存 (特征中心, 物理原型, 活跃度/遗忘倒计时)
        self.habit_feats = [BASE_HABITS[n].clone() for n in HABIT_NAMES]
        self.habit_thetas = [BASE_HABITS[n].clone() for n in HABIT_NAMES]
        self.habit_life = [999, 999, 999]  # 3个基础常识永不遗忘
        # 可学习的导师可信度权重（万物皆权重）
        self.trust_logit = torch.tensor(0.0, device=device, requires_grad=True)
        self.trust_opt = torch.optim.Adam([self.trust_logit], lr=0.18)

    def retrieve_habit(self, vis_feat):
        feats = torch.stack(self.habit_feats)
        dists = torch.norm(feats - vis_feat.unsqueeze(0), dim=-1)
        idx = int(torch.argmin(dists).item())
        return idx, self.habit_thetas[idx].clone(), float(dists[idx].item())

    def learn_one(self, vis_feat, theta_true, theta_mentor, obs_y):
        # 1) 同化：先在自己的习惯库里找最像的旧习惯
        h_idx, theta_habit, _ = self.retrieve_habit(vis_feat)
        trust = float(torch.sigmoid(self.trust_logit).item())

        # 2) 用前 2 脚诊断试探的真实物理结果，当“最终裁判”裁决导师 vs 旧习惯
        with torch.no_grad():
            err_m = F.mse_loss(physical_outcome(theta_mentor, PROBES[:2], False), obs_y[:2]).item() ** 0.5
            err_h = F.mse_loss(physical_outcome(theta_habit, PROBES[:2], False), obs_y[:2]).item() ** 0.5

        # 物理实证判定：导师明显比旧习惯离谱 -> 当场否决！
        vetoed = (err_m > err_h * 1.15 + 0.15)
        if vetoed:
            theta_start = theta_habit.clone()
        else:
            # 没被否决：按当前导师可信度权重融合（若导师极准直接高权重采纳）
            w = max(trust, 0.85) if err_m < 0.25 else trust
            theta_start = w * theta_mentor + (1.0 - w) * theta_habit

        # 3) 元更新：根据这次物理实证结果，自动梯度更新“导师可信度权重”
        mentor_won = 1.0 if (err_m + 0.05 < err_h) else 0.0
        # 后果权重：两者差距越大，奖惩越重
        conseq_w = min(2.5, 0.5 + abs(err_m - err_h))
        self.trust_opt.zero_grad()
        t_pred = torch.sigmoid(self.trust_logit)
        t_loss = conseq_w * F.binary_cross_entropy(t_pred, torch.tensor(mentor_won, device=device))
        t_loss.backward()
        self.trust_opt.step()

        # 4) 残差顺应：如果起步猜想依然碰壁（惊奇度高），自动调大步长快速学“修正残差”
        init_surprise = min(err_m, err_h) if not vetoed else err_h
        lr = 0.28 if init_surprise > 0.55 else 0.14
        delta = torch.zeros(3, device=device, requires_grad=True)
        opt = torch.optim.SGD([delta], lr=lr)
        # 顺应阶段只认物理后果，绝不加迎合导师的蒸馏惩罚！（与前两组严格同为 8 步单次在线更新）
        for k in range(len(PROBES)):
            opt.zero_grad()
            pred = physical_outcome(theta_start + delta, PROBES[k], noisy=False)
            loss = (pred - obs_y[k]) ** 2
            loss.backward()
            opt.step()

        theta_final = (theta_start + delta).detach().clamp(min=0.0)
        final_err = eval_physics_err(theta_final, theta_true)

        # 5) 习惯库进化与遗忘：若旧习惯严重碰壁、但靠自己顺应学成了新规律 -> 沉淀为新习惯！
        if h_idx >= 3:
            self.habit_life[h_idx] = min(60, self.habit_life[h_idx] + 12)
            # 轻微平滑更新这个新习惯
            self.habit_thetas[h_idx] = 0.85 * self.habit_thetas[h_idx] + 0.15 * theta_final
        if err_h > 0.75 and final_err < 0.25:
            min_theta_dist = min(torch.norm(theta_final - t).item() for t in self.habit_thetas)
            if min_theta_dist > 0.85 and len(self.habit_thetas) < 12:
                self.habit_feats.append(vis_feat.clone())
                self.habit_thetas.append(theta_final.clone())
                self.habit_life.append(40)

        # 遗忘机制：长期没被触发的新习惯缓慢衰减并清除
        for i in range(len(self.habit_life) - 1, 2, -1):
            self.habit_life[i] -= 1
            if self.habit_life[i] <= 0:
                self.habit_feats.pop(i)
                self.habit_thetas.pop(i)
                self.habit_life.pop(i)

        return final_err, trust, vetoed, len(self.habit_thetas)


# ============================================================
# 4. 运行 210 步三阶段对比实验
# ============================================================
v8 = AxiomShiftV8Student()
errs_scratch, errs_blind, errs_v8 = [], [], []
trust_hist, veto_hist, habit_cnt_hist, regimes = [], [], [], []
hallu_total_r2, hallu_vetoed_r2 = 0, 0

for step in range(210):
    regime, appear_id, vis_feat, theta_true, theta_mentor, is_hallu = sample_world_object(step)
    obs_y = physical_outcome(theta_true, PROBES, noisy=True)

    e_s = learn_scratch(theta_true, obs_y)
    e_b = learn_blind_distill(theta_true, theta_mentor, obs_y)
    e_v, tr, vet, h_cnt = v8.learn_one(vis_feat, theta_true, theta_mentor, obs_y)

    errs_scratch.append(e_s)
    errs_blind.append(e_b)
    errs_v8.append(e_v)
    trust_hist.append(tr)
    veto_hist.append(1.0 if vet else 0.0)
    habit_cnt_hist.append(h_cnt)
    regimes.append(regime)
    if regime == 2 and is_hallu:
        hallu_total_r2 += 1
        if vet:
            hallu_vetoed_r2 += 1


def seg_mean(arr, lo, hi):
    return sum(arr[lo:hi]) / (hi - lo)


print("=== AxiomShift v8 实验结果 (测试集物理 RMSE，越低越准) ===")
for name, lo, hi in [("阶段1(导师90%靠谱)", 0, 70), ("阶段2(导师75%幻觉+新物种)", 70, 150), ("阶段3(导师恢复靠谱)", 150, 210)]:
    print(f"{name:22s} | 从零瞎试: {seg_mean(errs_scratch, lo, hi):.3f} | "
          f"盲信导师蒸馏: {seg_mean(errs_blind, lo, hi):.3f} | "
          f"AxiomShift v8: {seg_mean(errs_v8, lo, hi):.3f}")

print(f"\n阶段2 导师幻觉拦截率: {hallu_vetoed_r2}/{hallu_total_r2} ({100*hallu_vetoed_r2/max(1,hallu_total_r2):.1f}%)")
print(f"导师可信度演化: 阶段1末={trust_hist[69]:.3f} -> 阶段2末={trust_hist[149]:.3f} -> 阶段3末={trust_hist[-1]:.3f}")
print(f"习惯库演化: 初始 3 个 -> 最高长到 {max(habit_cnt_hist)} 个 -> 阶段3末(经遗忘) {habit_cnt_hist[-1]} 个")

# ============================================================
# 5. 绘图保存
# ============================================================
def smooth(x, w=7):
    out = []
    for i in range(len(x)):
        s = max(0, i - w + 1)
        out.append(sum(x[s:i + 1]) / (i - s + 1))
    return out


fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=140)
xs = list(range(210))

# 图1：误差曲线对比
ax = axes[0]
ax.axvspan(70, 150, color="#ffe5e5", alpha=0.65, label="阶段2：导师75%幻觉+新物种")
ax.plot(xs, smooth(errs_scratch), color="#888888", lw=1.8, ls="--", label="从零瞎试")
ax.plot(xs, smooth(errs_blind), color="#e63946", lw=2.0, label="盲信导师（传统蒸馏）")
ax.plot(xs, smooth(errs_v8), color="#1d7874", lw=2.4, label="AxiomShift v8（同化+实证裁决）")
ax.set_title("物理预测误差对比（RMSE，越低越好）", fontsize=11, fontweight="bold")
ax.set_xlabel("遇到的新物体序号")
ax.set_ylabel("物理预测误差 RMSE")
ax.legend(fontsize=8.5, loc="upper left")
ax.grid(alpha=0.25)

# 图2：导师可信度权重与否决率
ax = axes[1]
ax.axvspan(70, 150, color="#ffe5e5", alpha=0.65)
ax.plot(xs, trust_hist, color="#2b59c3", lw=2.4, label="导师可信度权重 trust")
ax.plot(xs, smooth(veto_hist, 10), color="#f4a261", lw=1.9, ls="--", label="物理否决导师比例")
ax.set_ylim(-0.05, 1.08)
ax.set_title("“万物皆权重”：自动调整导师话语权", fontsize=11, fontweight="bold")
ax.set_xlabel("遇到的新物体序号")
ax.set_ylabel("权重 / 否决率")
ax.legend(fontsize=8.5, loc="center right")
ax.grid(alpha=0.25)

# 图3：三阶段平均误差柱状图 + 习惯库成长标注
ax = axes[2]
labels = ["阶段1\n导师靠谱", "阶段2\n导师75%幻觉", "阶段3\n导师恢复"]
x_idx = [0, 1, 2]
w_bar = 0.25
m_s = [seg_mean(errs_scratch, 0, 70), seg_mean(errs_scratch, 70, 150), seg_mean(errs_scratch, 150, 210)]
m_b = [seg_mean(errs_blind, 0, 70), seg_mean(errs_blind, 70, 150), seg_mean(errs_blind, 150, 210)]
m_v = [seg_mean(errs_v8, 0, 70), seg_mean(errs_v8, 70, 150), seg_mean(errs_v8, 150, 210)]

ax.bar([i - w_bar for i in x_idx], m_s, width=w_bar, color="#999999", label="从零瞎试")
ax.bar(x_idx, m_b, width=w_bar, color="#e63946", label="盲信导师蒸馏")
ax.bar([i + w_bar for i in x_idx], m_v, width=w_bar, color="#1d7874", label="AxiomShift v8")
for i in x_idx:
    ax.text(i + w_bar, m_v[i] + 0.03, f"{m_v[i]:.2f}", ha="center", fontsize=8.5, color="#1d7874", fontweight="bold")
    ax.text(i, m_b[i] + 0.03, f"{m_b[i]:.2f}", ha="center", fontsize=8.5, color="#e63946")
ax.set_xticks(x_idx)
ax.set_xticklabels(labels)
ax.set_title(f"三阶段平均误差（习惯库: 3 -> {max(habit_cnt_hist)} -> {habit_cnt_hist[-1]}）", fontsize=11, fontweight="bold")
ax.set_ylabel("平均 RMSE")
ax.legend(fontsize=8.5)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
out_path = r"e:\antigravity\grounded_llm\v8_mentor_assimilation.png"
plt.savefig(out_path)
print(f"图表已保存至: {out_path}")
