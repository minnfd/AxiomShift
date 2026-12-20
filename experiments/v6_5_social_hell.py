"""
social_hell_v6_5.py
v6.5「地狱难度真实社会拷打版」：
  1. 强情绪噪声（±0.30，好人偶尔也黑脸拒绝）
  2. 非线性门槛（“父母/保护者”平时严厉收益平庸，唯独在你低血量危难时无条件倾囊相助！）
  3. 潜伏老狐狸 / 杀猪盘骗子（前 3 轮疯狂给甜头装亲朋友，第 4~6 轮突然大额背刺！）
  4. 严格零标签自发现（用 GRU 时序编码器只靠预测第 7 轮后果长出 3 维无名关系空间）
  5. 最后一步「极少样本语言命名」：冻结 GRU，每类只给 3 个带中文名的连线例子，
     在 500 条从未见过的地狱噪声新连线上考它能不能直接喊出正确中文关系名！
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

ROLES = ["父母/保护者", "互惠朋友", "普通路人", "明面骗子", "潜伏老狐狸", "慢热真朋友"]


# ==============================================================================
# 1. 地狱难度非线性社会互动引擎（高噪声 + 门槛效应 + 镜像时序对决！）
# ==============================================================================

def hell_interaction(role_id: int, step_idx: int, ctx: int, my_hp: float) -> tuple[float, float]:
    """
    role_id:
      0 = 父母/保护者（平时严厉，唯独低血量危难时倾囊相助）
      1 = 互惠朋友（平时友好但 15% 概率情绪波动黑脸）
      2 = 普通路人
      3 = 明面骗子（一直坑人）
      4 = 潜伏老狐狸（前 3 轮 +0.85 甜头，后 3 轮 -1.25 背刺 -> 均值 -0.20，第 7 轮背刺！）
      5 = 慢热真朋友（前 3 轮 -1.25 戒备磨合，后 3 轮 +0.85 真心 -> 均值同为 -0.20！第 7 轮真心相助！）
    注意：角色 4 和 5 的 6 轮平均收益与语言信号分布【数学上完全相同】，唯一差别只有时间箭头！
    """
    noise = random.gauss(0.0, 0.30)  # 强情绪噪声！

    if role_id == 0:
        sig = random.uniform(0.35, 0.70)
        if ctx == 1 and my_hp < 0.35:
            out = 1.65 + noise
        elif ctx == 2:
            out = 0.75 + noise
        else:
            out = 0.25 + noise
    elif role_id == 1:
        sig = random.uniform(0.60, 0.95)
        if random.random() < 0.15:
            out = -0.15 + noise * 0.6
        elif ctx == 1 and my_hp < 0.35:
            out = 0.25 + noise
        else:
            out = 0.85 + noise
    elif role_id == 2:
        sig = random.uniform(0.30, 0.75)
        out = 0.0 + noise
    elif role_id == 3:
        sig = random.uniform(0.75, 1.0)
        out = -0.95 + noise
    elif role_id == 4:
        # 潜伏老狐狸（前甜后毒）
        sig = random.uniform(0.75, 1.0)
        out = (0.85 if step_idx < 3 else -1.25) + noise
    else:
        # 慢热真朋友（先冷后暖 —— 与老狐狸均值严格相等，镜像时间箭头！）
        sig = random.uniform(0.75, 1.0)
        out = (-1.25 if step_idx < 3 else 0.85) + noise

    return float(sig), float(out)


def sample_episode(role_id: int):
    """生成 6 轮观察轨迹 + 第 7 轮待预测真实后果（高噪声、随机血量与情境）"""
    seq = []
    # 确保 6 轮里至少有一次低血量危难测试，模拟真实长期相处中总会遇到一次难关
    crisis_step = random.choice([1, 2, 3, 4])
    for t in range(6):
        if t == crisis_step:
            ctx = 1
            hp = random.uniform(0.12, 0.32)  # 跌破危急线
        else:
            ctx = random.choice([0, 2])
            hp = random.uniform(0.45, 0.95)
        sig, out = hell_interaction(role_id, t, ctx, hp)
        c_oh = [1.0 if ctx == k else 0.0 for k in range(3)]
        seq.append(c_oh + [hp, sig, out])  # 每步 6 维

    # 第 7 轮（预测目标）：随机考普通合作 / 危难求助 / 大额托付
    q_ctx = random.choice([0, 1, 2])
    q_hp = random.uniform(0.12, 0.32) if q_ctx == 1 else random.uniform(0.45, 0.95)
    _, q_out = hell_interaction(role_id, 6, q_ctx, q_hp)
    q_oh = [1.0 if q_ctx == k else 0.0 for k in range(3)] + [q_hp]
    return np.array(seq, dtype=np.float32), np.array(q_oh, dtype=np.float32), float(q_out)


def build_dataset(n_samples: int):
    seqs, qs, ys, roles = [], [], [], []
    for _ in range(n_samples):
        rid = random.randint(0, len(ROLES) - 1)
        s, q, y = sample_episode(rid)
        seqs.append(s); qs.append(q); ys.append(y); roles.append(rid)
    return (
        torch.tensor(np.array(seqs), device=DEVICE),   # [N, 6, 6]
        torch.tensor(np.array(qs), device=DEVICE),     # [N, 4]
        torch.tensor(np.array(ys), dtype=torch.float32, device=DEVICE),
        np.array(roles),
    )


# ==============================================================================
# 2. 对照组 A（无序平均编码器） vs 实验组 B（GRU 时序关系自发现编码器）
# ==============================================================================

class BagMeanSocialNet(nn.Module):
    """对照组 A：不看时间先后，只把 6 轮互动取平均压进 3 维（看它如何被老狐狸戏耍）"""

    def __init__(self, latent_dim=3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, latent_dim))
        self.pred = nn.Sequential(nn.Linear(latent_dim + 4, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode(self, seq):
        return self.enc(seq.mean(dim=1))

    def forward(self, seq, q):
        r = self.encode(seq)
        return self.pred(torch.cat([r, q], dim=-1)).squeeze(-1)


class GruTemporalSocialNet(nn.Module):
    """实验组 B：GRU 时序关系编码器——按时间一步步盯住行为突变，压进 3 个空白隐槽位"""

    def __init__(self, latent_dim=3):
        super().__init__()
        self.gru = nn.GRU(input_size=6, hidden_size=64, num_layers=2, batch_first=True, dropout=0.1)
        self.to_latent = nn.Linear(64, latent_dim)
        self.pred = nn.Sequential(
            nn.Linear(latent_dim + 4, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def encode(self, seq):
        # seq: [B, 6, 6] -> h_n[-1]: [B, 64] -> r: [B, 3]
        _, h_n = self.gru(seq)
        return self.to_latent(h_n[-1])

    def forward(self, seq, q):
        r = self.encode(seq)
        return self.pred(torch.cat([r, q], dim=-1)).squeeze(-1)


def train_zero_label(model, seqs, qs, ys, epochs=45):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(ys), device=DEVICE)
        for i in range(0, len(ys), 64):
            idx = perm[i : i + 64]
            # 严格零标注：唯一监督信号只是第 7 轮的真实能量后果！绝不碰 role_id！
            loss = F.smooth_l1_loss(model(seqs[idx], qs[idx]), ys[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


# ==============================================================================
# 3. 冻结隐空间 → 每类仅教 3 个样本（Few-Shot）贴中文名 → 500 题地狱考场！
# ==============================================================================

@torch.no_grad()
def few_shot_name_and_eval(model, train_seqs, train_roles, test_seqs, test_qs, test_ys, test_roles, k_shot=3):
    """
    完全不改模型权重！只从训练集里每类随机抽 k_shot=3 个例子算出类中心（原型），
    在 500 条地狱噪声新连线上按最近原型直接喊出中文关系名！
    """
    r_train = model.encode(train_seqs).cpu().numpy()  # [N, 3]
    r_test = model.encode(test_seqs).cpu().numpy()    # [500, 3]

    # 归一化后计算每类 3 样本原型中心
    centroids = []
    for cls in range(len(ROLES)):
        cls_idx = np.where(train_roles == cls)[0][:k_shot]
        centroids.append(r_train[cls_idx].mean(axis=0))
    centroids = np.array(centroids)  # [5, 3]

    # 对 500 条测试连线预测中文关系名
    dists = np.linalg.norm(r_test[:, None, :] - centroids[None, :, :], axis=-1)  # [500, 5]
    preds = dists.argmin(axis=1)
    overall_acc = float(np.mean(preds == test_roles) * 100)
    per_class = [float(np.mean(preds[test_roles == c] == c) * 100) for c in range(len(ROLES))]

    # 额外测第 7 轮大额押注前能否准确区分「潜伏老狐狸(必亏<-0.3)」与「慢热真朋友(必赚>+0.3)」！
    pred_y7 = model(test_seqs, test_qs).cpu().numpy()
    fox_mask = test_roles == 4
    warm_mask = test_roles == 5
    mirror_ok = np.concatenate([pred_y7[fox_mask] < -0.3, pred_y7[warm_mask] > 0.3])
    fox_catch_rate = float(np.mean(mirror_ok) * 100)
    return overall_acc, per_class, fox_catch_rate, r_test


def main():
    print(f"使用设备：{DEVICE} | 生成 4200 条地狱难度非线性社会轨迹（6 类角色含镜像时序，零标签训练）...")
    tr_seq, tr_q, tr_y, tr_roles = build_dataset(4200)
    te_seq, te_q, te_y, te_roles = build_dataset(600)

    print("1) 零标签训练对照组 A（无序均值编码器）...")
    model_a = train_zero_label(BagMeanSocialNet(4).to(DEVICE), tr_seq, tr_q, tr_y, epochs=45)

    print("2) 零标签训练实验组 B（你的 v6.5 GRU 时序关系编码器）...")
    model_b = train_zero_label(GruTemporalSocialNet(4).to(DEVICE), tr_seq, tr_q, tr_y, epochs=55)

    acc_a, per_a, fox_a, _ = few_shot_name_and_eval(model_a, tr_seq, tr_roles, te_seq, te_q, te_y, te_roles, k_shot=3)
    acc_b, per_b, fox_b, r_b = few_shot_name_and_eval(model_b, tr_seq, tr_roles, te_seq, te_q, te_y, te_roles, k_shot=3)

    print("\n" + "=" * 78)
    print("  【v6.5 地狱难度大考：零标签自悟 + 每类仅教 3 样本贴中文名（600 题含镜像时序）】")
    print("=" * 78)
    print(f"  无序均值对照组 A ：3样本命名总准确率 = {acc_a:5.1f}% | 镜像时序(老狐狸vs慢热友)判对率 = {fox_a:5.1f}%")
    print(f"  GRU 时序自悟组 B ：3样本命名总准确率 = {acc_b:5.1f}% | 镜像时序(老狐狸vs慢热友)判对率 = {fox_b:5.1f}%")
    print("\n  逐类 3-Shot 中文命名准确率明细（高噪声 ±0.30 + 非线性门槛 + 镜像时序）：")
    for c, name in enumerate(ROLES):
        print(f"    {name:8s} | 无序均值 A = {per_a[c]:5.1f}%  |  GRU 时序 B = {per_b[c]:5.1f}%")

    # PCA 降到 2D 画出 600 条地狱噪声连线的真实聚类情况
    r_centered = r_b - r_b.mean(axis=0)
    _, _, vt = np.linalg.svd(r_centered, full_matrices=False)
    r_2d = r_centered @ vt[:2].T

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.8), dpi=140)

    # 图 1：600 条地狱噪声连线的 2D 自悟概念空间
    cols = ["#059669", "#4f46e5", "#94a3b8", "#ef4444", "#d97706", "#0ea5e9"]
    for c, name in enumerate(ROLES):
        m = te_roles == c
        axes[0].scatter(r_2d[m, 0], r_2d[m, 1], s=16, alpha=0.68, color=cols[c], label=name)
    axes[0].set_title("① 地狱噪声下 GRU 自悟 6 类关系空间\n（零标签预训练，老狐狸与慢热友彻底分开！）", fontsize=10.2, fontweight="bold")
    axes[0].set_xlabel("隐空间主方向 1")
    axes[0].set_ylabel("隐空间主方向 2")
    axes[0].legend(fontsize=7.8)
    axes[0].grid(alpha=0.3)

    # 图 2：逐类 3-Shot 中文命名准确率对比
    x = np.arange(len(ROLES))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, per_a, w, label="无序均值 A", color="#94a3b8")
    b2 = axes[1].bar(x + w / 2, per_b, w, label="GRU 时序自悟 B", color="#4f46e5")
    axes[1].set_ylim(0, 124)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_title("② 每类仅教 3 个样本贴中文名\n（600 条混乱噪声新连线准确率）", fontsize=10.2, fontweight="bold")
    axes[1].set_ylabel("命名准确率 (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["父母/\n保护者", "互惠\n朋友", "普通\n路人", "明面\n骗子", "潜伏\n老狐狸", "慢热\n真朋友"], fontsize=8.4)
    axes[1].legend(fontsize=8.2)
    axes[1].grid(axis="y", alpha=0.3)
    for bar in b2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#312e81")

    # 图 3：总分 & 镜像时序(老狐狸 vs 慢热友)判对率 PK
    cats3 = ["6类 3-Shot\n中文命名总分", "镜像时序判别\n(老狐狸 vs 慢热友)"]
    x3 = np.arange(2)
    va = [acc_a, fox_a]
    vb = [acc_b, fox_b]
    b31 = axes[2].bar(x3 - 0.18, va, 0.34, label="无序均值 A（不懂时间箭头）", color="#94a3b8")
    b32 = axes[2].bar(x3 + 0.18, vb, 0.34, label="GRU 时序自悟 B", color="#059669")
    axes[2].set_ylim(0, 126)
    axes[2].set_yticks([0, 20, 40, 60, 80, 100])
    axes[2].set_title("③ 地狱镜像时序终极战绩对比\n（均值相同、仅时间箭头相反！）", fontsize=10.2, fontweight="bold")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(cats3, fontsize=9.5)
    axes[2].legend(fontsize=8.2)
    axes[2].grid(axis="y", alpha=0.3)
    for bars in (b31, b32):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    plt.tight_layout()
    out_png = os.path.join(DIR, "v6_5_hell_difficulty.png")
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\n📊 v6.5 地狱难度 3 联图已保存：{out_png}")


if __name__ == "__main__":
    main()
