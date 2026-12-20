"""
active_discovery_v4.py
真正跨过「坎 1」的实验：零人工标注 · 主动互动自己悟出隐藏物理量！

核心规则（铁律）：
1. 物理引擎后台为每个物体设置两个【隐藏真实参量】：质量 m 和 静摩擦阻力 μ。
2. 全程绝对不把 m、μ 或物体名字告诉模型！loss 里也完全不使用 m 或 μ！
3. 模型面对陌生物体，自己执行 3 次不同力度的试探推力 (F1, F2, F3)，观察现实世界返回的真实加速度
   a = max(0, F/m - μ)（外加微弱观测噪声），把互动经验压缩进【2 个空白无名隐槽位 z1, z2】。
4. 唯一的老师是物理现实本身：预测换一个新推力 F_new 时会滑多快，猜错就被真实结果“打脸”！

三大硬核检验：
- 检验 1：打开模型大脑，看它纯靠互动自己悟出来的无名槽位 z，和从未告诉它的真实 1/m、μ 相关性有多高！
- 检验 2：识破「伪装泡沫假铁块（长得像铁块但极轻）」与「灌铅假气球（长得像气球但极重）」！
- 检验 3：对比「纯看外观猜的被动模型 A」vs「主动试探自悟模型 B」的防幻觉预测误差！
"""

import os
import random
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
# 1. 隐藏参量的物理引擎（对模型完全黑盒，只返回“推完之后滑多快”）
# ==============================================================================

def physics_step(force: float, hidden_mass: float, hidden_mu: float, add_noise: bool = True) -> float:
    """牛顿力学真实反馈：a = max(0, F/m - μ)，只有推力克服静摩擦物体才会动"""
    acc = max(0.0, force / hidden_mass - hidden_mu)
    if add_noise and acc > 0:
        acc = max(0.0, acc + random.gauss(0.0, 0.015))
    return acc


def render_appearance(style: str) -> np.ndarray:
    """画 32x32 外观小图（故意用于测试视觉伪装：外表可以骗人，动手推不会骗人！）"""
    img = np.ones((32, 32, 3), dtype=np.float32) * 0.95
    yy, xx = np.ogrid[:32, :32]
    if style == "iron":      # 深灰大铁块外观
        mask = (np.abs(xx - 16) <= 10) & (np.abs(yy - 16) <= 10)
        img[mask] = np.array([0.38, 0.40, 0.45], dtype=np.float32)
    elif style == "balloon": # 粉红气球外观
        mask = (xx - 16) ** 2 + (yy - 14) ** 2 <= 9 ** 2
        img[mask] = np.array([0.96, 0.40, 0.55], dtype=np.float32)
        line = (np.abs(xx - 16) <= 0) & (yy > 23) & (yy < 30)
        img[line] = np.array([0.25, 0.25, 0.25], dtype=np.float32)
    else:                    # 蓝球常规外观
        mask = (xx - 16) ** 2 + (yy - 16) ** 2 <= 8 ** 2
        img[mask] = np.array([0.25, 0.55, 0.92], dtype=np.float32)
    return np.transpose(img, (2, 0, 1))


def sample_world_object(disguised: str = "none"):
    """生成一个带有隐藏 (m, μ) 的物体；常规物体外观与轻重一致，伪装物体故意反着来！"""
    if disguised == "foam_iron":
        # 伪装 1：长得像大铁块，实际是极轻光滑泡沫！
        return {"name": "伪装泡沫假铁块", "img": render_appearance("iron"), "m": 0.35, "mu": 0.06}
    if disguised == "lead_balloon":
        # 伪装 2：长得像粉红气球，实际是超重粗糙灌铅球！
        return {"name": "灌铅超重假气球", "img": render_appearance("balloon"), "m": 3.80, "mu": 0.42}

    # 常规训练世界里的自然分布（外表大致能反映轻重）
    r = random.random()
    if r < 0.34:
        return {"name": "常规气球", "img": render_appearance("balloon"), "m": random.uniform(0.25, 0.65), "mu": random.uniform(0.05, 0.25)}
    elif r < 0.67:
        return {"name": "常规蓝球", "img": render_appearance("ball"), "m": random.uniform(0.90, 2.00), "mu": random.uniform(0.10, 0.40)}
    else:
        return {"name": "常规铁块", "img": render_appearance("iron"), "m": random.uniform(2.40, 4.20), "mu": random.uniform(0.20, 0.55)}


# ==============================================================================
# 2. 对照组 A（纯看外表猜） vs 实验组 B（零标注 · 主动互动自悟模型）
# ==============================================================================

class PassiveVisionPredictor(nn.Module):
    """对照组 A：不动手试探，只看外表图片 + 推力 F 直接猜加速度（模拟纯看图凭经验猜）"""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),  # [B, 128]
            nn.Linear(128, 32), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(32 + 1, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, img, force):
        vf = self.cnn(img)
        return self.head(torch.cat([vf, force], dim=-1)).squeeze(-1)


class ActiveDiscoveryAgent(nn.Module):
    """
    实验组 B：真正跨过「坎 1」的主动探索模型！
    - interaction_enc：看自己 3 次试探操作记录 [F1, a1, F2, a2, F3, a3] -> 压缩进【2 个空白无名隐槽位 z】
    - world_pred：只用空白槽位 z + 新推力 F_new -> 预测真实加速度 a_new
    全程零人工标签，没有任何地方告诉模型什么是质量 m 或摩擦 μ！
    """

    def __init__(self, latent_dim: int = 2):
        super().__init__()
        self.interaction_enc = nn.Sequential(
            nn.Linear(6, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, latent_dim),  # 2 个空白隐概念槽位 z = [z1, z2]
        )
        self.world_pred = nn.Sequential(
            nn.Linear(latent_dim + 1, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def probe_and_infer_latent(self, probe_log):
        # probe_log: [B, 6] = [F1, a1, F2, a2, F3, a3] -> z: [B, 2]
        return self.interaction_enc(probe_log)

    def predict_next(self, z, new_force):
        # z: [B, 2], new_force: [B, 1] -> pred_a: [B]
        return F.softplus(self.world_pred(torch.cat([z, new_force], dim=-1))).squeeze(-1)


# ==============================================================================
# 3. 训练：零标注！物理世界的真实反馈就是唯一老师
# ==============================================================================

PROBE_FORCES = [0.6, 2.0, 4.0]  # 模型的 3 次主动试探动作：轻推、中推、大推


def build_interaction_batch(num_objects: int = 2400):
    imgs, logs, f_new_l, a_new_l, true_m_l, true_mu_l = [], [], [], [], [], []
    for _ in range(num_objects):
        obj = sample_world_object("none")
        m, mu = obj["m"], obj["mu"]
        # 模型自己做 3 次试探，拿到真实反馈（绝不把 m 和 mu 放进输入！）
        log = []
        for pf in PROBE_FORCES:
            log.extend([pf / 5.0, physics_step(pf, m, mu, add_noise=True) / 10.0])
        # 随机换一个新推力考模型预测
        fn = random.uniform(0.5, 5.0)
        an = physics_step(fn, m, mu, add_noise=True)

        imgs.append(obj["img"])
        logs.append(log)
        f_new_l.append([fn / 5.0])
        a_new_l.append(an)
        true_m_l.append(m)
        true_mu_l.append(mu)

    return (
        torch.tensor(np.array(imgs), dtype=torch.float32, device=DEVICE),
        torch.tensor(np.array(logs), dtype=torch.float32, device=DEVICE),
        torch.tensor(np.array(f_new_l), dtype=torch.float32, device=DEVICE),
        torch.tensor(np.array(a_new_l), dtype=torch.float32, device=DEVICE),
        np.array(true_m_l),
        np.array(true_mu_l),
    )


def train_both():
    print(f"使用设备：{DEVICE} | 正在通过物理引擎收集 2400 次零标注互动经验...")
    imgs, logs, f_new, a_new, _, _ = build_interaction_batch(2400)

    # 训练对照组 A（纯看外表猜）
    model_a = PassiveVisionPredictor().to(DEVICE)
    opt_a = torch.optim.Adam(model_a.parameters(), lr=3e-3)
    for _ in range(35):
        perm = torch.randperm(len(imgs), device=DEVICE)
        for i in range(0, len(imgs), 64):
            idx = perm[i : i + 64]
            loss = F.smooth_l1_loss(model_a(imgs[idx], f_new[idx]), a_new[idx])
            opt_a.zero_grad(); loss.backward(); opt_a.step()

    # 训练实验组 B（零标注 · 主动互动自悟模型）
    model_b = ActiveDiscoveryAgent(latent_dim=2).to(DEVICE)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=3e-3)
    for epoch in range(60):
        perm = torch.randperm(len(logs), device=DEVICE)
        total_loss = 0.0
        for i in range(0, len(logs), 64):
            idx = perm[i : i + 64]
            z = model_b.probe_and_infer_latent(logs[idx])
            pred = model_b.predict_next(z, f_new[idx])
            # 注意！唯一的损失函数只是“下一次推它，预测加速度和现实差多少”！绝无 m / μ 标签！
            loss = F.smooth_l1_loss(pred, a_new[idx])
            opt_b.zero_grad(); loss.backward(); opt_b.step()
            total_loss += loss.item()
        if epoch in (0, 19, 59):
            print(f"  [主动自悟模型 B] Epoch {epoch + 1:2d}/60 | 物理预测误差 Loss = {total_loss / (len(logs) // 64):.4f}")

    return model_a.eval(), model_b.eval()


# ==============================================================================
# 4. 三大硬核检验：打开大脑看自悟隐变量 + 识破伪装大考 + 绘图
# ==============================================================================

@torch.no_grad()
def evaluate_and_plot(model_a, model_b):
    # ---------- 检验 1：打开模型大脑，测它有没有自己“发明”出 1/m 和 μ！ ----------
    _, test_logs, _, _, true_m, true_mu = build_interaction_batch(400)
    z_discovered = model_b.probe_and_infer_latent(test_logs).cpu().numpy()  # [400, 2]

    # 用最简单的线性投影检查：2 维无名槽位 z 里，是否清晰编码了从未告诉它的真实 1/m 和 μ！
    Z_aug = np.hstack([z_discovered, np.ones((len(z_discovered), 1))])
    true_inv_m = 1.0 / true_m

    w_invm, _, _, _ = np.linalg.lstsq(Z_aug, true_inv_m, rcond=None)
    pred_invm_from_z = Z_aug @ w_invm
    r_invm = np.corrcoef(true_inv_m, pred_invm_from_z)[0, 1]

    w_mu, _, _, _ = np.linalg.lstsq(Z_aug, true_mu, rcond=None)
    pred_mu_from_z = Z_aug @ w_mu
    r_mu = np.corrcoef(true_mu, pred_mu_from_z)[0, 1]

    print("\n" + "=" * 72)
    print("【检验 1：零标注“开脑检查”——模型自己悟出隐藏物理量了吗？】")
    print("=" * 72)
    print(f"  无名隐槽位 z 与【从未告知的真实质量倒数 1/m】线性相关系数 r = {r_invm:.4f} (R² = {r_invm**2:.4f})")
    print(f"  无名隐槽位 z 与【从未告知的真实摩擦阻力 μ】  线性相关系数 r = {r_mu:.4f} (R² = {r_mu**2:.4f})")

    # ---------- 检验 2：识破“伪装泡沫假铁块”和“灌铅超重假气球”大考 ----------
    print("\n" + "=" * 72)
    print("【检验 2：识破视觉伪装大考（新推力 F = 3.0 下的真实加速度预测）】")
    print("=" * 72)

    test_cases = [
        sample_world_object("none"),
        sample_world_object("foam_iron"),
        sample_world_object("lead_balloon"),
    ]
    test_cases[0]["name"] = "常规物体（对照）"

    eval_force = 3.0
    errs_a, errs_b, case_names = [], [], []
    for obj in test_cases:
        m, mu = obj["m"], obj["mu"]
        real_a = physics_step(eval_force, m, mu, add_noise=False)

        # 对照组 A：只看外观图
        img_t = torch.tensor(obj["img"][None], device=DEVICE)
        f_t = torch.tensor([[eval_force / 5.0]], dtype=torch.float32, device=DEVICE)
        pred_a = model_a(img_t, f_t).item()

        # 实验组 B：先伸手试探 3 下，拿到真实反馈 -> 更新隐槽位 z -> 预测 F=3.0 滑多快
        log = []
        for pf in PROBE_FORCES:
            log.extend([pf / 5.0, physics_step(pf, m, mu, add_noise=False) / 10.0])
        log_t = torch.tensor([log], dtype=torch.float32, device=DEVICE)
        z = model_b.probe_and_infer_latent(log_t)
        pred_b = model_b.predict_next(z, f_t).item()

        ea, eb = abs(pred_a - real_a), abs(pred_b - real_a)
        errs_a.append(ea); errs_b.append(eb); case_names.append(obj["name"])
        print(f"  🎯 {obj['name']}（后台隐藏 m={m:.2f}, μ={mu:.2f}）")
        print(f"     真实加速度 = {real_a:.2f} | 纯看外观A = {pred_a:.2f} (误差 {ea:.2f}) | 主动试探B = {pred_b:.2f} (误差 {eb:.2f})")

    # 额外结论推理：通过试探，谁更重？（模型自动判断：泡沫假铁块 vs 灌铅假气球！）
    foam = sample_world_object("foam_iron")
    lead = sample_world_object("lead_balloon")
    f_big = torch.tensor([[4.5 / 5.0]], dtype=torch.float32, device=DEVICE)
    log_foam = torch.tensor([[x for pf in PROBE_FORCES for x in (pf / 5.0, physics_step(pf, foam["m"], foam["mu"], False) / 10.0)]], dtype=torch.float32, device=DEVICE)
    log_lead = torch.tensor([[x for pf in PROBE_FORCES for x in (pf / 5.0, physics_step(pf, lead["m"], lead["mu"], False) / 10.0)]], dtype=torch.float32, device=DEVICE)
    a_foam_b = model_b.predict_next(model_b.probe_and_infer_latent(log_foam), f_big).item()
    a_lead_b = model_b.predict_next(model_b.probe_and_infer_latent(log_lead), f_big).item()
    a_foam_a = model_a(torch.tensor(foam["img"][None], device=DEVICE), f_big).item()
    a_lead_a = model_a(torch.tensor(lead["img"][None], device=DEVICE), f_big).item()
    print("\n【检验 3：反常识终极推理——「伪装泡沫假铁块」vs「灌铅超重假气球」谁更重？】")
    print(f"  真实答案：灌铅假气球更重 (m=3.80 > m=0.35)")
    print(f"  纯看外观 A 推论：{'泡沫假铁块更重 ❌(被外表骗了!)' if a_foam_a < a_lead_a else '灌铅假气球更重 ✅'}")
    print(f"  主动试探 B 推论：{'灌铅假气球更重 ✅(一推识破伪装!)' if a_lead_b < a_foam_b else '泡沫假铁块更重 ❌'}")

    # ---------- 画 3 联科研总结图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=140)

    # 图 1：自悟隐概念 vs 真实质量倒数 1/m
    axes[0].scatter(true_inv_m, pred_invm_from_z, s=14, alpha=0.65, color="#4f46e5")
    mn, mx = true_inv_m.min(), true_inv_m.max()
    axes[0].plot([mn, mx], [mn, mx], "r--", lw=1.5, label="完美对齐线")
    axes[0].set_title(f"零标注自悟「质量倒数 1/m」\n相关系数 r = {r_invm:.3f}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("隐藏真实值 1/m（从未告诉模型）")
    axes[0].set_ylabel("模型自悟隐槽位解码值")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    # 图 2：自悟隐概念 vs 真实摩擦阻力 μ
    axes[1].scatter(true_mu, pred_mu_from_z, s=14, alpha=0.65, color="#059669")
    mn2, mx2 = true_mu.min(), true_mu.max()
    axes[1].plot([mn2, mx2], [mn2, mx2], "r--", lw=1.5, label="完美对齐线")
    axes[1].set_title(f"零标注自悟「静摩擦阻力 μ」\n相关系数 r = {r_mu:.3f}", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("隐藏真实值 μ（从未告诉模型）")
    axes[1].set_ylabel("模型自悟隐槽位解码值")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    # 图 3：识破伪装预测误差对比（越低越好！）
    x = np.arange(len(case_names))
    w = 0.34
    b1 = axes[2].bar(x - w / 2, errs_a, w, label="纯看外观猜 A（误差越大越幻觉）", color="#ef4444", alpha=0.85)
    b2 = axes[2].bar(x + w / 2, errs_b, w, label="主动试探自悟 B（误差几乎为 0）", color="#4f46e5")
    axes[2].set_title("识破「伪装物体」预测误差对比\n（越低越准！）", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("加速度预测绝对误差")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["常规对照", "伪装泡沫\n假铁块", "灌铅超重\n假气球"], fontsize=9.5)
    axes[2].set_ylim(0, max(errs_a) * 1.28)
    axes[2].legend(fontsize=8.5, loc="upper left")
    axes[2].grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(DIR, "v4_active_discovery.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n📊 零标注自悟物理量 3 联图已保存：{out_path}")


if __name__ == "__main__":
    ma, mb = train_both()
    evaluate_and_plot(ma, mb)
