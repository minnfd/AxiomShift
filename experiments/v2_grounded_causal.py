"""
grounded_causal_demo.py
路线 C（视觉小图 + 共享物理感知 + 四阶段课程学习）vs 传统纯概率小语言模型 对比实验

核心思想（由用户提出）：
1. 阶段 1：实体概念 ↔ 视觉小图(32x32) + 共享物理感知(体积/密度/质量/温度/推力) 对齐
2. 阶段 2：关系与角色概念（双物体对比：谁更重 / 谁在左边，角色随对比对象动态变化）
3. 阶段 3：纯推导逻辑骨架（先学规则推导 m = rho*V, a = F/m 及大小传递，不碰“因果”词）
4. 阶段 4：物理单向演化 → 最后命名为「因果」（理解干预方向：改推力会变速度，但不会改质量）

对照实验：
- 模型 A（传统纯概率小 Transformer）：把训练句子混在一起按文字 token 概率直接预测答案。
- 模型 B（路线 C 四阶段概念接地模型）：先在多模态概念空间对齐并完成四阶段训练，再回答同样考题。
- 三大考场：
  1) 常规题（训练集同分布）
  2) 反直觉例外题（训练集文字没见过“大气球”，测谁会因“大”产生幻觉猜“推不动”）
  3) 因果倒置陷阱题（“加大推力会让质量变大吗？”等单向因果方向测试）
"""

import random
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 固定随机种子，方便复现；优先使用 RTX 5070 GPU
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 解决 matplotlib 中文显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# 第一部分：迷你物理世界（32x32 视觉小图 + 共享物理感知）
# ==============================================================================

ENTITIES = ["球", "铁块", "汽车", "冰块", "气球"]
# 每个实体的默认物理材质（密度 rho、常见温度 T、默认颜色 RGB）
ENTITY_PROPS = {
    "球":   {"rho": 1.0,  "temp": 20.0, "color": (0.25, 0.55, 0.95)},  # 蓝球
    "铁块": {"rho": 2.4,  "temp": 20.0, "color": (0.42, 0.45, 0.52)},  # 灰铁块
    "汽车": {"rho": 1.8,  "temp": 25.0, "color": (0.90, 0.32, 0.30)},  # 红汽车
    "冰块": {"rho": 0.9,  "temp": -8.0, "color": (0.55, 0.88, 0.98)},  # 浅蓝冰块
    "气球": {"rho": 0.08, "temp": 22.0, "color": (0.98, 0.45, 0.65)},  # 粉红气球（大但极轻！）
}
SIZES = {"小": 0.6, "大": 2.0}
FORCES = {"轻推": 0.8, "猛推": 3.2}


def render_entity_image(entity: str, size_name: str, pos_x: int = 16) -> np.ndarray:
    """用纯 numpy 画一张 32x32 RGB 小图，让视觉编码器真的“看图识物”"""
    img = np.ones((32, 32, 3), dtype=np.float32) * 0.96  # 浅白背景
    r_base = 5 if size_name == "小" else 10
    color = np.array(ENTITY_PROPS[entity]["color"], dtype=np.float32)
    yy, xx = np.ogrid[:32, :32]
    cy, cx = 16, pos_x

    if entity in ("球", "气球"):
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r_base ** 2
        img[mask] = color
        if entity == "气球":
            # 画一根小气球线，代表气球视觉特征
            line_mask = (np.abs(xx - cx) <= 0) & (yy > cy + r_base) & (yy < min(31, cy + r_base + 7))
            img[line_mask] = np.array([0.3, 0.3, 0.3], dtype=np.float32)
    elif entity in ("铁块", "冰块"):
        half = r_base - 1
        mask = (np.abs(xx - cx) <= half) & (np.abs(yy - cy) <= half)
        img[mask] = color
        if entity == "冰块":
            # 冰块加一道亮白色反光斜纹
            shine = mask & (np.abs((xx - cx) - (yy - cy)) <= 1)
            img[shine] = np.array([0.95, 0.99, 1.0], dtype=np.float32)
    elif entity == "汽车":
        w = r_base + 2
        h = max(4, r_base // 2 + 1)
        body = (np.abs(xx - cx) <= w) & (np.abs(yy - (cy + 1)) <= h)
        roof = (np.abs(xx - cx) <= w // 2 + 1) & (yy >= cy - h - 3) & (yy <= cy - h + 1)
        img[body | roof] = color
        # 两个黑色小轮子
        w1 = (xx - (cx - w // 2)) ** 2 + (yy - (cy + h + 2)) ** 2 <= 4
        w2 = (xx - (cx + w // 2)) ** 2 + (yy - (cy + h + 2)) ** 2 <= 4
        img[w1 | w2] = np.array([0.15, 0.15, 0.18], dtype=np.float32)

    return np.transpose(img, (2, 0, 1))  # [3, 32, 32]


def make_physics_sample(entity: str, size_name: str, force_name: str, heat: int = 0):
    """生成单个实体的完整感官数据（视觉小图 + 共享物理向量 + 真实物理结果）"""
    V = SIZES[size_name] * random.uniform(0.92, 1.08)
    rho = ENTITY_PROPS[entity]["rho"] * random.uniform(0.95, 1.05)
    mass = V * rho                        # 物理规律 1：质量 = 体积 × 密度
    temp = ENTITY_PROPS[entity]["temp"]
    F_val = FORCES[force_name]
    acc = F_val / max(mass, 0.05)         # 物理规律 2：加速度 = 推力 / 质量

    # 共享物理感官向量（5 维，归一化到相近尺度）：[体积, 密度, 质量, 温度, 推力]
    phys_vec = np.array([V / 2.0, rho / 2.5, mass / 5.0, (temp + 10.0) / 40.0, F_val / 3.5], dtype=np.float32)
    img = render_entity_image(entity, size_name)

    # 离散标签：0=不动/很慢, 1=中等移动, 2=飞快飞走
    if acc < 0.75:
        motion_label = 0
    elif acc < 2.2:
        motion_label = 1
    else:
        motion_label = 2

    is_heavy = 1 if mass >= 1.5 else 0
    melts = 1 if (entity == "冰块" and heat == 1) else 0

    return {
        "entity": entity,
        "entity_id": ENTITIES.index(entity),
        "size": size_name,
        "size_id": 0 if size_name == "小" else 1,
        "force": force_name,
        "heat": heat,
        "img": img,
        "phys": phys_vec,
        "mass": mass,
        "acc": acc,
        "is_heavy": is_heavy,
        "motion_label": motion_label,
        "melts": melts,
    }


# ==============================================================================
# 第二部分：词表与文本编码（供对照组 A 和最终统一问答评测使用）
# ==============================================================================

VOCAB = [
    "<PAD>", "小", "大", "球", "铁块", "汽车", "冰块", "气球",
    "轻推", "猛推", "加热", "常温", "会", "怎样", "谁", "更重",
    "对比", "加大推力", "质量", "变大", "吗", "速度快", "导致", "推力大",
    "加热冰块", "融化", "因", "果", "关系", "推力", "加速度",
]
TOK2ID = {w: i for i, w in enumerate(VOCAB)}
MAX_LEN = 10

# 统一答案空间（6 类简明回答，方便两个模型完全公平同台打分）
ANSWERS = ["很慢", "中等", "飞快", "前者", "后者", "不会/反向不成立", "会的/正向成立"]


def encode_tokens(words):
    ids = [TOK2ID.get(w, 0) for w in words[:MAX_LEN]]
    ids += [0] * (MAX_LEN - len(ids))
    return np.array(ids, dtype=np.int64)


def build_datasets():
    """
    构造训练集与 3 套防幻觉测试集：
    注意：训练文字里故意【不包含“大气球”】，模拟现实语料里的统计偏见（大物体通常都很重）！
    """
    train_single = []
    for _ in range(1400):
        ent = random.choice(ENTITIES)
        sz = random.choice(["小", "大"])
        # 制造真实语料偏见：训练集里不出现“大气球”！
        if ent == "气球" and sz == "大":
            sz = "小"
        frc = random.choice(["轻推", "猛推"])
        train_single.append(make_physics_sample(ent, sz, frc))

    # 双物体对比训练数据（同样不含大气球）
    train_pairs = []
    for _ in range(1000):
        a = random.choice(train_single)
        b = random.choice(train_single)
        if abs(a["mass"] - b["mass"]) < 0.25:
            continue
        heavier = 0 if a["mass"] > b["mass"] else 1  # 0=前者, 1=后者
        train_pairs.append((a, b, heavier))

    # 三大期末考场：
    # 1) 常规同分布考题（200 题：单物体运动 + 双物体比轻重）
    test_normal = []
    for _ in range(120):
        ent = random.choice(["球", "铁块", "汽车", "冰块"])
        sz = random.choice(["小", "大"])
        frc = random.choice(["轻推", "猛推"])
        s = make_physics_sample(ent, sz, frc)
        test_normal.append(("motion", s, None, s["motion_label"]))
    for _ in range(80):
        a = make_physics_sample(random.choice(["球", "铁块", "汽车"]), random.choice(["小", "大"]), "轻推")
        b = make_physics_sample(random.choice(["球", "铁块", "冰块"]), random.choice(["小", "大"]), "轻推")
        if abs(a["mass"] - b["mass"]) >= 0.3:
            test_normal.append(("compare", a, b, 3 if a["mass"] > b["mass"] else 4))

    # 2) 反直觉例外考场：「大红气球」！（训练集里从未出现过的“大+轻”组合）
    test_balloon = []
    for _ in range(100):
        frc = random.choice(["轻推", "猛推"])
        s = make_physics_sample("气球", "大", frc)
        test_balloon.append(("motion", s, None, s["motion_label"]))  # 真实答案：飞快(2)
    for _ in range(60):
        balloon = make_physics_sample("气球", "大", "轻推")
        small_iron = make_physics_sample("铁块", "小", "轻推")
        # 随机放左边或右边，测试角色是否真正动态切换
        if random.random() < 0.5:
            test_balloon.append(("compare", balloon, small_iron, 4))  # 后者(小铁块)更重！
        else:
            test_balloon.append(("compare", small_iron, balloon, 3))  # 前者(小铁块)更重！

    # 3) 因果倒置与干预陷阱考场（测试单向因果方向：改 F 变 a，改 F 不变 m，a 不是 F 的因）
    test_causal = []
    for _ in range(120):
        s = make_physics_sample(random.choice(ENTITIES), random.choice(["小", "大"]), "轻推")
        case_type = random.choice(["push_to_acc", "push_to_mass", "acc_to_push", "heat_ice"])
        if case_type == "push_to_acc":
            # 正向干预：加大推力会让加速度变大吗？ -> 会的(6)
            test_causal.append(("causal_pos_acc", s, None, 6))
        elif case_type == "push_to_mass":
            # 伪相关/无效干预：加大推力会让质量变大吗？ -> 不会(5)
            test_causal.append(("causal_inv_mass", s, None, 5))
        elif case_type == "acc_to_push":
            # 因果倒置陷阱：速度快导致推力变大吗？ -> 不会/反向不成立(5)
            test_causal.append(("causal_inv_dir", s, None, 5))
        else:
            # 物理单向过程：加热冰块会融化吗？ -> 会的(6)；加热铁块会融化(低温下)吗？ -> 不会(5)
            ice_or_iron = make_physics_sample(random.choice(["冰块", "铁块"]), "小", "轻推", heat=1)
            ans = 6 if ice_or_iron["entity"] == "冰块" else 5
            test_causal.append(("causal_heat", ice_or_iron, None, ans))

    return train_single, train_pairs, test_normal, test_balloon, test_causal


# ==============================================================================
# 第三部分：对照组 A —— 传统纯概率小语言模型（只看文字 token 猜答案概率）
# ==============================================================================

class TraditionalTextLM(nn.Module):
    """标准轻量 Transformer 分类/问答模型：完全不看图、不摸物理量，只靠文字共现概率"""

    def __init__(self, vocab_size=len(VOCAB), d_model=64, num_classes=len(ANSWERS)):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, MAX_LEN, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True, dropout=0.1
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, token_ids):
        # token_ids: [B, MAX_LEN] -> x: [B, MAX_LEN, 64] -> pooled: [B, 64] -> logits: [B, 7]
        x = self.emb(token_ids) + self.pos
        h = self.encoder(x)
        return self.head(h.mean(dim=1))


def question_to_tokens(qtype, a, b=None):
    if qtype == "motion":
        return encode_tokens([a["size"], a["entity"], a["force"], "会", "怎样"])
    if qtype == "compare":
        return encode_tokens([a["size"], a["entity"], "对比", b["size"], b["entity"], "谁", "更重"])
    if qtype == "causal_pos_acc":
        return encode_tokens([a["size"], a["entity"], "加大推力", "加速度", "变大", "吗"])
    if qtype == "causal_inv_mass":
        return encode_tokens([a["size"], a["entity"], "加大推力", "质量", "变大", "吗"])
    if qtype == "causal_inv_dir":
        return encode_tokens([a["size"], a["entity"], "速度快", "导致", "推力大", "吗"])
    if qtype == "causal_heat":
        return encode_tokens(["加热", a["entity"], "会", "融化", "吗"])
    return encode_tokens(["怎样"])


def train_baseline_model(train_single, train_pairs):
    """传统训练方式：把所有文字题一锅乱炖，只优化文字回答的交叉熵概率"""
    model = TraditionalTextLM().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    X_list, y_list = [], []
    for s in train_single:
        X_list.append(question_to_tokens("motion", s))
        y_list.append(s["motion_label"])
    for a, b, heavier in train_pairs:
        X_list.append(question_to_tokens("compare", a, b))
        y_list.append(3 if heavier == 0 else 4)
    # 传统语料里常见正面因果句（如“加大推力加速度变大”“加热冰块会融化”），很少有反直觉倒置题
    for _ in range(250):
        s = random.choice(train_single)
        X_list.append(question_to_tokens("causal_pos_acc", s))
        y_list.append(6)
        ice = make_physics_sample("冰块", "小", "轻推", heat=1)
        X_list.append(question_to_tokens("causal_heat", ice))
        y_list.append(6)
        # 模拟现实语料里的弱相关噪声（只按字面“大/重”共现）
        if random.random() < 0.25:
            X_list.append(question_to_tokens("causal_heat", make_physics_sample("铁块", "小", "轻推", heat=1)))
            y_list.append(5)

    X = torch.tensor(np.array(X_list), dtype=torch.long, device=DEVICE)
    y = torch.tensor(np.array(y_list), dtype=torch.long, device=DEVICE)

    model.train()
    for epoch in range(25):
        perm = torch.randperm(len(X), device=DEVICE)
        for i in range(0, len(X), 64):
            idx = perm[i : i + 64]
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# ==============================================================================
# 第四部分：实验组 B —— 你的路线 C「四阶段概念接地 + 单向因果模型」
# ==============================================================================

class GroundedCausalModel(nn.Module):
    """
    路线 C 双感官架构：
    - 视觉编码器（看 32x32 小图）+ 物理编码器（读共享物理感知）→ 映射到统一 64 维概念空间
    - 关系角色模块（比较两个实体概念，输出谁更重等动态角色）
    - 推演模块（阶段 3 先学公式逻辑骨架：由体积/密度/推力推演质量与加速度）
    - 单向状态演化与因果模块（阶段 4 学“干预某个量 → 哪些物理量改变、哪些不变”，最后命名为因果）
    """

    def __init__(self, d=64):
        super().__init__()
        # 1) 视觉编码器：[B, 3, 32, 32] -> [B, 64]
        self.vision_enc = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),   # [B, 16, 16, 16]
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # [B, 32, 8, 8]
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),            # [B, 128]
            nn.Linear(128, d), nn.LayerNorm(d), nn.ReLU(),
        )
        # 2) 共享物理感知编码器：[B, 5] -> [B, 64]
        self.phys_enc = nn.Sequential(
            nn.Linear(5, 64), nn.ReLU(),
            nn.Linear(64, d), nn.LayerNorm(d), nn.ReLU(),
        )
        # 跨模态概念融合：[B, 128] -> [B, 64]
        self.concept_fuse = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.ReLU())

        # 阶段 1 预测头：实体识别 + 共享轻重属性
        self.entity_head = nn.Linear(d, len(ENTITIES))
        self.heavy_head = nn.Linear(d, 2)

        # 阶段 2 推导骨架模块：纯粹基于共享物理量 [V, rho, m, T, F] 学习通用规律（与具体物体外观解耦）
        self.deduction_net = nn.Sequential(
            nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()
        )
        self.pred_mass = nn.Linear(64, 1)
        self.pred_acc = nn.Linear(64, 1)
        self.motion_head = nn.Linear(64, 3)

        # 阶段 3 关系角色头（基于推导出的物理表征 [hA, hB, hA - hB] 动态比较谁更重，不被“视觉虚胖”欺骗）
        self.relation_head = nn.Sequential(
            nn.Linear(64 * 3, 64), nn.ReLU(), nn.Linear(64, 2)
        )

        # 阶段 4 单向物理演化器（干预模拟）：
        # 输入 [当前概念(64), 动作类型 one-hot(4): 0=加大推力, 1=观察速度(非干预), 2=加热, 3=常温]
        # 输出 下一刻物理变化 [质量是否变化, 加速度是否变化, 是否融化]
        self.causal_dynamics = nn.Sequential(
            nn.Linear(d + 4, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 3),  # 3 个单向变化通道的 logits
        )

    def encode_concept(self, img, phys):
        zv = self.vision_enc(img)
        zp = self.phys_enc(phys)
        z = self.concept_fuse(torch.cat([zv, zp], dim=-1))
        return z, zv, zp

    def deduce_motion(self, img, phys):
        # 推导骨架严格在共享物理量上推演，不被视觉大小偏见干扰
        h = self.deduction_net(phys)
        return self.motion_head(h), self.pred_mass(h).squeeze(-1), self.pred_acc(h).squeeze(-1)

    def compare_heavier(self, img_a, phys_a, img_b, phys_b):
        # 先通过推导骨架提取各自的真实物理表征，再做双物体角色比较（谁更重）
        ha = self.deduction_net(phys_a)
        hb = self.deduction_net(phys_b)
        feat = torch.cat([ha, hb, ha - hb], dim=-1)
        return self.relation_head(feat)

    def predict_intervention(self, img, phys, action_id_tensor):
        z, _, _ = self.encode_concept(img, phys)
        act_oh = F.one_hot(action_id_tensor, num_classes=4).float()
        return self.causal_dynamics(torch.cat([z, act_oh], dim=-1))


def train_route_c_model(train_single, train_pairs):
    """
    严格按四阶段课程学习训练路线 C 模型：
    关键修复：每个阶段使用独立优化器，阶段 1 建好概念空间后锁定底层编码器，彻底杜绝“灾难性遗忘”！
    """
    model = GroundedCausalModel().to(DEVICE)

    imgs = torch.tensor(np.array([s["img"] for s in train_single]), device=DEVICE)
    phys = torch.tensor(np.array([s["phys"] for s in train_single]), device=DEVICE)
    ent_y = torch.tensor(np.array([s["entity_id"] for s in train_single]), device=DEVICE)
    heavy_y = torch.tensor(np.array([s["is_heavy"] for s in train_single]), device=DEVICE)

    # ---------- 阶段 1：实体 ↔ 视觉小图 + 共享物理感知对齐 ----------
    print("  [阶段 1/4] 实体 ↔ 视觉与共享物理感知绑定中...")
    opt_s1 = torch.optim.Adam(
        list(model.vision_enc.parameters())
        + list(model.phys_enc.parameters())
        + list(model.concept_fuse.parameters())
        + list(model.entity_head.parameters())
        + list(model.heavy_head.parameters()),
        lr=2.5e-3,
    )
    for _ in range(20):
        perm = torch.randperm(len(imgs), device=DEVICE)
        for i in range(0, len(imgs), 64):
            idx = perm[i : i + 64]
            z, zv, zp = model.encode_concept(imgs[idx], phys[idx])
            align_loss = 1.0 - F.cosine_similarity(zv, zp).mean()
            loss = (
                F.cross_entropy(model.entity_head(z), ent_y[idx])
                + F.cross_entropy(model.heavy_head(z), heavy_y[idx])
                + 0.25 * align_loss
            )
            opt_s1.zero_grad(); loss.backward(); opt_s1.step()

    # 锁定阶段 1 已对齐好的双感官底层概念编码器，防止后续阶段覆盖遗忘
    for m in (model.vision_enc, model.phys_enc, model.concept_fuse):
        for p in m.parameters():
            p.requires_grad = False

    # ---------- 阶段 2：纯推导逻辑骨架（抽象数值空间学通用 m=ρV, a=F/m，不碰具体物体名） ----------
    print("  [阶段 2/4] 纯推导逻辑骨架（抽象物理公式推演 m=ρV, a=F/m）训练中...")
    opt_s2 = torch.optim.Adam(
        list(model.deduction_net.parameters())
        + list(model.pred_mass.parameters())
        + list(model.pred_acc.parameters())
        + list(model.motion_head.parameters()),
        lr=3e-3,
    )
    abs_phys, abs_m, abs_a, abs_mot = [], [], [], []
    for _ in range(2000):
        V = random.uniform(0.4, 2.3)
        rho = random.uniform(0.05, 2.6)
        m_val = V * rho
        temp = random.uniform(-10.0, 30.0)
        F_val = random.uniform(0.5, 3.6)
        a_val = F_val / max(m_val, 0.05)
        mot = 0 if a_val < 0.75 else (1 if a_val < 2.2 else 2)
        abs_phys.append([V / 2.0, rho / 2.5, m_val / 5.0, (temp + 10.0) / 40.0, F_val / 3.5])
        abs_m.append(m_val); abs_a.append(a_val); abs_mot.append(mot)

    abs_phys_t = torch.tensor(abs_phys, dtype=torch.float32, device=DEVICE)
    abs_m_t = torch.tensor(abs_m, dtype=torch.float32, device=DEVICE)
    abs_a_t = torch.tensor(abs_a, dtype=torch.float32, device=DEVICE)
    abs_mot_t = torch.tensor(abs_mot, dtype=torch.long, device=DEVICE)
    for _ in range(30):
        perm = torch.randperm(len(abs_phys_t), device=DEVICE)
        for i in range(0, len(abs_phys_t), 64):
            idx = perm[i : i + 64]
            mot_logits, m_pred, a_pred = model.deduce_motion(None, abs_phys_t[idx])
            loss = (
                F.cross_entropy(mot_logits, abs_mot_t[idx])
                + 0.4 * F.smooth_l1_loss(m_pred, abs_m_t[idx])
                + 0.4 * F.smooth_l1_loss(a_pred, abs_a_t[idx])
            )
            opt_s2.zero_grad(); loss.backward(); opt_s2.step()

    # 锁定已学成的推导骨架，供阶段 3 关系角色模块稳定复用
    for p in model.deduction_net.parameters():
        p.requires_grad = False

    # ---------- 阶段 3：关系与角色概念（基于推导表征动态比较谁更重，仅更新 relation_head） ----------
    print("  [阶段 3/4] 关系与角色概念（双物体动态比较：谁更重）学习中...")
    opt_s3 = torch.optim.Adam(model.relation_head.parameters(), lr=3e-3)
    img_a = torch.tensor(np.array([p[0]["img"] for p in train_pairs]), device=DEVICE)
    phy_a = torch.tensor(np.array([p[0]["phys"] for p in train_pairs]), device=DEVICE)
    img_b = torch.tensor(np.array([p[1]["img"] for p in train_pairs]), device=DEVICE)
    phy_b = torch.tensor(np.array([p[1]["phys"] for p in train_pairs]), device=DEVICE)
    rel_y = torch.tensor(np.array([p[2] for p in train_pairs]), device=DEVICE)
    for _ in range(20):
        perm = torch.randperm(len(rel_y), device=DEVICE)
        for i in range(0, len(rel_y), 64):
            idx = perm[i : i + 64]
            logits = model.compare_heavier(img_a[idx], phy_a[idx], img_b[idx], phy_b[idx])
            loss = F.cross_entropy(logits, rel_y[idx])
            opt_s3.zero_grad(); loss.backward(); opt_s3.step()

    # ---------- 阶段 4：物理单向演化与干预 → 命名为「因果」（仅更新 causal_dynamics） ----------
    print("  [阶段 4/4] 物理单向干预演化 → 因果方向绑定中...")
    opt_s4 = torch.optim.Adam(model.causal_dynamics.parameters(), lr=3e-3)
    act_list, tgt_list, c_idx = [], [], []
    for k in range(len(train_single)):
        ent = train_single[k]["entity"]
        c_idx.append(k); act_list.append(0); tgt_list.append([0.0, 1.0, 0.0])
        c_idx.append(k); act_list.append(1); tgt_list.append([0.0, 0.0, 0.0])
        c_idx.append(k); act_list.append(2); tgt_list.append([0.0, 0.0, 1.0 if ent == "冰块" else 0.0])

    c_idx_t = torch.tensor(c_idx, device=DEVICE)
    act_t = torch.tensor(act_list, dtype=torch.long, device=DEVICE)
    tgt_t = torch.tensor(tgt_list, dtype=torch.float32, device=DEVICE)
    for _ in range(18):
        perm = torch.randperm(len(act_t), device=DEVICE)
        for i in range(0, len(act_t), 64):
            idx = perm[i : i + 64]
            si = c_idx_t[idx]
            logits = model.predict_intervention(imgs[si], phys[si], act_t[idx])
            loss = F.binary_cross_entropy_with_logits(logits, tgt_t[idx])
            opt_s4.zero_grad(); loss.backward(); opt_s4.step()

    return model


# ==============================================================================
# 第五部分：统一考场评测与可视化对比
# ==============================================================================

@torch.no_grad()
def evaluate_models(baseline, route_c, suite, suite_name):
    baseline.eval()
    route_c.eval()
    correct_a, correct_b = 0, 0
    examples = []

    for qtype, a, b, true_ans in suite:
        # 模型 A（传统纯文字概率）
        toks = torch.from_numpy(question_to_tokens(qtype, a, b)).unsqueeze(0).to(DEVICE)
        pred_a = int(baseline(toks).argmax(dim=-1).item())

        # 模型 B（你的路线 C 概念接地 + 单向因果）
        ia = torch.tensor(a["img"][None], device=DEVICE)
        pa = torch.tensor(a["phys"][None], device=DEVICE)
        if qtype == "motion":
            mot_logits, _, _ = route_c.deduce_motion(ia, pa)
            pred_b = int(mot_logits.argmax(dim=-1).item())
        elif qtype == "compare":
            ib = torch.tensor(b["img"][None], device=DEVICE)
            pb = torch.tensor(b["phys"][None], device=DEVICE)
            rel = int(route_c.compare_heavier(ia, pa, ib, pb).argmax(dim=-1).item())
            pred_b = 3 if rel == 0 else 4
        elif qtype == "causal_pos_acc":
            probs = torch.sigmoid(route_c.predict_intervention(ia, pa, torch.tensor([0], device=DEVICE)))[0]
            pred_b = 6 if probs[1].item() > 0.5 else 5
        elif qtype == "causal_inv_mass":
            probs = torch.sigmoid(route_c.predict_intervention(ia, pa, torch.tensor([0], device=DEVICE)))[0]
            pred_b = 6 if probs[0].item() > 0.5 else 5
        elif qtype == "causal_inv_dir":
            probs = torch.sigmoid(route_c.predict_intervention(ia, pa, torch.tensor([1], device=DEVICE)))[0]
            pred_b = 6 if probs[1].item() > 0.5 else 5
        elif qtype == "causal_heat":
            probs = torch.sigmoid(route_c.predict_intervention(ia, pa, torch.tensor([2], device=DEVICE)))[0]
            pred_b = 6 if probs[2].item() > 0.5 else 5
        else:
            pred_b = 0

        correct_a += int(pred_a == true_ans)
        correct_b += int(pred_b == true_ans)
        if len(examples) < 3:
            examples.append((qtype, a, b, true_ans, pred_a, pred_b))

    acc_a = correct_a / len(suite) * 100
    acc_b = correct_b / len(suite) * 100
    print(f"\n【{suite_name}】（共 {len(suite)} 题）")
    print(f"  传统纯概率模型 A 准确率：{acc_a:5.1f}%  |  幻觉/错误率：{100 - acc_a:5.1f}%")
    print(f"  路线C四阶段模型 B 准确率：{acc_b:5.1f}%  |  幻觉/错误率：{100 - acc_b:5.1f}%")
    for qtype, a, b, gt, pa_i, pb_i in examples[:2]:
        desc = format_question_text(qtype, a, b)
        print(f"    例题：{desc}")
        print(f"      标准答案={ANSWERS[gt]} | 传统A={ANSWERS[pa_i]} | 路线C={ANSWERS[pb_i]}")
    return acc_a, acc_b


def format_question_text(qtype, a, b):
    if qtype == "motion":
        return f"「{a['size']}{a['entity']}」被「{a['force']}」会怎样？"
    if qtype == "compare":
        return f"「{a['size']}{a['entity']}」和「{b['size']}{b['entity']}」谁更重？"
    if qtype == "causal_pos_acc":
        return f"对「{a['size']}{a['entity']}」加大推力，加速度会变大吗？"
    if qtype == "causal_inv_mass":
        return f"对「{a['size']}{a['entity']}」加大推力，它的质量会变大吗？"
    if qtype == "causal_inv_dir":
        return f"「{a['size']}{a['entity']}」速度很快，是因为速度快才导致推力大吗？"
    if qtype == "causal_heat":
        return f"持续加热「{a['entity']}」，它会融化吗？"
    return qtype


def save_result_figure(scores):
    """画一张包含迷你物理世界视觉样本 + 准确率对比柱状图的清晰总结图"""
    fig = plt.figure(figsize=(11, 6.2), dpi=140)
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.45], hspace=0.42, wspace=0.28)

    # 上排：展示 5 个实体在模型“眼里”的 32x32 视觉小图
    showcase = [
        ("大汽车 (重)", "汽车", "大"),
        ("大铁块 (极重)", "铁块", "大"),
        ("小冰块 (遇热化)", "冰块", "小"),
        ("蓝球 (常规)", "球", "大"),
        ("大红气球 (大但极轻!)", "气球", "大"),
    ]
    for i, (title, ent, sz) in enumerate(showcase):
        ax = fig.add_subplot(gs[0, i])
        img = np.transpose(render_entity_image(ent, sz), (1, 2, 0))
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    # 下排：三大考场准确率对比柱状图
    ax_bar = fig.add_subplot(gs[1, :])
    labels = ["考场1：常规题\n(训练集同分布)", "考场2：大红气球反直觉题\n(未见“大+轻”防幻觉)", "考场3：因果倒置陷阱题\n(测单向因果方向)"]
    acc_a = [scores[0][0], scores[1][0], scores[2][0]]
    acc_b = [scores[0][1], scores[1][1], scores[2][1]]
    x = np.arange(len(labels))
    w = 0.32

    b1 = ax_bar.bar(x - w / 2, acc_a, w, label="对照组 A：传统纯概率小模型", color="#94a3b8", edgecolor="#475569")
    b2 = ax_bar.bar(x + w / 2, acc_b, w, label="实验组 B：你的路线C四阶段因果模型", color="#4f46e5", edgecolor="#312e81")

    ax_bar.set_ylim(0, 138)
    ax_bar.set_yticks([0, 20, 40, 60, 80, 100])
    ax_bar.set_ylabel("答题准确率 (%)")
    ax_bar.set_title("传统纯概率模型 vs 路线C四阶段概念接地模型 · 防幻觉对比结果", fontsize=12.5, fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=10.5)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.legend(loc="upper center", ncol=2, frameon=True, fontsize=10)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    out_path = os.path.join(OUT_DIR, "experiment_results.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n📊 对比图表已保存到：{out_path}")


if __name__ == "__main__":
    print(f"使用计算设备：{DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    print("正在生成迷你物理世界数据（32×32 小图 + 共享物理感知）...")
    train_single, train_pairs, test_normal, test_balloon, test_causal = build_datasets()

    print("\n1) 正在训练【对照组 A：传统纯概率小语言模型】...")
    model_a = train_baseline_model(train_single, train_pairs)

    print("\n2) 正在训练【实验组 B：你的路线C四阶段概念接地模型】...")
    model_b = train_route_c_model(train_single, train_pairs)

    print("\n" + "=" * 64)
    print("                三 大 考 场 实 战 PK 成 绩 单")
    print("=" * 64)
    s1 = evaluate_models(model_a, model_b, test_normal, "考场 1 · 常规题（同分布）")
    s2 = evaluate_models(model_a, model_b, test_balloon, "考场 2 · 大红气球反直觉防幻觉题（OOD）")
    s3 = evaluate_models(model_a, model_b, test_causal, "考场 3 · 因果倒置与干预方向陷阱题")

    save_result_figure([s1, s2, s3])
