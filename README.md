# AxiomShift（磐律 / 原识）

> **从「抗幻觉多感官接地」出发，一路演化至「全软弹性刚度 · SINDy 符号科学革命 · 双向物理接地反教真实大模型」的世界模型原型系列。**

主流大语言模型（LLM）本质上在文本符号空间做概率拟合，缺乏真实物理交互后果的约束，因此在反直觉或未知物理场下极易产生幻觉。**AxiomShift** 探索一条自下而上的认知与世界模型路线：让轻量级世界模型在物理交互中自主发现隐变量与符号规律、在脑内滚动推演规划（CEM-MPC），并将外部 LLM 定位为**可被物理现实打脸、也可被新发现的符号公式反教的「苏格拉底式导师」**。

---

## 核心亮点与实测成果

### 1. AxiomShift v5：3D 芯片热-力-电多物理场世界模型 + SINDy 符号革命反教真实 Qwen2.5-3B

* 代码：[`v5_chiplet_world_model/axiomshift_chip_v5.py`](v5_chiplet_world_model/axiomshift_chip_v5.py)
* 场景：双芯粒 3D 堆叠热串扰、亚阈值高温指数漏电热失控与热机械翘曲应力（105°C 烧芯红线）。
* 关键闭环：
  1. **抗热失控脑内规划**：从平面封装切换至 3D 堆叠首局因漏电冲破 105°C 烧芯红线（118°C），经 SINDy 推导新漏电公式并升级世界模型后，脑内调功规划将峰值结温稳稳压回 **102°C**；
  2. **双向物理接地（打脸 → 反教真 LLM）**：Ep 20 开启未知漏电后，真实 `Qwen2.5-3B-Instruct` 因物理盲区被实证打脸并降权拉黑（`0.18`）；**Ep 45 将小模型用 SINDy 发现的新公式反馈给真实 Qwen 后，Qwen 吸收新规律重新答准，信任度回升至 `0.70+`，零烧芯安全率稳居 `100%`**！

![AxiomShift v5 芯片多物理场世界模型与 SINDy 反教真实 Qwen2.5-3B](v5_chiplet_world_model/v5_chiplet_multiphysics.png)

---

### 2. AxiomShift v4：连续 2D 世界模型雏形 + 全软无只读刚度 + 真实 Qwen2.5-3B 盲区实测

* 代码：[`v4_world_model/axiomshift_world_v4.py`](v4_world_model/axiomshift_world_v4.py) / [`v4_world_model/run_v4_qwen_mentor.py`](v4_world_model/run_v4_qwen_mentor.py)
* 关键机制：
  * **脑内放电影规划（CEM-MPC）**：动手前并行推演 96 条 14 步未来轨迹，主动绕开高危陷阱并抵抗突发横向磁场；
  * **彻底无只读锁的连续弹性刚度 $\Omega$**：不写死 `requires_grad=False`，基础力学与外场通路实现严格自动分工（纪元 1 末外场刚度仅 `0.11`，纪元 2 开启磁场后迅速建起 `9.37`），重返无磁场零微调防遗忘回测通过；
  * **真实 `Qwen2.5-3B-Instruct` 盲区拦截**：经典力学下信任升至 `0.77`；突发隐藏磁场后自动识别大模型盲区并将其降权至 `0.15` 拉黑拒陪。

![AxiomShift v4 连续 2D 世界模型三联图](v4_world_model/v4_world_model.png)

![AxiomShift v4 接入真实 Qwen2.5-3B 导师实测](v4_world_model/v4_real_qwen_mentor.png)

---

### 3. AxiomShift v3.4：端到端真融合单步认知闭环整机

* 代码：[`v3_4_cognitive_core/axiomshift_v3_4.py`](v3_4_cognitive_core/axiomshift_v3_4.py)
* 在单步 `interact_step()` 闭环内完整融合：ResNet-18 视觉物理估计、4 级显式优先级法典（L1–L4）、GRU 社会识人防“潜伏老狐狸”、A-最优可微主动试探、动态概念槽信息瓶颈扩容（`3/6 → 1/6 → 2/6`）、单边可微元遗忘、在线磁场科学革命与 Gen2 代际传承。

---

## 仓库目录结构

```text
AxiomShift/
├── v5_chiplet_world_model/   # C位主打：芯片多物理场 + SINDy 符号回归 + 反教真实 Qwen2.5-3B
├── v4_world_model/           # 连续 2D 世界模型雏形（CEM-MPC + 全软刚度 + 真 Qwen2.5-3B）
├── v3_4_cognitive_core/      # 端到端真融合单步认知闭环整机（零闲置、零上帝视角）
├── experiments/              # v2 → v8 核心机理演进精选脚本与实测图
├── docs/                     # 完整实验报告（.docx）
├── requirements.txt
└── .gitignore
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 运行 v5 芯片多物理场世界模型（快速模式 ~10 秒）
python v5_chiplet_world_model/axiomshift_chip_v5.py

# 2. 接入真实 Qwen2.5-3B-Instruct 导师运行 v5（推荐 GPU >= 8GB / Colab T4）
python v5_chiplet_world_model/axiomshift_chip_v5.py --real-qwen

# 3. 运行 v4 连续 2D 世界模型雏形
python v4_world_model/axiomshift_world_v4.py

# 4. 运行 v3.4 端到端认知闭环整机（无本地照片时自动进入纯认知模式，Colab 零报错直跑）
python v3_4_cognitive_core/axiomshift_v3_4.py
```

详细演进思考与完整实验数据见 [`docs/AxiomShift_完整实验报告（v1至v4世界模型全记录）.docx`](docs/)。
