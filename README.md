# AxiomShift

> **从「抗幻觉多感官接地」出发，一路演化至「全软弹性刚度 · SINDy 符号科学革命 · 双向物理接地反教真实大模型」的世界模型原型系列。**

主流大语言模型（LLM）本质上在文本符号空间做概率拟合，缺乏真实物理交互后果的约束，因此在反直觉或未知物理场下极易产生幻觉。**AxiomShift** 探索一条自下而上的认知与世界模型路线：让轻量级世界模型在物理交互中自主发现隐变量与符号规律、在脑内滚动推演规划（CEM-MPC），并将外部 LLM 定位为**可被物理现实打脸、也可被新发现的符号公式反教的「苏格拉底式导师」**。

---

## 核心亮点与实测成果

### 1. AxiomShift v6：彻底走出自写仿真，实战官方 Gymnasium `Pendulum-v1`

* 代码：[`v6_gymnasium_world_model/axiomshift_gym_pendulum_v6.py`](v6_gymnasium_world_model/axiomshift_gym_pendulum_v6.py)
* 场景：直接调用第三方标准物理环境 Farama `gym.make("Pendulum-v1")`（100% 纯黑盒 `probe_once` 交互，无任何上帝视角参数读取；地球标准重力 `g=10` → 突变外星重力 `g=11.5` + 未知阻尼 `-0.30·ω` + 未知侧向恒定风力矩 `+1.20` → 零微调重返地球）。
* 实测结论（纯 8 项通用三角+多项式基函数，零专用提示）：
  * **双方程精准自发现**：第 1 局推导出地球官方方程 `dω/dt = 14.98·sin(θ) + 3.00·u`（真值 `15·sin + 3·u`）；第 9 局推导出外星方程 `dω/dt = 1.20·1 + 17.23·sin(θ) - 0.30·ω + 2.99·u`（真值 `1.20 + 17.25·sin - 0.30·ω + 3·u`）；
  * **3 随机种子公平强基线消融**：对比使用标准 `Adam(lr=3e-3)` 的纯神经网络世界模型，完整版外星 15 步开环误差更低（**`0.030` vs `0.080`，准 2.7 倍**），重返地球零微调防遗忘误差从 `0.730` 骤降至 **`0.015`（准 48.7 倍，100% 自动切回 Law#1）**；
  * **黑盒探针导师 OOD 泛化双考**：极端倾角高速外推误差 `0.0847 → 0.0021`（降 97.5%），反推顶风平衡力矩残余角加速度 `1.69 → 0.02 rad/s²`（降 98.8%），导师信任走出完整 V 型反转（`0.762 → 0.289 → 0.574`）。

![AxiomShift v6 官方 Gymnasium Pendulum-v1 实测与 3 种子消融](v6_gymnasium_world_model/v6_gym_pendulum.png)

---

### 2. AxiomShift v5 / v5.1：3D 芯片热-力-电多物理场世界模型 + 纯通用基盲考与反教真实 Qwen2.5-3B

* 代码：[`v5_chiplet_world_model/axiomshift_chip_v5.py`](v5_chiplet_world_model/axiomshift_chip_v5.py)（真 Qwen2.5-3B 双向接地版） / [`v5_chiplet_world_model/axiomshift_chip_v5_1_blind.py`](v5_chiplet_world_model/axiomshift_chip_v5_1_blind.py)（彻底移除专用漏电函数盲考 + 3 种子消融版）
* 场景：双芯粒 3D 堆叠热串扰、亚阈值高温指数漏电热失控与热机械翘曲应力（105°C 烧芯红线）。
* 关键闭环：
  1. **双向物理接地反教真实 Qwen2.5-3B（v5）**：Ep 20 开启未知漏电后，真实 `Qwen2.5-3B-Instruct` 因物理盲区被实证打脸并降权拉黑（`0.18`）；**Ep 45 将小模型用 SINDy 发现的新公式反馈给真实 Qwen 后，Qwen 吸收新规律重新答准，信任度回升至 `0.70+`，零烧芯安全率稳居 `100%`**；
  2. **撕掉专用漏电函数后的严格盲考（v5.1）**：删除候选库内专用 `leakage_fn`，仅靠通用多项式+指数基自动发现三次热失控主干项（`+0.566·θ1³`），首撞烧芯 `119.2°C` 革命后压回 **`102.5°C`**；导师 OOD 泛化三连考（92–102°C 外推误差降 77%、88°C 反推安全功率由烧芯 `110.4°C` 稳至 **`103.8°C`**、工艺漂移 +15% 误差降 83%）；3 种子消融实证通用 SINDy（去 SINDy 安全率 `91.1% → 60.0%`）与弹性刚度 $\Omega$ 的「稳定性–可塑性」权衡（重返 Era1 误差 `0.0253` vs 无刚度 `0.0394`）。

![AxiomShift v5 芯片多物理场世界模型与 SINDy 反教真实 Qwen2.5-3B](v5_chiplet_world_model/v5_chiplet_multiphysics.png)

![AxiomShift v5.1 纯通用基严格盲考、OOD 泛化三连考与 3 种子消融](v5_chiplet_world_model/v5_1_blind_exam.png)

---

### 3. AxiomShift v4：连续 2D 世界模型雏形 + 全软无只读刚度 + 真实 Qwen2.5-3B 盲区实测

* 代码：[`v4_world_model/axiomshift_world_v4.py`](v4_world_model/axiomshift_world_v4.py) / [`v4_world_model/run_v4_qwen_mentor.py`](v4_world_model/run_v4_qwen_mentor.py)
* 关键机制：
  * **脑内放电影规划（CEM-MPC）**：动手前并行推演 96 条 14 步未来轨迹，主动绕开高危陷阱并抵抗突发横向磁场；
  * **彻底无只读锁的连续弹性刚度 $\Omega$**：不写死 `requires_grad=False`，基础力学与外场通路实现严格自动分工（纪元 1 末外场刚度仅 `0.11`，纪元 2 开启磁场后迅速建起 `9.37`），重返无磁场零微调防遗忘回测通过；
  * **真实 `Qwen2.5-3B-Instruct` 盲区拦截**：经典力学下信任升至 `0.77`；突发隐藏磁场后自动识别大模型盲区并将其降权至 `0.15` 拉黑拒陪。

![AxiomShift v4 连续 2D 世界模型三联图](v4_world_model/v4_world_model.png)

![AxiomShift v4 接入真实 Qwen2.5-3B 导师实测](v4_world_model/v4_real_qwen_mentor.png)

---

### 4. AxiomShift v3.4：端到端真融合单步认知闭环整机

* 代码：[`v3_4_cognitive_core/axiomshift_v3_4.py`](v3_4_cognitive_core/axiomshift_v3_4.py)
* 在单步 `interact_step()` 闭环内完整融合：ResNet-18 视觉物理估计、4 级显式优先级法典（L1–L4）、GRU 社会识人防“潜伏老狐狸”、A-最优可微主动试探、动态概念槽信息瓶颈扩容（`3/6 → 1/6 → 2/6`）、单边可微元遗忘、在线磁场科学革命与 Gen2 代际传承。

---

## 仓库目录结构

```text
AxiomShift/
├── v6_gymnasium_world_model/ # 官方 Gymnasium Pendulum-v1 外部环境通用 SINDy + 3 种子消融
├── v5_chiplet_world_model/   # 芯片多物理场 + 真实 Qwen2.5-3B 反教 + v5.1 纯通用基盲考与消融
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

# 1. 运行 v6 官方 Gymnasium Pendulum-v1 外部标准环境实验 + 3 种子消融
python v6_gymnasium_world_model/axiomshift_gym_pendulum_v6.py

# 2. 运行 v5.1 芯片多物理场纯通用基盲考 + 泛化三连考 + 3 种子消融
python v5_chiplet_world_model/axiomshift_chip_v5_1_blind.py

# 3. 接入真实 Qwen2.5-3B-Instruct 导师运行 v5（推荐 GPU >= 8GB / Colab T4）
python v5_chiplet_world_model/axiomshift_chip_v5.py --real-qwen

# 4. 运行 v4 连续 2D 世界模型雏形
python v4_world_model/axiomshift_world_v4.py

# 5. 运行 v3.4 端到端认知闭环整机（无本地照片时自动进入纯认知模式，Colab 零报错直跑）
python v3_4_cognitive_core/axiomshift_v3_4.py
```

详细演进思考与完整实验数据见 [`docs/AxiomShift_完整实验报告（v1至v4世界模型全记录）.docx`](docs/)。
