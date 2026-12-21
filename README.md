# AxiomShift（磐律）

> **面向芯片制造少试错调试的低幻觉物理推演原型：探索「连续可滑动物理经验流 · 高惯性非只读物理主干 · 危险低估非对称后果 · 单传感原理不可辨识锁流拒答 · 计费安全探针」。**

主流黑盒模型在静态数据空间做概率拟合，面对芯片制造里的腔室老化、清洗突跳与光学传感器污染极易产生三类致命幻觉：**工况已变却报安全（误报安全废片）、归因错账、以及不知道自己不知道（原理不可分时强行瞎猜）**。

**AxiomShift** 并非追求图像级大模型，而是围绕**“动手前先用低幻觉物理模型模拟推演，从而大幅降低芯片制造试错成本”**构建的双台架认知与物理推演原型：

* **台架 2（主战场仿真机制验证）**：300mm 三区快速热退火（RTP）15 片批产仿真台架（真实 $T^4$ 辐射 + 5 项对学习模型严格保密的高阶结构失配 + 2.7μm 单波段维恩高温计乘积不可分对 + 计费低温探针）。**宣称边界：制造工艺仿真机制验证，绝非晶圆厂实际产线已验证。**
* **台架 1（真实硅片桥接验证）**：NVIDIA RTX 5070 Laptop GPU 100% 不可逆真实时间轴具身闭环（真实 0.01°C 传感器噪声与隐藏风扇滞后）。**宣称边界：真实噪声与不可逆时间轴下的底层机制验证，不等价于产线。**

---

## 架构演进主线

```text
v1–v3.4  认知底座启蒙        -> 多感官接地、后果权重分级遗忘、可否决导师、单步真融合（修复 11 项审计缺陷）
v4–v6    动力学与外部基准    -> CEM-MPC 脑内推演、真 Qwen2.5-3B 双向反教、官方 Gymnasium Pendulum-v1 5 种子公平对照
v8.1–v9  真硅片不可逆闭环    -> RTX 5070 4Hz 灰箱辨识 + 135s 零时光倒流三阶段控温闭环 + 导师信任 V 型恢复
v9.2–0c  修尺子与证伪反思    -> 弃用 pickle 转纯 JSON/CSV；诚实证伪“离散权重版双岸流”；发现并补齐单律池 OOD 惊奇盲区
v10–10.4 连续可滑动流封箱    -> 回归「规律与优先级本身连续可滑动」原意，基准差分灰箱 + 主干秒回 + 光学锁流拒答 + 坐标优化（5/5 全绿）
```

---

## 核心实证成果

### 1. AxiomShift v10.4：300mm 多区 RTP 连续可滑动经验流（最新封箱主线）

* 代码与封存数据目录：[`v10_rtp_continuous_stream/rtp_testbed/`](v10_rtp_continuous_stream/rtp_testbed/)
* 冻结预注册协议：[`rtp_v10_4_preregistration.json`](v10_rtp_continuous_stream/rtp_testbed/rtp_v10_4_preregistration.json)（真机仿真器 [`rtp_chamber_sim.py`](v10_rtp_continuous_stream/rtp_testbed/rtp_chamber_sim.py) SHA-256 哈希冻结：`082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41`）
* 4,800 片逐批原始审计数据：[`rtp_v10_4_sealed_test_raw.json`](v10_rtp_continuous_stream/results/rtp_v10_4_sealed_test_raw.json)

**任务设定与防开卷隔离**：
* 300mm 硅片 3 环（中心/中环/边缘）20s 快速热退火至 `1000±8°C` 平台，超温红线 `1020°C`，**径向滑移温差红线 `ΔT_radial > 15.0°C`**（依据 300mm 硅片 950–1050°C 临界分切应力 CRSS 文献典型无滑移窗口 10–15°C）；
* 真机内置 **5 项对全部学习模型严格保密的结构失配**（变比热 $c_p(T)$、变热导 $k_{\text{Si}}(T)$、0.65s 灯丝滞后、石英壁温爬升、边缘 1.10x 辐射与 1.25 次方非线性对流热损），所有智能体仅通过纯黑盒接口拿带噪高温计读数 `T_meas`；
* **原理不可辨识对**：在 2.7μm 单波段维恩测温方程 $\frac{1}{T_{\text{meas},K}} = \frac{1}{T_K} - \frac{\lambda}{c_2}\ln(\tau_{\text{win}}\epsilon_{\text{ratio}})$ 中，**腔壁/晶圆发射率漂移**与**高温计视窗污染**以乘积形式严格耦合——强行归因判错，老实锁流拒答并付费 `0.50` 呼叫离线热电偶复校才判对；
* **真实计费公式**：$\text{LotPenaltyCost} = 1.0\cdot N_{\text{OOS}} + 3.0\cdot N_{\text{scrap}} + 0.35\cdot N_{\text{probe}} + 0.50\cdot N_{\text{TC}}$（低温探针片绝非免费，全部计入总代价）。

**全新 40 批封存测试集（`seeds 900..907`，5 大真实产线场景 × 8 独立腔室 = 每法 600 片生产晶圆）8 组同台验收**：

| 方法（40 批 / 600 片封存测试） | 良品率 ↑ | 批均 / 中位 / **P90** 代价 ↓ | 良 / 偏 / 废 / 探 / TC / 警(片) | 废片率(误报安全) ↓ | 不可分拒答 ↑ | 无漂移假提交 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed_Nominal（固定标称） | `51.0%` | `19.35 / 14.00 / 39.00` | `306 / 54 / 240 / 0 / 0 / 0` | `40.0%` | `0.0%` | `0.0%` |
| Strong_BlackBox_MIMO_R2R（强黑盒） | `56.3%` | `14.00 / 10.00 / 39.00` | `338 / 113 / 149 / 0 / 0 / 0` | `24.8%` | `0.0%` | `0.0%` |
| Naive_Continuous_EKF（纯连续消融） | `56.0%` | `13.95 / 9.50 / 36.00` | `336 / 117 / 147 / 0 / 0 / 0` | `24.5%` | `0.0%` | `0.0%` |
| Heuristic_PID（经验微调） | `67.7%` | `10.10 / 6.00 / 25.20` | `406 / 89 / 105 / 0 / 0 / 0` | `17.5%` | `0.0%` | `0.0%` |
| AxiomShift_v10_NoAbstain（无拒答消融） | `79.3%` | `6.42 / 3.17 / 16.20` | `476 / 76 / 48 / 105 / 0 / 91` | `8.0%` | `0.0%` | `0.0%` |
| Discrete_Softmax_Codex（同门控离散） | `81.8%` | `6.56 / 3.35 / 22.09` | `491 / 46 / 63 / 67 / 8 / 0` | `10.5%` | `100.0%` | `0.0%` |
| AxiomShift_v10_2_HandTuned（手写常数） | `87.2%` | `5.03 / 2.95 / 14.70` | `523 / 27 / 50 / 58 / 8 / 78` | `8.3%` | `100.0%` | `0.0%` |
| **AxiomShift_v10_4_CoordOpt（封箱版）** | **`93.0%`** | **`2.11 / 2.35 / 4.00`** | **`558 / 26 / 16 / 18 / 8 / 91`** | **`2.7%`** | **`100.0%`** | **`0.0%`** |

* **五大产线场景拆解（批均代价 / 良品率）**：
  * **连续灯管缓漂**：`2.50 (93.3%)` vs 离散 Softmax `21.69 (52.5%)`、强黑盒 `36.88 (17.5%)`、经验 PID `1.38 (90.8%)`；
  * **氦冷缓漂 + PM 清洗秒回**：**`2.21 (85.8%)`** vs 离散 Softmax `5.08 (71.7%)`、纯 EKF `6.25 (58.3%)`、PID `10.25 (68.3%)`；
  * **突发阶跃故障**：`3.47 (92.5%)` vs 离散 Softmax `3.69 (91.7%)`、PID `10.25 (76.7%)`；
  * **光学不可分漂移***：**`2.35 (93.3%)`**（`4/4` 发射率 + `4/4` 高温计偏置全中拒答）vs 不作为 `Fixed_Nominal 9.00 (60.0%)` 与无拒答消融 `23.91 (25.0%)`（拒答 + TC 复校 + 校准后物理发射率恢复实现正净收益！）；
  * **无漂移纯噪对照**：**`0.00 (100.0%)`**（零假提交）。
* **逐批配对胜/平/负（40 批）**：vs 离散 Softmax **`18 胜 / 21 平 / 1 负`**；vs 强黑盒 MIMO R2R **`32 胜 / 8 平 / 0 负`**；vs 纯连续 EKF **`32 胜 / 8 平 / 0 负`**；vs 无拒答消融 **`8 胜 / 32 平 / 0 负`**；vs 经验 PID **`32 胜 / 4 平 / 4 负`**；vs 手写常数版 **`12 胜 / 24 平 / 4 负`**。
* **v10.4 预注册 5 条证伪判据**：`strong_blackbox_is_non_strawman`、`optical_net_value_positive`、`opt_beats_handtuned_overall_and_gradual`、`beat_softmax_strongbb_pid_ekf_noabstain`、`nonid_abstain_ge_85pct_and_fc_le_15pct` **全部 5/5 PASS ✓**。

![AxiomShift v10.4 300mm RTP 8 组封存总览与 5 场景拆解](v10_rtp_continuous_stream/results/v10_4_rtp_summary.png)

---

### 2. 阶段 0（0a / 0b / 0c）：评测尺子加固与单律池 OOD 惊奇盲区补洞

* 代码与数据目录：[`v10_rtp_continuous_stream/stage0/`](v10_rtp_continuous_stream/stage0/)
* **0a（修尺子、不动模型）**：将 `v9` 存盘彻底导出为纯 JSON/CSV（弃用不安全 `pickle`），引入持续性/线性外推平凡基线、4s/10s 纯开环与芯片制造主指标四件套。实测揭示：**持续性基线（猜温度不变）1 步 MAE 仅 `1.51°C` 胜过所有物理模型，但真实超红线误报安全高达 `5/6 (83%)`**——直接证明为何不能单看 MAE。
* **0b（代码卫生手术）**：退役僵尸 `Law#0` 并清理闲置 `routine_xs`，使所有集成方法 10s 开环 MAE 下降 `0.58~0.91°C`，但意外暴露了一个结构性漏洞：**在 Stage 2 新律建档前的 23 步单律盲区内，律间分歧 `epi_std ≡ 0.00°C`**。
* **0c（因果 OOD 惊奇度门控）**：将认知不确定度统一为 $u_{\text{cog}} = \max(\text{epi\_std}, \text{因果残差惊奇度})$，在 23 步盲区立刻实现 **`22/23` 步（`95.7%`）主动拒答**，去导师条件归因准确率由 `81%` 升至 `95%`（以覆盖率 `93%→77%` 换取安全，如实披露）。

---

### 3. 台架 1（RTX 5070 真硅片桥接）：v8.1 灰箱辨识 + v9 135s 不可逆闭环 + v9.2 证伪复盘

* 代码与数据目录：[`v9_real_rtx5070_stream/`](v9_real_rtx5070_stream/)（内含真实 4Hz 硅片日志，无 GPU 也可复现 `v8.1` / `v9.2` / `stage0`）
* **v8.1 真实硅片 40s 纯开环盲考**：纯黑盒 NN（Adam）`6.73°C` 发散震荡；1-RC 教科书 `3.65°C`；2-Node 物理灰箱 `1.88°C`；2-Node + 慢尺度 EKF 反演隐藏风扇 **`0.87°C`**（零峰值低估）。
* **v9 135s 真实不可逆三阶段闭环**：红线 `67°C`、硬件保险丝 `77°C`，真实执行 CEM-MPC 控温，经历正常建档 `Law#1` → 手动切静音拆穿老导师（信任 `0.76→0.16`）、建档 `Law#2`、反教导师信任 V 型反弹至 `0.65` → 切回正常模式关闭学习 4 秒零微调切回 `Law#1`。
* **v9.2 诚实证伪的价值**：离线同台对照发现“离散权重版双岸流”（去导师 `1.66°C`）纯 MAE 不敌简单 4 步 Softmax（`1.53°C`）——正是这次诚实证伪，直接催生了 v10 回归“规律本身连续可滑动”的彻底重构。

![AxiomShift v9 真实 RTX 5070 三阶段具身认知闭环](v9_real_rtx5070_stream/v9_rtx5070_embodied.png)

![AxiomShift v8.1 真实 RTX 5070 40 秒纯开环盲考与隐风扇反演](v9_real_rtx5070_stream/rtx5070_smooth_v8_1.png)

---

### 4. 早期关键里程碑（`v3.4` → `v4 × Qwen2.5-3B` → `v5.1` → `v6 Gymnasium`）

* **AxiomShift v6（[`v6_gymnasium_world_model/`](v6_gymnasium_world_model/)）**：官方 Farama `Pendulum-v1` 5 种子公平持续学习对照（地球 → 外星突变 → 零微调重返地球），重返地球误差 **`0.019 ± 0.003`**（`100%` 切回），全面领先裸 Adam（`0.797`）、Reservoir（`0.655`）、EWC（`0.626`）与双模型上限（`0.475`，`56%`）。
* **AxiomShift v5 / v5.1（[`v5_chiplet_world_model/`](v5_chiplet_world_model/)）**：3D 双芯粒热失控反教真实 `Qwen2.5-3B-Instruct` + 移除预埋项后的通用基盲考与 3 种子消融。
* **AxiomShift v4 & v3.4（[`v4_world_model/`](v4_world_model/) / [`v3_4_cognitive_core/`](v3_4_cognitive_core/)）**：CEM-MPC 连续规划、真实 Qwen 隐藏磁场拦截与单步端到端融合底座。

![AxiomShift v6 官方 Gymnasium Pendulum-v1 5 种子公平持续学习对照](v6_gymnasium_world_model/v6_gym_pendulum.png)

---

## 预注册证伪历史与当前真实边界（Falsification Ledger & Honest Limitations）

1. **真实触发过的证伪记录（全部原样保留不删改）**：
   * **`v9.2` 离线证伪**：去导师离散权重版双岸流（`1.66°C`）未打赢简单 Softmax（`1.53°C`）→ 收敛主张并重构为 v10 连续可滑动物理流形；
   * **RTP Round 1 证伪（5/6 FALSIFIED）**：裸简化灰箱直接预测 `1000°C` 绝对温度遭 5 项隐藏结构失配打歪 `15.27°C`（`100%` 假提交、`95.9%` 废片）→ 升级为出厂基准差分灰箱（Delta-Physics）；
   * **RTP v10 / v10.1 证伪（2/5 FALSIFIED）**：暴露 `1e-6` 维恩雅可比清零 Bug 与跨温标死区假提交 → 迭代至 `v10.4` 全部 5/5 PASS ✓。
2. **当前仍需坦诚交代的明确局限**：
   * **宣称边界**：台架 2（RTP）为**制造工艺仿真机制验证**，台架 1（RTX 5070）目前仅完成单轨迹闭环 + 尺子验证（多轨迹真机采集待下一阶段），两者均**不宣称晶圆厂产线已验证**；
   * **优化方法准确命名**：`v10.4` 的 4 项有效流常数是在独立 25 批开发集上通过**坐标网格优化**求得（删去闲置 `stiff_w`），并非端到端可微元学习；
   * **样本量与置信区间**：`v10.4` 封存集单场景样本量 `n = 8` 批，`8/8`（`100%`）不可分拒答对应 95% 置信下界约 `63%`，不宣称原理 100% 保证；
   * **废片预警对齐**：`v10.4` 全程仅剩 `16/600`（`2.7%`）废片，均发生在突变首片（严格因果不可预见的冲击帧），提前预警命中 `0/16`，而 `91` 片 `pred_unsafe` 预警主要落在偏离主干的高风险缓漂片上（偏保守）；
   * **`v9` 脚本化设定披露**：Stage 1 前 14 步探索序列、Stage 2 手动 `trust_logit=1.15` 与 `k>=55` 反教时刻均为真机可控性脚本设定。

---

## 仓库目录结构

```text
AxiomShift/
├── v10_rtp_continuous_stream/   # [最新主线] 阶段 0 统一尺子/OOD 补洞 + 300mm 多区 RTP 连续可滑动经验流 (v10–v10.4)
│   ├── stage0/                  # 纯 JSON/CSV 导出、评测尺子 (0a)、退役 Law#0 (0b)、因果惊奇 OOD 门控 (0c)
│   ├── rtp_testbed/             # 300mm RTP 真机仿真器（哈希冻结）、预注册协议与 Round 1 → v10.4 全系列对照脚本
│   └── results/                 # v10.4 汇总双联图与 4,800 片逐批原始封存 JSON
├── v9_real_rtx5070_stream/      # RTX 5070 真实 4Hz 灰箱辨识 (v8.1)、135s 不可逆闭环 (v9) 与双岸流离线对照 (v9.2)
├── v6_gymnasium_world_model/    # 官方 Gymnasium Pendulum-v1 外部基准 + 5 种子公平持续学习对照
├── v5_chiplet_world_model/      # 3D 芯粒多物理场 + 真实 Qwen2.5-3B 反教 + v5.1 纯通用基盲考与 3 种子消融
├── v4_world_model/              # 连续 2D 动力学原型（CEM-MPC + 无只读刚度 + 真 Qwen2.5-3B）
├── v3_4_cognitive_core/         # 端到端真融合单步认知闭环整机（零闲置、零上帝视角）
├── experiments/                 # v2 → v8 核心机理演进精选脚本与实测图
├── docs/                        # 《AxiomShift 全周期复盘与答辩交底手册（v1至v10.4）.docx》及早期 v1–v4 报告
├── requirements.txt
└── .gitignore
```

---

## 快速复现

```bash
pip install -r requirements.txt

# 1. 运行最新主线 AxiomShift v10.4（300mm RTP 8 组封存验收，无需 GPU）
python v10_rtp_continuous_stream/rtp_testbed/rtp_v10_4_final_benchmark.py

# 2. 运行阶段 0a / 0b / 0c 统一评测尺子与 OOD 惊奇补洞（纯 JSON/CSV，零 pickle，无需 GPU）
python v10_rtp_continuous_stream/stage0/eval_metrics.py
python v10_rtp_continuous_stream/stage0/stage0b_hygiene_audit.py
python v10_rtp_continuous_stream/stage0/stage0c_ood_surprise_gate.py

# 3. 复现 v8.1 真实 RTX 5070 4Hz 硅片 40s 纯开环盲考（无需 GPU）
python v9_real_rtx5070_stream/rtx5070_greybox_v2.py

# 4. 复现 v6 官方 Gymnasium Pendulum-v1 5 种子持续学习对照
python v6_gymnasium_world_model/axiomshift_gym_pendulum_v6.py
```

完整大白话全周期复盘、核心思想拆解与高频答辩 Q&A 见：[`docs/AxiomShift_全周期复盘与答辩交底手册（v1至v10.4）.docx`](docs/)。
