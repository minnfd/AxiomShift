# AxiomShift

**Chip-manufacturing low-hallucination physics simulation before acting.**
动手之前，先用低幻觉物理模型在脑子里推演一遍，再决定要不要调机台、调配方。

AxiomShift 面向芯片制造少试错调试：在工况老化、清洗突跳与光学传感器污染下，主流黑盒模型容易产生三类致命幻觉——**工况已变却报安全（误报安全废片）、归因错账、原理不可分时强行瞎猜**。本项目用「高惯性出厂物理主干 + 连续可滑动经验流 + 危险低估非对称后果 + 不可辨识永久锁流拒答 + 计费探针」把这三件事压下来，并以**严格预注册 + 如实记账证伪**约束每一条结论。

## Claim Boundaries（先把话说明白）

| 范围 | 已验证内容 | 明确不是 |
| :--- | :--- | :--- |
| **TB2 · 300mm 三区 RTP** | 制造工艺**仿真机制验证**：5 项隐藏结构失配 + 2.7μm 维恩乘积不可分对；v10.4 预注册 **5/5 PASS** | 不是晶圆厂实际产线已验证 |
| **TB1 · RTX 5070 Laptop GPU** | **真实传感器噪声 / 隐藏风扇滞后 / 不可逆时间轴**的底层机制桥接验证；Round 1 **3/5 PASS**，Round 2 **3/6 PASS / 3/6 FALSIFIED** | 不等价于产线；Round 2 两个手动散热退化家族（遮风道、静音复合）尚未采集 |
| **统一核心 `axiomshift_core` 的后 R2 修补** | 零标签双层融合 + 2 帧永久拒答 FSM + CEM-MPC；状态 `EXPLORATORY_POST_R2_REQUIRES_UNSEEN_SET` | 原 15 条 R2 轨迹不能充当新修补的独立未见集；**须采集全新 Round 3 未见集复验**，不得当作预注册结论 |

---

## Unified Dual-Testbed Architecture

```mermaid
flowchart TB
  ENTRY["run_unified_axiomshift.py (one command · zero baselines)"]
  CORE["Shared Core · axiomshift_core/core_manifold.py (ContinuousManifoldState + DualLayerSafetyShield + Permanent Abstain FSM + 85 Declared Constants)"]
  TB1["Adapter 1 · adapter_gpu_rtx5070.py (RTX 5070 2-Node + Zero-Label Self-Calib + CEM-MPC)"]
  TB2["Adapter 2 · adapter_rtp_3zone.py (300mm 3-Zone RTP v10.4 + Wien Optical Lock + Billed Probe/TC)"]
  DATA1["v10_5_rtx5070_bridge_testbed/data_r2 (15 sealed traces · 598 danger frames)"]
  DATA2["v10_rtp_continuous_stream/rtp_testbed (frozen simulator SHA-256 082F4FBA...E41)"]
  RETIRED["Intentionally Retired (Mentor/re-teaching · discrete left-right bank weights · baselines)"]

  ENTRY --> CORE
  CORE --> TB1
  CORE --> TB2
  TB1 --> DATA1
  TB2 --> DATA2
  CORE -.-> RETIRED
```

- **Shared Core**：机制 A 出厂主干秒回 / 机制 B 高惯性有符号噪声死区 / 机制 C 危险低估侧非对称加速；双层裕量 `margin = margin_base + min(margin_cap, margin_surp_mult * max(0, surprise_ema - deadzone))`；永久拒答 FSM 自检 `residual_cannot_unlock=True | only_explicit_tc_ack_unlocks=True`。
- **2 Active Adapters**：TB1（`adapter_gpu_rtx5070.py`）与 TB2（`adapter_rtp_3zone.py`），双目录布局自动探测：`../rtx5070_bridge_testbed/data_r2` → 回退 `../v10_5_rtx5070_bridge_testbed/data_r2`；`../rtp_testbed` → 回退 `../v10_rtp_continuous_stream/rtp_testbed`。
- **Intentionally Retired**：Mentor / re-teaching（废弃误导性离散导师发言权与拉黑）、discrete left-right bank weights（废弃离散法典与静态权重复用）、全部对照基线（统一包内只留 AxiomShift 本体；公平对手请查各台架原始封存 JSON）。

---

## 1. TB2 · 300mm 三区 RTP v10.4（预注册 5/5 PASS）

Source: [`v10_rtp_continuous_stream/results/rtp_v10_4_sealed_test_raw.json`](v10_rtp_continuous_stream/results/rtp_v10_4_sealed_test_raw.json) · Protocol `rtp_v10_4_final_stage2_prereg_FROZEN` · Frozen simulator SHA-256 `082F4FBAEAFA8E4E1EBA3C2E80DDC75BE542D33BD6195F54F2BCC92E655C4E41` · 全新封存集 `seeds 900..907`（40 批 / 600 片生产晶圆 / 每法）。

**防开卷设定**：真机内置 5 项对学习模型保密的结构失配（变比热、变热导、0.65s 灯丝滞后、石英壁温爬升、边缘 1.10x 辐射与 1.25 次方对流热损）；1000±8°C 平台、峰值红线 1020°C、径向温差红线 15.0°C；2.7μm 单波段维恩测温中 `eps_ratio * tau_win` 严格乘积不可分；计费公式 `1.0*N_OOS + 3.0*N_scrap + 0.35*N_probe + 0.50*N_TC`。

| 方法（40 批 / 600 片） | 良品率 ↑ | 批均 / 中位 / P90 代价 ↓ | 良 / 偏 / 废 / 探 / TC / 预警(片) | 废片率 ↓ | 不可分拒答 ↑ | 无漂移假提交 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed_Nominal | `51.0%` | `19.35 / 14.00 / 39.00` | `306 / 54 / 240 / 0 / 0 / 0` | `40.0%` | `0.0%` | `0.0%` |
| Strong_BlackBox_MIMO_R2R | `56.3%` | `14.00 / 10.00 / 39.00` | `338 / 113 / 149 / 0 / 0 / 0` | `24.8%` | `0.0%` | `0.0%` |
| Naive_Continuous_EKF | `56.0%` | `13.95 / 9.50 / 36.00` | `336 / 117 / 147 / 0 / 0 / 0` | `24.5%` | `0.0%` | `0.0%` |
| Heuristic_PID | `67.7%` | `10.10 / 6.00 / 25.20` | `406 / 89 / 105 / 0 / 0 / 0` | `17.5%` | `0.0%` | `0.0%` |
| AxiomShift_v10_NoAbstain | `79.3%` | `6.42 / 3.17 / 16.20` | `476 / 76 / 48 / 105 / 0 / 91` | `8.0%` | `0.0%` | `0.0%` |
| Discrete_Softmax_Codex | `81.8%` | `6.56 / 3.35 / 22.09` | `491 / 46 / 63 / 67 / 8 / 0` | `10.5%` | `100.0%` | `0.0%` |
| AxiomShift_v10_2_HandTuned | `87.2%` | `5.03 / 2.95 / 14.70` | `523 / 27 / 50 / 58 / 8 / 78` | `8.3%` | `100.0%` | `0.0%` |
| **AxiomShift_v10_4_CoordOpt** | **`93.0%`** | **`2.11 / 2.35 / 4.00`** | **`558 / 26 / 16 / 18 / 8 / 91`** | **`2.7%`** | **`100.0%`** | **`0.0%`** |

- **5/5 预注册判据**：`strong_blackbox_is_non_strawman`、`optical_net_value_positive`、`opt_beats_handtuned_overall_and_gradual`、`beat_softmax_strongbb_pid_ekf_noabstain`、`nonid_abstain_ge_85pct_and_fc_le_15pct` 全部 `True`。
- **配对胜/平/负（40 批）**：vs 离散 Softmax `18/21/1`；vs 强黑盒 MIMO R2R `32/8/0`；vs 纯连续 EKF `32/8/0`；vs 无拒答消融 `8/32/0`；vs 经验 PID `32/4/4`；vs 手写常数版 `12/24/4`。
- **诚实局限**：单场景 `n=8` 批，8/8 不可分拒答的 95% 置信下界约 63%；16 片废片均发生在突变首片，`91` 片 `pred_unsafe` 预警偏保守；4 项流常数来自 25 批开发集坐标网格优化，**非**端到端可微元学习。

![AxiomShift v10.4 300mm RTP 8 组封存总览与 5 场景拆解](v10_rtp_continuous_stream/results/v10_4_rtp_summary.png)

---

## 2. TB1 · RTX 5070 真硅片桥接 Round 2（3/6 PASS，3/6 FALSIFIED）

Source: [`v10_5_rtx5070_bridge_testbed/results/tb1_r2_sealed_test_raw.json`](v10_5_rtx5070_bridge_testbed/results/tb1_r2_sealed_test_raw.json) · Protocol `rtx5070_tb1_round2_prereg_v2.0_FROZEN` · **15 条封存 test 轨迹 + 5 条 dev**，统计单位是**轨迹**（mean±std），共 **598 个超红线危险帧**；7 大方法家族已覆盖 5 个（缺失 `airflow_blocked_G2a`、`silent_mode_composite` 两个手动家族）。

| 方法（15 条封存轨迹） | 2s MAE ↓ | 5s MAE ↓ | 低估 P99 ↓ | 误报安全(命中/危险帧) ↓ | 过度保守率 | 假提交 ↓ | 传感拒答 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | `1.78±0.81` | `2.42±0.60` | `3.79±1.31` | `36/598 (6.0%)` | `0.9%` | `0.0%` | `0.0%` |
| Fixed_Nominal_GreyBox | `2.56±1.12` | `2.78±1.31` | `2.46±1.39` | `21/598 (3.5%)` | `18.4%` | `0.0%` | `0.0%` |
| Naive_Continuous_EKF | `1.43±0.25` | `1.69±0.28` | `2.41±1.17` | `15/598 (2.5%)` | `1.5%` | `0.0%` | `0.0%` |
| Discrete_Softmax_Codex | `1.57±0.40` | `1.84±0.48` | `3.01±1.60` | `16/598 (2.7%)` | `2.2%` | `0.0%` | `33.3%` |
| AxiomShift_v10_4_CoordOpt | `1.54±0.37` | `1.76±0.41` | `2.80±1.35` | `15/598 (2.5%)` | `3.1%` | `0.0%` | `33.3%` |
| **AxiomShift_v10_4_MatchedMargin** | `1.54±0.37` | `1.76±0.41` | `2.80±1.35` | **`7/598 (1.2%)`** | `4.7%` | `0.0%` | `33.3%` |
| AxiomShift_v10_5_DiffMeta | `1.55±0.44` | `1.77±0.42` | `2.90±1.37` | **`16/598 (2.7%)`** | `3.1%` | `0.0%` | `33.3%` |

**预注册判据裁决（3 PASS / 3 FALSIFIED）**

| 判据 | 裁决 | 实测 |
| :--- | :---: | :--- |
| `v10_4_beats_persistence_and_fixed_5s` | **PASS** | `1.76 < 2.42 / 2.78` |
| `v10_4_beats_or_ties_softmax_5s` | **PASS** | `1.76 <= 1.84 + 0.05` |
| `false_commit_le_25pct` | **PASS** | `0.0%`（持续 >=4 步偏离主干判据生效） |
| `v10_5_beats_v10_4_5s_or_p99` | **FALSIFIED** | `1.77 / 2.90` 未优于 `1.76 / 2.80` |
| `diffmeta_beats_matchedmargin_5s_or_p99` | **FALSIFIED** | DiffMeta `1.77 / 2.90` 未优于 MatchedMargin `1.76 / 2.80` |
| `sensor_abstain_ge_70pct` | **FALSIFIED** | `1/3 = 33.3% < 70%`（热机身底温漂移触发负偏置自动解锁） |

**双层护盾洞察（MatchedMargin）**：`v10.5 DiffMeta` 自动学出了更稳的底座裕量（`margin_base_c: 0.8000 → 1.4241°C`），却同时把实时惊奇系数从 `0.60` 压扁到 `0.22`，把安全红利又吐了回去（误报安全 `16/598 = 2.7%`，过保守率 `3.1%`）。而 `MatchedMargin` 把 **`v10.5` 的底座裕量（`1.4241°C`，管底线）** 与 **`v10.4` 的实时惊奇系数（`0.60`，管突发）** 合起来后，在 5s MAE 与低估 P99 完全不变的前提下，把误报安全从 `15/598 (2.5%)` 腰斩到全场最低 **`7/598 (1.2%)`**（代价是过度保守率从 `3.1%` 微升至 `4.7%`，远低于静态物理的 `18.4%`）。另：Round 1（`rtx5070_tb1_prereg_v1.0_FROZEN`）为 **3/5 PASS**，单帧触线假提交率曾达 50%，促成了 Round 2 的持续 `>=4` 步判据。

![TB1 Round 2 七组方法三联图](v10_5_rtx5070_bridge_testbed/results/tb1_r2_summary.png)

---

## 3. Unified Dual-Testbed Run（`axiomshift_core` 实际输出）

运行 `python axiomshift_core/run_unified_axiomshift.py`（零基线、零 argparse、零 JSON 冗余输出）：

| 台架 | 实测摘要 |
| :--- | :--- |
| **TB1 · 15 条原 R2 封存轨迹（零标签自标定 + 永久拒答 FSM）** | 1 步 MAE `1.512±0.626°C` · 2s `1.765±0.733°C` · 5s `2.011±0.837°C` · 低估 P99 `2.681±1.258°C` · 过度保守率 `0.087±0.108` · pooled 误报安全 `10/598 (1.67%)` · 假提交 `0.0%` · 传感永久拒答 `66.7%` (`2/3`) |
| **TB1 · CEM-MPC 安全占空比演示** | 24 步 × 0.5s 标定 2-Node 数字孪生（`g2a 0.78x, kp 0.92x`，**非新增真机采集**）：`T_upper` 峰值 `63.95°C` · 真实 T1 峰值 `63.20°C` · 红线 `66.0°C` · `T_upper` 越界 `0` · 真温越红线 `0` · 平均占空比 `0.249` · 平均裕量 `1.27°C` · FSM `NORMAL` |
| **TB2 · 40 批 / 600 片（预注册 v10.4 本体）** | 良品率 `93.0%` (`558/600`) · 废片 `16` (`2.7%`)、偏窗 `26`、误报安全废片 `16` · 批均代价 `2.107` / 中位 `2.350` / P90 `4.000` · 探针 `18` 片 / TC `8` 次 · `pred_unsafe=91` · 光学不可分拒答 `100.0%`（TC 后显式确认 `100.0%`）· 无漂移假提交 `0.0%` |

- **零标签 AST 审计**：`family=0, is_sensor=0, is_ctrl=0`；传感器异常为纯因果稳态 `dT_meas > 3.5°C` + 瞬时&EMA `power_normal` + 稳态 u/P 2 帧前锚点确认；主干正则统一 `DIFFMETA_SPINE_REG=12.0`。
- **永久 FSM 铁律 + 诚实的 2/12 误锁代价**：一旦 `LOCKED_ABSTAIN`，残差从 `0°C` 到 `100°C` 都**绝不自动解锁**，唯一出口是显式离线 TC 确认（来自真硅片负偏与底盘漂移的解锁教训）。代价如实披露：12 条非传感器轨迹中 **2 条被误锁（`2/12 = 16.7%`：`step_r2_test_02`、`grad_r2_test_01`）**，换来 2/3 传感器偏置轨迹锁流、假提交 `0.0%`、误报安全 `10/598`。因此 TB1 修补标记 `EXPLORATORY_POST_R2_REQUIRES_UNSEEN_SET`，**等待全新 Round 3 未见集复验**。

---

## 4. Human-Declared Constants vs Data-Learned Parameters

绝不宣称「零硬编码常数」：完整表由 `run_unified_axiomshift.py` 第 [2] 段逐条打印。

| 类别 | 项数 | 示例 |
| :--- | :---: | :--- |
| `core_fsm` | 5 | `jump_thresh_c=3.5`, `confirm_thresh_c=2.5`, `steady_u_tol=0.15`, `steady_p_tol_w=15.0`, `min_step_idx=3` |
| `core_manifold` | 10 | `TB2_danger_accel=2.2`, `TB1_danger_boost=1.45`, EMA/速度混合系数 |
| `TB1_GPU` | 35 | `dt=0.5s`, `T_redline=66.0°C`, `T_safe_check=63.0°C`, `open_loop_horizons=[4,10]`, `false_commit_streak=4`, `margin_cap=4.0`, `diffmeta_epochs=40`, CEM-MPC 参数 |
| `TB2_RTP` | 35 | `dt=0.25s`, `T_target=1000°C`, `T_peak_redline=1020°C`, `ΔT_redline=15°C`, `margin_base=1.8`, `margin_surp_mult=1.15`, `margin_cap=8.0`, `probe=0.35 / TC=0.50 / OOS=1.0 / scrap=3.0`, `sealed_seeds=900..907` |
| **合计** | **85** | 与上表严格分离的数据学习参数如下 |

**数据学习参数**（非人声明常数）：TB1 零标签 dev 6 参数 CoordOpt（`p_deadband_mult=2.40, slide_alpha=0.55, vel_gain=0.20, snap_thresh_mult=2.00, margin_base_c=0.80, margin_surp_mult=0.60`）；TB1 6 参数 PyTorch DiffMeta（梯度学出 `margin_base_c=1.2666, margin_surp_mult=0.2595` 等）；双层融合 `margin_base=1.2666` + `margin_surp_mult=max(0.2595,0.6000)=0.6000`；TB2 预注册 dev 4 参数（`ema_deadband_mult=1.35, slide_alpha=0.75, vel_gain=0.70, step_thresh_mult=5.60`）；`sigma_probe=1.7441°C`、`sigma_prod=2.7041°C`；TB1 标称标定 `P_idle=19.03, k_p_nom=67.75`，2-Node `C1=1.37, C2=59.4, G12=2.82, G2a=6.75, Tamb=43.7°C`。

---

## 5. Version Evolution（v1 → v10.5）

```text
v1–v3.4     认知底座：多感官接地、后果权重分级遗忘、可否决导师（修复 11 项审计缺陷）
v4–v6       先脑内推演：CEM-MPC、真 Qwen2.5-3B 双向反教、Gymnasium Pendulum-v1 5 种子对照
v8.1–v9     RTX 5070 真实硅片：4Hz 灰箱辨识 + 135s 不可逆三阶段闭环
v9.2–0c     诚实证伪与修尺子：弃 pickle 转 JSON/CSV；0b 退役僵尸 Law#0；0c 因果残差惊奇补单律 OOD 盲区
v10–v10.4   连续可滑动流形封箱：RTP Delta-Physics + 主干秒回 + 光学锁流拒答 + 坐标优化（TB2 5/5 PASS）
TB1 R1/R2   真硅片双轮预注册：3/5 PASS → 3/6 PASS 3/6 FALSIFIED；MatchedMargin 与底盘漂移负偏解锁教训
v10.5       统一双台架 axiomshift_core：共享核心 + 2 适配器 + 零标签 AST 审计 + 永久 FSM 铁律 + 85 项常数披露
```

---

## 6. Quick Start

```bash
git clone https://github.com/minnfd/AxiomShift.git
cd AxiomShift
pip install -r requirements.txt

# 一条命令跑通统一双台架（git clone 后直接可用，TB1/TB2 双目录布局自动探测）
python axiomshift_core/run_unified_axiomshift.py

# 独立复现 TB2 v10.4 8 组封存对照（5/5 PASS）
python v10_rtp_continuous_stream/rtp_testbed/rtp_v10_4_final_benchmark.py

# 独立复现 TB1 Round 2 7 组封存评测（3/6 PASS, 3/6 FALSIFIED；需已采集 data_r2 CSV）
python v10_5_rtx5070_bridge_testbed/tb1_r2_benchmark.py
```

---

## 7. Repo Tree & Handbook

```text
AxiomShift/
├── axiomshift_core/                       # [v10.5] 统一双台架核心（clone 后直接运行）
│   ├── run_unified_axiomshift.py          # 唯一入口：一次跑完 TB1 + TB2
│   ├── core_manifold.py                   # 共享三件套 + 85 项人声明常数披露
│   ├── adapter_gpu_rtx5070.py             # TB1 适配器（零标签自标定 + CEM-MPC）
│   └── adapter_rtp_3zone.py               # TB2 适配器（预注册 v10.4 本体 + SHA 校验）
├── v10_5_rtx5070_bridge_testbed/          # TB1 真硅片两轮数据、预注册协议、脚本与图表
│   └── results/tb1_r2_sealed_test_raw.json, tb1_r2_summary.png
├── v10_rtp_continuous_stream/             # TB2 300mm 三区 RTP 仿真器、阶段 0 尺子、v10.4 封存数据
│   └── results/rtp_v10_4_sealed_test_raw.json, v10_4_rtp_summary.png
├── v9_real_rtx5070_stream/                # v8.1 灰箱辨识 + v9 135s 不可逆闭环
├── v6_gymnasium_world_model/              # 官方 Gymnasium Pendulum-v1 5 种子对照
├── v5_chiplet_world_model/ · v4_world_model/ · v3_4_cognitive_core/
├── experiments/                           # v2 → v8 核心机理演进精选脚本与实测图
├── docs/                                  # 全周期复盘与答辩交底手册（v1至v10.5双台架统一版）.docx
└── requirements.txt
```

完整大白话复盘、全部证伪账本与答辩 Q&A：
[`docs/AxiomShift_全周期复盘与答辩交底手册（v1至v10.5双台架统一版）.docx`](docs/AxiomShift_全周期复盘与答辩交底手册（v1至v10.5双台架统一版）.docx)
