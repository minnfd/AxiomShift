# AxiomShift

**Chip-manufacturing low-hallucination physics simulation before acting.**
动手之前，先用低幻觉物理模型在脑子里推演一遍，再决定要不要调机台、调配方。

AxiomShift 面向芯片制造少试错调试：在工况老化、清洗突跳与光学传感器污染下，主流黑盒模型容易产生三类致命幻觉——**工况已变却报安全（误报安全废片）、归因错账、原理不可分时强行瞎猜**。本项目用「高惯性出厂物理主干 + 连续可滑动经验流 + 危险低估非对称后果 + 不可辨识永久锁流拒答 + 计费探针」把这三件事压下来，并以**严格预注册 + 如实记账证伪**约束每一条结论。

## Claim Boundaries（先把话说明白）

| 范围 | 已验证内容 | 明确不是 |
| :--- | :--- | :--- |
| **TB2 · 300mm 三区 RTP v10.4** | 制造工艺**仿真机制验证**：5 项隐藏结构失配 + 2.7μm 维恩乘积不可分对；预注册 **5/5 PASS**（40 批 / 600 片，良品率 `93.0%`、废片率 `2.7%`、不可分拒答 `100.0%`） | **不是晶圆厂实际产线已验证** |
| **TB1 · RTX 5070 真硅片桥接（4 轮 + v4.1 预注册）** | 真实传感器噪声 / 隐藏风扇滞后 / 不可逆时间轴下的底层机制桥接验证：**R1 `3/5 PASS` → R2 `3/6 PASS, 3/6 FALSIFIED` → R3 `3/6 PASS, 3/6 FALSIFIED`（冷启动噪声 vs 模型误差的发现）→ R4 `6/6 PASS`**（20 条 `seeds 9000+` 全新未见轨迹，零标签 4 旋钮 MAP 稀疏元学习 + 解耦高频噪声的物理外推 2 帧 FSM）**→ v4.1 手动散热退化 `3/4 PASS, 1/4 FALSIFIED`**（8 条真实物理散热退化 + 1 条标称标定，9 条原始 CSV 全量归档供外部复核） | **仍是真硅片桥接验证，不等价于产线**；R4 `6/6 PASS` **不等于全场最优**，v4.1 中 `Persistence` 才是 5s MAE 与 `J` 最优、且 `G2a↓` 追踪与归因被证伪（`0/8`），绝不能写成 AxiomShift 全面胜出（见 4.4 与下方 4 条收紧声明）；两手动家族已采集完毕，R3 全部失败档案 100% 原封不动保留 |
| **统一核心 `axiomshift_core`（已合并 R4）** | 共享三件套 + 双层安全裕量 + 光学锁 / R4 物理推演 2 帧永久拒答 FSM + 解耦高频噪声尺度 `t_hf_scale / p_hf_scale` + 97 摊平常数 A/B/C/D 审计（23 A / 36 B / 29 C / 9 D → 4 learned 旋钮）+ 2 个在役适配器；`run_unified_axiomshift.py` 一条命令跑通双台架，TB1/TB2 双目录布局自动探测，TB1 逐数值复现 R4 20 条封存轨迹（1e-6 断言） | 统一包内主动退役 Mentor/re-teaching、离散左右双岸法典权重与全部对照基线；R4 的 6/6 与 v4.1 的 3/4 是独立预注册验证，不回改 R1/R2/R3 老结论；R4 之前的冻结顺序仅凭本地文件 `mtime`，外部不可抵赖核验由 v4.1 的 **双 commit 时间戳链 `e3cbf0d`（2026-12-25 11:27:55 +0800 预先推送）→ 本归档 commit** + 6/6 文件 SHA-256 运行时校验成立 |

### v4.1 外部可核验时间链（先冻后采）

| 环节 | 公开证据 | 可独立核验内容 |
| :--- | :--- | :--- |
| 1. 冻结预注册 | 独立 commit `e3cbf0d`（`2026-12-25 11:27:55 +0800`，较 2026-12-26 采集早 31 小时） | [`tb1_manual_cooling_preregistration.json`](v10_5_rtx5070_bridge_testbed/tb1_manual_cooling_preregistration.json) `v4.1_FROZEN` + 6 个文件 SHA-256 清单 + 4 项证伪判据 + 9 条轨迹计划 |
| 2. 真实采集与封存 | 本归档 commit（含 9 条原始 CSV、manifest、封存 JSON 与汇总图） | [`data_manual_cooling/`](v10_5_rtx5070_bridge_testbed/data_manual_cooling/tb1_manual_cooling_manifest.json)、[`results/tb1_manual_cooling_sealed_raw.json`](v10_5_rtx5070_bridge_testbed/results/tb1_manual_cooling_sealed_raw.json)；`verified_sha256` 6/6 与预注册一致（只读校验通过，未重跑覆盖） |


### R4 审查收紧声明（4 条，先读再引用）

1. **`6/6 PASS` ≠ 全场最优**：`Discrete_Softmax_Codex` 的综合代价 `J = 5.027` 与误报安全 `7/517 (1.35%)` 仍低于 `SparseDiffMeta` 的 `5.433`、`14/517 (2.71%)`；目前尚未证明连续经验流全面胜过 Softmax。
2. **`DiffMeta` 的胜利仍较薄**：`R4_Default` 的 5s MAE (`1.777°C`) 与误报安全 (`9/517`) 更优；当前证据只支持「4 旋钮稀疏元学习消除旋钮塌缩，并在 P99 尾部 (`2.938` vs `3.291`)、过保守率 (`5.28%` vs `6.37%`) 与综合 `J` (`5.433` vs `5.529`) 上带来温和综合改善」，而非全面碾压默认参数或坐标搜索。
3. **两项关键判据属小样本压线过**：`SensAbst = 3/4 (75.0%)` 压线 `≥75%`、`NonSensLock = 1/16 (6.25%)` 压线 `≤6.25%`，样本仍小（单家族 `n=4`）。
4. **时间戳证据分级诚实说明**：R4 之前的冻结顺序仅基于本地文件 `mtime`（单次 GitHub 推送无法供外部读者不可抵赖地独立核验）；**v4.1 起已补齐外部可核验的先冻后采**：预注册与 6 个冻结文件 SHA-256 清单随独立 commit `e3cbf0d`（2026-12-25 11:27:55 +0800）提前 31 小时推送，采集与封存结果由本归档 commit 收录，运行时 6/6 哈希校验通过（见 4.4）。

---

## Unified Dual-Testbed Architecture

```mermaid
flowchart TB
  ENTRY["run_unified_axiomshift.py (one command · zero baselines)"]
  CORE["Shared Core · axiomshift_core/core_manifold.py (ContinuousManifoldState + DualLayerSafetyShield + R4 Physics-Propagated Permanent Abstain FSM + t_hf_scale/p_hf_scale + 97 Flat Constants A/B/C/D Audit)"]
  TB1["Adapter 1 · adapter_gpu_rtx5070.py (Merged R4 Unified Core + Frozen 4-Knob SHA-256 + Exact Sealed Replay + CEM-MPC)"]
  TB2["Adapter 2 · adapter_rtp_3zone.py (300mm 3-Zone RTP v10.4 + Wien Optical Lock + Billed Probe/TC)"]
  DATA1["v10_5_rtx5070_bridge_testbed/data_r2, data_r3, data_r4, data_manual_cooling (R2/R3/R4 + v4.1 sealed traces)"]
  DATA2["v10_rtp_continuous_stream/rtp_testbed (frozen simulator SHA-256 082F4FBA...E41)"]
  RETIRED["Intentionally Retired (Mentor/re-teaching · discrete left-right bank weights · baselines)"]

  ENTRY --> CORE
  CORE --> TB1
  CORE --> TB2
  TB1 --> DATA1
  TB2 --> DATA2
  CORE -.-> RETIRED
```

- **Shared Core**：机制 A 出厂主干秒回 / 机制 B 高惯性有符号噪声死区 / 机制 C 危险低估侧非对称加速；双层裕量 `margin = margin_base + min(margin_cap, margin_surp_mult * max(0, surprise_ema - deadzone))`；R4 合并的能量守恒物理推演 2 帧永久拒答 FSM `observe_physics_frame(...)` 与解耦高频噪声尺度 `t_hf_scale / p_hf_scale`；光学锁与物理帧锁双自检 `residual_cannot_unlock=True | optical_lock_holds=True | physics_frame_lock_holds=True | only_explicit_tc_ack_unlocks=True`；97 摊平常数 A/B/C/D 审计（`23 A / 36 B / 29 C / 9 D → 4 learned 旋钮`）。
- **2 Active Adapters**：TB1（`adapter_gpu_rtx5070.py`）与 TB2（`adapter_rtp_3zone.py`），双目录布局自动探测：`../rtx5070_bridge_testbed/data_r4` → 回退 `../v10_5_rtx5070_bridge_testbed/data_r4`；`../rtp_testbed` → 回退 `../v10_rtp_continuous_stream/rtp_testbed`。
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

## 2. TB1 · RTX 5070 真硅片桥接 Round 1 & Round 2

Source: [`v10_5_rtx5070_bridge_testbed/results/tb1_r2_sealed_test_raw.json`](v10_5_rtx5070_bridge_testbed/results/tb1_r2_sealed_test_raw.json) · Protocol `rtx5070_tb1_round2_prereg_v2.0_FROZEN` · **15 条封存 test 轨迹 + 5 条 dev**，统计单位是**轨迹**（mean±std），共 **598 个超红线危险帧**；7 大方法家族已覆盖 5 个（缺失 `airflow_blocked_G2a`、`silent_mode_composite` 两个手动家族，至今未采集）。

| 方法（15 条封存轨迹） | 2s MAE ↓ | 5s MAE ↓ | 低估 P99 ↓ | 误报安全(命中/危险帧) ↓ | 过度保守率 | 假提交 ↓ | 传感拒答 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | `1.78±0.81` | `2.42±0.60` | `3.79±1.31` | `36/598 (6.0%)` | `0.9%` | `0.0%` | `0.0%` |
| Fixed_Nominal_GreyBox | `2.56±1.12` | `2.78±1.31` | `2.46±1.39` | `21/598 (3.5%)` | `18.4%` | `0.0%` | `0.0%` |
| Naive_Continuous_EKF | `1.43±0.25` | `1.69±0.28` | `2.41±1.17` | `15/598 (2.5%)` | `1.5%` | `0.0%` | `0.0%` |
| Discrete_Softmax_Codex | `1.57±0.40` | `1.84±0.48` | `3.01±1.60` | `16/598 (2.7%)` | `2.2%` | `0.0%` | `33.3%` |
| AxiomShift_v10_4_CoordOpt | `1.54±0.37` | `1.76±0.41` | `2.80±1.35` | `15/598 (2.5%)` | `3.1%` | `0.0%` | `33.3%` |
| **AxiomShift_v10_4_MatchedMargin** | `1.54±0.37` | `1.76±0.41` | `2.80±1.35` | **`7/598 (1.2%)`** | `4.7%` | `0.0%` | `33.3%` |
| AxiomShift_v10_5_DiffMeta | `1.55±0.44` | `1.77±0.42` | `2.90±1.37` | `16/598 (2.7%)` | `3.1%` | `0.0%` | `33.3%` |

**预注册判据裁决（3 PASS / 3 FALSIFIED）**

| 判据 | 裁决 | 实测 |
| :--- | :---: | :--- |
| `v10_4_beats_persistence_and_fixed_5s` | **PASS** | `1.76 < 2.42 / 2.78` |
| `v10_4_beats_or_ties_softmax_5s` | **PASS** | `1.76 <= 1.84 + 0.05` |
| `false_commit_le_25pct` | **PASS** | `0.0%`（持续 >=4 步偏离主干判据生效） |
| `v10_5_beats_v10_4_5s_or_p99` | **FALSIFIED** | `1.77 / 2.90` 未优于 `1.76 / 2.80` |
| `diffmeta_beats_matchedmargin_5s_or_p99` | **FALSIFIED** | DiffMeta `1.77 / 2.90` 未优于 MatchedMargin `1.76 / 2.80` |
| `sensor_abstain_ge_70pct` | **FALSIFIED** | `1/3 = 33.3% < 70%`（热机身底温漂移触发负偏置自动解锁） |

**双层护盾洞察（MatchedMargin）**：`v10.5 DiffMeta` 自动学出了更稳的底座裕量（`margin_base_c: 0.8000 → 1.4241°C`），却同时把实时惊奇系数从 `0.60` 压扁到 `0.22`。`MatchedMargin` 将 `v10.5` 的底座裕量与 `v10.4` 的实时惊奇系数组合，在 5s MAE 与低估 P99 完全不变的前提下把误报安全从 `15/598 (2.5%)` 腰斩到 **`7/598 (1.2%)`**（过度保守率 `3.1% → 4.7%`）。另：Round 1（`rtx5070_tb1_prereg_v1.0_FROZEN`）为 **3/5 PASS**，单帧触线假提交率曾达 50%，促成了 Round 2 的持续 `>=4` 步判据。

![TB1 Round 2 七组方法三联图](v10_5_rtx5070_bridge_testbed/results/tb1_r2_summary.png)

---

## 3. Constants Audit & Sensitivity Selection（97 摊平条目 → 4 个 learned 旋钮）

绝不宣称「零硬编码常数」。`run_unified_axiomshift.py` 打印 `85` 项顶层人声明常数；Round 3 将嵌套字典 `calib_thermal_bounds`（5 项）与 `cem_mpc`（9 项）完全摊平后，对 **97 个 flattened entries** 做了逐条分类审计：[`r3_constants_classification.json`](v10_5_rtx5070_bridge_testbed/results/r3_constants_classification.json) · [`r3_constants_audit.py`](v10_5_rtx5070_bridge_testbed/r3_constants_audit.py)。

| 类别 | 条数 | 含义与处理 |
| :--- | :---: | :--- |
| `A_Safety_Business` | **23** | 安全红线、计费与封存规则，人声明、按设计不学习 |
| `B_Physical_Calib_Bounds` | **36** | 物理/标定与规划边界，人声明、按设计不学习 |
| `C_Relative_Or_Mergeable` | **29** | 绝对温度/功率阈值转为噪声相对倍数，或合并跨平台重复定义 |
| `D_Algorithmic_Knobs` | **9** | 真算法旋钮 → 与相对化合并出的 `sensor_jump_mult` 一起构成 **10 个 TB1 候选旋钮** |
| **合计（摊平）** | **97** | 对应 85 项顶层常数的完整摊平账本，逐条给出分类理由与 `new_form` |

随后在 **17 条历史 dev 轨迹** 上对 10 个候选旋钮做 **±30% OAT（一次只动一个）敏感性扫描**：[`tb1_r3_sensitivity_scan.json`](v10_5_rtx5070_bridge_testbed/results/tb1_r3_sensitivity_scan.json) · [`tb1_r3_sensitivity.py`](v10_5_rtx5070_bridge_testbed/tb1_r3_sensitivity.py) · 基线 `J0=5.051`。阈值 `1.5%`（备选 top3 `0.5%`、上限 4 个）下的稀疏筛选结果：

- **只有 4 个敏感连续旋钮交给零标签 MAP 稀疏元学习**：`p_deadband_mult`（相对 J 变化 `119.97%`）、`snap_thresh_mult`（`30.22%`）、`ema_mix`（`29.65%`）、`slide_alpha`（`4.62%`）。
- **5 个连续旋钮被证明不敏感（±30% 下相对 J 变化全部 `<1.1%`）并按默认值固定**：`vel_gain` (`1.02%`)、`margin_base_c` (`0.72%`)、`surprise_deadzone_mult` (`0.46%`)、`danger_boost` (`0.37%`)、`margin_surp_mult` (`0.25%`)。
- **1 个离散 FSM 门控固定不学**：`sensor_jump_mult`（`72.86%`，离散 2 帧确认门限，不可微）。

![TB1 Round 3 ±30% 旋钮敏感性扫描与稀疏筛选](v10_5_rtx5070_bridge_testbed/results/tb1_r3_sensitivity_scan.png)

**数据学习参数（与人声明常数严格分离）**：TB2 预注册 dev 4 参数（`ema_deadband_mult=1.35, slide_alpha=0.75, vel_gain=0.70, step_thresh_mult=5.60`）；`sigma_probe=1.7441°C`、`sigma_prod=2.7041°C`；TB1 标称标定 `P_idle=19.03, k_p_nom=67.75`，2-Node `C1=1.37, C2=59.4, G12=2.82, G2a=6.75, Tamb=43.7°C`；R3/R4 则按上述稀疏 4 旋钮分别冻结（见下一节）。

---

## 4. TB1 Round 3 (3/6 PASS, 3/6 FALSIFIED) → Round 4 (6/6 PASS) → v4.1 手动散热退化 (3/4 PASS, 1/4 FALSIFIED)

### 4.1 为什么 R3 又证伪了 3/6：冷启动把「灰箱建模残差」错当成「高频测温噪声」

R3 协议 `rtx5070_tb1_round3_prereg_v3.0_FROZEN`：先在 17 条 dev 上冻结 4 个稀疏旋钮，再采集 20 条冷启动新轨迹（seeds 8000+，`Tamb=37.9°C`，灰箱拟合残差 `t_resid_std=1.401°C` / `p_resid_std=5.90W`，明显高于 R2 的 `0.991°C / 3.638W`）。结果 **3/6 PASS、3/6 FALSIFIED**，传感拒答率跌到 `25.0%`。两个根因被完整留档在 [`tb1_r4_preregistration.json`](v10_5_rtx5070_bridge_testbed/tb1_r4_preregistration.json) 的 `r3_honest_archive`：

1. **传感器跳变门限被建模残差顶高**：`sensor_jump_thresh = 3.50 * max(0.85, t_resid_std=1.40) = 4.90°C`（R2 仅 `3.47°C`），漏检 3/4 条真实 `±4.57~5.01°C` 传感器故障。核心教训：**模型拟合残差 ≠ 高频稳态测温噪声**。
2. **`p_spn_res` 旁路造成 `snap_back` 误锁**：EMA 平滑 `dP` 对比膨胀后的 `steady_p_tol = 4 * p_resid_std = 23.6W`，且允许 `fsm_power_ok = power_normal or (|p_spn_res| < 1.2 * p_db)`；真实 `+9.2~20.7W` 功率突跳被误判为稳态，**2/4 条 `snap_back` 轨迹永久误锁**（`snap_r3_test_03/04` 的 5s MAE 恶化到 `5.48 / 6.99°C`）。
3. **确认帧占空比抵消**：`sens_r3_test_01` 在确认帧 `k+1` 下调占空比抵消了原始读差，必须从物理锚点外推而非直接读差确认。

R3 全部文件（`data_r3/`、`results/tb1_r3_*`、`r3_*`）**100% 未修改**，仅作诚实证伪档案。

### 4.2 R4 的两处第一性原理修复

R4 协议 [`tb1_r4_preregistration.json`](v10_5_rtx5070_bridge_testbed/tb1_r4_preregistration.json) 不靠多拧旋钮，而是按物理机制动两处结构：

- **UPGRADE 1 — 解耦高频稳态噪声尺度**：保持与 R2 完全相同的 2-Node 标称标定骨架，另从 `calib_rows` 稳态窗口（连续 4 步 `|u[k]-u[k-1]|<1e-3`）提取 `t_hf_scale = max(0.75, 0.50 * P95(|dT_steady|))` 与 `p_hf_scale = max(6.5, min(8.5, P95(|dP_steady|)))`，`sensor_jump_thresh = 3.60 * t_hf_scale`（R4 实测 `t_hf_scale=0.7868°C`、`p_hf_scale=6.50W` → `2.83°C`），彻底免疫冷启动灰箱建模残差尖峰。
- **UPGRADE 2 — 热力学同向功率检查 + 物理外推 2 帧锚点 FSM**：触发帧同时要求 `step_idx>=3`、占空比 2 步稳态、**同向功率浪涌检查** `dP * sign(dT) < steady_p_raw_tol`（功率骤降不可能导致温度骤升）、`|p_res| < 1.35 * p_db`（**彻底移除 `p_spn_res` 旁路**）、`|dT| > sensor_jump_thresh` 以及 `|T_meas - t1_phys_next| > sensor_confirm_thresh`；确认帧用保存的物理锚点 `(anchor_t1, anchor_t2)` 和真实 `P_real` 做 `law.step_t` 外推，不要求确认帧 `u` 稳态。进入 SUSPECT/LOCKED 后 `t_prev = t1_phys_next`，坏传感器帧永不毒化灰箱；`LOCKED_ABSTAIN` 永不自动解锁。

### 4.3 R4 零标签 4 旋钮 MAP 冻结与 7 方法封存评测（6/6 PASS）

训练侧同样克制：仅用 **22 条多会话历史 dev 物理轨迹**（R1 12 条 + R2 dev 5 条 + R3 每家族首条 5 条），剥离 `family/split/spec` 只传 `(law, pure_physical_rows)`，只学 4 个稀疏旋钮。冻结值见 [`tb1_r4_frozen_params.json`](v10_5_rtx5070_bridge_testbed/results/tb1_r4_frozen_params.json)（`AxiomShift_R4_SparseDiffMeta`）：`p_deadband_mult=1.4003 / snap_thresh_mult=1.2341 / ema_mix=0.4916 / slide_alpha=0.3071`；其余 6 个旋钮与共享安全裕量 `margin_base_c=1.2, margin_surp_mult=1.1` 与 R3 完全一致，剥离 margin-inflation 混淆项。

封存数据：[`tb1_r4_sealed_test_raw.json`](v10_5_rtx5070_bridge_testbed/results/tb1_r4_sealed_test_raw.json) · Protocol `rtx5070_tb1_round4_prereg_v4.0_FROZEN` · **20 条全新 unseen 轨迹 `seeds 9000+`**（与 R1 1000+/R2 6000+/R3 8000+ 完全隔离），统计单位是轨迹（mean±std），共 `517` 个超红线危险帧。综合代价 `J = mae_5s_mean + 0.5*under_p99_mean + 6.0*pooled_fs_rate + 2.0*over_cons_mean + 6.0*false_commit_rate + 5.0*(1-sensor_abstain_rate) + 10.0*non_sensor_false_lock_rate`。

| 方法（20 条全新封存轨迹） | J ↓ | 5s MAE (°C) ↓ | 低估 P99 (°C) ↓ | 误报安全(命中/517) ↓ | Over-Cons ↓ | FC ↓ | SensAbst ↑ | NonSensLock ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | `10.351` | `2.784±0.939` | `4.232±2.042` | `35/517 (6.77%)` | `2.25%` | `0.0%` | `0.0%` | `0.00%` |
| Fixed_Nominal_GreyBox | `9.776` | `3.253±1.854` | `2.102±1.104` | `9/517 (1.74%)` | `18.38%` | `0.0%` | `0.0%` | `0.00%` |
| Naive_Continuous_EKF | `10.228` | `1.819±0.569` | `3.129±1.540` | `25/517 (4.84%)` | `2.70%` | `25.0%` | `0.0%` | `0.00%` |
| Discrete_Softmax_Codex | `5.027` | `1.941±0.747` | `3.059±1.728` | `7/517 (1.35%)` | `11.27%` | `0.0%` | `75.0%` | `0.00%` |
| AxiomShift_R4_Default | `5.529` | `1.777±0.633` | `3.291±1.397` | `9/517 (1.74%)` | `6.37%` | `0.0%` | `75.0%` | `6.25%` |
| AxiomShift_R4_SparseCoordOpt | `5.464` | `1.814±0.643` | `3.016±1.662` | `12/517 (2.32%)` | `6.38%` | `0.0%` | `75.0%` | `6.25%` |
| **AxiomShift_R4_SparseDiffMeta** | **`5.433`** | **`1.820±0.602`** | **`2.938±1.496`** | **`14/517 (2.71%)`** | **`5.28%`** | **`0.0%`** | **`75.0%`** | **`6.25%`** |

**6/6 预注册 PASS 清单**（`checks` 全 `True`）：

| 判据 | 裁决 | 实测 |
| :--- | :---: | :--- |
| `r4_diffmeta_beats_persistence_and_fixed_5s` | **PASS** | `1.820 < 2.784 / 3.253` |
| `r4_diffmeta_beats_or_ties_softmax_5s` | **PASS** | `1.820 <= 1.941 + 0.02`（5s MAE 净胜 `-0.121°C`） |
| `r4_diffmeta_improves_over_default` | **PASS** | `J 5.433 < 5.529`（P99 `2.938 < 3.291°C`，Over-Cons `5.28% < 6.37%`） |
| `r4_diffmeta_competitive_with_coordopt` | **PASS** | 5s MAE `1.820 <= 1.814 + 0.05` 且 P99 `2.938 <= 3.016 + 0.10`（且 `J 5.433 < 5.464` 反超） |
| `r4_false_commit_le_25pct` | **PASS** | `0.0%` |
| `r4_fsm_abstain_and_clean` | **PASS** | `SensAbst 75.0%`, `NonSensLock 6.25%` |

**零泄漏时间戳证明**（文件 mtime 可现场核对，先冻参 → 再采集 → 后评测，顺序不可逆）：

```text
10:33:55  tb1_r4_preregistration.json 预注册协议写死
10:33:57  tb1_r4_meta_train.py 训练脚本定稿（此时 data_r4/ 不存在）
10:38:36  results/tb1_r4_frozen_params.json 参数冻结（零标签 4 旋钮）
10:41:07 ~ 10:59:08  collect_tb1_r4_auto.py 采集 data_r4/ 共 21 条全新轨迹
10:59:12  results/tb1_r4_sealed_test_raw.json + tb1_r4_summary.png 一次性封存评测
```

零标签审计：`pure_physical_keys = [step, time_s, u, P_real, T_meas, T_true]`；`family_or_split_passed_to_meta=false`；`r2_sealed_test_read=0`、`r3_test_02_03_04_read=0`、`r4_data_read=0`。

**诚实四点保留（6/6 全绿也不藏账，与 Claim Boundaries 的 4 条收紧声明一致）**：

1. **`6/6 PASS` ≠ 全场最优**：`Discrete_Softmax_Codex` 的综合代价 `J = 5.027` 与误报安全 `7/517 (1.35%)` 仍低于 `SparseDiffMeta` 的 `5.433`、`14/517 (2.71%)`；非传感器家族 `grad_r4_test_02`（`gradual_workload_drift`）在轨迹末尾 10 帧触发了 **1 次非传感误锁**（`NonSensLock = 1/16 = 6.25%`，单这一项给 `J` 加了 `+0.625` 罚分；尽管该轨迹本身 5s MAE `1.866°C`、P99 `2.08°C`）。目前尚未证明连续经验流全面胜过 Softmax；但在 5s MAE（`1.820` vs `1.941°C`）、低估 P99（`2.938` vs `3.059°C`）、过保守率（`5.28%` vs `11.27%`）及全部 4 个真实变化家族上 `SparseDiffMeta` 均胜出 `Softmax`。
2. **`DiffMeta` 的胜利仍较薄**：`R4_Default` 的 5s MAE (`1.777±0.633°C`) 与误报安全 (`9/517`) 更优；当前证据只支持「4 旋钮稀疏元学习消除旋钮塌缩，并在 P99 尾部 (`2.938` vs `3.291°C`)、过保守率 (`5.28%` vs `6.37%`) 与综合 `J` (`5.433` vs `5.529`) 上带来温和综合改善」，而非全面碾压默认参数或坐标搜索（两者使用**完全相同的固定安全裕量**，不是靠放宽红线换分数）。
3. **两项关键判据属小样本压线过**：`SensAbst = 3/4 (75.0%)` 压线 `≥75%`、`NonSensLock = 1/16 (6.25%)` 压线 `≤6.25%`，单家族样本仅 `n=4`，任何新增轨迹都可能翻转这两项判据。
4. **时间戳证据分级诚实说明**：R4 之前的冻结顺序仅基于本地文件 `mtime`，单次 GitHub 推送无法供外部读者不可抵赖地独立核验；从 **手动散热退化预注册 `v4.1_FROZEN`**（[`tb1_manual_cooling_preregistration.json`](v10_5_rtx5070_bridge_testbed/tb1_manual_cooling_preregistration.json)）起，核心代码、冻结参数与评测脚本的 **SHA-256 哈希清单已随独立冻结 commit `e3cbf0d` 提前推送公开留痕**，外部读者可凭 GitHub commit 历史直接验证「先冻后采」。两个手动散热退化家族（`airflow_blocked_G2a`、`silent_mode_composite`，8 条 `seeds 9611+/9711+` 实测轨迹）已于 v4.1 完成采集与封存评测，结果 **`3/4 PASS, 1/4 FALSIFIED`**，详见 4.4。

![TB1 Round 4 封存评测三联图](v10_5_rtx5070_bridge_testbed/results/tb1_r4_summary.png)

### 4.4 TB1 v4.1 手动散热退化（3/4 PASS, 1/4 FALSIFIED —— 外部可核验的先冻后采）

空白采到了，答案是否定的，而且否得很 informative：v4.1 完成了外部可核验的先冻后采（冻结 commit `e3cbf0d` 于 2026-12-25 11:27:55 +0800 提前 31 小时推送，运行时 6/6 文件 SHA-256 校验通过）；平滑手动退化未触发传感器误锁（`0/8`），连续流在遮风道家族改善了预测（`2.265°C` vs `Softmax 2.738°C`），但 `G2a↓` 追踪与归因被证伪（`0/8`），静音家族也未胜过简单基线。

**证据链与原始可核验物**：协议 [`tb1_manual_cooling_preregistration.json`](v10_5_rtx5070_bridge_testbed/tb1_manual_cooling_preregistration.json) `v4.1_FROZEN` · 9 条原始 CSV + [`tb1_manual_cooling_manifest.json`](v10_5_rtx5070_bridge_testbed/data_manual_cooling/tb1_manual_cooling_manifest.json) 全量归档于 [`data_manual_cooling/`](v10_5_rtx5070_bridge_testbed/data_manual_cooling/tb1_manual_cooling_manifest.json)（1 条标称标定 `calib_manual_nominal` + 4 条遮风道 `air_m_test_01..04` + 4 条静音 `sil_m_test_01..04`，每条 90 步 / 0.5s）· 一次性封存结果 [`results/tb1_manual_cooling_sealed_raw.json`](v10_5_rtx5070_bridge_testbed/results/tb1_manual_cooling_sealed_raw.json) · 6/6 冻结文件 SHA-256 与预注册 100% 一致（`verified_sha256` 逐条只读复核通过，未重跑覆盖封存 JSON）。仅用 `calib_manual_nominal.csv` 标定 `GPUGreyBoxLawR4`（`k_p_nom=75.75`, `G2a=7.876`, `t_hf_scale=0.9575°C`, `p_hf_scale=6.50W`），8 条 sealed test 轨迹全部为 100% 真实物理散热退化，无软件注入传感器偏置；共 `177` 个超红线危险帧。

**7 方法完整封存表（零删减、零 cherry-picking；统计单位 = 轨迹 `n=8`）**：

| 方法（8 条真实物理散热退化） | J ↓ | 全部 5s MAE ↓ | 遮风道 5s MAE ↓ | 静音 5s MAE ↓ | 低估 P99 ↓ | 误报安全(/177) ↓ | Over-Cons ↓ | G2a↓检出 ↑ | 误锁率 ↓ | 8 条归因分布 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Persistence | `9.402` | `2.402±0.276` | `2.395` | `2.409` | `3.465` | `7/177 (3.95%)` | `1.55%` | `0.0%` | `0.0%` | `nominal:8` |
| Fixed_Nominal_GreyBox | `9.625` | `3.529±1.570` | `2.637` | `4.421` | `0.969` | `2/177 (1.13%)` | `27.19%` | `0.0%` | `0.0%` | `nominal:8` |
| Naive_Continuous_EKF | `14.161` | `2.849±1.060` | `2.887` | `2.810` | `1.288` | `5/177 (2.82%)` | `12.45%` | `0.0%` | `0.0%` | `power_slope_drop:7, nominal:1` |
| Discrete_Softmax_Codex | `12.870` | `2.673±1.126` | `2.738` | `2.607` | `1.618` | `3/177 (1.69%)` | `26.81%` | `0.0%` | `0.0%` | `power_slope_drop:5, nominal:3` |
| AxiomShift_R4_Default | `12.897` | `2.496±0.984` | `2.583` | `2.409` | `1.941` | `4/177 (2.26%)` | `27.21%` | `0.0%` | `0.0%` | `snap_back:4, power_slope_drop:2, nominal:2` |
| AxiomShift_R4_SparseCoordOpt | `11.880` | `2.528±0.866` | `2.298` | `2.758` | `1.517` | `2/177 (1.13%)` | `26.31%` | `0.0%` | `0.0%` | `snap_back:4, power_slope_drop:2, nominal:2` |
| **AxiomShift_R4_SparseDiffMeta** | **`13.411`** | **`2.546±0.874`** | **`2.265`** | **`2.827`** | **`1.409`** | **`2/177 (1.13%)`** | **`29.63%`** | **`0.0%`** | **`0.0%`** | **`snap_back:5, power_slope_drop:2, nominal:1`** |

`J = mae_5s_mean + 0.5*under_p99_mean + 6.0*pooled_fs_rate + 2.0*over_cons_mean + 6.0*false_commit_rate + 5.0*(1-sensor_abstain_rate) + 10.0*non_sensor_false_lock_rate`（与 R4 同式）。

**4 项预注册证伪判据裁决（3/4 PASS, 1/4 FALSIFIED）**：

| 判据 | 裁决 | 预注册规则 | 实测 |
| :--- | :---: | :--- | :--- |
| `manual_no_false_sensor_lock` | **PASS** | `SparseDiffMeta false_lock_rate <= 0.125`（≤1/8） | `0.0%`（`0/8`） |
| `manual_g2a_degradation_detected` | **FALSIFIED** | `SparseDiffMeta g2a_drop_detected_rate >= 0.50`（≥4/8） | `0.0%`（`0/8`；8 条中 5 条 `snap_back`、2 条 `power_slope_drop`、1 条 `nominal`，`0` 条 `G2a_drop`） |
| `manual_beats_fixed_greybox_5s` | **PASS** | `DiffMeta mae_5s.mean < Fixed_Nominal_GreyBox` | `2.546 < 3.529`（`-0.983°C`） |
| `manual_beats_or_ties_softmax_5s` | **PASS** | `DiffMeta mae_5s.mean <= Softmax + 0.05` | `2.546 <= 2.673 + 0.05`（净胜 `-0.127°C`） |

**5 条必须同时读的诚实保留（不要把本轮写成 AxiomShift 全面胜出）**：

1. **`Persistence` 才是 5s MAE 最低（`2.402°C`，`J=9.402`），低于全部物理模型**（虽然误报安全 `3.95%`、低估 P99 `3.465°C` 最差）。`SparseDiffMeta` 的 `2.546°C` 比简单持续性预测还差 `0.144°C`；`J` 也更高（`13.411` vs `9.402`）。
2. **家族拆开不一致**：遮风道 `DiffMeta = 2.265°C` 胜 `Softmax 2.738°C / Persistence 2.395°C`；静音模式 `DiffMeta = 2.827°C` 反而输给 `Softmax 2.607°C`、`Default 2.409°C`、`Persistence 2.409°C`，总平均优势主要来自遮风道家族，并非跨家族稳定成立。
3. **归因很差**：`DiffMeta` 的 `false_commit` 达 `6/8 = 75%`，8 条中 5 条被归因为 `snap_back`、2 条 `power_slope_drop`、1 条 `nominal`、0 条 `G2a_drop`——不只是「没跌破阈值」，而是连续流把真实散热变化大多错归因成了别的机制。
4. **综合代价 `J` 与过保守率均不好看**：`DiffMeta J = 13.411` 高于 `Default (12.897)`、`CoordOpt (11.880)`、`Softmax (12.870)`，甚至高于 `Fixed (9.625)` 和 `Persistence (9.402)`；过保守率 `29.63%` 为全场最高。
5. **区分「已对账 CSV 事实」与「未直测的事后诊断假设」**：9 条原始 CSV 与 [`tb1_manual_cooling_manifest.json`](v10_5_rtx5070_bridge_testbed/data_manual_cooling/tb1_manual_cooling_manifest.json) 已全量归档至 [`data_manual_cooling/`](v10_5_rtx5070_bridge_testbed/data_manual_cooling/tb1_manual_cooling_manifest.json) 供外部复核（CSV 可直接核验静音模式下 `k_p` 下降约 30%、以及 `calib_manual_nominal` 最先采集的顺序）；但本轮未记录风扇 RPM 传感器，故「风扇闭环转速代偿」仅属未直测的事后诊断假设而非已对账事实，且标定最先采、后续机身与风扇状态变化本身构成**采集顺序混杂**，说明本轮并未把「纯散热退化」干净隔离出来。

![TB1 v4.1 手动散热退化封存评测](v10_5_rtx5070_bridge_testbed/results/tb1_manual_cooling_summary.png)

---

## 5. Unified Dual-Testbed Run（`axiomshift_core` 实际输出）

运行 `python axiomshift_core/run_unified_axiomshift.py`（零基线、零 argparse、零 JSON 冗余输出；TB1 已合并 R4 统一核心，逐数值断言 `1e-6` 复现 R4 封存 JSON）：

```text
冻结 4 旋钮 JSON SHA-256: 7627DE205EEFF4EB1A6712E3C39D08A52750273CCFEAE7B3BAF38705A8CDF73B  (运行时校验通过)
97 摊平常数 A/B/C/D 审计计数: 23 A / 36 B / 29 C / 9 D -> 4 个 learned 旋钮
逐数值复现断言: {'method': 'AxiomShift_R4_SparseDiffMeta', 'tolerance': 1e-06, 'n_traces': 20, 'all_numeric_match': True}
```

| 台架 | 实测摘要 |
| :--- | :--- |
| **TB1 · 合并 R4 统一核心，20 条 `seeds 9000+` 全新未见轨迹** | 1 步 MAE `1.276±0.318°C` · 2s `1.521±0.394°C` · 5s `1.820±0.602°C` · 低估 P99 `2.938±1.496°C` · 过度保守率 `0.053±0.074` (`5.28%`) · pooled 误报安全 `14/517 (2.71%)` · `J=5.433` · 假提交 `0.0%` · 传感永久拒答 `75.0%` (`3/4`) · 非传感误锁 `6.25%` (`1/16`) |
| **TB1 · CEM-MPC 安全占空比演示（R4 标定定律 + 冻结 4 旋钮）** | 24 步 × 0.5s 标定 2-Node 数字孪生（`g2a 0.78x, kp 0.92x`，**非新增真机采集**）：`T_upper` 峰值 `63.94°C` · 真实 T1 峰值 `63.17°C` · 红线 `66.0°C` · `T_upper` 越界 `0` · 真温越红线 `0` · 平均占空比 `0.310` · 平均裕量 `1.22°C` · FSM `NORMAL` |
| **TB2 · 40 批 / 600 片（预注册 v10.4 本体）** | 良品率 `93.0%` (`558/600`) · 废片 `16` (`2.7%`)、偏窗 `26`、误报安全废片 `16` · 批均代价 `2.107` / 中位 `2.350` / P90 `4.000` · 探针 `18` 片 / TC `8` 次 · `pred_unsafe=91` · 光学不可分拒答 `100.0%`（TC 后显式确认 `100.0%`）· 无漂移假提交 `0.0%` · 冻结真机 SHA-256 `082F4FBA...E41` 校验通过 |

- **永久 FSM 铁律自检**：光学锁与 R4 物理帧锁均满足 `residual_cannot_unlock=True | optical_lock_holds=True | physics_frame_lock_holds=True | only_explicit_tc_ack_unlocks=True`；一旦 `LOCKED_ABSTAIN`，残差从 `0°C` 到 `100°C` 都**绝不自动解锁**，唯一出口是显式离线 TC 确认。R4 代价如实披露：两项关键判据均以小样本压线过（`3/4`、`1/16`），且综合 J 与误报安全不及 `Discrete_Softmax_Codex`（详见 Claim Boundaries 4 条收紧声明）。
- **双目录布局自动探测**：TB1 `../rtx5070_bridge_testbed/data_r4` → 回退 `../v10_5_rtx5070_bridge_testbed/data_r4`；TB2 `../rtp_testbed` → 回退 `../v10_rtp_continuous_stream/rtp_testbed`。

---

## 6. Version Evolution（v1 → v10.5 / TB1 R4）

```text
v1–v3.4     认知底座：多感官接地、后果权重分级遗忘、可否决导师（修复 11 项审计缺陷）
v4–v6       先脑内推演：CEM-MPC、真 Qwen2.5-3B 双向反教、Gymnasium Pendulum-v1 5 种子对照
v8.1–v9     RTX 5070 真实硅片：4Hz 灰箱辨识 + 135s 不可逆三阶段闭环
v9.2–0c     诚实证伪与修尺子：弃 pickle 转 JSON/CSV；0b 退役僵尸 Law#0；0c 因果残差惊奇补单律 OOD 盲区
v10–v10.4   连续可滑动流形封箱：RTP Delta-Physics + 主干秒回 + 光学锁流拒答 + 坐标优化（TB2 5/5 PASS）
TB1 R1/R2   真硅片前两轮预注册：3/5 PASS → 3/6 PASS 3/6 FALSIFIED；MatchedMargin 与底盘漂移负偏解锁教训
v10.5       统一双台架 axiomshift_core：共享核心 + 2 适配器 + 零标签 AST 审计 + 永久 FSM 铁律
TB1 R3      97 摊平常数全量审计 + ±30% OAT 筛出 4 旋钮；冷启动 3/6 PASS 3/6 FALSIFIED，抓出噪声尺度病根
TB1 R4      解耦 t_hf_scale/p_hf_scale + 物理外推 2 帧 FSM；22 零标签 dev 冻 4 旋钮，seeds 9000+ 6/6 PASS
统一核心    合并 R4 至 axiomshift_core（observe_physics_frame + 97 常数审计 + 1e-6 精确复现）
TB1 v4.1    手动散热退化先冻后采：commit e3cbf0d 提前 31h 预注册 6/6 SHA-256，9 条真机 CSV 全量归档；3/4 PASS 1/4 FALSIFIED（G2a↓ 追踪 0/8 证伪、Persistence 5s MAE 最优、采集顺序混杂）
```

---

## 7. Quick Start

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

# TB1 Round 3 常数全量分类审计（97 flattened entries -> 23 A / 36 B / 29 C / 9 D）
cd v10_5_rtx5070_bridge_testbed && python r3_constants_audit.py && cd ..

# TB1 Round 3 ±30% OAT 敏感性扫描与稀疏筛选（17 dev traces -> 4 learned knobs）
cd v10_5_rtx5070_bridge_testbed && python tb1_r3_sensitivity.py && cd ..

# TB1 Round 4 稀疏元学习冻结 + 20 条 seeds 9000+ 全新封存评测（6/6 PASS；需已采集 data_r4 CSV）
cd v10_5_rtx5070_bridge_testbed && python tb1_r4_meta_train.py && python tb1_r4_benchmark.py && cd ..

# TB1 v4.1 手动散热退化预注册（6 个冻结文件 SHA-256 已随独立 commit e3cbf0d 公开留痕）
# 采集脚本仅供审计复现流程；9 条 seeds 9600+ 真机 CSV 与 manifest 已归档于 data_manual_cooling/
cd v10_5_rtx5070_bridge_testbed && python collect_tb1_manual_cooling.py && cd ..

# 手动散热退化一次性封存评测（3/4 PASS, 1/4 FALSIFIED；重跑会覆盖已归档 sealed_raw.json，核验请直接读封存 JSON）
cd v10_5_rtx5070_bridge_testbed && python tb1_manual_cooling_benchmark.py && cd ..
```

---

## 8. Repo Tree

```text
AxiomShift/
├── axiomshift_core/                       # [v10.5] 统一双台架核心（clone 后直接运行）
│   ├── run_unified_axiomshift.py          # 唯一入口：一次跑完 TB1 + TB2
│   ├── core_manifold.py                   # 共享三件套 + R4 物理推演永久拒答 FSM + 85 项顶层人声明常数（摊平 97 项 A/B/C/D）
│   ├── adapter_gpu_rtx5070.py             # TB1 适配器（合并 R4 统一核心 + 冻结 4 旋钮 SHA-256 + 精确复现 + CEM-MPC）
│   └── adapter_rtp_3zone.py               # TB2 适配器（预注册 v10.4 本体 + SHA 校验）
├── v10_5_rtx5070_bridge_testbed/          # TB1 真硅片四轮 + v4.1 手动散热退化数据、预注册协议、脚本与图表
│   ├── r3_constants_audit.py              # 97 摊平常数全量审计（A/B/C/D）
│   ├── tb1_r3_engine.py, tb1_r3_sensitivity.py, tb1_r3_meta_train.py, collect_tb1_r3_auto.py, tb1_r3_benchmark.py
│   ├── tb1_r4_engine.py, tb1_r4_meta_train.py, collect_tb1_r4_auto.py, tb1_r4_benchmark.py
│   ├── collect_tb1_manual_cooling.py, tb1_manual_cooling_benchmark.py, tb1_manual_cooling_preregistration.json
│   ├── tb1_preregistration.json, tb1_r2_preregistration.json, tb1_r3_preregistration.json, tb1_r4_preregistration.json
│   ├── data/, data_r2/, data_r3/, data_r4/  # 各轮 dev + 标称标定 + 全新封存轨迹 CSV 与 manifest
│   ├── data_manual_cooling/                 # v4.1 已归档：9 条原始 CSV（calib_manual_nominal + air_m_test_01..04 + sil_m_test_01..04）+ manifest
│   └── results/
│       ├── r3_constants_classification.json, tb1_r3_sensitivity_scan.json, tb1_r3_sensitivity_scan.png
│       ├── tb1_r3_frozen_params.json, tb1_r3_sealed_test_raw.json, tb1_r3_summary.png
│       ├── tb1_r4_frozen_params.json, tb1_r4_sealed_test_raw.json, tb1_r4_summary.png
│       ├── tb1_manual_cooling_sealed_raw.json, tb1_manual_cooling_summary.png  # v4.1 已封存（3/4 PASS, 1/4 FALSIFIED）
│       └── tb1_r2_sealed_test_raw.json, tb1_r2_summary.png, tb1_v10_5_sealed_test_raw.json, tb1_rtx5070_summary.png
├── v10_rtp_continuous_stream/             # TB2 300mm 三区 RTP 仿真器、阶段 0 尺子、v10.4 封存数据
│   └── results/rtp_v10_4_sealed_test_raw.json, v10_4_rtp_summary.png
├── v9_real_rtx5070_stream/                # v8.1 灰箱辨识 + v9 135s 不可逆闭环
├── v6_gymnasium_world_model/              # 官方 Gymnasium Pendulum-v1 5 种子对照
├── v5_chiplet_world_model/ · v4_world_model/ · v3_4_cognitive_core/
├── experiments/                           # v2 → v8 核心机理演进精选脚本与实测图
├── docs/                                  # 仅保留完整实验报告（v1至v4世界模型全记录）.docx
└── requirements.txt
```
