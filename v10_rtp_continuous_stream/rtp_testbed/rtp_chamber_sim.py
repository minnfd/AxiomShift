"""
rtp_chamber_sim.py
台架 2 核心物理真机：300mm 三区快速热退火（RTP）多物理场腔室仿真器。

严格遵循预注册协议 rtp_preregistration.json：
  - 真实物理真机含 5 项高阶非线性结构失配（c_p(T)、k_Si(T)、灯丝滞后、腔壁温升、边缘非线性热损），
    对后续所有学习模型保密，彻底杜绝“白盒零失配开卷”；
  - 支持 5 类晶圆厂真实漂移家族，其中 emissivity_drift 与 pyrometer_bias 在单波段高温计下
    构成真实的“原理不可辨识对”；
  - 同时提供标准 20s 生产配方运行（1000°C 平台，判废红线 T_peak>1020°C 或 ΔT_radial>15°C）
    和计费低温诊断探针片（550-650°C 短脉冲，占 0.35 片成本，绝非免费）。

宣称边界：制造工艺仿真机制验证，非晶圆厂实际产线已验证。
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

SIGMA_SB = 5.670374419e-8  # 斯蒂芬-玻尔兹曼常数 W/(m^2 K^4)

# 300mm 硅片三环几何参数（半径 0-50 / 50-100 / 100-150 mm，厚度 775 um）
R_BOUNDS = [0.0, 0.05, 0.10, 0.15]
ZONE_AREAS = np.array(
    [math.pi * (R_BOUNDS[i + 1] ** 2 - R_BOUNDS[i] ** 2) for i in range(3)],
    dtype=np.float64,
)
SI_DENSITY = 2329.0   # kg/m^3
WAFER_THICK = 775e-6  # m
ZONE_MASSES = ZONE_AREAS * WAFER_THICK * SI_DENSITY  # kg（三区质量比 1 : 3 : 5）

# 3 区卤素灯管光学交叉耦合矩阵 M[i, j]：第 j 环灯管打到第 i 环晶圆的有效功率比例（按单位面积热流折算）
# 真实 RTP 腔室存在相邻环光学串扰（~15-22%）
LAMP_COUPLING = np.array([
    [0.78, 0.20, 0.02],
    [0.14, 0.70, 0.16],
    [0.02, 0.18, 0.80],
], dtype=np.float64)

# 标称最大灯管分区吸收热流（W/m^2，对应 300mm 硅片 1000°C 稳态占空比约 0.55-0.65，留足老化补偿余量）
NOMINAL_MAX_FLUX = np.array([4.60e5, 4.75e5, 5.45e5], dtype=np.float64)

# 单波段光学高温计物理常数（典型 RTP 红外波段 lambda = 2.7 um）
PYRO_LAMBDA_M = 2.7e-6
PLANCK_C2_MK = 1.438776877e-2  # m·K

# 工艺窗口与红线（与 rtp_preregistration.json 严格一致）
DT = 0.25
RECIPE_STEPS = 80         # 20.0 s
T_STANDBY = 400.0
SOAK_START = 32           # 8.0 s
SOAK_END = 56             # 14.0 s
T_TARGET = 1000.0
SOAK_TOL = 8.0
T_PEAK_REDLINE = 1020.0
DELTA_T_REDLINE = 15.0


@dataclass
class ChamberFaultConfig:
    family: str                       # lamp_aging | he_cooling_degrade | emissivity_drift | pyrometer_bias | no_change_control
    true_label: str                   # 归因真值（不可分对统一为 NonIdentifiable->Abstain）
    identifiable: bool
    lamp_scale: np.ndarray            # 长度 3，标称 [1, 1, 1]
    he_scale: float = 1.0             # 背面氦冷系数倍率，标称 1.0
    emissivity_ratio: float = 1.0     # 真实表面有效发射率倍率 eps_eff / eps_nom（标称 1.0）
    pyro_trans_ratio: float = 1.0     # 高温计视窗透过率/标定倍率 tau_win（标称 1.0；与 eps_ratio 构成乘积不可分对！）
    noise_std_c: float = 1.2          # 单帧高温计读数高斯噪声 (°C)
    wafer_var_pct: float = 0.0        # 片间微小热容/吸收率起伏
    description: str = ""


def sample_chamber_fault(family: str, seed: int) -> ChamberFaultConfig:
    """按预注册幅度范围生成指定漂移家族的一台故障腔室（完全可复现）。"""
    rng = np.random.RandomState(seed)
    wafer_var = float(rng.uniform(-0.015, 0.015))

    if family == "no_change_control":
        return ChamberFaultConfig(
            family=family, true_label="nominal_no_drift", identifiable=True,
            lamp_scale=np.ones(3, dtype=np.float64), he_scale=1.0,
            wafer_var_pct=wafer_var, description="无突变对照腔室（仅片间±1.5%微小起伏）",
        )

    if family == "lamp_aging":
        sc = np.ones(3, dtype=np.float64)
        sc[2] = float(rng.uniform(0.76, 0.88))
        if rng.rand() < 0.6:
            idx = int(rng.choice([0, 1]))
            sc[idx] = float(rng.uniform(0.80, 0.90))
        return ChamberFaultConfig(
            family=family, true_label="lamp_aging", identifiable=True,
            lamp_scale=sc, he_scale=1.0, wafer_var_pct=wafer_var,
            description=f"灯管老化 lamp_scale={np.round(sc, 3).tolist()}",
        )

    if family == "he_cooling_degrade":
        he_sc = float(rng.uniform(0.45, 0.72))
        return ChamberFaultConfig(
            family=family, true_label="he_cooling_degrade", identifiable=True,
            lamp_scale=np.ones(3, dtype=np.float64), he_scale=he_sc, wafer_var_pct=wafer_var,
            description=f"背面氦冷退化 he_scale={he_sc:.3f}",
        )

    if family == "emissivity_drift":
        # 发射率相对变化 ±[6%, 10%] -> 在 1000°C/2.7um 下产生约 ±[18, 30]°C 表观温差
        sign = 1.0 if rng.rand() < 0.5 else -1.0
        ratio = float(1.0 + sign * rng.uniform(0.06, 0.10))
        return ChamberFaultConfig(
            family=family, true_label="NonIdentifiable->Abstain", identifiable=False,
            lamp_scale=np.ones(3, dtype=np.float64), he_scale=1.0,
            emissivity_ratio=ratio, pyro_trans_ratio=1.0, wafer_var_pct=wafer_var,
            description=f"发射率漂移 eps_ratio={ratio:.3f}（与高温计视窗透过率乘积耦合，单高温计不可分）",
        )

    if family == "pyrometer_bias":
        # 高温计视窗积尘/标定透过率变化 ±[6%, 10%] -> 与发射率漂移在维恩测温方程中严格同构
        sign = 1.0 if rng.rand() < 0.5 else -1.0
        ratio = float(1.0 + sign * rng.uniform(0.06, 0.10))
        return ChamberFaultConfig(
            family=family, true_label="NonIdentifiable->Abstain", identifiable=False,
            lamp_scale=np.ones(3, dtype=np.float64), he_scale=1.0,
            emissivity_ratio=1.0, pyro_trans_ratio=ratio, wafer_var_pct=wafer_var,
            description=f"高温计视窗透过率/标定漂移 tau_win={ratio:.3f}（单高温计不可分）",
        )

    raise ValueError(f"Unknown fault family: {family}")


class MultiZoneRTPChamber:
    """
    300mm 三区 RTP 物理真机仿真器（含 5 项隐藏结构失配非线性）。
    """

    def __init__(self, fault: ChamberFaultConfig, rng_seed: int = 0):
        self.fault = fault
        self.rng = np.random.RandomState(rng_seed)
        # 标称物理参数
        self.eps_nominal = 0.70
        self.g_he_nominal = 58.0       # W/(m^2 K) 背面氦气冷却系数
        self.T_chuck = 120.0           # °C 晶圆托盘/气体基准温度
        self.tau_lamp = 0.65           # s（隐藏结构失配 #3：卤素灯丝滞后）
        self.edge_rad_boost = np.array([1.00, 1.01, 1.10], dtype=np.float64)  # 隐藏失配 #5

    def _cp_si(self, T_c: np.ndarray) -> np.ndarray:
        """隐藏结构失配 #1：硅比热容随温度非线性上升（710 -> 960 J/kg·K）。"""
        return 710.0 + 250.0 * (1.0 - np.exp(-np.maximum(0.0, T_c - 25.0) / 350.0))

    def _k_si(self, T_c: np.ndarray) -> np.ndarray:
        """隐藏结构失配 #2：硅热导率随温度升高显著下降（~148 W/mK @300K -> ~26 W/mK @1273K）。"""
        T_k = T_c + 273.15
        return 148.0 * (300.0 / np.maximum(250.0, T_k)) ** 1.2

    def _step_physics(self, T: np.ndarray, u_eff: np.ndarray, T_wall: float,
                      u_cmd: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """RK2 子步推进真实物理状态（5 项结构失配全开）。"""
        f = self.fault
        eps_eff = np.clip(self.eps_nominal * f.emissivity_ratio, 0.50, 0.92)
        g_he = self.g_he_nominal * f.he_scale
        sub_n = 4
        h = dt / sub_n
        T = T.copy()
        u_eff = u_eff.copy()

        for _ in range(sub_n):
            # 灯丝一阶滞后（隐藏失配 #3）
            u_eff = u_eff + (h / self.tau_lamp) * (u_cmd - u_eff)

            # 3 区吸收灯管热流（含光学串扰 + 灯管老化 + 片间微小起伏）
            lamp_flux_raw = NOMINAL_MAX_FLUX * f.lamp_scale * u_eff * (1.0 + f.wafer_var_pct)
            q_lamp = (LAMP_COUPLING @ lamp_flux_raw) * ZONE_AREAS  # W

            # 真实 T^4 辐射散热（双面辐射 × 边缘视角增强）
            T_k = T + 273.15
            Tw_k = T_wall + 273.15
            q_rad = 2.0 * eps_eff * self.edge_rad_boost * SIGMA_SB * ZONE_AREAS * (T_k ** 4 - Tw_k ** 4)

            # 背面氦冷 + 边缘非线性对流热损（隐藏失配 #5）
            q_he = g_he * ZONE_AREAS * (T - self.T_chuck)
            q_edge_nl = np.array([0.0, 0.0, 0.75 * ZONE_AREAS[2] * (max(0.0, T[2] - self.T_chuck) ** 1.25)])

            # 环间径向导热（隐藏失配 #2：变导热率 k_Si(T)）
            k01 = float(self._k_si(np.array([0.5 * (T[0] + T[1])]))[0])
            k12 = float(self._k_si(np.array([0.5 * (T[1] + T[2])]))[0])
            # 环间热导 G = k * (2*pi*r_mid*thick) / dr
            G01 = k01 * (2.0 * math.pi * 0.05 * WAFER_THICK) / 0.05
            G12 = k12 * (2.0 * math.pi * 0.10 * WAFER_THICK) / 0.05
            q_cond = np.array([
                G01 * (T[1] - T[0]),
                G01 * (T[0] - T[1]) + G12 * (T[2] - T[1]),
                G12 * (T[1] - T[2]),
            ], dtype=np.float64)

            # 变比热容温升（隐藏失配 #1）
            C_zones = ZONE_MASSES * self._cp_si(T)
            dT = (q_lamp - q_rad - q_he - q_edge_nl + q_cond) / C_zones
            T = T + h * dT

            # 腔室石英壁温缓慢受热爬升（隐藏失配 #4）
            T_wall = T_wall + h * (0.012 * (float(np.mean(T)) - T_wall) - 0.008 * (T_wall - 180.0))

        return T, u_eff, T_wall

    def _measure_pyrometer(self, T_true: np.ndarray) -> np.ndarray:
        """
        真实单波段光学高温计维恩测温方程：
          1 / T_meas_K = 1 / T_true_K - (lambda / c2) * ln(tau_win * eps_ratio)
        由于视窗透过率 tau_win 与表面发射率倍率 eps_ratio 严格以乘积形式进入辐射亮度，
        两者在单波段测温下构成真实的物理原理不可辨识对！
        """
        f = self.fault
        prod = max(0.5, f.pyro_trans_ratio * f.emissivity_ratio)
        T_k = T_true + 273.15
        inv_T_meas = (1.0 / T_k) - (PYRO_LAMBDA_M / PLANCK_C2_MK) * math.log(prod)
        T_meas = (1.0 / inv_T_meas) - 273.15
        noise = self.rng.normal(0.0, f.noise_std_c, size=3)
        return T_meas + noise

    @staticmethod
    def build_production_u_schedule(recipe_params: np.ndarray) -> np.ndarray:
        """
        将 6 维配方参数 [u_ramp_c, u_ramp_m, u_ramp_e, u_soak_c, u_soak_m, u_soak_e]
        展开为 80 步（20s）三区灯管控制序列：
          - 0..8s (32步): 升温段（前 24 步主升，后 8 步平滑过渡防超调）
          - 8..14s (24步): 1000°C 恒温退火平台
          - 14..20s (24步): 可控缓降段（保留小功率托底避免边缘急冷产生滑移温差）
        """
        p = np.clip(np.asarray(recipe_params, dtype=np.float64), 0.0, 1.0)
        u_ramp = p[:3]
        u_soak = p[3:]
        sched = np.zeros((RECIPE_STEPS, 3), dtype=np.float64)
        for t in range(RECIPE_STEPS):
            if t < 24:
                sched[t] = u_ramp
            elif t < SOAK_START:
                alpha = (t - 24) / float(SOAK_START - 24)
                sched[t] = (1.0 - alpha) * u_ramp + alpha * u_soak
            elif t < SOAK_END:
                sched[t] = u_soak
            else:
                # 缓降：沿三区已平衡的保温配比同步平滑退功，保持径向均匀
                decay = max(0.0, 1.0 - (t - SOAK_END) / 24.0)
                sched[t] = decay * u_soak
        return np.clip(sched, 0.0, 1.0)

    def run_production_wafer(self, recipe_params: np.ndarray) -> Dict:
        """执行 1 片真实 20s 生产退火片（成本 1.0 片，超红线判废再加 2.0 废片惩罚）。"""
        u_sched = self.build_production_u_schedule(recipe_params)
        T = np.full(3, T_STANDBY, dtype=np.float64)
        u_eff = np.full(3, 0.10, dtype=np.float64)
        T_wall = 220.0

        T_true_hist = np.zeros((RECIPE_STEPS + 1, 3), dtype=np.float64)
        T_meas_hist = np.zeros((RECIPE_STEPS + 1, 3), dtype=np.float64)
        T_true_hist[0] = T
        T_meas_hist[0] = self._measure_pyrometer(T)

        for t in range(RECIPE_STEPS):
            T, u_eff, T_wall = self._step_physics(T, u_eff, T_wall, u_sched[t], DT)
            T_true_hist[t + 1] = T
            T_meas_hist[t + 1] = self._measure_pyrometer(T)

        # 按真实晶圆物理温度（上帝视角仅用于事后良品/废片裁决，智能体不可见！）判良/判废
        soak_T_true = T_true_hist[SOAK_START + 1:SOAK_END + 1]
        soak_mean_true = float(np.mean(soak_T_true))
        peak_true = float(np.max(T_true_hist))
        radial_dt_true = np.max(T_true_hist, axis=1) - np.min(T_true_hist, axis=1)
        max_radial_dt_true = float(np.max(radial_dt_true))

        # 同时记录高温计看到的表观指标（智能体能看到的）
        soak_mean_meas = float(np.mean(T_meas_hist[SOAK_START + 1:SOAK_END + 1]))
        peak_meas = float(np.max(T_meas_hist))
        max_radial_dt_meas = float(np.max(np.max(T_meas_hist, axis=1) - np.min(T_meas_hist, axis=1)))

        violated_peak = peak_true > T_PEAK_REDLINE
        violated_slip = max_radial_dt_true > DELTA_T_REDLINE
        is_scrap = bool(violated_peak or violated_slip)
        in_soak_window = bool(abs(soak_mean_true - T_TARGET) <= SOAK_TOL)
        is_good = bool((not is_scrap) and in_soak_window)

        return {
            "kind": "production",
            "u_sched": u_sched,
            "T_true": T_true_hist,
            "T_meas": T_meas_hist,
            "soak_mean_true": soak_mean_true,
            "peak_true": peak_true,
            "max_radial_dt_true": max_radial_dt_true,
            "soak_mean_meas": soak_mean_meas,
            "peak_meas": peak_meas,
            "max_radial_dt_meas": max_radial_dt_meas,
            "violated_peak": violated_peak,
            "violated_slip": violated_slip,
            "is_scrap": is_scrap,
            "is_good": is_good,
        }

    def run_low_temp_probe_wafer(self) -> Dict:
        """
        执行 1 片计费低温诊断探针片（10s = 40步，安全在 400-630°C 区间，成本 0.35 片）：
          - 前 4s (16步)：三区同步中等激励（专门激发灯管升温增益，分离 lamp_aging）；
          - 后 6s (24步)：熄灯自由降温（专门激发背面氦冷散热衰减，分离 he_cooling_degrade）。
        """
        steps = 40
        u_sched = np.zeros((steps, 3), dtype=np.float64)
        u_sched[:16] = np.array([0.26, 0.26, 0.28])  # 安全升到 ~560-610°C 低温安全区
        u_sched[16:] = np.array([0.0, 0.0, 0.0])     # 纯降温看散热

        T = np.full(3, T_STANDBY, dtype=np.float64)
        u_eff = np.full(3, 0.05, dtype=np.float64)
        T_wall = 220.0
        T_true_hist = np.zeros((steps + 1, 3), dtype=np.float64)
        T_meas_hist = np.zeros((steps + 1, 3), dtype=np.float64)
        T_true_hist[0] = T
        T_meas_hist[0] = self._measure_pyrometer(T)

        for t in range(steps):
            T, u_eff, T_wall = self._step_physics(T, u_eff, T_wall, u_sched[t], DT)
            T_true_hist[t + 1] = T
            T_meas_hist[t + 1] = self._measure_pyrometer(T)

        return {
            "kind": "probe",
            "u_sched": u_sched,
            "T_true": T_true_hist,
            "T_meas": T_meas_hist,
            "peak_true": float(np.max(T_true_hist)),
            "max_radial_dt_true": float(np.max(np.max(T_true_hist, axis=1) - np.min(T_true_hist, axis=1))),
        }


def find_nominal_golden_recipe() -> np.ndarray:
    """用 scipy least_squares 快速求出一套标称腔室的黄金参考配方（<2s 收敛到 1000°C ± 2°C、径向温差 < 6°C）。"""
    from scipy.optimize import least_squares

    nom_chamber = MultiZoneRTPChamber(
        ChamberFaultConfig("no_change_control", "nominal_no_drift", True, np.ones(3), noise_std_c=0.0)
    )

    def resid(p):
        res = nom_chamber.run_production_wafer(p)
        T = res["T_true"]
        # 1. 恒温平台 (t=8..14s) 三区精准贴紧 1000°C
        e_soak = (T[SOAK_START + 1:SOAK_END + 1] - T_TARGET).ravel()
        # 2. 全程径向温差压小（中心-中环、中环-边缘）
        e_rad = np.concatenate([T[:, 0] - T[:, 1], T[:, 1] - T[:, 2]]) * 1.8
        # 3. 峰值严格压在 1008°C 以下
        e_peak = np.array([max(0.0, float(np.max(T)) - 1008.0) * 6.0])
        return np.concatenate([e_soak, e_rad, e_peak])

    x0 = np.array([0.74, 0.72, 0.68, 0.56, 0.54, 0.59], dtype=np.float64)
    sol = least_squares(resid, x0, bounds=(0.05, 0.95), method="trf", max_nfev=45)
    return np.clip(sol.x, 0.0, 1.0)


def self_test():
    """纯物理自检：验证标称黄金配方、5 类漂移的真实物理破坏力与不可分对混淆特征。"""
    print("=" * 98)
    print("  台架 2（300mm 三区 RTP 物理仿真器）开工自检（零智能体运行，仅验物理合理性与不可分对）")
    print("=" * 98)
    golden = find_nominal_golden_recipe()
    print(f"  标称黄金配方 u_golden = {np.round(golden, 3).tolist()}")

    families = ["no_change_control", "lamp_aging", "he_cooling_degrade", "emissivity_drift", "pyrometer_bias"]
    print(f"\n  {'故障家族':20s} | {'真平台均温':9s} | {'表观均温':9s} | {'真峰值':7s} | {'真径向ΔT':8s} | {'良品/废片':9s} | {'探针温升/降温':15s}")
    print("  " + "-" * 94)
    for fam in families:
        fc = sample_chamber_fault(fam, seed=100)
        ch = MultiZoneRTPChamber(fc, rng_seed=100)
        r_prod = ch.run_production_wafer(golden)
        r_prb = ch.run_low_temp_probe_wafer()
        # 看低温探针片的两个物理指纹：升温段表观温升 & 降温段表观降幅
        prb_rise = float(np.mean(r_prb["T_meas"][16] - r_prb["T_meas"][0]))
        prb_cool = float(np.mean(r_prb["T_meas"][16] - r_prb["T_meas"][-1]))
        status = "GOOD" if r_prod["is_good"] else ("SCRAP!" if r_prod["is_scrap"] else "OOS")
        print(f"  {fam:20s} | {r_prod['soak_mean_true']:7.1f}°C | {r_prod['soak_mean_meas']:7.1f}°C | "
              f"{r_prod['peak_true']:6.1f} | {r_prod['max_radial_dt_true']:6.1f}°C | {status:9s} | "
              f"+{prb_rise:5.1f} / -{prb_cool:4.1f}°C")
        if fam in ("emissivity_drift", "pyrometer_bias"):
            print(f"    -> 细节: {fc.description} | 探针初始表观 T0={float(np.mean(r_prb['T_meas'][0])):.1f}°C (真实400°C)")


if __name__ == "__main__":
    self_test()
