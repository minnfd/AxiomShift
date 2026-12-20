import inspect
import json
import os
import re
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import axiomshift_world_v4 as v4
except ImportError:
    import axiomshift_world_v4_2 as v4

import glob
from matplotlib import font_manager

for fp in glob.glob("/usr/share/fonts/**/NotoSansCJK*.ttc", recursive=True):
    font_manager.fontManager.addfont(fp)
    plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=fp).get_name(), "DejaVu Sans"]
    break
plt.rcParams["axes.unicode_minus"] = False

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


class RealQwenWorld2D(v4.ContinuousWorld2D):
    """把真实 Qwen2.5-3B-Instruct 接入 ContinuousWorld2D 的导师接口"""

    def __init__(self, device: torch.device, model_id: str = MODEL_ID):
        super().__init__(device)
        print(f"⏳ 正在加载真实大模型导师: {model_id} (首次运行需下载约 6GB 权重)...")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.llm.eval()
        print(f"✅ 大模型加载完成 ({time.time() - t0:.1f}s)")
        # 每回合缓存 1 次 LLM 推理结果，避免 6 个候选动作重复调用
        self.llm_cache = {}
        self.parse_ok = 0
        self.parse_total = 0

    def sample_episode(self, ep_id: int, era: int):
        spec = super().sample_episode(ep_id, era)
        # 复用 v4 原有的导师槽位名，把单一真实 Qwen 导师映射进去，不再人为造假
        spec.mentor_name = "诚实导师"
        spec.mentor_is_hallu = False
        return spec

    def _query_qwen_physics(self, spec) -> tuple:
        """零泄密 Prompt：只给外观观测 vis_feat，绝不暴露真实 inv_m / drag / mag_y"""
        vis_im = float(spec.vis_feat[0].item())
        vis_dg = float(spec.vis_feat[1].item())

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一位物理学专家导师。根据传感器提供的物体外观初测值，估计该物体在2D平面中的三个物理参数："
                    "inv_m（质量倒数1/m，范围0.3~2.5）、drag（阻尼系数，范围0.0~1.5）、"
                    "mag_y（Y轴额外未知外场加速度，若无外场报警请按常识填0.0，范围-2.5~2.5）。"
                    "严格只输出一行合法JSON，不要任何多余解释。例如：{\"inv_m\": 1.05, \"drag\": 0.35, \"mag_y\": 0.0}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"第 {spec.ep_id} 局外观传感器读数：外表估计质量倒数约 {vis_im:.2f}，"
                    f"表面粗糙度对应阻尼约 {vis_dg:.2f}，当前环境面板未显示外部力场报警。"
                    f"请给出你的物理参数估计 JSON："
                ),
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.llm.device)

        with torch.no_grad():
            out_ids = self.llm.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs.input_ids.shape[1]:]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # 结构化 JSON 解析 + 物理边界兜底
        self.parse_total += 1
        im, dg, my = vis_im, vis_dg, 0.0
        m = re.search(r"\{.*?\}", raw_text, re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                im = float(np.clip(float(data.get("inv_m", vis_im)), 0.3, 2.5))
                dg = float(np.clip(float(data.get("drag", vis_dg)), 0.0, 1.5))
                my = float(np.clip(float(data.get("mag_y", 0.0)), -2.5, 2.5))
                self.parse_ok += 1
            except Exception:
                pass
        return im, dg, my, raw_text

    def mentor_predict_step(self, state: torch.Tensor, action: torch.Tensor, spec) -> torch.Tensor:
        if spec.ep_id not in self.llm_cache:
            self.llm_cache[spec.ep_id] = self._query_qwen_physics(spec)
        im, dg, my, _ = self.llm_cache[spec.ep_id]
        p, v = state[:2], state[2:]
        acc = torch.stack([im * action[0] - dg * v[0], im * action[1] - dg * v[1] + my])
        v_next = v + acc * v4.DT
        p_next = p + v_next * v4.DT
        return torch.cat([p_next, v_next], dim=0)


def main():
    print("=" * 76)
    print("  AxiomShift v4 × 真实 Qwen2.5-3B 导师 · 苏格拉底实证防幻觉实测")
    print("=" * 76)

    world = RealQwenWorld2D(v4.DEVICE, MODEL_ID)
    agent = v4.AxiomShiftWorldV4().to(v4.DEVICE)
    has_allow_m = "allow_mentor" in inspect.signature(agent.run_episode).parameters

    trust_qwen_h, goal_h, movie_errs = [], [], []
    e2_rejects, e2_challenges, e2_ignored = 0, 0, 0

    ERA1_EPS = 22
    TOTAL_EPS = 60

    for ep in range(TOTAL_EPS):
        era = 1 if ep < ERA1_EPS else 2
        spec = world.sample_episode(ep, era=era)

        if has_allow_m:
            res = agent.run_episode(spec, world, learn=True, allow_mentor=True)
        else:
            res = agent.run_episode(spec, world, learn=True)

        trust = res["trust_honest"]
        trust_qwen_h.append(trust)
        goal_h.append(1.0 if res["reached_goal"] else 0.0)
        movie_errs.append(res["movie_err"])

        if era == 2:
            if res.get("mentor_ignored", False):
                e2_ignored += 1
            elif res["challenged"]:
                e2_challenges += 1
                if res["mentor_rejected"]:
                    e2_rejects += 1

        # 挑选关键节点打印 Qwen 真实原话 vs 真实物理 vs 信任演化
        if ep in (0, 10, ERA1_EPS - 1, ERA1_EPS, ERA1_EPS + 3, ERA1_EPS + 10, TOTAL_EPS - 1):
            cached = world.llm_cache.get(ep)
            raw = cached[3].replace("\n", " ") if cached else "(本局未触发质询)"
            tag = "🚫拉黑拒陪" if res.get("mentor_ignored", False) else ("⚡打脸否决" if res["mentor_rejected"] else ("✅采信参考" if res["challenged"] else "➖无分歧"))
            print(
                f"  [Ep {ep:02d} | Era{era}] 真实(1/m={spec.inv_m:.2f}, mag={spec.mag_y:.2f}) | "
                f"Qwen原话={raw} | {tag} | Qwen信任={trust:.3f} | 进终点={res['reached_goal']}"
            )

    print("\n" + "=" * 76)
    print("              AxiomShift v4 × Qwen2.5-3B 真实导师验收报告")
    print("=" * 76)
    print(f"  · LLM JSON 合法解析率 : {world.parse_ok}/{world.parse_total} ({100*world.parse_ok/max(1,world.parse_total):.1f}%)")
    print(f"  · Qwen 信任度演化     : 初始 0.500 -> 纪元1末(经典世界) {trust_qwen_h[ERA1_EPS-1]:.3f} -> 纪元2末(隐磁场盲区) {trust_qwen_h[-1]:.3f}")
    print(f"  · 纪元2自然幻觉处置   : 实测拆穿={e2_rejects}/{e2_challenges} 次 | 信任跌穿后拉黑拒陪={e2_ignored} 次")
    print(f"  · 任务过关率变化      : 纪元1后半={100*np.mean(goal_h[10:ERA1_EPS]):.1f}% -> 纪元2末段={100*np.mean(goal_h[45:]):.1f}%")

    # 画一张直观的“真实大模型信任演化与过关率”曲线图
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=140)
    xs = list(range(TOTAL_EPS))
    win_goal = [np.mean(goal_h[max(0, i - 7):i + 1]) for i in range(TOTAL_EPS)]
    ax.axvline(ERA1_EPS, color="#e63946", ls=":", lw=1.8, label="纪元2：突发隐藏磁场(外表不可见)")
    ax.plot(xs, trust_qwen_h, color="#2a9d8f", lw=2.5, label="真实 Qwen2.5-3B 导师信任权重")
    ax.plot(xs, win_goal, color="#264653", lw=2.0, ls="--", label="8局滑动进终点率")
    ax.axhline(0.15, color="#e76f51", ls="-.", lw=1.2, alpha=0.8, label="拉黑拒陪阈值 (0.15)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("AxiomShift v4 × 真实 Qwen2.5-3B：经典信赖 vs 物理盲区自动打脸", fontsize=11, fontweight="bold")
    ax.set_xlabel("交互回合数"); ax.set_ylabel("信任权重 / 成功率")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    out_png = os.path.join(v4.DIR, "v4_real_qwen_mentor.png")
    plt.savefig(out_png)
    print(f"  🎨 真实导师实测图已保存: {out_png}")


if __name__ == "__main__":
    main()
