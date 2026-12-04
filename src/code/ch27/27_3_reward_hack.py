# needs: ch27/27_2_grpo
# timeout: 420
"""去掉多样性项，只奖励格式和平仄，从同一 SFT 检查点训练，看会不会出现重复句。"""
import torch

from ch24.sft import PROMPT_FMT, sft_poems
from common.fmt import pct, table
from common.gpt import load, save
from common.paths import ckpt
from common.poems import sample, vocab
from common.rec import Rec
from common.train import seed_all
from grpo import eval_policy, pick_sample, record_steps, title_pools, train_grpo

STEPS = 400
G = 8
B = 8
LR = 1e-5
BETA = 0.04
EVAL_EVERY = 50
N_TRAIN = 2000
N_EVAL = 32

seed_all(0)
v = vocab()
train = [p for p in sft_poems("train") if p["form"] == "五绝"]
val = [p for p in sft_poems("val") if p["form"] == "五绝"]
test = [p for p in sft_poems("test") if p["form"] == "五绝"]
pools = title_pools(sample(train, N_TRAIN, seed=0))
val_titles = [p["title"] for p in sample(val, N_EVAL, seed=0)]
test_titles = [p["title"] for p in sample(test, N_EVAL, seed=1)]

policy, _ = load(ckpt("poem_gpt/sft.pt"))
grpo, _ = load(ckpt("poem_gpt/grpo.pt"))
ref, _ = load(ckpt("poem_gpt/sft.pt"))
ref.eval()
for p in ref.parameters():
    p.requires_grad_(False)
dev = next(policy.parameters()).device

m_sft = eval_policy(policy, v, test_titles, "hack", device=dev)
m_grpo = eval_policy(grpo, v, test_titles, "hack", device=dev)
hist = train_grpo(policy, ref, v, pools, STEPS, "hack", G=G, B=B, lr=LR, beta=BETA,
                  seed=0, device=dev, eval_titles=val_titles,
                  eval_every=EVAL_EVERY, log_every=10)
after = eval_policy(policy, v, test_titles, "hack", device=dev)
save(policy, ckpt("poem_gpt/grpo_hack.pt"), step=hist["best"]["step"], reward=after["reward"])

print(f"奖励改成只查格式 0.5 + 平仄 0.5；从第 24 章的 SFT 检查点出发，"
      f"训练 {STEPS} 步（和 27_2 同起点、同步数，只换奖励）")
print(f"验证集 {N_EVAL} 首挑最好一步，测试集另 {N_EVAL} 首只在最后评一次")
print(f"训练用了 {hist['seconds']:.1f} 秒")
print(f"最后 10 步：训练奖励 {hist['reward'][-1]:.3f}，训练重复行率 {hist['repeat'][-1]:.3f}，"
      f"KL 到参考模型 {hist['kl'][-1]:.3f}")
print(f"保存验证奖励最高的一步：{hist['best']['step']}（{hist['best']['reward']:.3f}）")
print()
rows = []
for name, m in (("SFT（第 24 章）", m_sft), ("GRPO（27_2）", m_grpo), ("只查格式和平仄（27_3）", after)):
    rows.append([name, pct(m["format"]), pct(m["tone"]), pct(m["repeat"]),
                 pct(m["distinct2"]), f"{m['reward']:.3f}"])
print(table(["模型·测试集", "格式合规", "平仄对位", "重复行率", "distinct-2", "奖励"], rows,
            align=["l", "r", "r", "r", "r", "r"]))

text = pick_sample(after["texts"], lowest_distinct=True)
title = test_titles[after["texts"].index(text)]
print(f"\ndistinct-2 最低的样本（题：{title}）：{text}")

rec = Rec(__file__)
rec.curve("hack", "去掉多样性项后的奖励和重复行率",
          [{"name": "训练奖励", "x": hist["step"], "y": hist["reward"]},
           {"name": "验证奖励", "dash": True, "x": hist["eval_step"], "y": hist["eval_reward"]},
           {"name": "训练重复行率", "x": hist["step"], "y": hist["repeat"]},
           {"name": "验证重复行率", "dash": True, "x": hist["eval_step"], "y": hist["eval_repeat"]}],
          x={"label": "训练步数"}, y={"label": "奖励 / 比例", "min": 0, "max": 1},
          note=f"从 SFT 训练 {STEPS} 步；奖励 = 格式 0.5 + 平仄 0.5，不再给多样性加分")
rec.bar("repeat", "三种模型的重复行率和 distinct-2",
        ["SFT(24章)", "GRPO(27_2)", "去多样性(27_3)"],
        [{"name": "重复行率", "values": [m_sft["repeat"], m_grpo["repeat"], after["repeat"]]},
         {"name": "distinct-2", "values": [m_sft["distinct2"], m_grpo["distinct2"], after["distinct2"]]}],
        y={"label": "比例", "percent": True, "min": 0, "max": 1},
        note=f"测试集 {N_EVAL} 首五绝，贪心生成；重复行率越高、distinct-2 越低越重复")
rec.gen("hack_sample", f"distinct-2 最低的样本（题：{title}）",
        prompt=list(PROMPT_FMT.format(title=title)), steps=record_steps(policy, v, title)[1],
        note="贪心解码，每步显示概率最高的 6 个候选字（含 <eos>）")
rec.save()
