# needs: ch24/24_4_poem_sft
# timeout: 420
"""从第 24 章的 SFT 诗 GPT 出发做 GRPO：同一题采 8 条，奖励格式 + 平仄 + 多样性。

验证集只用来挑最好的一步，测试集最后评一次。
"""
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
ref, _ = load(ckpt("poem_gpt/sft.pt"))
ref.eval()
for p in ref.parameters():
    p.requires_grad_(False)

dev = next(policy.parameters()).device
before = eval_policy(policy, v, test_titles, "diverse", device=dev)
hist = train_grpo(policy, ref, v, pools, STEPS, "diverse", G=G, B=B, lr=LR, beta=BETA,
                  seed=0, device=dev, eval_titles=val_titles,
                  eval_every=EVAL_EVERY, log_every=10)
after = eval_policy(policy, v, test_titles, "diverse", device=dev)
save(policy, ckpt("poem_gpt/grpo.pt"), step=hist["best"]["step"], reward=after["reward"])

print(f"GRPO：{STEPS} 步，每题采 G={G} 条，每步 {B} 个题目；"
      f"每步奖励 = 格式 0.4 + 平仄 0.5 + distinct-2 0.1")
print(f"验证集 {N_EVAL} 首五绝用来挑最好一步，测试集另 {N_EVAL} 首只在最后评一次")
print(f"训练用了 {hist['seconds']:.1f} 秒；最后 10 步平均训练奖励 {hist['reward'][-1]:.3f}，"
      f"KL 到参考模型 {hist['kl'][-1]:.3f}")
print(f"保存验证奖励最高的一步：{hist['best']['step']}（{hist['best']['reward']:.3f}）")
print()
rows = []
for k, step in enumerate(hist["eval_step"]):
    rows.append([f"验证 {step}", pct(hist["eval_format"][k]), pct(hist["eval_tone"][k]),
                 pct(hist["eval_repeat"][k]), f"{hist['eval_reward'][k]:.3f}"])
rows.append(["SFT·测试", pct(before["format"]), pct(before["tone"]), pct(before["repeat"]),
             f"{before['reward']:.3f}"])
rows.append(["GRPO·测试", pct(after["format"]), pct(after["tone"]), pct(after["repeat"]),
             f"{after['reward']:.3f}"])
print(table(["数据", "格式合规", "平仄对位", "重复行率", "奖励"], rows,
            align=["l", "r", "r", "r", "r"]))


text = pick_sample(after["texts"])
title = test_titles[after["texts"].index(text)]
print(f"\n测试集贪心样本（题：{title}）：{text}")

rec = Rec(__file__)
rec.curve("reward", "GRPO 的奖励：训练采样与验证集评估",
          [{"name": "训练采样", "x": hist["step"], "y": hist["reward"]},
           {"name": "验证评估", "dash": True, "x": hist["eval_step"], "y": hist["eval_reward"]}],
          x={"label": "训练步数"}, y={"label": "奖励", "min": 0, "max": 1},
          note=f"训练采样每 10 步平均；验证评估每 50 步一次，{N_EVAL} 首五绝")
rec.curve("tone", "平仄对位率：训练采样与验证集评估",
          [{"name": "训练采样", "x": hist["step"], "y": [100 * y for y in hist["tone"]]},
           {"name": "验证评估", "dash": True, "x": hist["eval_step"],
            "y": [100 * y for y in hist["eval_tone"]]}],
          x={"label": "训练步数"}, y={"label": "平仄对位率（%）", "min": 0, "max": 100},
          note="只在五绝格式合规的诗上统计；两联第 2、4 字平仄相反的比例")
rec.gen("sample", f"GRPO 后按题目“{title}”逐字写诗",
        prompt=list(PROMPT_FMT.format(title=title)), steps=record_steps(policy, v, title)[1],
        note="贪心解码，每步显示概率最高的 6 个候选字（含 <eos>）；点第 4 个字看候选")
rec.save()
