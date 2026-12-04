# needs: ch27/27_3_reward_hack
# timeout: 420
"""给奖励补上重复行惩罚和 distinct-2 下限，从 27_3 的检查点继续训练。"""
import torch

from ch24.sft import sft_poems
from common.fmt import pct, table
from common.gpt import load, save
from common.paths import ckpt
from common.poems import sample, vocab
from common.rec import Rec
from common.train import seed_all
from grpo import eval_policy, title_pools, train_grpo

STEPS = 300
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

sft, _ = load(ckpt("poem_gpt/sft.pt"))
grpo, _ = load(ckpt("poem_gpt/grpo.pt"))
hack, _ = load(ckpt("poem_gpt/grpo_hack.pt"))
ref, _ = load(ckpt("poem_gpt/sft.pt"))
ref.eval()
for p in ref.parameters():
    p.requires_grad_(False)
dev = next(hack.parameters()).device

before = eval_policy(hack, v, test_titles, "fixed", device=dev)
hist = train_grpo(hack, ref, v, pools, STEPS, "fixed", G=G, B=B, lr=LR, beta=BETA,
                  seed=0, device=dev, eval_titles=val_titles,
                  eval_every=EVAL_EVERY, log_every=10)
after = eval_policy(hack, v, test_titles, "fixed", device=dev)
save(hack, ckpt("poem_gpt/grpo_fixed.pt"), step=hist["best"]["step"], reward=after["reward"])

# 27_3 的指标必须在训练前量：训练会覆盖同一个检查点
names = ["SFT(24章)", "GRPO(27_2)", "去多样性(27_3)", "加惩罚(27_4)"]
ms = [eval_policy(sft, v, test_titles, "fixed", device=dev),
      eval_policy(grpo, v, test_titles, "fixed", device=dev),
      before, after]

print(f"奖励加上重复行惩罚和 distinct-2 下限，继续 {STEPS} 步；训练用了 {hist['seconds']:.1f} 秒")
print(f"验证集 {N_EVAL} 首挑最好一步，测试集另 {N_EVAL} 首只在最后评一次")
print(f"最后 10 步：训练奖励 {hist['reward'][-1]:.3f}，训练重复行率 {hist['repeat'][-1]:.3f}，"
      f"KL 到参考模型 {hist['kl'][-1]:.3f}")
print()
rows = []
for name, m in zip(names, ms):
    rows.append([name, pct(m["format"]), pct(m["tone"]), pct(m["repeat"]),
                 pct(m["distinct2"]), f"{m['reward']:.3f}"])
print(f"保存验证奖励最高的一步：{hist['best']['step']}（{hist['best']['reward']:.3f}）")
print(table(["模型", "格式合规", "平仄对位", "重复行率", "distinct-2", "按 27_4 奖励"], rows,
            align=["l", "r", "r", "r", "r", "r"]))
print("（最后一列用同一套 27_4 奖励给四个模型打分，可以横向比较）")

rec = Rec(__file__)
rec.curve("fixed", "加惩罚后的奖励和重复行率",
          [{"name": "训练奖励", "x": hist["step"], "y": hist["reward"]},
           {"name": "验证奖励", "dash": True, "x": hist["eval_step"], "y": hist["eval_reward"]},
           {"name": "训练重复行率", "x": hist["step"], "y": hist["repeat"]},
           {"name": "验证重复行率", "dash": True, "x": hist["eval_step"], "y": hist["eval_repeat"]}],
          x={"label": "训练步数"}, y={"label": "奖励 / 比例", "min": 0, "max": 1},
          note=f"继续 {STEPS} 步；重复行惩罚 -0.3×重复率，distinct-2 低于 0.5 不再给多样性分")
rec.bar("compare", "四个模型在同一批留出题目上的指标",
        ["SFT(24章)", "GRPO(27_2)", "去多样性(27_3)", "加惩罚(27_4)"],
        [{"name": "格式合规", "values": [m["format"] for m in ms]},
         {"name": "平仄对位", "values": [m["tone"] for m in ms]},
         {"name": "无重复行", "values": [1 - m["repeat"] for m in ms]},
         {"name": "distinct-2", "values": [m["distinct2"] for m in ms]}],
        y={"label": "比例", "percent": True, "min": 0, "max": 1},
        note=f"测试集 {N_EVAL} 首五绝，贪心生成；四个模型用同一批题目")
rec.save()
