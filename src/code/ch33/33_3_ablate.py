# needs: ch12/12_1_train
# needs: ch33/33_2_induction
"""33.3 关掉那个头：置零 induction head 验证因果作用。"""
import json
import random

import torch
import torch.nn.functional as F

from common import fmt, gpt, hf
from common.paths import ckpt
from common.poems import dedup_poems, load_poems, vocab
from common.rec import Rec
from common.train import Timer, device, seed_all
from interp import ablate_heads, make_repeated_seqs

seed_all(0)
dev = device()
meta = json.loads(ckpt("ch33/induction_heads.json").read_text(encoding="utf-8"))
L, R, N = meta["L"], meta["R"], 50
T = L * R

# 1. Qwen3-0.6B 三组各 50 条（均长 32 token，预测第 L-1..T-2 位，目标是第 L..T-1 位）
tok, qwen = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
q_pool = meta["q_pool"]
q_rep, _ = make_repeated_seqs(q_pool, N, L, R, seed=101)
rng = random.Random(102)
q_rand = torch.tensor([rng.sample(q_pool, T) for _ in range(N)], dtype=torch.long)

test_poems = dedup_poems(load_poems("test"))
rng_p = random.Random(103)
rng_p.shuffle(test_poems)
q_poem_list = []
for p in test_poems:
    ids = tok(p["text"], add_special_tokens=False)["input_ids"]
    if len(ids) >= T:
        q_poem_list.append(ids[:T])
        if len(q_poem_list) == N:
            break
q_poem = torch.tensor(q_poem_list, dtype=torch.long)

groups = [("重复随机字", q_rep.to(dev)), ("正常唐诗", q_poem.to(dev)), ("不重复随机字", q_rand.to(dev))]
o_projs = [layer.self_attn.o_proj for layer in qwen.model.layers]
hd = qwen.config.head_dim


@torch.no_grad()
def eval_qwen(x, heads):
    with ablate_heads(o_projs, heads, hd):
        lg = qwen(x).logits[:, L - 1:-1].float()
    return float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, L:].reshape(-1)))


top_heads = [(l, h) for l, h, _, _ in meta["qwen_top"]]
# 中位得分附近的 9 个非 induction 头，固定切成 3 组、每组 3 个作为对照（不是随机抽样）
mid_pool = [(l, h) for l, h, _, _ in meta["qwen_mid"]]
mid_sets = [mid_pool[0:3], mid_pool[3:6], mid_pool[6:9]]

settings = [
    ("原模型", []),
    ("关掉 top-1", top_heads[:1]),
    ("关掉 top-3", top_heads[:3]),
    ("关掉 top-5", top_heads[:5]),
]

results = {}
with Timer() as tm:
    for sname, hs in settings:
        results[sname] = {gname: eval_qwen(gx, hs) for gname, gx in groups}
    # 3 组中位对照头各关 3 个，取均值
    results["关掉对照 3 头"] = {
        gname: sum(eval_qwen(gx, rs) for rs in mid_sets) / len(mid_sets)
        for gname, gx in groups
    }

del qwen
torch.cuda.empty_cache()

# 2. 补充对照：在 13M 诗 GPT base 上关掉最强候选 L4H5 与 top-3
v = vocab()
poem_model, _ = gpt.load(ckpt("poem_gpt/base.pt"), device=dev)
poem_model.eval()
p_rep, _ = make_repeated_seqs(meta["poem_pool"], N, L, R, seed=101)
p_o_projs = [blk.attn.o for blk in poem_model.blocks]
p_hd = poem_model.cfg.d // poem_model.cfg.n_head
p_top = [(l, h) for l, h, _, _ in meta["poem_top_diff"][:3]]


@torch.no_grad()
def eval_poem(x, heads):
    with ablate_heads(p_o_projs, heads, p_hd):
        lg, _, _ = poem_model(x)
    lg = lg[:, L - 1:-1].float()
    return float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, L:].reshape(-1)))


p_base = eval_poem(p_rep.to(dev), [])
p_ab1 = eval_poem(p_rep.to(dev), p_top[:1])
p_ab3 = eval_poem(p_rep.to(dev), p_top[:3])

# 打印结果
gnames = [g for g, _ in groups]
base_vals = results["原模型"]
table_rows = []
for sname in ["原模型", "关掉 top-1", "关掉 top-3", "关掉 top-5", "关掉对照 3 头"]:
    row = [sname]
    for gn in gnames:
        val = results[sname][gn]
        if sname == "原模型":
            row.append(f"{val:.3f}")
        else:
            row.append(f"{val:.3f} ({val - base_vals[gn]:+.3f})")
    table_rows.append(row)

h_names = "、".join(f"L{l+1}H{h}" for l, h in top_heads[:5])
print(f"Qwen3-0.6B 置零实验（三组各 {N} 条，长 {T} token，评估第 {L+1}–{T} 位；用时 {tm.seconds:.1f} 秒）")
print(f"被置零的 induction 头（前 5）：{h_names}")
print(fmt.table(["设置", "重复随机字", "正常唐诗", "不重复随机字"], table_rows, align=["l", "r", "r", "r"]))
print(f"\n补充（诗 GPT base 重复随机字）：原模型 {p_base:.3f}，关掉 L{p_top[0][0]+1}H{p_top[0][1]} 后 {p_ab1:.3f} ({p_ab1-p_base:+.3f})，"
      f"关掉前 3 后 {p_ab3:.3f} ({p_ab3-p_base:+.3f})")

# 录制视图
bar_settings = ["关掉 top-1", "关掉 top-3", "关掉 top-5", "关掉对照 3 头"]
rec = Rec(__file__)
rec.bar("delta", "关掉注意力头后三组任务的损失增量 ΔL（nat）", gnames,
        [{"name": s, "values": [results[s][gn] - base_vals[gn] for gn in gnames]}
         for s in bar_settings],
        y={"label": "损失增量 ΔL（nat）"},
        note="Qwen3-0.6B，每组 50 条长 32 序列；对照 3 头为 3 组中位得分头的均值")
rec.table("groups", "置零前后三组任务的交叉熵损失（nat）",
          ["设置", "重复随机字", "正常唐诗", "不重复随机字"],
          [[sname] + [f"{results[sname][gn]:.3f}" for gn in gnames]
           for sname in ["原模型", "关掉 top-1", "关掉 top-3", "关掉 top-5", "关掉对照 3 头"]],
          align=["l", "r", "r", "r"],
          note="Qwen3-0.6B，每组 50 条长 32 序列；损失增量见上图")
rec.save()
