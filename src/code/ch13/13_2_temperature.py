# needs: ch12/12_1_train
"""诗 GPT 在不同温度下续写 20 首测试诗；另录一条带前 50 个 logits 的交互采样轨迹。"""
import torch

from ch13.decode import (distinct_n, filter_probs, generate_batch, punct_stats,
                         repeat_ratio, special_ids, test_prompts)
from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import device, seed_all

TEMPS = [0.3, 0.5, 0.7, 0.8, 1.0, 1.2, 1.3, 1.5]
SHOW_TEMPS = {0.5, 0.8, 1.0, 1.3, 1.5}
STEPS = 60
REC_STEPS = 24
TOP_LOGITS = 50

seed_all(0)
dev = device()
v = vocab()
model, _ = load(ckpt("poem_gpt/base.pt"), device=dev)
prompts = test_prompts(20, seed=0)
pids = torch.tensor([v.encode(p) for p in prompts], device=dev)
ban = special_ids(v)

stats = []
samples_by_t = {}
for T in TEMPS:
    res = generate_batch(model, pids, STEPS, temperature=T, ban_ids=ban, seed=0)
    d2 = sum(distinct_n(s, 2) for s in res["seqs"]) / len(prompts)
    rr = sum(repeat_ratio(s, 4) for s in res["seqs"]) / len(prompts)
    lp = sum(res["mean_logprob"]) / len(prompts)
    regs = [punct_stats(v.decode(s))[1] for s in res["seqs"]]
    reg = sum(regs) / len(regs)
    stats.append({"T": T, "d2": d2, "rep4": rr, "lp": lp, "reg": reg})
    if T in SHOW_TEMPS:
        samples_by_t[T] = v.decode(res["seqs"][0])[:32]

print(f"诗 GPT base（13.0M），{len(prompts)} 个测试集五言首句，各续写 {STEPS} 字（屏蔽特殊符号）\n")
print(table(
    ["温度 T", "distinct-2", "重复率(4-gram)", "平均对数概率", "五/七言句占比"],
    [[r["T"], r["d2"], pct(r["rep4"]), r["lp"], pct(r["reg"])] for r in stats],
))

print(f"\n同一提示「{prompts[0]}」在不同温度下的前 32 字：")
for T in sorted(samples_by_t):
    print(f"  T={T:.1f}  {samples_by_t[T]}")

# 录一条带前 50 个原始 logits 的生成，供浏览器滑块实时重算温度和 top-p
model.eval()
gen = torch.Generator(device=dev).manual_seed(0)
caches = [dict() for _ in model.blocks]
with torch.no_grad():
    logits, _, _ = model(pids[:1], caches=caches)
    rec_steps = []
    for _ in range(REC_STEPS):
        lg = logits[0, -1].float()
        lg[ban] = float("-inf")
        top = lg.topk(TOP_LOGITS)
        probs = filter_probs(lg[None], temperature=0.7, top_k=TOP_LOGITS, top_p=0.9)[0]
        nxt = int(torch.multinomial(probs, 1, generator=gen))
        top_ids = [int(i) for i in top.indices.tolist()]
        rank = top_ids.index(nxt) + 1
        step_rec = {
            "logits": [[v.itos[i], float(val)] for val, i in zip(top.values.tolist(), top_ids)],
            "chosen": v.itos[nxt],
        }
        if rank > 10:
            step_rec["info"] = f"本步实选「{v.itos[nxt]}」（前 {TOP_LOGITS} 中排第 {rank}）"
        rec_steps.append(step_rec)
        pos = caches[0]["k"].shape[2]
        logits, _, _ = model(torch.tensor([[nxt]], device=dev), caches=caches, start=pos)

rec = Rec(__file__)
rec.gen("gen", f"拖动温度和 top-p 重算每一步分布（{prompts[0]}）",
        prompt=list(prompts[0]),
        steps=rec_steps,
        sampling=True,
        note="仅在前 50 候选内重算（忽略长尾，百分比高于全词表值）；轨迹按 T=0.7、top-k=50、top-p=0.9 采样")
rec.curve("curve", "诗 GPT：平均对数概率随温度变化",
          [{"name": "平均对数概率", "x": [r["T"] for r in stats], "y": [round(r["lp"], 3) for r in stats]}],
          x={"label": "温度 T"},
          y={"label": "平均对数概率（nat/字）"},
          note=f"20 个训练集未出现的测试集五言首句，每段续写 {STEPS} 字，固定种子")
rec.table("table", "不同温度下的多样性、对数概率与句式",
          ["温度 T", "distinct-2", "4-gram 重复", "平均对数概率", "五/七言占比"],
          [[f"{r['T']:.1f}", round(r["d2"], 3), pct(r["rep4"]), round(r["lp"], 3), pct(r["reg"])]
           for r in stats],
          align=["r", "r", "r", "r", "r"],
          note=f"20 个测试集五言首句，每段续写 {STEPS} 字；平均对数概率按原始未缩放分布计算")
rec.save()
