# needs: ch12/12_1_train
"""诗 GPT 上对比 beam=1（贪心）/3/5 的平均对数概率、distinct-2 和重复率。"""
import torch

from ch13.decode import beam_search, distinct_n, longest_repeat, repeat_ratio, special_ids, test_prompts
from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import Timer, device, seed_all

BEAMS = [1, 3, 5]
STEPS = 40

seed_all(0)
dev = device()
v = vocab()
model, _ = load(ckpt("poem_gpt/base.pt"), device=dev)
prompts = test_prompts(20, seed=0)
ban = special_ids(v)
# 预热一次 CUDA，免得把首次初始化时间算在 beam=1 上
beam_search(model, torch.tensor([v.encode(prompts[0])], device=dev), 4, beam_width=1, ban_ids=ban)

summary = []
samples = {}
rec_trace = None
for k in BEAMS:
    lps, d2s, reps, lreps = [], [], [], []
    with Timer() as timer:
        for idx, p in enumerate(prompts):
            pid = torch.tensor([v.encode(p)], device=dev)
            want_rec = 8 if (k == 5 and idx == 0) else 0
            seq, total_lp, trace = beam_search(model, pid, STEPS, beam_width=k,
                                               ban_ids=ban, record_k=want_rec)
            lps.append(total_lp / STEPS)
            d2s.append(distinct_n(seq, 2))
            reps.append(repeat_ratio(seq, 4))
            lreps.append(longest_repeat(seq))
            if idx == 0:
                samples[k] = v.decode(seq)
            if want_rec:
                rec_trace = trace
    summary.append({
        "k": k,
        "label": "beam=1（贪心）" if k == 1 else f"beam={k}",
        "lp": sum(lps) / len(lps),
        "d2": sum(d2s) / len(d2s),
        "rep4": sum(reps) / len(reps),
        "lrep": sum(lreps) / len(lreps),
        "sec": timer.seconds,
    })

print(f"诗 GPT base，{len(prompts)} 个测试集五言首句，固定续写 {STEPS} 字（屏蔽特殊符号）\n")
print(table(
    ["束宽", "平均对数概率", "distinct-2", "4-gram 重复", "最长重复(字)", "耗时(秒)"],
    [[r["label"], r["lp"], r["d2"], pct(r["rep4"]), f"{r['lrep']:.1f}", f"{r['sec']:.2f}"]
     for r in summary],
))

print(f"\n同一提示「{prompts[0]}」的续写对照：")
for k in BEAMS:
    print(f"  beam={k}  {samples[k]}")

non_top1 = sum(1 for st in rec_trace if st["rank"] > 1)
print(f"\nbeam=5 在「{prompts[0]}」的 {STEPS} 步中，有 {non_top1} 步没有选当前局部概率第 1 的字。")

gen_steps = []
for st in rec_trace:
    cands = [[v.itos[i], p] for i, p in zip(st["ids"], st["probs"])]
    chosen = v.itos[st["chosen"]]
    if st["rank"] > 1:
        info = f"局部排第 {st['rank']}（累计 logP={st['score']:.2f}）"
    else:
        info = f"局部第 1（累计 logP={st['score']:.2f}）"
    gen_steps.append({"cands": cands, "chosen": chosen, "info": info})

rec = Rec(__file__)
rec.table("table", "束宽 1 / 3 / 5 的整句概率与重复度对照",
          ["束宽", "平均对数概率", "distinct-2", "4-gram 重复", "最长重复(字)"],
          [[r["label"], round(r["lp"], 3), round(r["d2"], 3), pct(r["rep4"]), round(r["lrep"], 1)]
           for r in summary],
          align=["l", "r", "r", "r", "r"],
          note=f"20 个测试集五言首句，固定续写 {STEPS} 字；平均对数概率越接近 0 模型越偏爱，最长重复为 20 首均值")
rec.gen("gen", f"beam=5 胜出路径逐字回放（{prompts[0]}）",
        prompt=list(prompts[0]),
        steps=gen_steps,
        note=f"回溯 beam=5 最终胜出路径；共 {non_top1} 步放弃局部最大概率以换取更高整句得分")
rec.save()
