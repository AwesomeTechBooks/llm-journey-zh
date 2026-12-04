# needs: ch12/12_1_train
"""诗 GPT 上测试 presence penalty（0–2.0 及过强反例）与 frequency penalty 的取舍。"""
import torch

from ch13.decode import (distinct_n, generate_batch, longest_repeat, punct_stats,
                         repeat_ratio, special_ids, test_prompts)
from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import device, seed_all

PRESENCE_VALS = [0.0, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0]
STEPS = 80

seed_all(0)
dev = device()
v = vocab()
model, _ = load(ckpt("poem_gpt/base.pt"), device=dev)
prompts = test_prompts(20, seed=0)
pids = torch.tensor([v.encode(p) for p in prompts], device=dev)
ban = special_ids(v)

punct_ids = {v.stoi["，"], v.stoi["。"]}
configs = [(f"presence={p:.1f}", p, 0.0) for p in PRESENCE_VALS] + [("frequency=1.5", 0.0, 1.5)]
rows = []
punct_margins = []
loop_idx = None
for name, pres, freq in configs:
    track = punct_ids if (pres == 0.0 and freq == 0.0) else None
    res = generate_batch(model, pids, STEPS, greedy=True, presence=pres, frequency=freq,
                         ban_ids=ban, seed=0, track_margins=track)
    if track is not None:
        punct_margins = sorted(res["margins"])
        # 挑无惩罚时重复最严重的一首（排除首条锚点诗）作为样例 2
        loop_idx = max(range(1, len(prompts)),
                       key=lambda i: (repeat_ratio(res["seqs"][i], 4), longest_repeat(res["seqs"][i])))
    d2 = sum(distinct_n(s, 2) for s in res["seqs"]) / len(prompts)
    rr = sum(repeat_ratio(s, 4) for s in res["seqs"]) / len(prompts)
    lr = sum(longest_repeat(s) for s in res["seqs"]) / len(prompts)
    lp = sum(res["mean_logprob"]) / len(prompts)
    ps_list = [punct_stats(v.decode(s)) for s in res["seqs"]]
    p_ratio = sum(x[0] for x in ps_list) / len(ps_list)
    reg = sum(x[1] for x in ps_list) / len(ps_list)
    rows.append({
        "name": name, "pres": pres, "freq": freq,
        "d2": d2, "rep4": rr, "lrep": lr, "lp": lp, "punct": p_ratio, "reg": reg,
        "s0": v.decode(res["seqs"][0]),
        "s1": v.decode(res["seqs"][loop_idx]),
    })

print(f"诗 GPT base（贪心解码，{len(prompts)} 个测试集五言首句，各续写 {STEPS} 字）\n")
print(table(
    ["惩罚设置", "重复率(4-gram)", "distinct-2", "平均对数概率", "标点占比", "五/七言占比"],
    [[r["name"], pct(r["rep4"]), r["d2"], r["lp"], pct(r["punct"]), pct(r["reg"])] for r in rows],
))

n_m = len(punct_margins)
med_m = punct_margins[n_m // 2] if n_m else 0.0
mean_m = sum(punct_margins) / max(1, n_m)
gt2 = sum(g > 2.0 for g in punct_margins) / max(1, n_m)
gt5 = sum(g > 5.0 for g in punct_margins) / max(1, n_m)
print(f"\n无惩罚时逗号/句号排第 1 的步共 {n_m} 步：相对第 2 名 logit 优势中位数 {med_m:.2f}，"
      f"均值 {mean_m:.2f}（超过 2.0 占 {pct(gt2)}，超过 5.0 占 {pct(gt5)}）")

print(f"\n样例 1（提示「{prompts[0]}」，前 36 字）：")
for r in rows:
    print(f"  {r['name']:13s}  {r['s0'][:36]}")

print(f"\n样例 2（提示「{prompts[loop_idx]}」，前 44 字）：")
for r in rows:
    print(f"  {r['name']:13s}  {r['s1'][:44]}")

pres_rows = [r for r in rows if r["freq"] == 0.0]
rec = Rec(__file__)
rec.bar("bar", "presence penalty 下的 distinct-2 与重复率",
        categories=[f"{r['pres']:.1f}" for r in pres_rows],
        series=[
            {"name": "distinct-2", "values": [round(r["d2"], 3) for r in pres_rows]},
            {"name": "重复率(4-gram)", "values": [round(r["rep4"], 3) for r in pres_rows]},
        ],
        y={"label": "比例", "min": 0, "max": 1.05},
        note=f"贪心解码，20 个测试集五言首句，每段 {STEPS} 字；横轴为 presence penalty")
rec.table("table", "不同重复惩罚下的指标与续写样例",
          ["设置", "重复率", "distinct-2", "平均对数概率", "标点占比", "五/七言", f"样例（{prompts[loop_idx]}后半段）"],
          [[r["name"], pct(r["rep4"]), round(r["d2"], 3), round(r["lp"], 3),
            pct(r["punct"]), pct(r["reg"]), r["s1"][24:56]] for r in rows],
          align=["l", "r", "r", "r", "r", "r", "l"],
          note=f"展示样例 2「{prompts[loop_idx]}」第 25–56 字，方便看清从循环到断句崩溃的变化")
rec.save()
