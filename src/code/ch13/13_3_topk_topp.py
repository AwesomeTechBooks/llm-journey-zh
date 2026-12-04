# needs: ch12/12_1_train
"""诗 GPT 上做 top-k × top-p 网格实验，对比平均候选数、distinct-2、重复率和平均对数概率。"""
import torch

from ch13.decode import distinct_n, generate_batch, repeat_ratio, special_ids, test_prompts
from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import device, seed_all

TOP_KS = [0, 5, 20, 50]
TOP_PS = [1.0, 0.95, 0.9, 0.8]
STEPS = 60

seed_all(0)
dev = device()
v = vocab()
model, _ = load(ckpt("poem_gpt/base.pt"), device=dev)
prompts = test_prompts(20, seed=0)
pids = torch.tensor([v.encode(p) for p in prompts], device=dev)
ban = special_ids(v)

grid = []
sharp_flat = {}
for k in TOP_KS:
    for p in TOP_PS:
        res = generate_batch(model, pids, STEPS, temperature=1.0, top_k=k, top_p=p,
                             ban_ids=ban, seed=0)
        d2 = sum(distinct_n(s, 2) for s in res["seqs"]) / len(prompts)
        rr = sum(repeat_ratio(s, 4) for s in res["seqs"]) / len(prompts)
        lp = sum(res["mean_logprob"]) / len(prompts)
        all_kept = [x for row in res["kept"] for x in row]
        avg_kept = sum(all_kept) / len(all_kept)
        sharp = [x for row_k, row_t in zip(res["kept"], res["top1_prob"])
                 for x, t in zip(row_k, row_t) if t >= 0.5]
        flat = [x for row_k, row_t in zip(res["kept"], res["top1_prob"])
                for x, t in zip(row_k, row_t) if t <= 0.1]
        s_avg = sum(sharp) / max(1, len(sharp))
        f_avg = sum(flat) / max(1, len(flat))
        grid.append({"k": k, "p": p, "kept": avg_kept, "d2": d2, "rep4": rr, "lp": lp,
                     "sharp": s_avg, "flat": f_avg, "n_sharp": len(sharp), "n_flat": len(flat)})
        if k == 0 and p in (0.9, 0.8):
            sharp_flat[p] = (s_avg, len(sharp), f_avg, len(flat))

print(f"诗 GPT base（T=1.0），{len(prompts)} 个测试集五言首句，各续写 {STEPS} 字\n")
rows = []
for r in grid:
    k_str = "不限" if r["k"] == 0 else str(r["k"])
    rows.append([k_str, f"{r['p']:.2f}", f"{r['kept']:.1f}", r["d2"], pct(r["rep4"]), r["lp"]])

print(table(["top-k", "top-p", "平均候选数", "distinct-2", "重复率", "平均对数概率"],
            rows, align=["r", "r", "r", "r", "r", "r"]))

print("\n尖分布步(top1≥50%) 与 平分布步(top1≤10%) 的平均保留候选数：")
for label, kp in [("top-p=0.9", (0, 0.9)), ("top-p=0.8", (0, 0.8)), ("k=20,p=0.8", (20, 0.8))]:
    r = next(x for x in grid if (x["k"], x["p"]) == kp)
    print(f"  {label:10s}：尖分布({r['n_sharp']}步)平均留 {r['sharp']:.1f} 个；"
          f"平分布({r['n_flat']}步)平均留 {r['flat']:.1f} 个")

by_kp = {(r["k"], r["p"]): r for r in grid}
picked = [
    ("k=5", (5, 1.0)),
    ("k=20", (20, 1.0)),
    ("k=50", (50, 1.0)),
    ("p=0.95", (0, 0.95)),
    ("p=0.9", (0, 0.9)),
    ("p=0.8", (0, 0.8)),
    ("k=20 p=0.8", (20, 0.8)),
]

rec = Rec(__file__)
rec.table("table", "top-k × top-p 网格结果（T=1.0）",
          ["top-k", "top-p", "平均候选数", "distinct-2", "重复率", "平均对数概率"],
          [[("不限" if r["k"] == 0 else str(r["k"])), f"{r['p']:.2f}", round(r["kept"], 1),
            round(r["d2"], 3), pct(r["rep4"]), round(r["lp"], 3)] for r in grid],
          align=["r", "r", "r", "r", "r", "r"],
          note=f"20 个测试集五言首句，每段 {STEPS} 字，T=1.0；平均候选数是截断后剩余字数")
rec.bar("bar", "尖分布步与平分布步的平均保留候选数",
        categories=[name for name, _ in picked],
        series=[
            {"name": "尖分布步 (top1≥50%)", "values": [round(by_kp[kp]["sharp"], 1) for _, kp in picked]},
            {"name": "平分布步 (top1≤10%)", "values": [round(by_kp[kp]["flat"], 1) for _, kp in picked]},
        ],
        y={"label": "平均保留候选数", "log": True},
        note=f"20 个测试集五言首句，每段 {STEPS} 字，T=1.0，纵轴为对数刻度")
rec.save()
