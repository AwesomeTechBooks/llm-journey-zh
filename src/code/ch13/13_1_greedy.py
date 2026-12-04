"""Qwen3-0.6B 在几个诗歌提示上贪心生成 80 个 token，统计重复指标并录下进入循环的一段。"""
import torch

from ch13.decode import distinct_n, longest_repeat, repeat_ratio
from common.fmt import pct, table
from common.hf import generate_steps, load
from common.rec import Rec
from common.train import Timer, device

PROMPTS = [
    "床前明月光，",
    "春眠不觉晓，",
    "白日依山尽，",
    "孤帆远影碧空尽，",
    "山连翠羽屏，",
]
STEPS = 80
REC_STEPS = 48

dev = device()
tok, model = load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
# 预热一次，避免把首次 CUDA 内核初始化算进生成计时
generate_steps(model, tok, PROMPTS[0], 4, k=4, greedy=True)

records = []
total_tokens = 0
with Timer() as timer:
    for prompt in PROMPTS:
        text, steps = generate_steps(model, tok, prompt, STEPS, k=8, greedy=True)
        pieces = [st["chosen"] for st in steps]
        total_tokens += len(pieces)
        records.append({
            "prompt": prompt,
            "text": text,
            "steps": steps,
            "pieces": pieces,
            "n_tok": len(pieces),
            "d2": distinct_n(pieces, 2),
            "lrep": longest_repeat(pieces),
            "rep3": repeat_ratio(pieces, 3),
        })

tps = total_tokens / timer.seconds
print(f"模型：Qwen3-0.6B（bf16，贪心解码，最多 {STEPS} token）")
print(f"本机一次运行：共生成 {total_tokens} 个 token，用时 {timer.seconds:.2f} 秒（约 {tps:.1f} token/s）\n")

rows = []
for r in records:
    snippet = r["text"].replace("\n", "⏎")[:28]
    rows.append([r["prompt"], r["n_tok"], r["d2"], r["lrep"], pct(r["rep3"]), snippet])

print(table(["提示", "token数", "distinct-2", "最长重复", "重复token比", "生成片段（前28字）"],
            rows, align=["l", "r", "r", "r", "r", "l"]))

# 挑重复比例最高的那条做逐步回放（通常就是“床前明月光，”）
best = max(records, key=lambda r: (r["rep3"], r["lrep"]))
print(f"\n回放样例（提示：{best['prompt']}）：")
print(best["prompt"] + best["text"].replace("\n", "⏎"))

def show_tok(s):
    return s.replace("\r", "").replace("\n", "⏎")


# 标记哪一步开始落进已经出现过的 3-gram
seen3 = set()
gen_steps = []
for i, st in enumerate(best["steps"][:REC_STEPS]):
    entry = {
        "cands": [[show_tok(t), p] for t, p in st["cands"]],
        "chosen": show_tok(st["chosen"]),
    }
    if i >= 2:
        g = tuple(best["pieces"][i - 2:i + 1])
        if g in seen3:
            entry["info"] = "命中已出现过的 3-gram，处于重复片段中"
        else:
            seen3.add(g)
    gen_steps.append(entry)

rec = Rec(__file__)
rec.gen("gen", f"Qwen3-0.6B 贪心续写「{best['prompt']}」",
        prompt=list(best["prompt"]),
        steps=gen_steps,
        note=f"贪心解码（每步选最大概率），展示前 {len(gen_steps)} 个 token，每步列前 8 个候选")
rec.table("stats", "Qwen3-0.6B 贪心 80 token 的重复指标",
          ["提示", "distinct-2", "最长重复(token)", "重复比例", "生成片段（前 20 字）"],
          [[r["prompt"], round(r["d2"], 3), r["lrep"], pct(r["rep3"]),
            r["text"].replace("\n", "⏎")[:20]] for r in records],
          align=["l", "r", "r", "r", "l"],
          note="本机一次运行，每条生成 80 token；最长重复为不重叠片段，重复比例按 3-gram 覆盖计算")
rec.save()
