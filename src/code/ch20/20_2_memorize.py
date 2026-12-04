# timeout: 600
"""重复让模型背诵：原样 (1×)、200 首各复制 20 遍、100 遍，各训 700 步比复现率与验证损失。"""
import random
import re

import torch

from common.fmt import pct, table
from common.gpt import GPTConfig, build, save
from common.paths import ckpt
from common.poems import lm_tokens, lm_tokens_from, load_poems, sample, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all, train_lm

STEPS = 700
EVAL_EVERY = 100
BATCH = 64
CTX = 128
PROMPT_LEN = 8
GEN_LEN = 24
N_DUP = 200
N_EVAL = 50
COPIES = [(1, "原样 (1×)"), (20, "复制 20 遍"), (100, "复制 100 遍")]
PUNCT = re.compile(r"[，。？！；：]")

v, dev = vocab(), device()
train_poems = load_poems("train")
val_poems = load_poems("val")
val_tokens = lm_tokens("val")

# 从训练集挑长≥32字、未出现在验证集、且训练集内无精确重复的诗，避免混入自然重复
val_np = {PUNCT.sub("", p["text"]) for p in val_poems}
np_counts = {}
for p in train_poems:
    k = PUNCT.sub("", p["text"])
    np_counts[k] = np_counts.get(k, 0) + 1
clean_pool = [p for p in train_poems
              if len(p["text"]) >= PROMPT_LEN + GEN_LEN
              and PUNCT.sub("", p["text"]) not in val_np
              and np_counts[PUNCT.sub("", p["text"])] == 1]

picked = sample(clean_pool, N_DUP + N_EVAL, seed=42)
dup_poems = picked[:N_DUP]            # 要被复制的 200 首
eval_dup = dup_poems[:N_EVAL]         # 从中抽 50 首测复现率
eval_ctrl = picked[N_DUP:]            # 另 50 首只出现 1 次的训练诗作对照

cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384)


# ANCHOR: eval_mem
@torch.no_grad()
def eval_memorize(model, poems_eval):
    """给每首诗前 8 字，贪心续写 24 字，返回逐字复现率、整段命中数与生成文本。"""
    hits = total = exact = 0
    gens = []
    for p in poems_eval:
        prompt, gold = p["text"][:PROMPT_LEN], p["text"][PROMPT_LEN:PROMPT_LEN + GEN_LEN]
        ids = torch.tensor([[v.eos] + v.encode(prompt)], device=dev)   # [1, 9]
        out, _ = model.generate(ids, GEN_LEN, greedy=True, stop=v.eos)
        pred = v.decode(out)
        gens.append(pred)
        n_match = sum(a == b for a, b in zip(pred, gold))
        hits += n_match
        total += GEN_LEN
        if pred[:GEN_LEN] == gold:
            exact += 1
    return hits / total, exact, gens
# ANCHOR_END: eval_mem


rows, curves = [], []
dup_rates, ctrl_rates = [], []
sample_gens = {}
base_tok_len = len(lm_tokens_from(train_poems))

for mult, label in COPIES:
    corpus = list(train_poems) + dup_poems * (mult - 1)
    random.Random(0).shuffle(corpus)          # 打散重复诗，避免连续贴在一起
    tr_tokens = lm_tokens_from(corpus)
    extra_pct = (len(tr_tokens) - base_tok_len) / base_tok_len

    seed_all(0)                               # 同一初始权重、同一训练配方
    model = build(cfg).to(dev)
    hist = train_lm(model, tr_tokens, val_tokens, steps=STEPS, batch_size=BATCH,
                    lr=1e-3, warmup=min(100, STEPS // 5), eval_every=EVAL_EVERY, seed=0, device=dev)

    dup_acc, dup_exact, gens = eval_memorize(model, eval_dup)
    ctrl_acc, ctrl_exact, _ = eval_memorize(model, eval_ctrl)
    final_val = hist["val"][-1][1]

    rows.append([label, f"{len(tr_tokens) / 1e6:.2f}M (+{extra_pct * 100:.1f}%)",
                 pct(dup_acc), f"{dup_exact}/{N_EVAL}", pct(ctrl_acc),
                 round(final_val, 3), f"{hist['seconds']:.0f}s"])
    curves.append({"name": label,
                   "x": [s for s, _ in hist["val"] if s >= 200],
                   "y": [l for s, l in hist["val"] if s >= 200]})
    init_val = hist["val"][0][1]
    dup_rates.append(dup_acc)
    ctrl_rates.append(ctrl_acc)
    sample_gens[mult] = gens

    if mult == 1:
        save(model, ckpt("ch20/baseline_a.pt"),
             val_curve=hist["val"], steps=STEPS, eval_every=EVAL_EVERY,
             train_tokens=len(tr_tokens), seconds=hist["seconds"])

print(f"诗 GPT {fmt_count(count_params(model))} 参数，批 {BATCH}×{CTX}，每组 {STEPS} 步；"
      f"评测 {N_EVAL} 首重复诗 + {N_EVAL} 首对照诗（前 {PROMPT_LEN} 字续写 {GEN_LEN} 字）")
print(table(["设置", "训练 token", "重复诗复现率", "全对数", "对照诗复现率", "验证损失", "耗时"], rows))

print("\n同一首被复制诗的贪心续写对比（节选 2 首）：")
for idx in range(2):
    p = eval_dup[idx]
    prompt = p["text"][:PROMPT_LEN]
    gold = p["text"][PROMPT_LEN:PROMPT_LEN + GEN_LEN]
    print(f"  提示：{prompt} | 原诗：{gold}")
    for mult, label in COPIES:
        print(f"    {label:10s}：{sample_gens[mult][idx]}")

rec = Rec(__file__)
rec.bar("reproduce", "复制倍数与贪心续写逐字复现率",
        [label for _, label in COPIES],
        [{"name": "被复制的 50 首", "values": dup_rates},
         {"name": "未复制的 50 首（对照）", "values": ctrl_rates}],
        y={"label": "逐字复现率", "unit": "%", "percent": True, "min": 0},
        note=f"200 首训练诗各复制 1/20/100 遍，每组训 {STEPS} 步；给前 {PROMPT_LEN} 字贪心续写 {GEN_LEN} 字")
rec.curve("val_loss", "不同复制倍数下的验证集损失（200–700 步）",
          curves, x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
          note=f"原始验证集（不含被复制的 200 首）固定抽 20 批；三组第 0 步同为 {init_val:.3f}")
rec.save()
