# timeout: 600
"""配比改变输出分布：自然配比 vs 七绝过采样到 50% token（总 token 不变），各训 700 步。"""
import collections
import random
import re

import torch

from common.fmt import pct, table
from common.gpt import GPTConfig, build
from common.poems import lm_tokens, lm_tokens_from, load_poems, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all, train_lm

STEPS = 700
EVAL_EVERY = 100
BATCH = 64
CTX = 128
N_GEN = 50        # 每组生成的诗数
FORMS = ["五绝", "五律", "七绝", "七律", "其他"]
PUNCT = re.compile(r"[，。？！；：]")

v, dev = vocab(), device()
train_poems = load_poems("train")
val_poems = load_poems("val")
val_tokens = lm_tokens("val")


# ANCHOR: remix
def make_mixed_corpus(poems, target_form="七绝", target_ratio=0.5, seed=0):
    """把指定体裁过采样到 target_ratio 的 token 占比，其余按原比例补足总 token。"""
    rng = random.Random(seed)
    total_tok = sum(len(p["text"]) + 1 for p in poems)
    tgt = [p for p in poems if p["form"] == target_form]
    rest = [p for p in poems if p["form"] != target_form]
    out, cur, quota = [], 0, int(total_tok * target_ratio)
    while cur < quota:                                   # 整轮循环过采样，各首均匀重复
        rng.shuffle(tgt)
        for p in tgt:
            out.append(p); cur += len(p["text"]) + 1
            if cur >= quota:
                break
    rng.shuffle(rest)
    for p in rest:                                       # 其余体裁按自然比例补足总 token
        out.append(p); cur += len(p["text"]) + 1
        if cur >= total_tok:
            break
    rng.shuffle(out)
    return out
# ANCHOR_END: remix


def form_tok_share(poems):
    cnt = collections.Counter()
    for p in poems:
        cnt[p["form"]] += len(p["text"]) + 1
    tot = sum(cnt.values())
    return {f: cnt[f] / tot for f in FORMS}, tot


@torch.no_grad()
def eval_stream(model, tokens):
    """在整段 token 流的不重叠 ctx 窗口上精确计算平均交叉熵。"""
    model.eval()
    n_chunks = (len(tokens) - 1) // CTX
    xs = torch.stack([tokens[i * CTX:(i + 1) * CTX] for i in range(n_chunks)])
    ys = torch.stack([tokens[i * CTX + 1:(i + 1) * CTX + 1] for i in range(n_chunks)])
    total, count = 0.0, 0
    for i in range(0, n_chunks, BATCH):
        bx, by = xs[i:i + BATCH].to(dev), ys[i:i + BATCH].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            _, loss, _ = model(bx, by)
        b = bx.shape[0]
        total += float(loss) * b
        count += b
    return total / count


@torch.no_grad()
def sample_poems(model, n=N_GEN, seed=123):
    """从 <eos> 出发采样生成 n 首诗，统计句长（五言/七言/其他）和七绝占比。"""
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    start = torch.tensor([[v.eos]], device=dev)
    line_cnt = collections.Counter()
    qijue_cnt = 0
    texts = []
    for _ in range(n):
        out, _ = model.generate(start, 80, temperature=0.8, top_p=0.9, stop=v.eos, generator=g)
        txt = v.decode(out)
        texts.append(txt)
        lines = [s for s in PUNCT.split(txt) if s]
        for ln in lines:
            k = len(ln)
            line_cnt["五言" if k == 5 else "七言" if k == 7 else "其他"] += 1
        if len(lines) == 4 and all(len(ln) == 7 for ln in lines):
            qijue_cnt += 1
    tot = max(1, sum(line_cnt.values()))
    ratios = [line_cnt["五言"] / tot, line_cnt["七言"] / tot, line_cnt["其他"] / tot]
    return ratios, qijue_cnt, tot, texts


corpus_a = list(train_poems)
random.Random(0).shuffle(corpus_a)
corpus_b = make_mixed_corpus(train_poems, "七绝", 0.5, seed=0)

share_a, tok_a = form_tok_share(corpus_a)
share_b, tok_b = form_tok_share(corpus_b)

cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384)
models, hists, gen_stats, gen_texts = {}, {}, {}, {}
for key, label, corpus in [("A", "自然配比 (A)", corpus_a), ("B", "七绝过采样 50% (B)", corpus_b)]:
    tr_tokens = lm_tokens_from(corpus)
    seed_all(0)
    m = build(cfg).to(dev)
    hists[key] = train_lm(m, tr_tokens, val_tokens, steps=STEPS, batch_size=BATCH,
                          lr=1e-3, warmup=min(100, STEPS // 5), eval_every=EVAL_EVERY, seed=0, device=dev)
    models[key] = m
    ratios, qj_n, n_lines, texts = sample_poems(m)
    gen_stats[key] = (ratios, qj_n, n_lines)
    gen_texts[key] = texts

# 分体裁验证损失
val_by_form = {f: lm_tokens_from([p for p in val_poems if p["form"] == f]) for f in FORMS}
val_by_form["全部"] = val_tokens

form_rows = []
for f in FORMS + ["全部"]:
    la = eval_stream(models["A"], val_by_form[f])
    lb = eval_stream(models["B"], val_by_form[f])
    sa = "100.0%" if f == "全部" else pct(share_a[f])
    sb = "100.0%" if f == "全部" else pct(share_b[f])
    form_rows.append([f, sa, sb, round(la, 3), round(lb, 3), f"{lb - la:+.3f}"])

print(f"语料 A：{len(corpus_a)} 首（{tok_a / 1e6:.2f}M token），耗时 {hists['A']['seconds']:.0f}s")
print(f"语料 B：{len(corpus_b)} 首（{tok_b / 1e6:.2f}M token），耗时 {hists['B']['seconds']:.0f}s")
print(f"\n各生成 {N_GEN} 首诗（temperature=0.8, top_p=0.9）的句长分布：")
mix_rows = []
for key, label in [("A", "自然配比 (A)"), ("B", "七绝过采样 50% (B)")]:
    r, qj_n, nl = gen_stats[key]
    mix_rows.append([label, nl, pct(r[0]), pct(r[1]), pct(r[2]), f"{qj_n}/{N_GEN}"])
print(table(["模型", "总句数", "五言句", "七言句", "其他句长", "标准七绝数"], mix_rows))

print("\n分体裁验证损失（交叉熵，nat/字）：")
print(table(["体裁", "A 训练占比", "B 训练占比", "A 验证损失", "B 验证损失", "差值 (B−A)"], form_rows))

print("\n生成样本节选（各 2 首）：")
for key, label in [("A", "自然配比 (A)"), ("B", "七绝过采样 50% (B)")]:
    for s in gen_texts[key][:2]:
        print(f"  [{label}] {s[:40]}")

rec = Rec(__file__)
rec.bar("form_mix", "不同配比下生成诗句的字数分布",
        ["五言句", "七言句", "其他句长"],
        [{"name": "自然配比 (A)", "values": gen_stats["A"][0]},
         {"name": "七绝过采样 50% (B)", "values": gen_stats["B"][0]}],
        y={"label": "占生成总句数比例", "unit": "%", "percent": True, "min": 0},
        note=f"各从 <eos> 出发采样 {N_GEN} 首（T=0.8, top_p=0.9），按标点切句统计每句字数")
rec.table("by_form", "不同训练配比在各体裁验证集上的损失（nat/字）",
          ["体裁", "A 训练占比", "B 训练占比", "A 验证损失", "B 验证损失", "差值 (B−A)"],
          form_rows, align=["l", "r", "r", "r", "r", "r"],
          note=f"A = 自然配比，B = 七绝过采样 50%；交叉熵（nat/字），不重叠 128 字窗口精确评估，各训 {STEPS} 步")
rec.save()
