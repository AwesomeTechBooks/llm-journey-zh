# timeout: 600
"""位置编码：没有位置信息时，语言模型看到的是“一袋字”。

训练两个 4 层语言模型，只有位置编码不同（learned / none）；再取同一段字的
不同排列，比较最后一个位置给出的下一个字分布。另训两个同样配置的 1 层模型，
把“一层自注意力对位置是否敏感”单独测一次。
"""
import math
import random

import torch

from common.fmt import table
from common.gpt import GPT, GPTConfig
from common.poems import load_poems, lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_eval, seed_all, train_lm

STEPS = 1000
CTX, BATCH, D, LAYERS, HEADS = 128, 64, 288, 4, 6
L, N_WIN, N_PERM = 32, 48, 4


def js_bits(p, q):
    """两个分布之间的 Jensen–Shannon 散度，以 2 为底（0 到 1 bit）。"""
    m = 0.5 * (p + q)
    return float(0.5 * (torch.xlogy(p, p / m).sum() + torch.xlogy(q, q / m).sum()) / math.log(2))


# ANCHOR: perm
def permute_prefix(ids, rng):
    head = ids[:-1][:]
    rng.shuffle(head)
    return head + ids[-1:]
# ANCHOR_END: perm


@torch.no_grad()
def next_probs(model, seqs):
    out = []
    for i in range(0, len(seqs), 64):
        batch = torch.tensor(seqs[i:i + 64], device=dev)
        logits, _, _ = model(batch)
        out.append(logits[:, -1].float().softmax(-1))
    return torch.cat(out)


v, dev = vocab(), device()
train_tok, val_tok = lm_tokens("train"), lm_tokens("val")
print(f"字表 {len(v)}，训练 {len(train_tok) / 1e4:.1f} 万字，验证 {len(val_tok) / 1e4:.1f} 万字")
print(f"4 层、d={D}、{HEADS} 个头、窗口 {CTX}；每个版本训练 {STEPS} 步\n")

def build_pair(layers, seed):
    """先建 learned 版，再把共有参数拷给 none 版；两版只差位置编码。"""
    seed_all(seed)
    learned = GPT(GPTConfig(vocab=len(v), ctx=CTX, n_layer=layers, n_head=HEADS, d=D, pos="learned")).to(dev)
    none = GPT(GPTConfig(vocab=len(v), ctx=CTX, n_layer=layers, n_head=HEADS, d=D, pos="none")).to(dev)
    none.load_state_dict(learned.state_dict(), strict=False)
    return {"learned": learned, "none": none}


models = build_pair(LAYERS, 0)
same = all(torch.equal(v, models["none"].state_dict()[k]) for k, v in models["learned"].state_dict().items()
           if k in models["none"].state_dict())
print(f"4 层两版的共有参数逐项相同：{same}")
hists, vals, params = {}, {}, {}
for pos in ("learned", "none"):
    model = models[pos]
    hist = train_lm(model, train_tok, val_tok, steps=STEPS, batch_size=BATCH, lr=1e-3,
                    eval_every=100, seed=0, device=dev)
    val = lm_eval(model, val_tok, CTX, device=dev)
    models[pos], hists[pos], vals[pos] = model, hist, val
    params[pos] = count_params(model)
    print(f"{pos:>7}：验证损失 {val:.3f}，最好第 {hist['best']['step']} 步（{hist['best']['val']:.3f}），"
          f"参数 {fmt_count(count_params(model))}，{hist['seconds']:.0f} 秒")

# 同一段字，打乱前面的 31 个字，最后一个字不动；标点也一起打乱
rng = random.Random(2026)
texts = [p["text"] for p in load_poems("val") if len(p["text"]) >= L]
groups, shown = [], None
for _ in range(N_WIN):
    while True:
        t = rng.choice(texts)
        s = rng.randrange(len(t) - L + 1)
        if all(c in v.stoi for c in t[s:s + L]):
            break
    ids = v.encode(t[s:s + L])
    seqs = [ids]
    tries = 0
    while len(seqs) < 1 + N_PERM and tries < 40:
        cand = permute_prefix(ids, rng)
        if cand not in seqs:
            seqs.append(cand)
        tries += 1
    groups.append(seqs)
    if shown is None:
        shown = ("".join(v.itos[i] for i in ids), "".join(v.itos[i] for i in seqs[1]))

# 同一套数据、同样的步数，再训两个 1 层模型：用来单独测一层自注意力的置换等变
ones = build_pair(1, 0)
one_vals = {}
for pos in ("learned", "none"):
    m1 = ones[pos]
    train_lm(m1, train_tok, val_tok, steps=STEPS, batch_size=BATCH, lr=1e-3,
             eval_every=STEPS, seed=0, device=dev)
    one_vals[pos] = lm_eval(m1, val_tok, CTX, device=dev)


def mean_js(model, groups):
    model.eval()
    scores = []
    for seqs in groups:
        p = next_probs(model, seqs)
        scores += [js_bits(p[0], p[j]) for j in range(1, len(seqs))]
    return sum(scores) / len(scores)


js4 = {pos: mean_js(model, groups) for pos, model in models.items()}
js1 = {pos: mean_js(model, groups) for pos, model in ones.items()}

print(f"\n置换测试：{N_WIN} 段 {L} 个字，打乱前 {L - 1} 个字，每段 {N_PERM} 种排列，比较最后一个位置的分布")
print(f"例：原序 {shown[0]}")
print(f"    乱序 {shown[1]}")
print(table(["模型", "验证损失", "参数量", "4 层 JS", "1 层 JS"],
            [["有位置编码（learned）", f"{vals['learned']:.3f}", fmt_count(params['learned']),
              f"{js4['learned']:.4f}", f"{js1['learned']:.4f}"],
             ["没有位置编码（none）", f"{vals['none']:.3f}", fmt_count(params['none']),
              f"{js4['none']:.4f}", f"{js1['none']:.2e}"]]))
print(f"1 层对照的验证损失：有位置 {one_vals['learned']:.3f}，没有位置 {one_vals['none']:.3f}")
print(f"4 层验证损失差：{vals['none'] - vals['learned']:.3f}")

rec = Rec(__file__)
rec.curve("loss", "验证集损失：有没有位置编码",
          [{"name": "有位置编码", "x": [s for s, _ in hists["learned"]["val"]],
            "y": [v for _, v in hists["learned"]["val"]]},
           {"name": "没有位置编码", "x": [s for s, _ in hists["none"]["val"]],
            "y": [v for _, v in hists["none"]["val"]]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
          note=f"4 层、d={D}；每 100 步在验证集固定 20 批窗口上算一次")
rec.bar("perm", "打乱字序后的 JS 散度",
        ["4 层", "1 层"],
        [{"name": "有位置编码", "values": [js4["learned"], js1["learned"]]},
         {"name": "没有位置编码", "values": [js4["none"], js1["none"]]}],
        y={"label": "JS 散度（bit）", "min": 0},
        note="1 层模型同样训练 1000 步；4 层的中间层会把顺序带进来，所以 4 层无位置不是严格的 0")
rec.save()
