# timeout: 600
"""多头：把 d 分成 H 份，训练 1、2、4、8 个头的两层语言模型。

总维度、层数、步数都一样，参数也一样多；变的只有每个头的维度 hd = d / H。
三种子各跑一遍，每个种子下四种头数用同一初值；再看 4 头模型每个头把权重放在哪里。
"""
import statistics

import torch

from common.fmt import table
from common.gpt import GPTConfig, build
from common.poems import load_poems, lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_batches, lm_eval, seed_all, train_lm

STEPS = 600
D, LAYERS, CTX = 320, 2, 128
BATCH = 64
HEADS = [1, 2, 4, 8]
SEEDS = [0, 1, 2]
PUNCT = "，。！？；："

v, dev = vocab(), device()
train_tokens, val_tokens = lm_tokens("train"), lm_tokens("val")
print(f"训练语料 {len(train_tokens) / 1e6:.1f}M 字，验证 {len(val_tokens) / 1e4:.1f} 万字")


def make(h, seed):
    """同一个种子下，不同头数的模型拿到同样的初始参数（投影矩阵形状不变）。"""
    seed_all(seed)
    cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=LAYERS, n_head=h, d=D)
    return build(cfg).to(dev)


def avg_curve(curves):
    xs = [s for s, _ in curves[0]]
    return xs, [sum(c[i][1] for c in curves) / len(curves) for i in range(len(xs))]


@torch.no_grad()
def head_stats(model, n_batches=6, batch=32):
    """每个头在验证窗口里的三个平均权重：前一个字、行首（诗的第一个字）、最近的标点。"""
    model.eval()
    H = model.cfg.n_head
    T = CTX
    gen = torch.Generator().manual_seed(7)
    punct = torch.tensor([v.stoi[c] for c in PUNCT if c in v.stoi], device=dev)
    idx = torch.arange(T, device=dev)
    sums = {k: torch.zeros(H, device=dev) for k in ("前一个字", "行首", "标点")}
    counts = {k: 0 for k in sums}

    def recent(flag):
        """每一行最近一次 True 的位置；没有就是 -1。"""
        return torch.cummax(flag * (idx + 1), dim=1).values - 1

    def gather(a, last):
        pos = last.clamp_min(0)[:, None, :, None].expand(-1, H, -1, 1)
        return a.gather(-1, pos).squeeze(-1)                 # [B, H, T]

    for _ in range(n_batches):
        x, _ = lm_batches(val_tokens, batch, T, gen, dev)
        _, _, atts = model(x, return_attn=True)
        a = atts[-1]                                          # [B, H, T, T]
        B = x.shape[0]

        prev = a.diagonal(offset=-1, dim1=-2, dim2=-1)    # a[t, t-1]，[B, H, T-1]
        sums["前一个字"] += prev.sum((0, 2))
        counts["前一个字"] += B * (T - 1)

        start = torch.zeros(B, T, dtype=torch.bool, device=dev)
        start[:, 1:] = x[:, :-1] == v.eos                     # 这首诗的第一个字
        last = recent(start)
        ok = (last >= 0) & (idx[None, :] > last)
        sums["行首"] += (gather(a, last) * ok[:, None, :]).sum((0, 2))
        counts["行首"] += int(ok.sum())

        is_p = torch.zeros(B, T, dtype=torch.bool, device=dev)
        is_p[:, 1:] = torch.isin(x[:, :-1], punct)
        last = recent(is_p)
        ok = (last >= 0) & (idx[None, :] > last)
        sums["标点"] += (gather(a, last) * ok[:, None, :]).sum((0, 2))
        counts["标点"] += int(ok.sum())

    return {k: (sums[k] / max(counts[k], 1)).tolist() for k in sums}


models, hists = {}, {h: [] for h in HEADS}
runs = {h: [] for h in HEADS}
params = {}
stats_seeds = []
for seed in SEEDS:
    for h in HEADS:
        model = make(h, seed)
        hist = train_lm(model, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH,
                        lr=1e-3, eval_every=200)
        val = lm_eval(model, val_tokens, CTX, batch_size=BATCH)
        hists[h].append(hist)
        runs[h].append(val)
        params[h] = count_params(model)
        if h == 4:
            stats_seeds.append(head_stats(model))
        if h == 4 and seed == 0:
            models[4] = model
        else:
            del model
        print(f"种子 {seed}  {h} 头：hd = {D // h}，验证损失 {val:.3f}")

rows = [[h, seed, runs[h][si]] for h in HEADS for si, seed in enumerate(SEEDS)]
print(table(["头数", "种子", "验证损失"], rows, align=["r", "r", "r"]))

summary = []
for h in HEADS:
    vals = runs[h]
    summary.append([h, D // h, fmt_count(params[h]),
                    f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}"])
print("三次种子的均值和标准差（每个种子下四种头数用同一初值）")
print(table(["头数", "hd", "参数量", "验证损失"], summary, align=["r", "r", "r", "r"]))

stats = {k: [statistics.mean([s[k][head] for s in stats_seeds]) for head in range(4)]
         for k in ("前一个字", "行首", "标点")}
print("4 头模型，第 2 层每个头的平均权重（3 个种子的平均）")
print(table(["头", "前一个字", "行首", "标点"],
            [[f"头 {h + 1}", stats["前一个字"][h], stats["行首"][h], stats["标点"][h]]
             for h in range(4)]))

# 一层 16 个字的热力图：4 个头各看各的，换两首诗对照（种子 0 的模型）
poems = [p for p in load_poems("test", {"七绝"})
         if len(p["text"]) == 32 and all(c in v.stoi for c in p["text"])][:2]
samples = []
for i, poem in enumerate(poems):
    text = poem["text"][:16]
    with torch.no_grad():
        _, _, atts = models[4](torch.tensor([v.encode(text)], device=dev), return_attn=True)
    samples.append({"name": f"七绝 {i + 1}", "rows": list(text), "cols": list(text),
                    "values": atts[-1][0].float().cpu().tolist()})   # [4, T, T]

rec = Rec(__file__)
rec.curve("loss", "不同头数的验证集损失（3 个种子的平均）",
          [{"name": f"{h} 头", "x": avg_curve([hist["val"] for hist in hists[h]])[0],
            "y": avg_curve([hist["val"] for hist in hists[h]])[1]} for h in HEADS],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"})
rec.heat("heads", "4 头模型第 2 层的注意力（16 个字）", samples,
         row_label="正在算的字", col_label="被看的字", slices=[f"头 {h + 1}" for h in range(4)],
         slices_label="头", range=[0, 1], note="因果掩码，上三角为零；种子 0 的模型")
rec.bar("special", "4 头模型每个头平均看向哪里", [f"头 {h + 1}" for h in range(4)],
        [{"name": k, "values": stats[k]} for k in ("前一个字", "行首", "标点")],
        y={"label": "平均注意力权重", "min": 0}, note="验证集 6 批 × 32 个窗口，第 2 层，3 个种子平均")
rec.table("seeds", "三个种子的验证损失",
          ["头数", "种子", "验证损失"], rows, align=["r", "r", "r"])
rec.save()
