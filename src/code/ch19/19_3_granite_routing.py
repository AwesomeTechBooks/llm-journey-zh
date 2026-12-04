"""19.3 Granite 1B-A400M 的路由：中文、英文、Python 三段各 128 个 token，hook 24 个 router。"""
import torch
from collections import Counter

from common.fmt import pct, table
from common.hf import load, token_pieces
from common.rec import Rec
from common.train import device

N_TOK = 128
STRIP_LAYER = 11          # 第 12 层（从 0 计）
GROUP = 4                 # strip 的配色上限是 16 类，32 个专家按编号 4 个一组画成 8 色
dev = device()

TEXTS = {
    "中文": (
        "君不见黄河之水天上来，奔流到海不复回。君不见高堂明镜悲白发，朝如青丝暮成雪。"
        "人生得意须尽欢，莫使金樽空对月。天生我材必有用，千金散尽还复来。"
        "烹羊宰牛且为乐，会须一饮三百杯。岑夫子，丹丘生，将进酒，杯莫停。"
        "与君歌一曲，请君为我倾耳听。钟鼓馔玉不足贵，但愿长醉不复醒。"
    ),
    "英文": (
        "Mixture of experts models replace the feed-forward network of a transformer block with many smaller experts. "
        "A router looks at each token and selects only a few experts, so the total number of parameters can grow while the computation for each token stays small. "
        "The router is trained together with the rest of the network, and a load balancing term keeps the experts busy. "
        "At inference time, the selected experts are scattered across memory, which makes the arithmetic less friendly to a GPU than one large dense matrix. "
        "This is why real systems group tokens by expert and use fused kernels. "
        "The same idea appears in many recent language models, including those designed for long contexts and multilingual text."
    ),
    "Python": (
        "import torch\n\n"
        "def route(logits, k):\n"
        "    p = torch.softmax(logits, -1)\n"
        "    w, idx = p.topk(k, -1)\n"
        "    w = w / w.sum(-1, keepdim=True)\n"
        "    out = torch.zeros_like(logits)\n"
        "    for e in range(p.shape[-1]):\n"
        "        rows = (idx == e).nonzero()[0]\n"
        "        if rows.numel():\n"
        "            out[rows] += w[rows] * expert(e, logits[rows])\n"
        "    return out\n"
        "# end of route here.\n"
    ),
}


def fit_tokens(tok, text, n):
    """把一段文字重复、截断到正好 n 个 token（不补 BOS）。"""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]


tok, model = load("granite-3.1-1b-a400m-instruct")
n_layer = model.config.num_hidden_layers
n_exp = model.config.num_local_experts
topk = model.config.num_experts_per_tok

# ANCHOR: hook
# 先按名字找 router：transformers 5.25 里是 block_sparse_moe.router，旧版是 ...router.layer。
routers = [(name, mod) for name, mod in model.named_modules()
           if name.endswith("block_sparse_moe.router") or name.endswith("block_sparse_moe.router.layer")]
assert len(routers) == n_layer, f"找到 {len(routers)} 个 router，预期 {n_layer} 个"
print(f"找到 {len(routers)} 个路由器，第 1 个是 {routers[0][0]}，最后一个 {routers[-1][0]}")

captured = {}
handles = []
for layer, (_name, router) in enumerate(routers):
    def hook(mod, inp, out, layer=layer):
        logits = out[0] if isinstance(out, tuple) else out
        captured[layer] = logits.detach().float().cpu()
    handles.append(router.register_forward_hook(hook))
# ANCHOR_END: hook

counts = torch.zeros(len(TEXTS), n_layer, n_exp)
strip_tokens, strip_cats, sample_top1 = [], [], []
for si, (lang, text) in enumerate(TEXTS.items()):
    ids = fit_tokens(tok, text, N_TOK)
    with torch.no_grad():
        model(torch.tensor([ids], dtype=torch.long, device=dev))
    for layer in range(n_layer):
        logits = captured[layer]                          # [T, E]，router 拿到的是拍平后的 token
        picked = logits.topk(topk, dim=-1).indices       # [T, k]
        for e in range(n_exp):
            counts[si, layer, e] += (picked == e).sum()
        if layer == STRIP_LAYER:
            top1 = logits.argmax(-1).tolist()

    # 字节级 BPE 的一个汉字可能拆成几个 token，逐个 decode 会得到“�”。把 bytes 拼回去。
    pieces = token_pieces(tok, tok.decode(ids))[:N_TOK]
    if len(pieces) != N_TOK:
        pieces = [{"text": tok.decode([i]), "id": i} for i in ids]
    start = len(strip_tokens)
    acc, owner = b"", None
    for t, piece in enumerate(pieces):
        if "bytes" in piece:
            if owner is None:
                owner = t
            acc += bytes.fromhex(piece["bytes"].replace(" ", ""))
            try:
                ch = acc.decode("utf-8")
            except UnicodeDecodeError:
                continue
            strip_tokens.append(ch)
            strip_cats.append(int(top1[owner]) // GROUP)
            acc, owner = b"", None
        else:
            if acc:
                strip_tokens.append(acc.decode("utf-8", "ignore"))
                strip_cats.append(int(top1[owner]) // GROUP)
                acc, owner = b"", None
            strip_tokens.append(piece["text"])
            strip_cats.append(int(top1[t]) // GROUP)
    sample_top1.append(top1)
    strip_tokens.append("◆")
    strip_cats.append(0)
    print(f"{lang}：{N_TOK} token，开头是“{tok.decode(ids[:12]).replace(chr(10), ' ')}…”")

for h in handles:
    h.remove()

# 含换行和缩进的 token 拆成“纯换行 + 空格”，否则渲染器会把整块色块拉高跨行。
clean_tokens, clean_cats = [], []
for token, cat in zip(strip_tokens, strip_cats):
    parts = token.split("\n")
    for j, part in enumerate(parts):
        if j:
            clean_tokens.append("↵")
            clean_cats.append(0)
        if part:
            clean_tokens.append(part)
            clean_cats.append(cat)
strip_tokens, strip_cats = clean_tokens, clean_cats

print("\n第 12 层第一选择专家（4 个一组）的分布（按 128 个 token 统计）：")
for lang, top1 in zip(TEXTS, sample_top1):
    cnt = Counter(int(e) // GROUP for e in top1)
    top = "，".join(f"E{g * GROUP}–{g * GROUP + GROUP - 1} {pct(c / len(top1))}" for g, c in cnt.most_common(2))
    print(f"{lang}：{top}")

share = (counts / (N_TOK * topk)).numpy()                 # 每层每专家分到的路由份额
hi = float(share.max())
print(f"\n均匀时每个专家分到 {pct(1 / n_exp)}；实测最高 {pct(hi)}（{hi * n_exp:.2f} 倍均匀）")

# 每层：各语言最大份额，以及三种语言两两之间的总变差距离（0 = 同分布）
rows = []
for layer in range(n_layer):
    a, b, c = share[0, layer], share[1, layer], share[2, layer]
    tv = lambda x, y: 0.5 * float(abs(x - y).sum())
    rows.append([
        f"第 {layer + 1} 层",
        pct(a.max()), pct(b.max()), pct(c.max()),
        pct(tv(a, b)), pct(tv(a, c)), pct(tv(b, c)),
    ])
header = ["层", "中文最大", "英文最大", "代码最大", "中英 TV", "中码 TV", "英码 TV"]
print(table(header, rows, align=["l", "r", "r", "r", "r", "r", "r"]))
pool = counts.sum(0)                                      # [层, 专家]，三段合在一起
g = torch.Generator().manual_seed(0)
null = []
for L in range(n_layer):
    p = pool[L] / pool[L].sum()
    for _ in range(50):
        a = torch.bincount(torch.multinomial(p, N_TOK * topk, replacement=True, generator=g), minlength=n_exp).float()
        b = torch.bincount(torch.multinomial(p, N_TOK * topk, replacement=True, generator=g), minlength=n_exp).float()
        null.append(0.5 * float((a / a.sum() - b / b.sum()).abs().sum()))
print(f"\n同样本量的抽样噪声（同分布两组 {N_TOK * topk} 次路由的 TV 平均）：{pct(sum(null) / len(null))}")
for pair, i, j in [("中英", 0, 1), ("中码", 0, 2), ("英码", 1, 2)]:
    tv_mean = sum(0.5 * float(abs(share[i, L] - share[j, L]).sum()) for L in range(n_layer)) / n_layer
    print(f"{pair} 的 24 层平均 TV：{pct(tv_mean)}")

order = list(range(n_layer))
rec = Rec(__file__)
rec.heat(
    "routing_heat", "Granite 每层每个专家的路由份额",
    [{
        "name": lang,
        "rows": [f"第 {L + 1} 层" for L in order],
        "cols": [f"E{e}" for e in range(n_exp)],
        "values": share[si].tolist(),
    } for si, lang in enumerate(TEXTS)],
    row_label="层", col_label="专家", range=[0, max(hi, 0.0625)],
    samples_label="输入",
    note=f"每段 {N_TOK} 个 token、top-{topk} 共 {N_TOK * topk} 次路由；均匀为 {1 / n_exp:.3f}",
)
rec.strip(
    "routing_strip", "第 12 层每个 token 的第一选择专家（4 个一组）",
    strip_tokens,
    [{"name": "第 12 层", "cats": strip_cats,
      "catNames": [f"E{a}–{a + GROUP - 1}" for a in range(0, n_exp, GROUP)]}],
    note="配色上限 16 类，32 个专家每 4 个一组；◆ 分隔中文/英文/Python 三段，↵ 表示换行，中文按字合并",
)
rec.save()
