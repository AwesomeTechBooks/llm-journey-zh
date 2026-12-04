# needs: ch18/18_2_collapse
"""18.3 专家到底在分工什么：在测试集七绝上统计不同字类落入各专家的比例，并录制逐字路由。"""
import torch

from common.fmt import pct, table
from common.gpt import load
from common.paths import ckpt
from common.poems import load_poems, sample, tone_table, vocab
from common.rec import Rec
from common.train import device

PUNCT = set("，。？！、；：")
CATEGORIES = ["全体", "标点", "句首", "句末", "平声", "仄声", "高频", "低频"]
SHOW_LAYER = 2       # 第 3 层（从 0 计）

v, dev = vocab(), device()
tones = tone_table()
model, _ = load(ckpt("ch18/moe_aux.pt"), device=dev)
model.eval()
n_layer = model.cfg.n_layer
n_exp = model.cfg.moe.experts

# 取测试集全部标准七绝（4 句×7 字，便于精确标注句首、句末）
qijue = [p for p in load_poems("test", forms={"七绝"})
         if len(p["lines"]) == 4 and all(len(ln) == 7 for ln in p["lines"])]

# 统计每层 [类别][专家] 的 top-1 命中次数
counts = torch.zeros(n_layer, len(CATEGORIES), n_exp, dtype=torch.long)
cat_totals = [0] * len(CATEGORIES)

with torch.no_grad():
    seqs = [v.encode(p["text"]) for p in qijue]
    for i in range(0, len(seqs), 64):
        batch = seqs[i:i + 64]
        T = max(len(s) for s in batch)
        x = torch.full((len(batch), T), v.pad, dtype=torch.long, device=dev)
        for bi, s in enumerate(batch):
            x[bi, :len(s)] = torch.tensor(s, dtype=torch.long)
        model(x)
        top1_layers = [r["idx"][..., 0].cpu() for r in model.routes()]
        for bi, p in enumerate(qijue[i:i + 64]):
            text = p["text"]
            for pos, ch in enumerate(text):
                if pos >= T:
                    break
                cats = [0]                                     # 全部字（基线）
                if ch in PUNCT:
                    cats.append(1)
                else:
                    in_line = pos % 8
                    if in_line == 0:
                        cats.append(2)
                    if in_line == 6:
                        cats.append(3)
                    t = tones.get(ch)
                    if t == "平":
                        cats.append(4)
                    elif t == "仄":
                        cats.append(5)
                    cid = v.stoi.get(ch, v.unk)
                    if 4 <= cid < 504:
                        cats.append(6)
                    else:
                        cats.append(7)
                for c in cats:
                    cat_totals[c] += 1
                    for L in range(n_layer):
                        counts[L, c, int(top1_layers[L][bi, pos])] += 1

probs = counts.float() / counts.sum(-1, keepdim=True).clamp_min(1.0)

print(f"测试集标准七绝共 {len(qijue)} 首（合计 {cat_totals[0]} 字，含标点）")
print("各类别字数：" + "，".join(f"{c} {n}" for c, n in zip(CATEGORIES[1:], cat_totals[1:])))
print(f"\n第 {SHOW_LAYER + 1} 层（top-1 路由，每行之和 = 100%，首行为全体基线）：")
rows = []
for ci, c in enumerate(CATEGORIES):
    row = probs[SHOW_LAYER, ci].tolist()
    rows.append([c] + [pct(x) for x in row] + [pct(max(row))])
print(table(["类别"] + [f"E{e}" for e in range(n_exp)] + ["最高"], rows, align=["l"] + ["r"] * (n_exp + 1)))

print("\n各层各类别相对全体基线的最大总变差距离（0% 表示与全体完全同分布，越大越偏科）：")
tv_rows = []
for L in range(n_layer):
    base = probs[L, 0]
    tvs = [0.5 * float((probs[L, ci] - base).abs().sum()) for ci in range(1, len(CATEGORIES))]
    tv_rows.append([f"第 {L + 1} 层"] + [pct(x) for x in tvs])
print(table(["层"] + CATEGORIES[1:], tv_rows, align=["l"] + ["r"] * (len(CATEGORIES) - 1)))

# 抽取 3 首七绝做逐字 strip（96 字）
picks = sample(qijue, 3, seed=7)
strip_tokens = []
strip_tracks = [[] for _ in range(n_layer)]
with torch.no_grad():
    for pi, p in enumerate(picks):
        text = p["text"]
        x = torch.tensor([v.encode(text)], dtype=torch.long, device=dev)
        model(x)
        top1_layers = [r["idx"][0, :, 0].cpu().tolist() for r in model.routes()]
        for pos, ch in enumerate(text):
            strip_tokens.append(ch)
            for L in range(n_layer):
                strip_tracks[L].append(top1_layers[L][pos])
            if pos in (15, 31) and not (pi == len(picks) - 1 and pos == 31):
                strip_tokens.append("\n")
                for L in range(n_layer):
                    strip_tracks[L].append(0)

print("\n逐字展示的 3 首七绝：")
for p in picks:
    print(f"  {p['author']}《{p['title']}》：{p['text']}")

order = [SHOW_LAYER] + [L for L in range(n_layer) if L != SHOW_LAYER]
# 热力图转置为 [层][专家][类别]，行标签 E0–E7 更紧凑，窄屏下无需横向滚动；默认显示第 3 层
heat_vals = probs[order].transpose(1, 2).tolist()

rec = Rec(__file__)
rec.heat(
    "category_expert",
    "不同字类在各专家的 top-1 路由分布",
    [{
        "name": f"测试集 {len(qijue)} 首七绝",
        "rows": [f"E{e}" for e in range(n_exp)],
        "cols": CATEGORIES,
        "values": heat_vals,
    }],
    row_label="专家",
    col_label="字的类别",
    slices=[f"第 {L + 1} 层" for L in order],
    slices_label="层",
    range=[0, 1],
    note="每列和为 1，首列“全体”是基线；默认显示第 3 层，可切换其他层",
)
rec.strip(
    "routing",
    "三首七绝每个字被路由到哪个专家（top-1）",
    strip_tokens,
    [{"name": f"第 {L + 1} 层", "cats": strip_tracks[L], "catNames": [f"专家 {e}" for e in range(n_exp)]}
     for L in order],
    note="测试集 3 首七绝（96 字）；默认显示第 3 层，可切换其他层",
)
rec.save()
