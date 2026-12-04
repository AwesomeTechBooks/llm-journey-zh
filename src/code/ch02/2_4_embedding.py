# needs: ch02/2_1_mlp_lm
"""加载 2.2 节训好的嵌入：查 6 个代表字的高维近邻，再把 300 个字投影到二维。"""
import torch

from common.fmt import table
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import device, fmt_count
from mlp import WindowMLP

CHARS = ["月", "山", "水", "风", "花", "春"]
GROUPS = {
    "数字": "一二三四五六七八九十百千万两半双",
    "颜色": "红白青绿碧紫黄丹朱翠苍黑",
    "天象": "日月星云风雨雪霜露霞天烟",
    "方位": "东西南北上下前后中外内左右",
}

v, dev = vocab(), device()
V = len(v)
ck = torch.load(ckpt("ch02/mlp.pt"), map_location="cpu")
state = ck["state"]
model = WindowMLP(V, ck["window"]).to(dev)
model.load_state_dict(state)
emb = model.embed.weight.detach().float().cpu()
unit = emb / emb.norm(dim=1, keepdim=True)
print(f"2.2 节的窗口 {ck['window']} MLP：验证损失 {ck['val']:.3f}（第 {ck['step']} 步），"
      f"嵌入 {V:,} × {emb.shape[1]}，合计 {fmt_count(sum(p.numel() for p in model.parameters()))} 参数")

# ---- 6 个代表字的高维近邻：全部字，以及只看常用 300 字 ----
COMMON = 300
PUNCT = set("，。？！；：")
common_chars = [c for c in v.itos[4:] if c not in PUNCT][:COMMON]
common = torch.zeros(V, dtype=torch.bool)
common[[v.stoi[c] for c in common_chars]] = True
rows = []
for ch in CHARS:
    i = v.stoi[ch]
    sims = unit @ unit[i]
    sims[:4] = -2.0                     # 4 个特殊符号不算字
    sims[i] = -2.0
    vals, idx = torch.topk(sims, 6)
    near = "、".join(f"{v.itos[j]}\u00a0{s:.2f}" for s, j in zip(vals.tolist(), idx.tolist()))
    sims[~common] = -2.0
    vals, idx = torch.topk(sims, 6)
    near_c = "、".join(f"{v.itos[j]}\u00a0{s:.2f}" for s, j in zip(vals.tolist(), idx.tolist()))
    rows.append([ch, near, near_c])
print("\n64 维里的最近 6 个字（余弦相似度，排除自己）")
print(table(["字", "全部字", "常用 300 个字"], rows, align=["l", "l", "l"]))

# ---- 300 个常用字的二维 PCA ----
chars = []
for g in GROUPS.values():
    chars += [c for c in g if c in v.stoi and c not in chars]
pool = [c for c in v.itos[4:] if c not in PUNCT and c not in chars]
chars += pool[:300 - len(chars)]
ids = [v.stoi[c] for c in chars]
X = emb[ids]
Xc = X - X.mean(dim=0, keepdim=True)
U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
scores = U * S
for k in range(2):                       # 主成分的符号是任意的，固定成可复现的方向
    j = int(Vh[k].abs().argmax())
    if Vh[k, j] < 0:
        scores[:, k] = -scores[:, k]
        Vh[k] = -Vh[k]
var = (S ** 2) / (S ** 2).sum()

group_of = {}
for name, g in GROUPS.items():
    for c in g:
        group_of[c] = name
LABELS = set("月山水风花春是梦柳碧秋泉鸟叶香")
points = []
for n, c in enumerate(chars):
    group = group_of.get(c, "其他")
    points.append({"x": float(scores[n, 0]), "y": float(scores[n, 1]), "label": c,
                   "group": group, "show": c in LABELS})
counts = {g: sum(1 for c in chars if group_of.get(c, "其他") == g) for g in list(GROUPS) + ["其他"]}
print(f"\nPCA：{len(chars)} 个字，前两个主成分解释 {100 * float(var[:2].sum()):.1f}% 的方差")
print("二维最近 6 个（欧氏距离）")
idx_of = {c: i for i, c in enumerate(chars)}
for ch in ("风", "月"):
    n = idx_of[ch]
    d = torch.norm(scores[:, :2] - scores[n, :2], dim=1)
    d[n] = 1e9
    vals, ii = torch.topk(d, 6, largest=False)
    print(f"  {ch}：" + "、".join(f"{chars[j]}\u00a0{float(x):.2f}" for x, j in zip(vals, ii)))
print("分组：" + "、".join(f"{g} {n}" for g, n in counts.items()))

rec = Rec(__file__)
rec.table("neighbors", "6 个代表字的 64 维最近邻", ["字", "全部字", "常用 300 个字"], rows,
          align=["l", "l", "l"], note="余弦相似度，排除 4 个特殊符号和自己；常用字按训练集频次取前 300 个")
rec.scatter("pca", "300 个字的二维投影（PCA）", points, groups=list(GROUPS) + ["其他"],
            x={"label": "第 1 主成分"}, y={"label": "第 2 主成分"}, labels="auto",
            note=f"2.2 节训好的 64 维嵌入；前两个主成分合计解释 {100 * float(var[:2].sum()):.1f}% 的方差；风的二维近邻梦、是、柳、碧几乎重合")
rec.save()
