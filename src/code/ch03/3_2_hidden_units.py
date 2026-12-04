# needs: ch03/3_1_rnn_poem
# timeout: 120
"""隐状态里有没有位置和换行：在固定的一首七绝上，逐个单元算相关系数。"""
import torch

from common.fmt import table
from common.paths import ckpt
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import device, fmt_count
from rnn import hidden_states, load

v, dev = vocab(), device()

# 固定一首七绝：测试集里第一首 32 个字、每个字都在字表里的
poem = next(p for p in load_poems("test", {"七绝"})
            if len(p["text"]) == 32 and all(c in v.stoi for c in p["text"]))
text = poem["text"]
print(f"《{poem['title']}》{poem['author']}")
print(text)

model, ck = load(ckpt("ch03/rnn.pt"), dev)
H = hidden_states(model, v.encode(text), dev)          # [32, 256]
T = len(text)
dist = torch.tensor([7 - i % 8 for i in range(T)], dtype=torch.float)   # 距本句换行还有几个字
pos = torch.tensor([i % 8 for i in range(T)], dtype=torch.float)        # 句内第几个字


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


r_dist = torch.tensor([corr(H[:, u], dist) for u in range(H.shape[1])])
r_pos = torch.tensor([corr(H[:, u], pos) for u in range(H.shape[1])])
order = r_dist.abs().argsort(descending=True)[:5]

print(f"参数 {fmt_count(sum(p.numel() for p in model.parameters()))}，隐层 {H.shape[1]} 个单元，"
      f"在 {T} 个字的位置上算 Pearson 相关")
print(table(["单元", "r（距换行）", "r（句内位置）"],
            [[f"单元 {u}", f"{r_dist[u]:+.3f}", f"{r_pos[u]:+.3f}"] for u in order.tolist()]))

# 画图时每个字后面插一个换行符，只为了排版；轨道在换行处补 0
tokens, unit_vals, dist_vals = [], [], []
for i, c in enumerate(text):
    tokens.append(c)
    unit_vals.append(round(float(H[i, order[0]]), 4))
    dist_vals.append(int(dist[i]))
    if i % 8 == 7:
        tokens.append("\n")
        unit_vals.append(0.0)
        dist_vals.append(0)

top = order[0].item()
m = max(abs(min(unit_vals)), abs(max(unit_vals)))
rec = Rec(__file__)
rec.strip("strip", f"第 {top} 号单元沿着这首诗的取值",
          tokens,
          [{"name": f"单元 {top}", "values": unit_vals, "range": [-m, m], "diverging": True},
           {"name": "距换行（字）", "values": dist_vals, "range": [0, 7]}],
          note="换行符是为排版加的，不参与相关计算；距换行从 7 数到 0")
rec.table("corr", "和换行距离最相关的 5 个单元",
          ["单元", "r（距换行）", "r（句内位置）"],
          [[f"单元 {u}", round(float(r_dist[u]), 3), round(float(r_pos[u]), 3)] for u in order.tolist()],
          align=["l", "r", "r"], note="一首七绝、32 个字的位置上算 Pearson 相关")
rec.save()
