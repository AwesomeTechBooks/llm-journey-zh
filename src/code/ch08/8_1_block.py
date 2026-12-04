# timeout: 120
"""一个 Pre-LN 的 Transformer 块：形状在块里走一圈，参数都在哪。

块里只有两件事：自注意力和前馈网络；每条支路外面套一个归一化，输出加回残差流。
"""
import torch
import torch.nn.functional as F

from common.fmt import table
from common.gpt import Block, GPTConfig
from common.rec import Rec
from common.train import count_params, fmt_count, seed_all

seed_all(0)
B, T, d, H = 2, 8, 384, 6
cfg = GPTConfig(vocab=5984, ctx=T, n_layer=1, n_head=H, d=d)
block = Block(cfg).eval()

x = torch.randn(B, T, d)
with torch.no_grad():
    y, att = block(x, return_attn=True)

    # 把一个块拆开，逐步记下真实张量的形状
    h1 = block.n1(x)
    q = block.attn.q(h1).view(B, T, H, d // H).transpose(1, 2)
    k = block.attn.k(h1).view(B, T, H, d // H).transpose(1, 2)
    v = block.attn.v(h1).view(B, T, H, d // H).transpose(1, 2)
    a = block.attn(h1, return_attn=True)[0]
    x1 = x + a
    h2 = block.n2(x1)
    up = block.ff.up(h2)                     # 前馈的隐层，真实张量
    f = block.ff.down(F.gelu(up))
    y2 = x1 + f

shapes = [
    ("输入", "残差流 x", list(x.shape)),
    ("第 1 条支路", "LayerNorm(x)", list(h1.shape)),
    ("", "q / k / v 投影", list(block.attn.q(h1).shape)),
    ("", "拆成 6 个头（q / k / v）", list(q.shape)),
    ("", "注意力分数（因果掩码后）", list(att.shape)),
    ("", "加权求和、拼回头", list(a.shape)),
    ("第 1 条捷径", "x + Attn(Norm(x))", list(x1.shape)),
    ("第 2 条支路", "LayerNorm(x)", list(h2.shape)),
    ("", "前馈隐层（4 倍）", list(up.shape)),
    ("", "前馈输出", list(f.shape)),
    ("第 2 条捷径", "x + MLP(Norm(x))", list(y2.shape)),
]
print(f"输入 [B, T, d] = [{B}, {T}, {d}]，{H} 个头，每个头 {d // H} 维")
print(table(["步骤", "做了什么", "形状"], [(a, b, str(c)) for a, b, c in shapes]))

print(f"\n分步结果和 block(x) 一致：{torch.allclose(y, y2, atol=1e-6)}")

parts = [
    ("注意力 q, k, v, o", sum(p.numel() for p in block.attn.parameters()), "4d² + 偏置，四张 d×d 矩阵"),
    ("前馈 up, down", sum(p.numel() for p in block.ff.parameters()), "8d² + 偏置，中间 4d 维"),
    ("两个 LayerNorm", sum(p.numel() for p in list(block.n1.parameters()) + list(block.n2.parameters())),
     "每个 2d：缩放和偏置"),
]
total = count_params(block)
print("\n块的参数账")
print(table(["部件", "参数", "怎么来的"], [(n, f"{p:,}", s) for n, p, s in parts] +
            [("合计", f"{total:,}（{fmt_count(total)}）", "注意力约 1/3，前馈约 2/3")]))

rec = Rec(__file__)
rec.table("table", "一个块里每一步的形状",
          ["步骤", "做了什么", "形状"],
          [[a, b, str(c)] for a, b, c in shapes],
          align=["l", "l", "l"],
          note=f"[B,T,d]=[{B},{T},{d}]，6 个头，前馈 4 倍；随机初始化")
rec.table("params", "一个块的参数账",
          ["部件", "参数", "怎么来的"],
          [[n, f"{p:,}", s] for n, p, s in parts] + [["合计", f"{total:,}", "注意力约 1/3，前馈约 2/3"]],
          align=["l", "r", "l"],
          note="d=384、前馈隐层 1536；偏置算在内")
rec.save()
