# needs: ch02/2_1_mlp_lm
"""用“床前明月光”五个字看 one-hot 和嵌入查表：编号、内积、矩阵乘法。"""
import torch

from common.fmt import table
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec

CHARS = "床前明月光"

v = vocab()
V = len(v)
ck = torch.load(ckpt("ch02/mlp.pt"), map_location="cpu")
E = ck["state"]["embed.weight"].float()
assert E.shape == (V, ck["dim"]), E.shape
ids = [v.stoi[c] for c in CHARS]

print(f"字表 {V:,} 个；0–3 号是四个特殊符号：{'、'.join(v.itos[:4])}")
print("五个字的编号：" + "、".join(f"{c} {i}" for c, i in zip(CHARS, ids)))

# ---- “月”的 one-hot：V 维里只有一位是 1 ----
i_yue = v.stoi["月"]
yue = torch.zeros(V)
yue[i_yue] = 1
print(f"“月”的 one-hot：长度 {len(yue):,}，编号 {i_yue} 那一位是 1，"
      f"{int((yue == 0).sum()):,} 位是 0，所有元素之和 {yue.sum().item():.0f}")

# ---- 五个字两两的内积：只有自己和自己乘才是 1 ----
X = torch.zeros((len(CHARS), V))
X[torch.arange(len(CHARS)), torch.tensor(ids)] = 1
gram = (X @ X.T).long()
rows = [[c, *gram[k].tolist()] for k, c in enumerate(CHARS)]
print("\n五个字 one-hot 两两的内积")
print(table(["字", *CHARS], rows))

# ---- 查表就是 one-hot 乘嵌入矩阵 ----
diff1 = (yue @ E - E[i_yue]).abs().max().item()
diff5 = (X @ E - E[torch.tensor(ids)]).abs().max().item()
print(f"one-hot(月) @ E 和 E[{i_yue}] 的逐元素最大差：{diff1:.1e}")
print(f"{len(CHARS)} × {V:,} 的 one-hot 矩阵乘 E 和 E[ids] 的逐元素最大差：{diff5:.1e}")

# ---- 嵌入表长什么样：每行 64 个数，先看前 6 个 ----
print(f"\n嵌入表：{E.shape[0]:,} 行 × {E.shape[1]} 列")
head = ["字", "编号"] + [f"第 {j} 维" for j in range(1, 7)]
rows = [[c, i] + [f"{x:.4f}" for x in E[i, :6].tolist()] for c, i in zip(CHARS, ids)]
print(table(head, rows))

# ---- 录 one-hot 表：0、1、2 号，五个字的编号，最后一个位置；中间断开处用 … ----
rec = Rec(__file__)
pos = [0, 1, 2] + sorted(ids) + [V - 1]
assert len(set(pos)) == len(pos)
entries = []
for k, p in enumerate(pos):
    entries.append(("pos", p))
    if k + 1 < len(pos) and pos[k + 1] != p + 1:
        entries.append(("gap", None))
columns = ["字", "编号"] + [str(p) if kind == "pos" else "…" for kind, p in entries]
rows = []
for j in range(len(CHARS)):          # 行按诗句顺序，列按编号
    row = [CHARS[j], ids[j]]
    row += ["…" if kind == "gap" else int(X[j, p]) for kind, p in entries]
    rows.append(row)
rec.table("onehot", "床前明月光五个字的 one-hot", columns, rows,
          align=["l", "r"] + ["r"] * len(entries),
          note="省略号处全是 0；每行只有自己编号那一位是 1。")

columns = ["字", "编号"] + [f"第 {j} 维" for j in range(1, 7)] + ["…"]
rows = [[c, i] + [f"{x:.4f}" for x in E[i, :6].tolist()] + ["…"]
        for c, i in zip(CHARS, ids)]
rec.table("embed", "同样五个字在嵌入表里的行（前 6 维）", columns, rows,
          align=["l", "r"] + ["r"] * 7,
          note=f"嵌入表 {E.shape[0]:,} 行 × {E.shape[1]} 列，这里只列 {len(CHARS)} 行的前 6 列；数是训练出来的。")
rec.save()
