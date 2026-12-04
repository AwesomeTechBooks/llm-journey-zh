"""固定窗口的字符 MLP：先手算一遍 softmax/交叉熵/梯度，再训练 WINDOW 和窗口 2 两个模型。

同一个“猜下一个字”的任务，和加 α 平滑的 trigram 在同一批验证窗口上比。
"""
import torch

from common.fmt import table
from common.paths import ckpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count, seed_all
from mlp import (Trigram, WindowMLP, generate, param_breakdown, sample_windows,
                 softmax_check, train_mlp, trigram_loss)

WINDOW = 8
STEPS = 2000
PROMPT = "床前明月光，"

v, dev = vocab(), device()
V = len(v)
train_tokens, val_tokens = lm_tokens("train"), lm_tokens("val")
print(f"字表 {V:,}；训练集 {len(train_tokens):,} 个字位，验证集 {len(val_tokens):,} 个")

# ---- 一个批次上手算 softmax、交叉熵和对 logits 的梯度，再和 autograd 对 ----
seed_all(0)
model0 = WindowMLP(V, WINDOW).to(dev)
g = torch.Generator().manual_seed(7)
x, y = sample_windows(train_tokens, 8, WINDOW, g, dev)
idx = torch.arange(0, len(y), 8)[:8]          # 每段取一个位置，8 个互不相邻的字位
chk = softmax_check(model0, (x[idx], y[idx]))
hand = [
    ["交叉熵（nat/字）", f"{chk['loss_manual']:.4f}", f"{chk['loss_torch']:.4f}", f"{chk['loss_diff']:.1e}"],
    ["每行概率之和的极差", "—", "—", f"{chk['row_spread']:.1e}"],
    ["dL/dz 最大绝对差", "—", "—", f"{chk['grad_diff']:.1e}"],
]
print("\n手算和 autograd 对照（双精度，8 个字位）")
print(table(["量", "手算", "PyTorch", "差"], hand))

# ---- 参数分项：嵌入、输入、输出 ----
pb = param_breakdown(model0)
total = count_params(model0)
prows = [[k, fmt_count(n), f"{100 * n / total:.1f}%"] for k, n in pb.items()]
prows.append(["合计", fmt_count(total), "100.0%"])
print(f"\n参数分项（窗口 {WINDOW}、嵌入 64、隐层 512）")
print(table(["层", "参数", "占比"], prows))
print(f"count_params 核对：{total:,}（与分项之和 {'一致' if sum(pb.values()) == total else '不一致'}）")

# ---- 训练窗口 WINDOW 和窗口 2 的两个模型 ----
with Timer() as t8:
    model_w, hist_w = train_mlp(train_tokens, val_tokens, WINDOW, STEPS, V, seed=0, device=dev)
with Timer() as t2:
    model2, hist2 = train_mlp(train_tokens, val_tokens, 2, STEPS, V, seed=0, device=dev)
print(f"\n两个模型各 {STEPS} 步：窗口 {WINDOW} 用了 {t8.seconds:.0f} 秒，窗口 2 用了 {t2.seconds:.0f} 秒")

best_w = min(hist_w["val"], key=lambda kv: kv[1])
best2 = min(hist2["val"], key=lambda kv: kv[1])
tri = Trigram(train_tokens, V, alpha=0.1)
tri_loss, unseen = trigram_loss(train_tokens, val_tokens, WINDOW, V, tri=tri)
rows = [
    [f"窗口 {WINDOW} MLP", WINDOW, fmt_count(count_params(model_w)), f"{best_w[1]:.3f}", best_w[0]],
    ["窗口 2 MLP", 2, fmt_count(count_params(model2)), f"{best2[1]:.3f}", best2[0]],
    ["trigram α=0.1", 2, "计数表", f"{tri_loss:.3f}", "—"],
]
print("\n同一批验证窗口（20 批 × 512 个字位）")
print(table(["模型", "窗口", "参数量", "最好验证损失（nat/字）", "最好步数"], rows))
print(f"窗口 {WINDOW} 比窗口 2 低 {best2[1] - best_w[1]:.3f} nat/字")
print(f"trigram 的验证上下文里有 {unseen:.1%} 没在训练集里出现过")

# ---- 同样从“床前明月光，”接着写 32 个字 ----
def tri_generate(prompt, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = list(prompt)
    for _ in range(n):
        nxt = tri.sample(ids[-2], ids[-1], g, smooth=False)
        if nxt == v.eos:
            break
        ids.append(nxt)
    return ids[len(prompt):]


print(f"\n从“{PROMPT}”接着写 32 个字（两个 MLP 温度 0.8；trigram 按原始计数、不加平滑）")
print(f"  窗口 {WINDOW}：{v.decode(generate(model_w, v.encode(PROMPT), 32, v, dev, seed=0))}")
print(f"  窗口 2：{v.decode(generate(model2, v.encode(PROMPT), 32, v, dev, seed=0))}")
print(f"  trigram：{v.decode(tri_generate(v.encode(PROMPT), 32))}")

# ---- 几个字对的余弦相似度 ----
emb = model_w.embed.weight.detach().float()
unit = emb / emb.norm(dim=1, keepdim=True)
pairs = [("月", "明"), ("月", "夜"), ("山", "水"), ("天", "地"), ("花", "草"), ("春", "秋"), ("江", "河"), ("日", "月")]
crows = [[f"{a}–{b}", f"{float(unit[v.stoi[a]] @ unit[v.stoi[b]]):.3f}"] for a, b in pairs]
print("\n几个字对的余弦相似度")
print(table(["字对", "余弦"], crows, align=["l", "r"]))

torch.save({"state": model_w.state_dict(), "window": WINDOW, "dim": 64, "hidden": 512,
            "vocab": V, "val": best_w[1], "step": best_w[0], "unseen": unseen},
           ckpt("ch02/mlp.pt"))

rec = Rec(__file__)
rec.table("hand", "手算 softmax/交叉熵/梯度和 autograd 对照", ["量", "手算", "PyTorch", "差"], hand,
          align=["l", "r", "r", "r"], note="双精度；一个批次里的 8 个字位")
rec.table("params", f"窗口 {WINDOW} 模型的参数分项", ["层", "参数", "占比"], prows,
          align=["l", "r", "r"], note=f"窗口 {WINDOW}、嵌入 64、隐层 512；和 count_params 核对一致")
rec.table("compare", f"窗口 {WINDOW}、窗口 2 和 trigram 在同一批窗口上的损失",
          ["模型", "窗口", "参数量", "最好验证损失（nat/字）", "最好步数"], rows,
          align=["l", "r", "r", "r", "r"], note=f"验证集固定 20 批窗口，每批 512 个字位；trigram 加 α=0.1 平滑")
rec.curve("loss", f"验证集损失：窗口 {WINDOW}、窗口 2 和 trigram",
          [{"name": f"窗口 {WINDOW} MLP", "x": [s for s, _ in hist_w["val"]], "y": [l for _, l in hist_w["val"]]},
           {"name": "窗口 2 MLP", "x": [s for s, _ in hist2["val"]], "y": [l for _, l in hist2["val"]]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）", "ref": [{"y": tri_loss, "label": "trigram"}]},
          note="同一批验证窗口；trigram 是加 α=0.1 平滑的计数表")
rec.save()
