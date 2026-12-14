# needs: ch02/2_1_mlp_lm
"""拿训练好的窗口 8 模型对“白日依山尽，黄河”做一次前向，打印每一步的形状和下一个字的概率。"""
import torch

from common.fmt import table
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from mlp import WindowMLP

WINDOW_TEXT = "白日依山尽，黄河"

v = vocab()
V = len(v)
ck = torch.load(ckpt("ch02/mlp.pt"), map_location="cpu")
model = WindowMLP(V, ck["window"]).eval()
model.load_state_dict(ck["state"])

assert len(WINDOW_TEXT) == model.cfg.ctx, (len(WINDOW_TEXT), model.cfg.ctx)
assert all(c in v.stoi and v.stoi[c] != v.unk for c in WINDOW_TEXT), WINDOW_TEXT
ids = [v.stoi[c] for c in WINDOW_TEXT]

print(f"训练好的窗口 {model.cfg.ctx} 模型：验证损失 {ck['val']:.3f}（第 {ck['step']} 步），字表 {V:,} 个")
print("八个字的编号：" + "、".join(f"{c} {i}" for c, i in zip(WINDOW_TEXT, ids)))


def shape(t):
    """从张量本身读形状，写成 [1, 8, 64] 这样。"""
    return "[" + ", ".join(str(d) for d in t.shape) + "]"


with torch.no_grad():
    x = torch.tensor([ids])                       # [1, 8]
    e = model.embed(x)                            # [1, 8, 64]
    flat = e.flatten(1)                           # [1, 512]
    h = torch.tanh(flat @ model.fc1.weight.T + model.fc1.bias)      # [1, 512]
    logits = h @ model.fc2.weight.T + model.fc2.bias                # [1, 5984]
    p = torch.softmax(logits, dim=-1)             # [1, 5984]
    logits_ref = model(x)[0]
diff = (logits - logits_ref).abs().max().item()

print("\n每一步的形状")
print(f"编号：{shape(x)}")
print(f"查表后：{shape(e)}")
print(f"拼接后：{shape(flat)}")
print(f"隐层 tanh 后：{shape(h)}，最小值 {h.min():.3f}，最大值 {h.max():.3f}")
print(f"输出分数：{shape(logits)}，最小值 {logits.min():.3f}，最大值 {logits.max():.3f}")
print(f"softmax 后：{shape(p)}，所有概率之和 {p.sum():.4f}")
print(f"手算 logits 和 model(x)[0] 的最大差：{diff:.1e}")

probs, top = torch.topk(p[0], 10)
rows = [[r, v.itos[i], f"{100 * pr:.1f}%"]
        for r, (pr, i) in enumerate(zip(probs.tolist(), top.tolist()), 1)]
print("\n下一个字概率最高的 10 个")
print(table(["名次", "字", "概率"], rows))

top1 = int(top[0])
print(f"\n概率最高的字：{v.itos[top1]}（{100 * probs[0]:.1f}%），解码结果：{v.decode([top1])}")
i_ru = v.stoi["入"]
rank = int((p[0] > p[0, i_ru]).sum()) + 1
print(f"“入”的名次：第 {rank} 名，概率 {100 * p[0, i_ru]:.1f}%")
print("隐层前 8 个值：" + "、".join(f"{x:.3f}" for x in h[0, :8].tolist()))

rec = Rec(__file__)
rec.bar("next", "“白日依山尽，黄河”之后的下一个字",
        [v.itos[i] for i in top.tolist()],
        [{"name": "概率", "values": probs.tolist()}],
        y={"label": "概率", "percent": True, "min": 0},
        note="窗口 8 模型，训练好的参数；只列概率最高的 10 个字，不采样")
rec.table("shapes", "一个窗口走一遍前向：每一步的形状",
          ["步骤", "形状", "说明"],
          [[n, shape(t), desc] for n, (t, desc) in enumerate([
              (x, "八个字的编号"),
              (e, "查嵌入表"),
              (flat, f"{model.cfg.ctx} × {model.cfg.dim} 拼成一条"),
              (h, "过 fc1 再 tanh"),
              (logits, "过 fc2 得分数"),
              (p, "softmax 成概率"),
          ], 1)],
          align=["r", "r", "l"],
          note="输入“白日依山尽，黄河”；CPU 上一次前向，参数是训练好的")
rec.save()
