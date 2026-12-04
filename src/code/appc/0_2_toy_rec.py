"""在自建的 2 层玩具模型上使用 Rec：训练 50 步，用 hook 录下 heat、strip 和 curve。"""
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.fmt import table
from common.poems import load_poems, lm_tokens, sample, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, lm_batches, seed_all

STEPS = 50
BATCH = 64
CTX = 32
D = 32
LR = 1e-2


class ToyLM(nn.Module):
    """教学用的 2 层字符级 GRU 语言模型。"""

    def __init__(self, vocab_size, d=D):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.layer1 = nn.GRU(d, d, batch_first=True)
        self.layer2 = nn.GRU(d, d, batch_first=True)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, idx):
        x = self.emb(idx)               # [B, T, d]
        h1, _ = self.layer1(x)          # [B, T, d]
        h2, _ = self.layer2(h1)         # [B, T, d]
        return self.head(h2)            # [B, T, V]


@torch.no_grad()
def eval_loss(model, tokens, dev):
    model.eval()
    g = torch.Generator().manual_seed(1234)
    total = 0.0
    for _ in range(10):
        x, y = lm_batches(tokens, BATCH, CTX, g, dev)
        logits = model(x)
        total += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)))
    model.train()
    return total / 10


seed_all(0)
dev = device()
v = vocab()
train_tok = lm_tokens("train")
val_tok = lm_tokens("val")

model = ToyLM(len(v), D).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=LR)
gen = torch.Generator().manual_seed(0)

train_x, train_y = [], []
val_x, val_y = [0], [eval_loss(model, val_tok, dev)]
for step in range(1, STEPS + 1):
    x, y = lm_batches(train_tok, BATCH, CTX, gen, dev)
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    train_x.append(step)
    train_y.append(loss.item())
    if step % 5 == 0:
        val_x.append(step)
        val_y.append(eval_loss(model, val_tok, dev))

# ANCHOR: hook
acts = {}


def grab(name):
    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        acts[name] = h.detach().float().cpu()   # [B, T, d]
    return hook


handles = [
    model.emb.register_forward_hook(grab("嵌入")),
    model.layer1.register_forward_hook(grab("第 1 层")),
    model.layer2.register_forward_hook(grab("第 2 层")),
]
# ANCHOR_END: hook

model.eval()
wujue = [p["text"] for p in load_poems("test", {"五绝"}) if len(p["text"]) == 24]
picks = sample(wujue, 2, seed=7)

layer_names = ["嵌入", "第 1 层", "第 2 层"]
heat_samples = []
with torch.no_grad():
    for i, text in enumerate(picks, 1):
        ids = torch.tensor([v.encode(text)], device=dev)   # [1, T]
        _ = model(ids)
        rms = [acts[name][0].pow(2).mean(dim=-1).sqrt() for name in layer_names]
        heat_samples.append({"name": f"五绝 {i}", "rows": layer_names, "cols": list(text), "values": rms})

    strip_text = "\n".join(picks)
    ids = torch.tensor([v.encode(strip_text)], device=dev)
    _ = model(ids)
    h1_seq = acts["第 1 层"][0]        # [T, d]
    h2_seq = acts["第 2 层"][0]        # [T, d]
    n1 = int(h1_seq.var(dim=0).argmax())
    n2 = int(h2_seq.var(dim=0).argmax())

for h in handles:
    h.remove()

# ANCHOR: record
rec = Rec(__file__)
rec.curve("loss", "玩具模型 50 步训练与验证损失",
          [{"name": "训练损失", "x": train_x, "y": train_y},
           {"name": "验证损失", "x": val_x, "y": val_y, "dash": True}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat）"},
          note="2 层 GRU（d=32），全唐诗字符级，固定种子 0")
rec.heat("hidden", "各层隐状态的均方根幅值（层 × 位置）", heat_samples,
         row_label="层", col_label="诗句位置",
         note="每格为该位置 32 维隐向量的 RMS 范数")
rec.strip("neuron", "方差最大的单个神经元沿诗句的取值", list(strip_text),
          [{"name": f"第 1 层 #{n1}", "values": h1_seq[:, n1], "range": [-1, 1], "diverging": True},
           {"name": f"第 2 层 #{n2}", "values": h2_seq[:, n2], "range": [-1, 1], "diverging": True}],
          note="按方差自动挑出两层变化最明显的各 1 个神经元")
rec.save()
# ANCHOR_END: record

saved = json.loads(rec.path.read_text(encoding="utf-8"))
total_bytes = rec.path.stat().st_size
print(f"玩具模型：2 层 GRU（d={D}，参数 {fmt_count(count_params(model))}），训练 {STEPS} 步")
print(f"验证损失：第 0 步 {val_y[0]:.3f} → 第 {STEPS} 步 {val_y[-1]:.3f} nat")
print(f"选中神经元：第 1 层 #{n1}（方差 {float(h1_seq[:, n1].var()):.3f}），第 2 层 #{n2}（方差 {float(h2_seq[:, n2].var()):.3f}）")
print(f"录制文件：{rec.path.name}，共 {total_bytes} 字节")
print()

rows = []
for name, view in saved["views"].items():
    vb = len(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if view["kind"] == "heat":
        shape = f"{len(view['samples'])} 样本×{len(layer_names)}×{len(picks[0])}"
    elif view["kind"] == "strip":
        shape = f"{len(view['tokens'])} 字×{len(view['tracks'])} 轨"
    else:
        shape = f"训练 {len(train_x)} 点，验证 {len(val_x)} 点"
    rows.append([name, view["kind"], shape, vb])
print(table(["视图", "kind", "形状", "字节数"], rows, align=["l", "l", "l", "r"]))
