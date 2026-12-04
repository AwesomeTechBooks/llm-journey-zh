"""固定状态装不下什么：变长精确复制任务，全注意力对线性注意力。

任务：从 64 个常用汉字中无放回抽 L 个随机字（L ∈ [4, 64]），接分隔符后要求原样复制整段。
由于长度 L 每条随机变化，模型无法靠固定偏移偷懒，原文与复制段同一字符的间距为 L+1。
两个 2 层、d=128、4 头小 GPT（learned 位置嵌入）同初值、同批次训练 800 步，按 teacher forcing 测长度 4 到 64 的准确率。
"""
import gc

import torch

from common.fmt import pct, table
from common.gpt import GPTConfig, build
from common.poems import vocab
from common.rec import Rec
from common.train import count_params, device, fit, fmt_count, seed_all
from linear_gpt import make_linear_gpt

V_SYM = 64
L_MIN, L_MAX = 4, 64
SEP, PAD = V_SYM, V_SYM + 1
TEST_LENS = [4, 8, 12, 16, 24, 32, 48, 64]
STEPS = 800
BATCH = 128
LR = 1.5e-3


def sample_batch(batch_size, gen, dev, fixed_len=None):
    """构造 [x_0..x_{L-1}, <sep>, x_0..x_{L-1}]；仅在后半段（从 <sep> 起预测 x_0..x_{L-1}）算损失。"""
    T = 2 * L_MAX + 1
    x = torch.full((batch_size, T), PAD, dtype=torch.long)
    y = torch.full((batch_size, T), -100, dtype=torch.long)
    lens = [fixed_len] * batch_size if fixed_len is not None else torch.randint(L_MIN, L_MAX + 1, (batch_size,), generator=gen).tolist()
    for i, L in enumerate(lens):
        seq = torch.rand(V_SYM, generator=gen).argsort()[:L]
        full = torch.cat([seq, torch.tensor([SEP]), seq])
        x[i, :2 * L] = full[:-1]
        y[i, L:2 * L] = full[L + 1:]
    return x.to(dev), y.to(dev)


@torch.no_grad()
def eval_by_length(model, dev, per_len=200):
    was = model.training
    model.eval()
    accs = {}
    for L in TEST_LENS:
        g = torch.Generator().manual_seed(10000 + L)
        x, y = sample_batch(per_len, g, dev, fixed_len=L)
        logits, _, _ = model(x)
        mask = y != -100
        accs[L] = float((logits.argmax(dim=-1)[mask] == y[mask]).float().mean())
    model.train(was)
    return accs


dev = device()
v = vocab()
chars = [c for c in v.itos[4:] if c not in "，。？！、；：\"\"''（）\n "][:V_SYM]

cfg = GPTConfig(vocab=V_SYM + 2, ctx=2 * L_MAX + 2, n_layer=2, n_head=4, d=128, pos="learned")
seed_all(0)
init_state = {k: t.detach().cpu().clone() for k, t in build(cfg).state_dict().items()}

curve_series = []
summary_rows = []
demo_preds = {}

# 固定 1 条长度 24 的测试序列，直观展示两者的复制结果
demo_L = 24
demo_x, demo_y = sample_batch(1, torch.Generator().manual_seed(999), dev, fixed_len=demo_L)

for label, is_linear in [("全注意力", False), ("线性注意力", True)]:
    seed_all(0)
    model = (make_linear_gpt(cfg) if is_linear else build(cfg)).to(dev)
    model.load_state_dict(init_state)

    tr_gen = torch.Generator().manual_seed(0)
    def next_batch(_step, g=tr_gen):
        return sample_batch(BATCH, g, dev)

    def loss_fn(m, batch):
        x, y = batch
        _, loss, _ = m(x, y)
        return loss

    hist = fit(model, loss_fn, next_batch, steps=STEPS, lr=LR, warmup=50,
               schedule="cosine", weight_decay=0.01, eval_every=200, device=dev)
    accs = eval_by_length(model, dev, per_len=200)
    short_acc = sum(accs[L] for L in [4, 8, 12, 16]) / 4
    long_acc = sum(accs[L] for L in [32, 48, 64]) / 3
    mean_acc = sum(accs.values()) / len(accs)

    curve_series.append({"name": label, "x": TEST_LENS, "y": [accs[L] * 100 for L in TEST_LENS]})
    summary_rows.append([
        label, fmt_count(count_params(model)), f"{hist['seconds']:.1f}s",
        pct(short_acc), pct(long_acc), pct(mean_acc),
    ])

    with torch.no_grad():
        model.eval()
        pred = model(demo_x)[0][0, demo_L:2 * demo_L].argmax(dim=-1).tolist()
        demo_preds[label] = "".join(chars[i] if i < V_SYM else "?" for i in pred)

    del model
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()

demo_tgt = "".join(chars[i] for i in demo_y[0, demo_L:2 * demo_L].tolist())
print(f"变长精确复制任务（L∈[{L_MIN},{L_MAX}]、词表 {V_SYM}、2 层 d=128 4 头、{STEPS} 步、批 {BATCH}）：")
print(table(["模型", "参数量", "耗时", "短序列(4–16)", "长序列(32–64)", "总平均"],
            summary_rows, align=["l", "r", "r", "r", "r", "r"]))
print("\n按序列长度（原文与复制段同字间距 L+1）的 teacher forcing 逐字准确率（每长度 200 条，随机猜测 1.6%）：")
len_rows = [[L, L + 1, f"{curve_series[0]['y'][i]:.1f}%", f"{curve_series[1]['y'][i]:.1f}%"] for i, L in enumerate(TEST_LENS)]
print(table(["长度 L", "同字间距", "全注意力", "线性注意力"], len_rows, align=["r"] * 4))
print(f"\n示例（L={demo_L}，teacher forcing 逐位预测）：原文={demo_tgt}")
print(f"全注意力预测={demo_preds['全注意力']}")
print(f"线性注意力预测={demo_preds['线性注意力']}")

rec = Rec(__file__)
rec.curve("acc_by_distance", "精确复制准确率随序列长度的变化", curve_series,
          x={"label": "复制长度 L（原文与复制段同字间距 = L + 1）"},
          y={"label": "逐字准确率（%）", "min": 0, "max": 100, "ref": [{"y": 100 / V_SYM, "label": "随机猜测"}]},
          note=f"2 层、d=128、4 头（学习位置嵌入），同初值训练 {STEPS} 步；teacher forcing 逐位评测，每长度 200 条")
rec.save()
