# timeout: 300
# needs: ch04/4_4_lstm_gates
"""GRU 和 LSTM 在同一份诗、同一套训练配方下的对照：参数量、损失、两个门。"""
import torch

from common import poems
from common.fmt import table
from common.paths import ckpt
from common.rec import Rec
from common.train import (Timer, count_params, device, fit, fmt_count, lm_batches,
                          seed_all)
from gru import CharGRU, check_manual, gate_strip
from lstm import lm_eval

STEPS, CTX, BATCH, LR = 3000, 128, 64, 2e-3
v, dev = poems.vocab(), device()
train_tokens, val_tokens = poems.lm_tokens("train"), poems.lm_tokens("val")

lstm_ckpt = torch.load(ckpt("ch04/lstm.pt"), map_location=dev)
poem = lstm_ckpt["poem"]
tokens = list(poem) + ["<eos>"]
ids = v.encode(poem) + [v.eos]

seed_all(0)
model = CharGRU(len(v), emb=128, hid=224, ctx=CTX).to(dev)
torch.manual_seed(0)
x_probe = torch.randint(0, len(v), (2, 32), device=dev)
diff = check_manual(model, x_probe)
print(f"手算门值和 nn.GRU 的最大误差（随机权重）：{diff:.2e}")

best = {"val": float("inf"), "step": 0, "state": None}
count = {"n": 0}


def eval_fn(m):
    value = lm_eval(m, val_tokens, CTX)
    if value < best["val"]:
        best.update(val=value, step=count["n"] * 200,
                    state={k: t.detach().cpu().clone() for k, t in m.state_dict().items()})
    count["n"] += 1
    return value


gen = torch.Generator().manual_seed(0)
next_batch = lambda step: lm_batches(train_tokens, BATCH, CTX, gen, dev)
loss_fn = lambda m, batch: m(batch[0], batch[1])[1]
with Timer() as t:
    hist = fit(model, loss_fn, next_batch, STEPS, lr=LR, warmup=100, schedule="cosine",
               weight_decay=0.0, clip=1.0, device=dev, eval_every=200, eval_fn=eval_fn)
if best["state"] is not None:
    model.load_state_dict(best["state"])

val_loss = lm_eval(model, val_tokens, CTX)
n_params = count_params(model)
print(f"GRU：嵌入 128、隐层 224，参数 {n_params:,}（{fmt_count(n_params)}），训练 {STEPS} 步用了 {t.seconds:.0f} 秒，"
      f"最好验证损失 {best['val']:.3f}（第 {best['step']} 步），固定窗口 {val_loss:.3f} nat/字")

track = gate_strip(model, ids)
print(table(["门", "整首诗的均值", "最小", "最大"],
            [["更新门 z", f"{sum(track['update']) / len(track['update']):.3f}",
              f"{min(track['update']):.3f}", f"{max(track['update']):.3f}"],
             ["重置门 r", f"{sum(track['reset']) / len(track['reset']):.3f}",
              f"{min(track['reset']):.3f}", f"{max(track['reset']):.3f}"]]))
print(f"LSTM：参数 {lstm_ckpt['params']:,}，验证集损失 {lstm_ckpt['val_loss']:.3f} nat/字")
print(f"差值：参数 {lstm_ckpt['params'] - n_params:,}，验证损失 {lstm_ckpt['val_loss'] - val_loss:+.3f} nat")
print(f"GRU 生成：{v.decode(model.generate(v.encode('床前明月光，'), max_new=64, temperature=0.8, top_k=20))}")

torch.save({"model": model.state_dict(), "emb": 128, "hid": 224, "val_loss": val_loss,
            "params": n_params, "seconds": hist["seconds"], "poem": poem}, ckpt("ch04/gru.pt"))

rec = Rec(__file__)
rec.table("compare", "LSTM 和 GRU：参数量与验证集损失",
          ["模型", "参数量", "验证集损失"],
          [["LSTM", f"{lstm_ckpt['params']:,}", f"{lstm_ckpt['val_loss']:.3f}"],
           ["GRU", f"{n_params:,}", f"{val_loss:.3f}"]])
rec.strip("gates", "GRU 的更新门和重置门沿着诗句的取值", tokens,
          [{"name": "更新门 z 均值", "values": track["update"], "range": [0, 1]},
           {"name": "重置门 r 均值", "values": track["reset"], "range": [0, 1]}],
          note="和 4.4 节同一首七律；门值是 224 维的平均")
rec.save()
