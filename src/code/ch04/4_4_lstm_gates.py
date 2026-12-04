# timeout: 300
"""字符级 LSTM 在唐诗上训练，然后手算三个门，找句长计数单元。

训练配方和第 3 章的 RNN 对齐：3000 步、批 64×128、lr 2e-3、预热 100 + 余弦，
每 200 步算一次验证损失并保留最好的一步。这样第 12 章的 RNN/LSTM 对照才可比。
"""
import json

import torch

from common import poems
from common.fmt import table
from common.paths import ckpt
from common.rec import Rec
from common.train import (Timer, count_params, device, fit, fmt_count, lm_batches,
                          seed_all)
from lstm import (CharLSTM, check_manual, find_line_unit, gate_strip, line_positions,
                  lm_eval, manual_gates)

STEPS, CTX, BATCH, LR = 3000, 128, 64, 2e-3
v, dev = poems.vocab(), device()
train_tokens, val_tokens = poems.lm_tokens("train"), poems.lm_tokens("val")
seed_all(0)
model = CharLSTM(len(v), emb=128, hid=224, ctx=CTX).to(dev)

# 先在随机权重上确认手算和 nn.LSTM 是同一个东西，再训练
torch.manual_seed(0)
x_probe = torch.randint(0, len(v), (2, 32), device=dev)
diff = check_manual(model, x_probe)
print(f"手算门值和 nn.LSTM 的最大误差（随机权重）：{diff:.2e}")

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
    model.load_state_dict(best["state"])           # 回到验证损失最低的那一步

val_loss = lm_eval(model, val_tokens, CTX)
n_params = count_params(model)
print(f"LSTM：嵌入 128、隐层 224，参数 {fmt_count(n_params)}，训练 {STEPS} 步用了 {t.seconds:.0f} 秒，"
      f"最好验证损失 {best['val']:.3f}（第 {best['step']} 步），固定窗口 {val_loss:.3f} nat/字")

# 拿一首七律，逐字算门；句长单元取“句内位置”相关系数最负的那一维
poem = next(p for p in poems.load_poems("test", {"七律"}) if len(p["text"]) == 64)
tokens = list(poem["text"]) + ["<eos>"]
ids = v.encode(poem["text"]) + [v.eos]
g = manual_gates(model, torch.tensor([ids], device=dev))
unit, corr = find_line_unit(g["h"][:, 0].cpu(), tokens)


def corr_at(h, toks, j):
    pos = torch.tensor(line_positions(toks), dtype=torch.float32)
    pos = (pos - pos.mean()) / (pos.std() + 1e-6)
    x = (h[:, j] - h[:, j].mean()) / (h[:, j].std() + 1e-6)
    return float((x * pos).mean())


# 这一维是在第一首上挑的；换 8 首没参与挑选的七律，看同一个维度还灵不灵
others = [p for p in poems.load_poems("test", {"七律"}) if len(p["text"]) == 64][1:9]
rs = []
for p in others:
    g2 = manual_gates(model, torch.tensor([v.encode(p["text"]) + [v.eos]], device=dev))
    rs.append(corr_at(g2["h"][:, 0].cpu(), list(p["text"]) + ["<eos>"], unit))
track = gate_strip(model, tokens, ids, unit)
print(f"诗：{poem['text']}")
print(table(["门", "整首诗的均值", "最小", "最大"],
            [["遗忘门 f", f"{sum(track['forget']) / len(track['forget']):.3f}",
              f"{min(track['forget']):.3f}", f"{max(track['forget']):.3f}"],
             ["输入门 i", f"{sum(track['input']) / len(track['input']):.3f}",
              f"{min(track['input']):.3f}", f"{max(track['input']):.3f}"],
             ["输出门 o", f"{sum(track['output']) / len(track['output']):.3f}",
              f"{min(track['output']):.3f}", f"{max(track['output']):.3f}"]]))
rs_sorted = sorted(rs)
print(f"句长单元：第 {unit} 维，在第一首上的相关系数 {corr:.2f}；"
      f"另外 {len(rs)} 首上中位数 {rs_sorted[len(rs) // 2]:.2f}，"
      f"范围 {min(rs):.2f} 到 {max(rs):.2f}")

sample = v.decode(model.generate(v.encode("床前明月光，"), max_new=64, temperature=0.8,
                                top_k=20))
print(f"生成：{sample}")

torch.save({"model": model.state_dict(), "emb": 128, "hid": 224, "val_loss": val_loss,
            "params": n_params, "seconds": hist["seconds"], "poem": poem["text"]},
           ckpt("ch04/lstm.pt"))
summary = {"model": "LSTM", "val_loss": round(val_loss, 4), "params": n_params,
           "seconds": round(hist["seconds"], 1), "ctx": CTX, "sample": sample}
ckpt("ch04/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                    encoding="utf-8")

rec = Rec(__file__)
rec.strip("gates", "LSTM 的门和句长单元沿着诗句的取值", tokens,
          [{"name": "遗忘门均值", "values": track["forget"], "range": [0, 1]},
           {"name": "输入门均值", "values": track["input"], "range": [0, 1]},
           {"name": "输出门均值", "values": track["output"], "range": [0, 1]},
           {"name": f"第 {unit} 维（句长单元）", "values": track["unit"], "diverging": True}],
          note="一首七律加 <eos>；门值是 224 维的平均，单元是手算的隐状态")
rec.save()
