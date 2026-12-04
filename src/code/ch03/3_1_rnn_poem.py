# timeout: 600
"""字符级 RNN 读唐诗：嵌入 128、隐层 256、一层，3000 步，然后让它接着写。"""
import json

import torch

from common.paths import ckpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fit, fmt_count, lm_batches, lm_eval, seed_all
from rnn import CharRNN, generate

STEPS = 3000
CTX = 128
BATCH = 64
LR = 2e-3

v, dev = vocab(), device()
train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")
print(f"字表 {len(v)} 个字；训练 {len(train_tokens)} 个字符，验证 {len(val_tokens)} 个字符")

seed_all(0)
model = CharRNN(len(v), emb=128, hid=256, ctx=CTX).to(dev)
p_emb = model.emb.weight.numel()
p_rnn = sum(p.numel() for p in model.rnn.parameters())
p_out = sum(p.numel() for p in model.out.parameters())
print(f"参数 {count_params(model):,}（{fmt_count(count_params(model))}）：嵌入 {len(v)}×128，"
      f"RNN 128→256，输出 256→{len(v)}")
print(f"  分项：嵌入 {p_emb:,}（{fmt_count(p_emb)}），RNN {p_rnn:,}（{fmt_count(p_rnn)}），"
      f"输出 {p_out:,}（{fmt_count(p_out)}）")

best = {"val": float("inf"), "step": 0, "state": None}
count = {"n": 0}


def eval_fn(m):
    value = lm_eval(m, val_tokens, CTX, device=dev)
    if value < best["val"]:
        best.update(val=value, step=count["n"] * 200,
                    state={k: t.detach().cpu().clone() for k, t in m.state_dict().items()})
    count["n"] += 1
    return value


# ANCHOR: train
gen = torch.Generator().manual_seed(0)
next_batch = lambda step: lm_batches(train_tokens, BATCH, CTX, gen, dev)
loss_fn = lambda m, batch: m(batch[0], batch[1])[1]
# fit 的每一步：前向算 loss → loss.backward() → 裁剪梯度 → optimizer.step()
hist = fit(model, loss_fn, next_batch, STEPS, lr=LR, warmup=100, schedule="cosine",
           weight_decay=0.0, clip=1.0, device=dev, eval_every=200, eval_fn=eval_fn)
# ANCHOR_END: train

if best["state"] is not None:
    model.load_state_dict(best["state"])           # 回到验证损失最低的那一步

best_step, best_val = best["step"], best["val"]
val_loss = lm_eval(model, val_tokens, CTX, batch_size=64, batches_n=20, seed=1234, device=dev)
print(f"训练 {STEPS} 步用了 {hist['seconds']:.0f} 秒；最好验证损失 {best_val:.3f}（第 {best_step} 步），"
      f"最后 {hist['val'][-1][1]:.3f}")
print(f"固定 20 批验证窗口（种子 1234，批 64×128）上的损失：{val_loss:.4f} nat/字")
last = hist["grad_norm"][-200:]
print(f"训练末尾梯度范数（裁剪前）：平均 {sum(last) / len(last):.3f}，最小 {min(last):.3f}，最大 {max(last):.3f}")

PROMPT = "床前明月光，"
poems, prompt_steps = [], None
for name, prompt, seed in [("从诗首", "", 0), (f"续写“{PROMPT}”", PROMPT, 1)]:
    text, ids, steps = generate(model, v, dev, prompt=prompt, max_new=64, temperature=0.0, seed=seed)
    poems.append(text)
    if prompt:
        prompt_steps = steps
    print(f"{name}（贪心）：{text}")

with open(ckpt("ch03/summary.json"), "w", encoding="utf-8") as f:
    json.dump({"model": "RNN", "val_loss": round(val_loss, 4), "params": count_params(model),
               "seconds": round(hist["seconds"], 1), "ctx": CTX, "sample": max(poems, key=len)},
              f, ensure_ascii=False, indent=1)

torch.save({"model": model.state_dict(), "cfg": vars(model.cfg), "hist": hist,
            "val_loss": val_loss, "samples": poems}, ckpt("ch03/rnn.pt"))

rec = Rec(__file__)
rec.curve("loss", "训练和验证损失",
          [{"name": "训练", "x": [s for s, _ in hist["train"]], "y": [l for _, l in hist["train"]]},
           {"name": "验证", "x": [s for s, _ in hist["val"]], "y": [l for _, l in hist["val"]]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）", "log": True})
rec.gen("gen", "续写“床前明月光，”（贪心）", prompt=list(PROMPT),
        steps=[{"cands": s["cands"], "chosen": s["chosen"]} for s in prompt_steps[:24]],
        note="每一步只存前 5 个候选；贪心解码，停在诗末或 64 个字")
rec.save()
