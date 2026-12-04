# timeout: 600
"""弄坏它：只把“上一个状态”这条通路去掉。两组同样 1500 步、同样的学习率调度。"""
import torch

from common.fmt import table
from common.paths import ckpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fit, fmt_count, lm_batches, lm_eval, seed_all
from rnn import CharRNN, generate

STEPS = 1500
CTX = 128
BATCH = 64
PROMPT = "床前明月光，"

v, dev = vocab(), device()
train_tokens, val_tokens = lm_tokens("train"), lm_tokens("val")


def train_one(reset_every):
    """同样的种子、步数、调度和数据；只改 reset_every。"""
    seed_all(0)
    model = CharRNN(len(v), emb=128, hid=256, ctx=CTX, reset_every=reset_every).to(dev)
    gen = torch.Generator().manual_seed(0)
    next_batch = lambda step: lm_batches(train_tokens, BATCH, CTX, gen, dev)
    loss_fn = lambda m, batch: m(batch[0], batch[1])[1]
    hist = fit(model, loss_fn, next_batch, STEPS, lr=2e-3, warmup=100, schedule="cosine",
               weight_decay=0.0, clip=1.0, device=dev, eval_every=150,
               eval_fn=lambda m: lm_eval(m, val_tokens, CTX, device=dev))
    val = lm_eval(model, val_tokens, CTX, batch_size=64, batches_n=20, seed=1234, device=dev)
    poem, _, _ = generate(model, v, dev, prompt=PROMPT, max_new=64, temperature=0.0, seed=1)
    return model, hist, val, poem


memory, mem_hist, mem_val, mem_poem = train_one(0)
model, hist, val_loss, poem = train_one(1)

print(f"同样 {STEPS} 步、同样的余弦调度，只改“读每个字前要不要把 h 清零”：")
print(f"有记忆：参数 {fmt_count(count_params(memory))}，验证损失 {mem_val:.4f}")
print(f"每字清零：参数 {fmt_count(count_params(model))}，验证损失 {val_loss:.4f}"
      f"（比有记忆高 {val_loss - mem_val:+.4f}）")
print(f"有记忆续写“{PROMPT}”：{mem_poem}")
print(f"每字清零续写“{PROMPT}”：{poem}")

rows = [["有记忆（1500 步）", fmt_count(count_params(memory)), round(mem_val, 4), mem_poem],
        ["每字清零（1500 步）", fmt_count(count_params(model)), round(val_loss, 4), poem]]
print(table(["模型", "参数", "验证损失（nat/字）"], [r[:3] for r in rows]))

torch.save({"model_no_memory": model.state_dict(), "model_memory": memory.state_dict(),
            "cfg_no_memory": vars(model.cfg), "cfg_memory": vars(memory.cfg),
            "hist_no_memory": hist, "hist_memory": mem_hist,
            "val_no_memory": val_loss, "val_memory": mem_val,
            "samples": {"memory": mem_poem, "no_memory": poem}},
           ckpt("ch03/rnn_no_memory.pt"))

rec = Rec(__file__)
rec.curve("loss", "验证集损失：有记忆 vs 每字清零",
          [{"name": "有记忆（1500 步）", "x": [s for s, _ in mem_hist["val"]],
            "y": [l for _, l in mem_hist["val"]]},
           {"name": "每字清零（1500 步）", "x": [s for s, _ in hist["val"]],
            "y": [l for _, l in hist["val"]]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）", "log": True})
rec.table("summary", "有记忆和没有记忆的 RNN",
          ["模型", "参数", "验证损失（nat/字）", "从“床前明月光，”接着写（贪心）"], rows,
          align=["l", "r", "r", "l"],
          note="两组同样 1500 步、同样的学习率调度；损失用同样的 20 批窗口（种子 1234）")
rec.save()
