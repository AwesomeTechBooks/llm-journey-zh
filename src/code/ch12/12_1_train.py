# timeout: 900
"""训练诗 GPT base（13M，4500 步，按验证集早停）；另训一个“目标=输入”的反例。

反例从同一个未训练的模型复制出来，只把目标改成输入本身，训练 300 步。
"""
import copy

import torch

from common.gpt import GPTConfig, build, save
from common.paths import ckpt
from common.poems import lm_tokens, load_poems, vocab
from common.rec import Rec
from common.train import (count_params, device, fmt_count, lm_batches, seed_all, train_lm)

STEPS = 4500
EVAL_EVERY = 250
PATIENCE = 3
SAMPLE_AT = (500, 1500, 3000, 4500)
BAD_STEPS = 300
CTX = 128
# 测试集里的一首五绝：整首诗和它的前 18 个字都不在训练集里
TEST_POEM = next(p["text"] for p in load_poems("test", {"五绝"})
                 if p["text"].startswith("木末芙蓉花"))
PROMPT = TEST_POEM[:6]

seed_all(0)
v, dev = vocab(), device()
train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")
print(f"语料：训练 {len(train_tokens)} 个 token，验证 {len(val_tokens)} 个；字表 {len(v)} 个")
print(f"训练上限 {STEPS} 步；一个 epoch 约 {len(train_tokens) // (64 * CTX)} 步")

cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384)
model = build(cfg).to(dev)
print(f"诗 GPT：{cfg.n_layer} 层，d={cfg.d}，{cfg.n_head} 头，ctx={cfg.ctx}，"
      f"{fmt_count(count_params(model))} 参数")
bad = copy.deepcopy(model)        # 同一个起点，只改训练目标


@torch.no_grad()
def write(m, prompt=PROMPT, n=24, record=0):
    """贪心写 n 个字，遇到 <eos> 停；返回文字和每步的候选。"""
    ids = torch.tensor([[v.stoi.get(c, v.unk) for c in prompt]], device=dev)
    out, steps = m.generate(ids, n, greedy=True, record=record, stop=v.eos)
    return v.decode(out), steps


samples = []


def on_step(step, m, loss):
    if step + 1 in SAMPLE_AT:
        text, _ = write(m)
        samples.append([step + 1, None, text])


hist = train_lm(model, train_tokens, val_tokens, steps=STEPS, batch_size=64, lr=1e-3,
                warmup=100, eval_every=EVAL_EVERY, seed=0, device=dev, early_stop=True,
                patience=PATIENCE, on_step=on_step)
best_step, best_val = hist["best"]["step"], hist["best"]["val"]
if not samples or samples[-1][0] != best_step:
    text, _ = write(model)                       # 早停：补一张恢复后的最佳模型
    samples.append([best_step, None, text])
samples.sort(key=lambda r: r[0])

val_at = dict(hist["val"])
for row in samples:
    row[1] = round(val_at.get(row[0], float("nan")), 3)

print(f"\n训练结束：最好验证损失 {best_val:.3f}，在第 {best_step} 步，"
      f"用了 {hist['seconds']:.0f} 秒（早停：连续 {PATIENCE} 次评估没降就停）")
print("步数   训练损失  验证损失")
for step, loss in hist["train"]:
    print(f"{step:4d}   {loss:8.3f}  {val_at.get(step, float('nan')):8.3f}")
save(model, ckpt("poem_gpt/base.pt"), step=best_step, val=best_val, seconds=hist["seconds"])

print(f"\n提示：{PROMPT}（原诗：{TEST_POEM}）")
print("续写（贪心，最多 24 字）")
for step, val, text in samples:
    print(f"{step:4d}  {val:.3f}  {text}")

# ---------------------------------------------------------------- 反例：目标=输入
print(f"\n反例：把目标写成输入本身，训练 {BAD_STEPS} 步")
opt = torch.optim.AdamW(bad.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=dev == "cuda")
gen = torch.Generator().manual_seed(0)
bad.train()
marks = {0: "第 1 步", 49: "第 50 步", 99: "第 100 步", 199: "第 200 步", 299: "第 300 步"}
for step in range(BAD_STEPS):
    # ANCHOR: identity
    x, _ = lm_batches(train_tokens, 64, CTX, gen, dev)
    y = x.clone()                                       # 目标 = 输入本身
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        _, loss, _ = bad(x, y)
    # ANCHOR_END: identity
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(bad.parameters(), 1.0)
    opt.step()
    if step in marks:
        print(f"{marks[step]:8s} 损失 {float(loss.detach()):.4f}")

bad_text, bad_steps = write(bad, prompt="床", n=16, record=8)
print(f"反例生成：床 + {bad_text}")

# ---------------------------------------------------------------- 录制
rec = Rec(__file__)
train_pts = hist["train"]
val_pts = [(s, l) for s, l in hist["val"] if s > 0]
rec.curve("loss", "诗 GPT 的训练和验证损失",
          [{"name": "训练", "x": [s for s, _ in train_pts], "y": [l for _, l in train_pts]},
           {"name": "验证", "x": [s for s, _ in val_pts], "y": [l for _, l in val_pts]}],
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
          marks=[{"x": best_step, "label": f"最好 {best_val:.3f}（{best_step} 步）"}],
          note="本机一次运行；第 0 步随机初始化 8.783 未画入，验证集固定抽 20 批 64×128 的窗口")
rec.table("samples", "训练过程中续写同一首五绝的样本",
          ["步数", "验证损失", "贪心续写（≤24 字）"], samples,
          align=["r", "r", "l"],
          note=f"提示「{PROMPT}」，原诗在测试集里；贪心生成，最多 24 字")

text, steps = write(model, record=8)
gen_steps = []
for st in steps:
    gen_steps.append({"cands": [[v.itos[i], p] for i, p in zip(st["ids"], st["probs"])],
                      "chosen": v.itos[st["chosen"]]})
    if st["chosen"] == v.eos:
        break
rec.gen("gen", "给首句之后逐字续写",
        prompt=list(PROMPT), steps=gen_steps,
        note="贪心解码；提示是测试集一首五绝的首句，前 8 个候选按概率排序")
rec.gen("gen_bad", "反例：目标写成输入本身之后的生成",
        prompt=["床"], steps=[{"cands": [[v.itos[i], p] for i, p in zip(st["ids"], st["probs"])],
                              "chosen": v.itos[st["chosen"]]} for st in bad_steps[:12]],
        note="训练 300 步“目标=输入”，损失接近 0；生成时当前字还没写进输入")
rec.save()
