# timeout: 900
"""五个单开关对照实验：同一批数据、同一个种子，依次把 GPT-2 配方改向现代结构。

保存 base（GPT-2 配方）到 ckpt/ch15/base.pt，供 15.3 节和第 17 章使用。
"""
import torch

from common.fmt import table
from common.gpt import GPTConfig, build, save
from common.paths import ckpt
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import Timer, count_params, device, fmt_count, lm_batches, seed_all, train_lm

STEPS = 600
EVAL_EVERY = 100
BENCH_STEPS = 30
BATCH_SIZE = 64
LR = 1e-3
WARMUP = 100
CTX = 128

# ANCHOR: variants
VARIANTS = [
    ("base (GPT-2)", {}),
    ("+RMSNorm", {"norm": "rms"}),
    ("+SwiGLU", {"mlp": "swiglu", "mlp_mult": 8 / 3}),
    ("+RoPE", {"pos": "rope"}),
    ("-bias", {"bias": False}),
]
# ANCHOR_END: variants


def measure_step_ms(model, tokens, dev, warmup=5, steps=BENCH_STEPS):
    """独立测纯训练单步耗时（毫秒/步），排除验证评估干扰。"""
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), fused=dev == "cuda")
    gen = torch.Generator().manual_seed(99)
    model.train()
    for i in range(warmup + steps):
        if i == warmup:
            tm = Timer()
            tm.__enter__()
        x, y = lm_batches(tokens, BATCH_SIZE, CTX, gen, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    tm.__exit__(None, None, None)
    return 1000.0 * tm.seconds / steps


v, dev = vocab(), device()
train_tokens = lm_tokens("train")
val_tokens = lm_tokens("val")
print(f"配置：6 层，d=384，6 头，ctx={CTX}，batch={BATCH_SIZE}，{STEPS} 步，lr={LR:g}，warmup={WARMUP}")

curves, rows = [], []
base_params = None
for label, overrides in VARIANTS:
    seed_all(0)
    cfg = GPTConfig(vocab=len(v), ctx=CTX, n_layer=6, n_head=6, d=384, **overrides)
    model = build(cfg).to(dev)
    n_params = count_params(model)
    if base_params is None:
        base_params = n_params

    hist = train_lm(model, train_tokens, val_tokens, steps=STEPS, batch_size=BATCH_SIZE,
                    lr=LR, warmup=WARMUP, eval_every=EVAL_EVERY, seed=0, device=dev)
    final_val = hist["val"][-1][1]
    if label.startswith("base"):
        save(model, ckpt("ch15/base.pt"), step=STEPS, val=final_val, seconds=hist["seconds"])

    # 另建临时模型测纯训练步速，不破坏已训练/保存的权重
    seed_all(0)
    bench_model = build(cfg).to(dev)
    ms = measure_step_ms(bench_model, train_tokens, dev)
    del bench_model

    diff = n_params - base_params
    diff_str = "0" if diff == 0 else f"{diff:+,}"
    rows.append([label, fmt_count(n_params), diff_str, round(final_val, 3), f"{ms:.1f}"])
    curves.append({"name": label, "x": [s for s, _ in hist["val"]], "y": [l for _, l in hist["val"]]})

print(table(["配置", "参数量", "相对 base", f"{STEPS} 步验证损失", "每步(ms)"],
            rows, align=["l", "r", "r", "r", "r"]))
print(f"base 精确参数：{base_params:,}，已保存至 ckpt/ch15/base.pt")

rec = Rec(__file__)
rec.curve("val_loss", "单开关消融的验证集损失曲线", curves,
          x={"label": "训练步数"}, y={"label": "交叉熵（nat/字）"},
          note=f"同一批数据和种子（seed=0），{STEPS} 步，验证集固定抽 20 批")
rec.table("summary", "五个单开关变体对比",
          ["配置", "参数量", "相对 base", f"{STEPS} 步验证损失", "每步(ms)"],
          rows, align=["l", "r", "r", "r", "r"],
          note="SwiGLU 隐藏层取 1024（8/3×384）以保持矩阵参数不变；耗时为本机一次运行")
rec.save()
