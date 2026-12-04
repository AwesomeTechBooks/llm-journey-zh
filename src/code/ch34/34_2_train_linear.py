"""在全唐诗上训练线性注意力诗 GPT，与标准 softmax 注意力诗 GPT 公平对照。

两个模型共享完全相同的配置（6 层、d=384、6 头、ctx=128）、逐项相同的初始权重、
相同的批次顺序与 train_lm 配方；唯一差别是注意力层（Attention vs LinearAttention）。
"""
import gc

import torch

from common.fmt import table
from common.gpt import GPTConfig, build
from common.poems import lm_tokens, vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count, seed_all, train_lm
from linear_gpt import make_linear_gpt

STEPS = 1000
EVAL_EVERY = 200
BATCH = 64
LR = 1e-3
PROMPTS = ["床前明月光，", "白日依山尽，", "春风吹不尽，"]

v, dev = vocab(), device()
tr, va = lm_tokens("train"), lm_tokens("val")
cfg = GPTConfig(vocab=len(v), ctx=128, n_layer=6, n_head=6, d=384)

# 先在统一随机种子下生成一份初值，两个对照组逐项加载同一份初始权重
seed_all(0)
init_state = {k: t.detach().cpu().clone() for k, t in build(cfg).state_dict().items()}

val_series = []
cost_rows = []
gen_outputs = {p: [] for p in PROMPTS}

for label, is_linear in [("全注意力", False), ("线性注意力", True)]:
    seed_all(0)
    model = (make_linear_gpt(cfg) if is_linear else build(cfg)).to(dev)
    model.load_state_dict(init_state)
    n_params = count_params(model)

    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    hist = train_lm(model, tr, va, steps=STEPS, batch_size=BATCH, lr=LR, warmup=100,
                    eval_every=EVAL_EVERY, seed=0, device=dev)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if dev == "cuda" else 0.0
    tps = STEPS * BATCH * cfg.ctx / hist["seconds"]
    final_val = hist["val"][-1][1]

    val_series.append({
        "name": label,
        "x": [s for s, _ in hist["val"]],
        "y": [loss for _, loss in hist["val"]],
    })
    cost_rows.append([
        label, fmt_count(n_params), f"{final_val:.3f}",
        f"{tps / 1e4:.1f}万", f"{peak_mb:.0f}",
    ])

    for i, prompt in enumerate(PROMPTS):
        g = torch.Generator(device=dev).manual_seed(42 + i)
        ids = torch.tensor([v.encode(prompt)], device=dev)
        out_ids, _ = model.generate(ids, steps=24, temperature=0.8, top_k=40,
                                    stop=v.eos, generator=g, use_cache=False)
        gen_outputs[prompt].append(v.decode(out_ids).replace("\n", " "))

    del model
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()

sample_rows = [[p, gen_outputs[p][0], gen_outputs[p][1]] for p in PROMPTS]

print(f"诗 GPT 对比（6 层、d=384、ctx=128、批 {BATCH}、{STEPS} 步，同初值同批次）：")
print(table(["模型", "参数量", "终末损失", "吞吐(tok/s)", "显存(MB)"],
            cost_rows, align=["l", "r", "r", "r", "r"]))
print("\n同提示、同采样种子续写（temperature=0.8，top_k=40，各 24 字）：")
print(table(["开头", "全注意力续写", "线性注意力续写"], sample_rows, align=["l", "l", "l"]))

rec = Rec(__file__)
rec.curve("val", "验证集交叉熵损失（全注意力 vs 线性注意力）", val_series,
          x={"label": "训练步数"}, y={"label": "验证损失（nat/字）"},
          note=f"6 层、d=384、ctx=128、批 {BATCH}，两组同初始权重、同批次、同学习率")
rec.table("cost", "训练效果、吞吐与峰值显存对比",
          ["模型", "参数量", "终末损失", "吞吐(tok/s)", "显存(MB)"],
          cost_rows, align=["l", "r", "r", "r", "r"],
          note=f"本机一次运行，bf16 混合精度，吞吐按 {STEPS} 步总耗时（含定期验证）折算")
rec.table("samples", "同开头续写样本对比",
          ["开头", "全注意力续写", "线性注意力续写"],
          sample_rows, align=["l", "l", "l"],
          note="temperature=0.8、top_k=40，同提示使用相同采样种子，最多续写 24 字")
rec.save()
