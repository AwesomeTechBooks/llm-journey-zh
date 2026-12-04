"""19.4 总参数和激活参数：Granite 1B-A400M 与 Qwen3-0.6B 的参数、生成速度、峰值显存。"""
import gc

import torch

from common.fmt import table
from common.hf import load, params_by_part
from common.rec import Rec
from common.train import Timer, device, fmt_count

PROMPTS = [
    "The quick brown fox jumps over the lazy dog. ",
    "Mixture of experts models route each token to a few experts. ",
    "In 2024 the price of copper rose while wheat fell. ",
    "def add(a, b):\n    return a + b\n",
    "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
    "A long time ago, in a small village by the sea, a fisherman found a strange box. ",
    "The transformer block has attention and a feed-forward network. ",
    "1, 2, 3, 4, 5: count the numbers and print the sum.",
]
NEW = 64
dev = device()


def measure(name):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t:
        tok, model = load(name)
    load_s = t.seconds
    cfg = model.config
    total = sum(p.numel() for p in model.parameters())
    expert_total = sum(p.numel() for n, p in model.named_parameters() if "experts" in n)
    e = getattr(cfg, "num_local_experts", 0) or 0
    k = getattr(cfg, "num_experts_per_tok", 0) or 0
    active = total - expert_total * (1 - k / e) if e else total

    parts = params_by_part(model)
    ff_total = parts.get("前馈", 0)
    ff_active = ff_total - expert_total * (1 - k / e) if e else ff_total

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    speed, peak = {}, {}
    for bs in (1, 8):
        enc = tok(PROMPTS[:bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with Timer() as t:
            model.generate(**enc, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        speed[bs] = bs * NEW / t.seconds
        peak[bs] = torch.cuda.max_memory_allocated() / 2**30

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name, "total": total, "active": active, "load_s": load_s,
        "parts": parts, "ff_total": ff_total, "ff_active": ff_active,
        "speed": speed, "peak": peak,
    }


torch.zeros(8, 8, device=dev).matmul(torch.zeros(8, 8, device=dev))     # 先初始化 CUDA 上下文
qwen = measure("Qwen3-0.6B")
granite = measure("granite-3.1-1b-a400m-instruct")

parts_rows = []
for r in (qwen, granite):
    parts_rows.append([
        "Qwen3-0.6B" if r is qwen else "Granite 1B-A400M",
        f"{r['total'] / 1e9:.2f}B",
        f"{r['active'] / 1e9:.2f}B",
        fmt_count(r["parts"].get("嵌入", 0) + r["parts"].get("输出层", 0)),
        fmt_count(r["parts"].get("注意力", 0)),
        f"{r['ff_total'] / 1e9:.2f}B",
        f"{r['ff_active'] / 1e9:.2f}B",
    ])
header = ["模型", "总参数", "激活参数", "嵌入+输出", "注意力", "前馈总", "前馈激活"]
print("按部件数参数（共享的词嵌入只算一次）：")
print(table(header, parts_rows, align=["l", "r", "r", "r", "r", "r", "r"]))

speed_rows = []
for r in (qwen, granite):
    speed_rows.append([
        "Qwen3-0.6B" if r is qwen else "Granite 1B-A400M",
        f"{r['speed'][1]:.1f}", f"{r['speed'][8]:.1f}",
        f"{r['peak'][8]:.2f}", f"{r['load_s']:.2f}",
    ])
print(f"\n生成 {NEW} 个 token（贪心），batch 1 与 batch 8：")
print(table(["模型", "批1 tok/s", "批8 tok/s", "生成峰值(GiB)", "加载(s)"],
            speed_rows, align=["l", "r", "r", "r", "r"]))
print(f"Granite / Qwen3：批1 {granite['speed'][1] / qwen['speed'][1]:.2f}，"
      f"批8 {granite['speed'][8] / qwen['speed'][8]:.2f}，"
      f"生成峰值 {granite['peak'][8] / qwen['peak'][8]:.2f}，"
      f"加载 {granite['load_s'] / qwen['load_s']:.2f}")

rel = [
    100 * granite["speed"][1] / qwen["speed"][1],
    100 * granite["speed"][8] / qwen["speed"][8],
    100 * granite["peak"][8] / qwen["peak"][8],
    100 * granite["load_s"] / qwen["load_s"],
]
rec = Rec(__file__)
rec.table("params", "两个模型的参数：总数、单 token 激活、按部件", header, parts_rows,
          align=["l", "r", "r", "r", "r", "r", "r"],
          note="Granite 的激活参数按 24 层 × top-8/32 个专家计算；Qwen3 是稠密模型，激活等于总数")
rec.bar(
    "speed_memory", "Granite 相对 Qwen3-0.6B 的速度和显存",
    ["批1 tok/s", "批8 tok/s", "生成峰值显存", "加载时间"],
    [{"name": "Granite / Qwen3", "values": rel}],
    y={"label": "相对 Qwen3-0.6B", "unit": "%", "min": 0},
    note="Qwen3-0.6B = 100%；本机一次运行，生成 64 个 token，显存取 batch 8 的峰值",
)
rec.save()
