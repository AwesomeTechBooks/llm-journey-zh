"""测量 Qwen3-0.6B-Base 在不同秩下的可训练参数、峰值显存与步耗时，并与第 21 章全量估算对照。"""
import torch
from peft import LoraConfig, get_peft_model

from common.fmt import pct, table
from common.hf import load as hf_load
from common.rec import Rec
from common.train import Timer, device, fmt_count, seed_all
from lora import QWEN_ALL_TARGETS, clear_cuda, count_trainable

BATCH = 4
CTX = 256
WARMUP_STEPS = 3
MEASURE_STEPS = 5
GB = 1024 ** 3
MB = 1024 ** 2
RANKS = [4, 16, 64]

dev = device()


def measure_lora(r):
    clear_cuda()
    seed_all(0)
    tok, base = hf_load("Qwen3-0.6B-Base", dtype=torch.bfloat16, device=dev)
    base_mem = torch.cuda.memory_allocated()
    cfg = LoraConfig(
        r=r,
        lora_alpha=2 * r,
        target_modules=QWEN_ALL_TARGETS,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, cfg)
    model.train()
    train_n, total_n = count_trainable(model)
    after_lora_mem = torch.cuda.memory_allocated()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, betas=(0.9, 0.95), fused=dev == "cuda")
    ids = torch.randint(0, tok.vocab_size, (BATCH, CTX), device=dev)

    # 预热让优化器状态分配完毕
    for _ in range(WARMUP_STEPS):
        out = model(input_ids=ids, labels=ids, use_cache=False)
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        opt.step()

    torch.cuda.reset_peak_memory_stats()
    with Timer() as t:
        for _ in range(MEASURE_STEPS):
            out = model(input_ids=ids, labels=ids, use_cache=False)
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            opt.step()
    peak_mem = torch.cuda.max_memory_allocated()
    step_ms = t.seconds / MEASURE_STEPS * 1000.0
    del model, base, opt, ids, out
    clear_cuda()
    return {
        "r": r,
        "train_n": train_n,
        "total_n": total_n,
        "base_gb": base_mem / GB,
        "lora_gb": after_lora_mem / GB,
        "opt_mb": 8 * train_n / MB,      # fp32 Adam 一阶矩 + 二阶矩 = 8 B/可训练参数
        "peak_gb": peak_mem / GB,
        "step_ms": step_ms,
        "param_dtype": str(params[0].dtype),
        "grad_dtype": str(params[0].grad.dtype) if params[0].grad is not None else "None",
    }


stats = [measure_lora(r) for r in RANKS]
base_params = stats[0]["total_n"] - stats[0]["train_n"]
# 激活与临时缓冲的估算（以 r=4 峰值扣除底座权重和适配器 16B/参数静态项）
act_est_gb = stats[0]["peak_gb"] - stats[0]["base_gb"] - (16 * stats[0]["train_n"] / GB)

# 按第 21 章公式估算全量微调静态项 + 同样批 4×256 的激活开销（不真跑）
full_bf16_static = 8 * base_params / GB       # 纯 bf16：2+2+4 = 8 B/参数
full_12b_static = 12 * base_params / GB       # bf16 权重 + fp32 Adam：2+2+8 = 12 B/参数
full_16b_static = 16 * base_params / GB       # 标准 autocast：4+4+8 = 16 B/参数

rows = []
for s in stats:
    rows.append([
        f"LoRA r={s['r']}",
        fmt_count(s["train_n"]),
        pct(s["train_n"] / base_params, 2),
        f"{s['opt_mb']:.1f} MB",
        f"{s['peak_gb']:.2f} GB",
        f"{s['step_ms']:.1f} ms",
    ])
rows.append(["全量 bf16（8B）", fmt_count(base_params), "100.0%",
             f"{4 * base_params / MB:.0f} MB", f"~{full_bf16_static + act_est_gb:.2f} GB", "—"])
rows.append(["无主副本（12B）", fmt_count(base_params), "100.0%",
             f"{8 * base_params / MB:.0f} MB", f"~{full_12b_static + act_est_gb:.2f} GB", "—"])
rows.append(["autocast（16B）", fmt_count(base_params), "100.0%",
             f"{8 * base_params / MB:.0f} MB", f"~{full_16b_static + act_est_gb:.2f} GB", "—"])

header = ["配置", "可训练参数", "占底座比", "优化器状态", "峰值显存", "每步耗时"]
print(f"Qwen3-0.6B-Base 底座参数：{base_params:,}（{fmt_count(base_params)}），加载后显存 {stats[0]['base_gb']:.2f} GB")
print(f"适配器参数/梯度 dtype：{stats[0]['param_dtype']} / {stats[0]['grad_dtype']}")
print(f"批 {BATCH}×{CTX} 估算激活与缓冲开销：约 {act_est_gb:.2f} GB")
print(table(header, rows, align=["l", "r", "r", "r", "r", "r"]))

rec = Rec(__file__)
rec.bar(
    "memory",
    f"批 {BATCH}×{CTX} 峰值显存：LoRA 与全量估算",
    ["LoRA r=4", "LoRA r=16", "LoRA r=64", "全量估算(8B)", "全量估算(12B)", "全量估算(16B)"],
    [{
        "name": "峰值显存",
        "values": [
            *[s["peak_gb"] for s in stats],
            full_bf16_static + act_est_gb,
            full_12b_static + act_est_gb,
            full_16b_static + act_est_gb,
        ],
    }],
    y={"label": "显存", "unit": "GB", "min": 0},
    note=f"LoRA 为批 {BATCH}×{CTX} 本机实测；全量按第 21 章公式（静态项 + 同批次激活估算），不真跑",
)
rec.table(
    "params",
    "不同秩的可训练参数、优化器状态、峰值显存与步耗时",
    header,
    rows,
    align=["l", "r", "r", "r", "r", "r"],
    note=f"Qwen3-0.6B-Base，全 7 组线性层加 LoRA，批 {BATCH}×{CTX}（本机一次运行）",
)
rec.save()
