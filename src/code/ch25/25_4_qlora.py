# timeout: 900
"""QLoRA：用 bitsandbytes NF4 + 双重量化加载 Qwen3-0.6B-Base，与 bf16 LoRA 同条件对照。"""
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common.fmt import pct, table
from common.hf import load as hf_load
from common.paths import model_path
from common.rec import Rec
from common.train import Timer, device, lr_at, seed_all
from lora import (
    QWEN_ALL_TARGETS,
    batch_generate_couplets,
    clear_cuda,
    eval_couplet_preds,
    five_char_couplets,
    make_qwen_batches,
)

STEPS = 300
EVAL_N = 500
BATCH = 16
MEM_BATCH = 4
MEM_CTX = 256
RANK = 16
LR = 2e-4
WARMUP = 30
WEIGHT_DECAY = 0.01
GB = 1024 ** 3

dev = device()
train_pairs, eval_pairs = five_char_couplets(n_train=8000, n_eval=EVAL_N, seed_train=0, seed_eval=42)


# ANCHOR: qlora_load
def load_qlora_base(double_quant=True):
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=double_quant,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    path = model_path("Qwen3-0.6B-Base")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, quantization_config=qcfg,
        device_map={"": 0}, use_kernels=False,
    )
    return tok, model
# ANCHOR_END: qlora_load


def attach_lora(model):
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(
        r=RANK,
        lora_alpha=2 * RANK,
        target_modules=QWEN_ALL_TARGETS,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, cfg)


def measure_mem_256(kind):
    """测加载后权重显存与批 4×256 训练峰值显存。"""
    clear_cuda()
    seed_all(0)
    if kind == "bf16":
        tok, base = hf_load("Qwen3-0.6B-Base", dtype=torch.bfloat16, device=dev)
        load_gb = torch.cuda.memory_allocated() / GB
        model = attach_lora(base)
    else:
        tok, base = load_qlora_base(double_quant=(kind == "nf4_dq"))
        load_gb = torch.cuda.memory_allocated() / GB
        model = attach_lora(base)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), fused=dev == "cuda")
    ids = torch.randint(0, tok.vocab_size, (MEM_BATCH, MEM_CTX), device=dev)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(4):
        out = model(input_ids=ids, labels=ids, use_cache=False)
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        opt.step()
    peak_gb = torch.cuda.max_memory_allocated() / GB
    del model, base, opt, ids, out
    clear_cuda()
    return load_gb, peak_gb


def train_and_eval(is_qlora):
    """同初值种子、同数据流、同超参训练 300 步并测留出对句。"""
    clear_cuda()
    seed_all(0)
    if is_qlora:
        tok, base = load_qlora_base(double_quant=True)
    else:
        tok, base = hf_load("Qwen3-0.6B-Base", dtype=torch.bfloat16, device=dev)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base.generation_config.do_sample = False
    base.generation_config.temperature = None
    base.generation_config.top_p = None
    base.generation_config.top_k = None

    model = attach_lora(base)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY,
                            fused=dev == "cuda")
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t:
        for step, (ids, mask, labels) in enumerate(make_qwen_batches(train_pairs, tok, BATCH, STEPS, seed=0)):
            cur_lr = lr_at(step, STEPS, LR, warmup=WARMUP, schedule="cosine", min_ratio=0.1)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            ids, mask, labels = ids.to(dev), mask.to(dev), labels.to(dev)
            out = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    train_peak_gb = torch.cuda.max_memory_allocated() / GB
    preds = batch_generate_couplets(model, tok, eval_pairs, batch_size=64, max_new_tokens=16)
    metrics = eval_couplet_preds(eval_pairs, preds)
    del model, base, opt
    clear_cuda()
    return metrics, train_peak_gb, t.seconds


# 1. 显存对照（加载后底座权重 + 批 4×256 训练峰值）
bf_load, bf_peak256 = measure_mem_256("bf16")
q_no_dq_load, q_no_dq_peak256 = measure_mem_256("nf4_nodq")
q_load, q_peak256 = measure_mem_256("nf4_dq")

# 2. 训练质量对照（同条件训练 + 留出评测）
bf_m, bf_tr_peak, bf_sec = train_and_eval(is_qlora=False)
q_m, q_tr_peak, q_sec = train_and_eval(is_qlora=True)

rows = [
    ["bf16 LoRA (r=16)", f"{bf_load:.2f} GB", f"{bf_peak256:.2f} GB", f"{bf_tr_peak:.2f} GB",
     pct(bf_m["fmt"], 1), pct(bf_m["tone"], 1), f"{bf_m['f1']:.3f}", f"{bf_sec:.1f}s"],
    ["QLoRA NF4 (r=16)", f"{q_load:.2f} GB", f"{q_peak256:.2f} GB", f"{q_tr_peak:.2f} GB",
     pct(q_m["fmt"], 1), pct(q_m["tone"], 1), f"{q_m['f1']:.3f}", f"{q_sec:.1f}s"],
]
print(f"NF4 底座显存：单重量化 {q_no_dq_load:.3f} GB，开启双重量化 {q_load:.3f} GB（省 {(q_no_dq_load - q_load) * 1024:.1f} MB）")
print(table(["方案", "底座权重", "批4×256峰值", "对句训练峰值", "格式合规", "平仄对位", "逐字F1", "训练耗时"],
            rows, align=["l", "r", "r", "r", "r", "r", "r", "r"]))
print(f"平仄覆盖率：bf16 LoRA {pct(bf_m['tone_cov'], 1)}，QLoRA NF4 {pct(q_m['tone_cov'], 1)}")

rec = Rec(__file__)
rec.bar(
    "qlora",
    "bf16 LoRA 与 QLoRA 对句质量对照",
    ["格式合规率", "平仄对位率", "逐字 F1"],
    [
        {"name": "bf16 LoRA", "values": [bf_m["fmt"], bf_m["tone"], bf_m["f1"]]},
        {"name": "QLoRA NF4", "values": [q_m["fmt"], q_m["tone"], q_m["f1"]]},
    ],
    y={"label": "比例", "unit": "%", "percent": True, "min": 0},
    note=f"Qwen3-0.6B-Base，r=16，8000 副五言联训 {STEPS} 步，{len(eval_pairs)} 副留出联评测；柱顶取整，精确值见正文（本机一次运行）",
)
rec.bar(
    "memory_compare",
    "bf16 LoRA 与 QLoRA NF4 显存对照",
    ["底座权重显存", f"对句训练峰值(批{BATCH})", f"长序训练峰值(批{MEM_BATCH}×{MEM_CTX})"],
    [
        {"name": "bf16 LoRA", "values": [bf_load, bf_tr_peak, bf_peak256]},
        {"name": "QLoRA NF4", "values": [q_load, q_tr_peak, q_peak256]},
    ],
    y={"label": "显存", "unit": "GB", "min": 0},
    note="Qwen3-0.6B-Base（含 155.6M 未量化嵌入层），r=16，开启 NF4 双重量化（本机一次运行）",
)
rec.save()
