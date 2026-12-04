# timeout: 900
"""peft 在 Qwen3-0.6B-Base 上学“只写下句”：三个秩、弄坏它对照、合并复核。"""
import copy

import torch
from peft import LoraConfig, get_peft_model

from common.fmt import pct, table
from common.hf import generate_steps, load as hf_load
from common.rec import Rec
from common.train import Timer, device, fmt_count, lr_at, seed_all
from lora import (
    QWEN_ALL_TARGETS,
    batch_generate_couplets,
    clear_cuda,
    count_trainable,
    couplet_prompt,
    eval_couplet_preds,
    five_char_couplets,
    make_qwen_batches,
)

STEPS = 300
EVAL_N = 500
BATCH = 16
LR = 2e-4
WARMUP = 30
WEIGHT_DECAY = 0.01

dev = device()
train_pairs, eval_pairs = five_char_couplets(n_train=8000, n_eval=EVAL_N, seed_train=0, seed_eval=42)
print(f"五言对句（去重后）：训练 {len(train_pairs)} 副，留出评测 {len(eval_pairs)} 副")


# ANCHOR: peft_config
def wrap_lora(base_model, r, target_modules):
    cfg = LoraConfig(
        r=r,
        lora_alpha=2 * r,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base_model, cfg)
# ANCHOR_END: peft_config


def train_qwen_lora(r, target_modules):
    clear_cuda()
    seed_all(0)
    tok, base = hf_load("Qwen3-0.6B-Base", dtype=torch.bfloat16, device=dev)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    # 关闭默认采样参数，保证 greedy 生成干净无警告
    base.generation_config.do_sample = False
    base.generation_config.temperature = None
    base.generation_config.top_p = None
    base.generation_config.top_k = None

    model = wrap_lora(base, r=r, target_modules=target_modules)
    train_n, total_n = count_trainable(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY,
                            fused=dev == "cuda")
    model.train()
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
    preds = batch_generate_couplets(model, tok, eval_pairs, batch_size=64, max_new_tokens=16)
    metrics = eval_couplet_preds(eval_pairs, preds)
    return tok, model, train_n, total_n, metrics, preds, t.seconds


# 1. 底座基线
clear_cuda()
seed_all(0)
tok_base, base_model = hf_load("Qwen3-0.6B-Base", dtype=torch.bfloat16, device=dev)
base_model.generation_config.do_sample = False
base_model.generation_config.temperature = None
base_model.generation_config.top_p = None
base_model.generation_config.top_k = None
_, total_base = count_trainable(base_model)
base_preds = batch_generate_couplets(base_model, tok_base, eval_pairs, batch_size=64, max_new_tokens=16)
base_m = eval_couplet_preds(eval_pairs, base_preds)
del base_model
clear_cuda()

results = [("base", 0, total_base, base_m, 0.0)]
sample_view = None
merged_row = None
merge_diff_bf16 = None
sample_examples = []

configs = [
    ("r=4", 4, QWEN_ALL_TARGETS),
    ("r=16", 16, QWEN_ALL_TARGETS),
    ("r=64", 64, QWEN_ALL_TARGETS),
    ("r=1 仅 q", 1, ["q_proj"]),
]

for label, r, targets in configs:
    tok, model, tn, tot, m, preds, secs = train_qwen_lora(r, targets)
    results.append((label, tn, tot, m, secs))
    if label == "r=16":
        # 挑一个留出上句录逐步生成回放（优先挑合规且平仄对位的样本）
        pick_idx = 0
        from common.poems import tone_table
        tt = tone_table()
        for i, (it, pr) in enumerate(zip(eval_pairs, preds)):
            if len(pr) == 5 and all("\u4e00" <= c <= "\u9fff" for c in pr):
                ok_tone = all(tt.get(it["src"][k]) and tt.get(pr[k]) and tt[it["src"][k]] != tt[pr[k]]
                              for k in (1, 3))
                if ok_tone:
                    pick_idx = i
                    break
        pick = eval_pairs[pick_idx]
        prompt_str = couplet_prompt(pick["src"])
        gen_text, step_rec = generate_steps(
            model, tok, prompt_str, steps=12, k=6, greedy=True, stop_ids=[tok.eos_token_id]
        )
        prompt_tokens = [tok.decode([i]) for i in tok.encode(prompt_str, add_special_tokens=False)]
        prompt_tokens = ["↵" if t == "\n" else t for t in prompt_tokens]
        sample_view = {
            "src": pick["src"],
            "tgt": pick["tgt"],
            "gen": gen_text,
            "prompt": prompt_tokens,
            "steps": [{"cands": s["cands"], "chosen": s["chosen"]} for s in step_rec],
        }
        for i in range(min(4, len(eval_pairs))):
            sample_examples.append((eval_pairs[i]["src"], eval_pairs[i]["tgt"],
                                    base_preds[i].replace("\n", "\\n")[:18],
                                    preds[i].replace("\n", "\\n")[:18]))

        # 25.5 合并复核：合并前先录一批 logits 与耗时，再 merge_and_unload 后重测 500 副对句
        model.eval()
        enc_check = tok([couplet_prompt(it["src"]) for it in eval_pairs[:16]],
                        return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            lg_before = model(**enc_check).logits.float()
            for _ in range(5):
                model(**enc_check)
            with Timer() as tb:
                for _ in range(30):
                    model(**enc_check)
        merged_model = model.merge_and_unload()
        merged_model.eval()
        with torch.no_grad():
            lg_after = merged_model(**enc_check).logits.float()
            for _ in range(5):
                merged_model(**enc_check)
            with Timer() as ta:
                for _ in range(30):
                    merged_model(**enc_check)
        merge_diff_bf16 = float((lg_before - lg_after).abs().max())
        merge_ms = (tb.seconds / 30 * 1000.0, ta.seconds / 30 * 1000.0)
        merged_preds = batch_generate_couplets(merged_model, tok, eval_pairs, batch_size=64, max_new_tokens=16)
        merged_m = eval_couplet_preds(eval_pairs, merged_preds)
        same_cnt = sum(a == b for a, b in zip(preds, merged_preds))
        merged_row = ("合并后", 0, total_base, merged_m, 0.0, same_cnt)
        del merged_model
    del model
    clear_cuda()

rows = []
for label, tn, tot, m, secs in results:
    rows.append([
        label,
        fmt_count(tn) if tn else "0",
        pct(tn / total_base, 2) if tn else "0.00%",
        pct(m["fmt"], 1),
        pct(m["tone"], 1),
        pct(m["tone_cov"], 1),
        f"{m['f1']:.3f}",
        pct(m["exact"], 1),
    ])
if merged_row:
    label, tn, tot, m, _, same_cnt = merged_row
    rows.append([
        label,
        "—",
        "—",
        pct(m["fmt"], 1),
        pct(m["tone"], 1),
        pct(m["tone_cov"], 1),
        f"{m['f1']:.3f}",
        pct(m["exact"], 1),
    ])

header = ["配置", "可训练参数", "占底座比", "格式合规", "平仄对位", "平仄覆盖", "逐字F1", "完全匹配"]
print(table(header, rows, align=["l", "r", "r", "r", "r", "r", "r", "r"]))
print(f"\nr=16 合并验证：bf16 logits 最大差 {merge_diff_bf16:.2e}，生成完全一致 {merged_row[5]}/{len(eval_pairs)}，"
      f"前向耗时 {merge_ms[0]:.2f} ms -> {merge_ms[1]:.2f} ms")
print("\n抽样对比（上句 | 原下句 | base | LoRA r=16）：")
for src, tgt, bp, lp in sample_examples:
    print(f"  {src} | {tgt} | {bp} | {lp}")

rec = Rec(__file__)
bar_items = results  # 5 组：base + 3 个秩 + 破坏
rec.bar(
    "metrics",
    "Qwen3-0.6B-Base 对句适配：各项指标对照",
    [x[0] for x in bar_items],
    [
        {"name": "平仄对位率", "values": [x[3]["tone"] for x in bar_items]},
        {"name": "格式合规率", "values": [x[3]["fmt"] for x in bar_items]},
        {"name": "逐字 F1", "values": [x[3]["f1"] for x in bar_items]},
    ],
    y={"label": "比例", "unit": "%", "percent": True, "min": 0},
    note=f"Qwen3-0.6B-Base，8000 副五言联训 {STEPS} 步，{len(eval_pairs)} 副留出联评测；柱顶取整，精确值见表（本机一次运行）",
)
rec.table(
    "rank_table",
    "Qwen3-0.6B-Base 不同秩与合并后的评测汇总",
    header,
    rows,
    align=["l", "r", "r", "r", "r", "r", "r", "r"],
    note=f"除 base 外均为 LoRA，r=1 仅 q 为破坏组；平仄对位率按第 2、4 字计算，缺字跳过并单列覆盖率（本机一次运行）",
)
rec.gen(
    "sample",
    f"LoRA r=16 生成下句（原：{sample_view['tgt']}）",
    sample_view["prompt"],
    sample_view["steps"],
    note="Qwen3-0.6B-Base + LoRA r=16 贪心生成，每步展示前 6 个候选与概率（本机一次运行）",
)
rec.save()
