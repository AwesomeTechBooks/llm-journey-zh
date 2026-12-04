# timeout: 600
"""32.2 基准测试：一道题一条记录。

在 GAOKAO-Bench 四科分层抽样 120 题与 GSM8K 40 题上，对比 Qwen3-0.6B-Base、
Qwen3-0.6B（instruct）与 4 位 NF4 量化版，并用“选项打乱 / 答案全挪到 A”检验协议敏感度。
"""
import gc
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ch32.eval_utils import (
    extract_number,
    format_mcq,
    generate_batch,
    load_gaokao_mcqs,
    load_gsm8k,
    reorder_mcq,
)
from common import fmt, hf, paths
from common.paths import ckpt
from common.rec import Rec
from common.train import Timer, device, seed_all

N_GAOKAO = 120
N_GSM8K = 40


# ANCHOR: extract_eval
def parse_choice_strict(text):
    """严格抽取单选字母：只认开头字母或明确“答案/选 X”，避免误抓题干或解释里的字母。"""
    s = text.strip()
    if not s:
        return None
    m = re.match(r"^(?:答案[：:\s]*)?(?:\*\*)?([ABCD])(?:\*\*)?(?:[\.、．\s，。\n]|$)", s)
    if m:
        return m.group(1)
    m = re.search(r"(?:正确)?(?:答案|选择|选)\s*(?:为|是|[：:])?\s*(?:\*\*)?([ABCD])(?:\*\*)?(?![A-Za-z])", s)
    return m.group(1) if m else None
# ANCHOR_END: extract_eval


def build_mcq_prompts(items, shots, tok, is_instruct, n_shot):
    prefix = "\n\n".join(format_mcq(s, with_answer=True) for s in shots[:n_shot])
    prompts = []
    for it in items:
        q = format_mcq(it, with_answer=False)
        if is_instruct:
            if n_shot > 0:
                msgs = [{"role": "system", "content": "请做中国高中单选题，只回复正确选项字母（A、B、C 或 D），不要解释。"}]
                for s in shots[:n_shot]:
                    msgs.append({"role": "user", "content": format_mcq(s, with_answer=False)})
                    msgs.append({"role": "assistant", "content": s["answer"]})
                msgs.append({"role": "user", "content": q})
                prompts.append(hf.chat_prompt(tok, msgs, thinking=False))
            else:
                user = f"请做下面这道单选题，只输出正确选项字母（A、B、C 或 D），不要解释。\n\n{q}"
                prompts.append(hf.chat_prompt(tok, [{"role": "user", "content": user}], thinking=False))
        else:
            if n_shot > 0:
                prompts.append(f"以下是中国高中单选题，请直接写出正确选项字母。\n\n{prefix}\n\n{q}")
            else:
                prompts.append(f"以下是中国高中单选题，请直接写出正确选项字母（A/B/C/D）。\n\n{q}")
    return prompts


def build_gsm8k_prompts(items, shots, tok, is_instruct):
    shot_block = "\n\n".join(f"Question: {s['question']}\nAnswer: {s['solution']}" for s in shots)
    prompts = []
    for it in items:
        if is_instruct:
            user = (
                "Solve the math problem step by step. Put the final numeric answer on the last line "
                "in the format `#### <number>`.\n\n"
                f"Question: {it['question']}"
            )
            prompts.append(hf.chat_prompt(tok, [{"role": "user", "content": user}], thinking=False))
        else:
            prompts.append(f"{shot_block}\n\nQuestion: {it['question']}\nAnswer:")
    return prompts


def eval_mcq_setting(model, tok, items, shots, is_instruct, n_shot, batch_size=16):
    prompts = build_mcq_prompts(items, shots, tok, is_instruct, n_shot)
    outs = generate_batch(model, tok, prompts, max_new_tokens=24, batch_size=batch_size, greedy=True)
    records = []
    a_cnt = 0
    for it, (text, n_tok) in zip(items, outs):
        # 对 base 续写只取第一行，防止它顺着编出下一道题
        head = text.splitlines()[0] if (not is_instruct and text) else text
        pred = parse_choice_strict(head)
        invalid = int(pred is None)
        correct = int(pred == it["answer"])
        if pred == "A":
            a_cnt += 1
        records.append({"correct": correct, "invalid": invalid, "tokens": n_tok})
    n = len(records)
    return {
        "n": n,
        "acc": sum(r["correct"] for r in records) / n,
        "invalid": sum(r["invalid"] for r in records) / n,
        "rate_a": a_cnt / n,
        "avg_tok": sum(r["tokens"] for r in records) / n,
        "records": records,
    }


def eval_gsm8k_setting(model, tok, items, shots, is_instruct, batch_size=8):
    prompts = build_gsm8k_prompts(items, shots, tok, is_instruct)
    outs = generate_batch(model, tok, prompts, max_new_tokens=220, batch_size=batch_size, greedy=True)
    records = []
    for it, (text, n_tok) in zip(items, outs):
        clean = text.split("\nQuestion:")[0]
        pred = extract_number(clean)
        invalid = int(pred is None)
        correct = int(pred is not None and abs(pred - it["gold"]) < 1e-4)
        records.append({"correct": correct, "invalid": invalid, "tokens": n_tok})
    n = len(records)
    return {
        "n": n,
        "acc": sum(r["correct"] for r in records) / n,
        "invalid": sum(r["invalid"] for r in records) / n,
        "rate_a": None,
        "avg_tok": sum(r["tokens"] for r in records) / n,
        "records": records,
    }


def load_nf4(name):
    model_dir = paths.model_path(name)
    tok = AutoTokenizer.from_pretrained(model_dir)
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, quantization_config=qcfg, device_map={"": 0}, use_kernels=False,
    ).eval()
    return tok, model


def main():
    seed_all(32)
    dev = device()
    all_mcq, mcq_shots = load_gaokao_mcqs(seed=32)
    mcq_orig = all_mcq[:N_GAOKAO]
    mcq_shuf = [reorder_mcq(x, "shuffle", seed=100 + i) for i, x in enumerate(mcq_orig)]
    mcq_alla = [reorder_mcq(x, "all_a") for x in mcq_orig]

    all_gsm, gsm_shots = load_gsm8k(n=40, n_shots=4, seed=32)
    gsm_items = all_gsm[:N_GSM8K]

    print(f"评测题量：GAOKAO 四科分层抽样 {len(mcq_orig)} 题（生物/历史/政治各 32，语文 24），GSM8K {len(gsm_items)} 题")
    res = {}

    with Timer() as t_all:
        # 1. Qwen3-0.6B-Base
        tok, model = hf.load("Qwen3-0.6B-Base", dtype=torch.bfloat16, device=dev)
        res["base_0shot"] = eval_mcq_setting(model, tok, mcq_orig, mcq_shots, False, 0)
        res["base_5shot"] = eval_mcq_setting(model, tok, mcq_orig, mcq_shots, False, 5)
        res["base_5shot_shuf"] = eval_mcq_setting(model, tok, mcq_shuf, mcq_shots, False, 5)
        res["base_5shot_alla"] = eval_mcq_setting(model, tok, mcq_alla, mcq_shots, False, 5)
        res["base_gsm"] = eval_gsm8k_setting(model, tok, gsm_items, gsm_shots, False)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Qwen3-0.6B (instruct bf16)
        tok, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev)
        res["inst_0shot"] = eval_mcq_setting(model, tok, mcq_orig, mcq_shots, True, 0)
        res["inst_5shot"] = eval_mcq_setting(model, tok, mcq_orig, mcq_shots, True, 5)
        res["inst_0shot_shuf"] = eval_mcq_setting(model, tok, mcq_shuf, mcq_shots, True, 0)
        res["inst_0shot_alla"] = eval_mcq_setting(model, tok, mcq_alla, mcq_shots, True, 0)
        res["inst_gsm"] = eval_gsm8k_setting(model, tok, gsm_items, gsm_shots, True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Qwen3-0.6B (NF4 4-bit)
        tok, model = load_nf4("Qwen3-0.6B")
        res["nf4_0shot"] = eval_mcq_setting(model, tok, mcq_orig, mcq_shots, True, 0)
        res["nf4_gsm"] = eval_gsm8k_setting(model, tok, gsm_items, gsm_shots, True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    specs = [
        ("GAOKAO 原序", "Qwen3-0.6B-Base (0-shot)", "base_0shot"),
        ("GAOKAO 原序", "Qwen3-0.6B-Base (5-shot)", "base_5shot"),
        ("GAOKAO 打乱", "Qwen3-0.6B-Base (5-shot)", "base_5shot_shuf"),
        ("GAOKAO 全挪A", "Qwen3-0.6B-Base (5-shot)", "base_5shot_alla"),
        ("GAOKAO 原序", "Qwen3-0.6B (0-shot)", "inst_0shot"),
        ("GAOKAO 原序", "Qwen3-0.6B (5-shot)", "inst_5shot"),
        ("GAOKAO 打乱", "Qwen3-0.6B (0-shot)", "inst_0shot_shuf"),
        ("GAOKAO 全挪A", "Qwen3-0.6B (0-shot)", "inst_0shot_alla"),
        ("GAOKAO 原序", "Qwen3-0.6B NF4 (0-shot)", "nf4_0shot"),
        ("GSM8K 数学", "Qwen3-0.6B-Base (4-shot)", "base_gsm"),
        ("GSM8K 数学", "Qwen3-0.6B (0-shot)", "inst_gsm"),
        ("GSM8K 数学", "Qwen3-0.6B NF4 (0-shot)", "nf4_gsm"),
    ]

    header = ["评测项", "模型与协议", "准确率", "无效格式", "选A占比", "均输出tok"]
    rows, rec_rows = [], []
    for task, label, key in specs:
        r = res[key]
        ra = fmt.pct(r["rate_a"]) if r["rate_a"] is not None else "—"
        rows.append([task, label, fmt.pct(r["acc"]), fmt.pct(r["invalid"]), ra, f"{r['avg_tok']:.1f}"])
        rec_rows.append([task, label, fmt.pct(r["acc"]), fmt.pct(r["invalid"]), ra, round(r["avg_tok"], 1)])

    print()
    print(fmt.table(header, rows, align=["l", "l", "r", "r", "r", "r"]))
    print(f"\n本机一次运行合计耗时：{t_all.seconds:.1f} 秒")

    save_obj = {
        k: {
            "n": v["n"],
            "correct": [x["correct"] for x in v["records"]],
            "invalid": [x["invalid"] for x in v["records"]],
        }
        for k, v in res.items()
    }
    ckpt("ch32/bench_results.json").write_text(json.dumps(save_obj, ensure_ascii=False), encoding="utf-8")

    rec = Rec(__file__)
    rec.bar(
        "acc",
        "同一套题在不同模型与选项顺序下的准确率",
        ["GAOKAO 原序", "GAOKAO 打乱", "GAOKAO 全挪A", "GSM8K"],
        [
            {
                "name": "Qwen3-0.6B-Base（少样本续写）",
                "values": [
                    res["base_5shot"]["acc"],
                    res["base_5shot_shuf"]["acc"],
                    res["base_5shot_alla"]["acc"],
                    res["base_gsm"]["acc"],
                ],
            },
            {
                "name": "Qwen3-0.6B（0-shot 对话）",
                "values": [
                    res["inst_0shot"]["acc"],
                    res["inst_0shot_shuf"]["acc"],
                    res["inst_0shot_alla"]["acc"],
                    res["inst_gsm"]["acc"],
                ],
            },
        ],
        y={"label": "准确率", "percent": True, "min": 0, "max": 1},
        note=f"GAOKAO 四科分层抽样 {len(mcq_orig)} 题（随机水平 25%）、GSM8K {len(gsm_items)} 题；贪心解码",
    )
    rec.table(
        "detail",
        "基准评测汇总：协议、选项重排与 4 位量化",
        ["评测项", "模型与协议", "准确率", "无效格式率", "选 A 占比", "平均输出 token"],
        rec_rows,
        align=["l", "l", "r", "r", "r", "r"],
        note=f"GAOKAO {len(mcq_orig)} 题、GSM8K {len(gsm_items)} 题；NF4 为 bitsandbytes 4 位双量化",
    )
    rec.save()


if __name__ == "__main__":
    main()
