# needs: ch31/31_1_rtn
# needs: ch31/31_2_gptq
# needs: ch31/31_3_awq_smooth
# needs: ch31/31_4_kv_quant
"""31.5 4 位真实运行时（bitsandbytes NF4 / INT8）对照，并汇总 31.1–31.5 成 31.6 总表。"""
import gc
import json
import math
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ch28.bench import bench_generate, make_prompt_ids
from ch31.quant_llm import apply_rtn, eval_ppl, poem_chunks, weight_memory_breakdown
from common import fmt, hf, paths
from common.rec import Rec
from common.train import Timer, seed_all

TEST_CHUNKS = 32
SEQ_LEN = 512
PROMPT_LEN = 256
NEW_TOKENS = 64
PROMPTS = ["白日依山尽，", "春眠不觉晓，", "床前明月光，"]


def load_runtime(mode, device="cuda"):
    """按不同运行时加载 Qwen3-0.6B，返回 (tok, model)。"""
    model_dir = paths.model_path("Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(model_dir)
    if mode == "bf16":
        _, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=device)
        return tok, model
    if mode == "sim_int4":
        _, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=device)
        apply_rtn(model, bits=4, granularity="group", group_size=128, asymmetric=True)
        return tok, model
    if mode == "bnb_int8":
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, quantization_config=qcfg, device_map={"": 0}, use_kernels=False,
        ).eval()
        return tok, model
    if mode == "bnb_nf4":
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
    raise ValueError(mode)


@torch.no_grad()
def greedy_sample(model, tok, text, steps=16, device="cuda"):
    """贪心续写 steps 个 token，返回去掉换行的单行短文本。"""
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    out = model(ids, use_cache=True, logits_to_keep=1)
    past = getattr(out, "cache", None)
    if past is None:
        past = out.past_key_values
    nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    gen = [int(nxt.item())]
    for _ in range(steps - 1):
        out = model(nxt, cache=past, use_cache=True, logits_to_keep=1)
        past = getattr(out, "cache", None)
        if past is None:
            past = out.past_key_values
        nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        tid = int(nxt.item())
        if tid == tok.eos_token_id:
            break
        gen.append(tid)
    return tok.decode(gen).replace("\n", " ").replace("\ufffd", "").strip()


def read_rec(stem):
    p = Path(__file__).resolve().parent / f"{stem}.rec.json"
    return json.loads(p.read_text(encoding="utf-8"))["views"]


def read_kv_out():
    """从 31_4_kv_quant.out 读取准确的 4k 困惑度与显存，避免从 4 位有效数字曲线反算引入误差。"""
    p = Path(__file__).resolve().parent / "31_4_kv_quant.out"
    pat = re.compile(
        r"^(.+?)\s+(\d+\.\d+)\s+(\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+%)$"
    )
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            out[m.group(1).strip()] = {
                "kv_mb": float(m.group(2)),
                "peak_mb": float(m.group(3)),
                "ppl": float(m.group(7)),
            }
    return out


def round_int(v):
    return int(math.floor(float(v) + 0.5))


def lookup_bar(view, cat):
    idx = view["categories"].index(cat)
    return view["series"][0]["values"][idx]


def main():
    seed_all(0)
    device = "cuda"
    modes = [
        ("BF16 基线", "bf16", "16"),
        ("模拟 RTN 4位", "sim_int4", "4(模拟)"),
        ("bnb INT8", "bnb_int8", "8(真)"),
        ("bnb NF4 4位", "bnb_nf4", "4(真)"),
    ]

    results = []
    samples_by_prompt = {p: {} for p in PROMPTS}
    sq_mem_mb = None

    with Timer() as total_t:
        for label, mode, bit_str in modes:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            tok, model = load_runtime(mode, device=device)
            if mode == "bf16":
                sq_mem_mb = weight_memory_breakdown(
                    model, bits=8, group_size="channel", asymmetric=False
                )["total_mb"]
            torch.cuda.synchronize()
            weight_mb = torch.cuda.memory_allocated() / (1024 * 1024)

            prompt_ids = make_prompt_ids(tok, PROMPT_LEN, batch=1, device=device)
            bench = bench_generate(model, prompt_ids, new_tokens=NEW_TOKENS, warmup=2, reps=5)
            gen_peak_mb = bench["peak_bytes"] / (1024 * 1024)

            test_chunks = poem_chunks(tok, split="test", n_chunks=TEST_CHUNKS, seq_len=SEQ_LEN)
            ppl_res = eval_ppl(model, test_chunks, batch_size=4, device=device)

            for p in PROMPTS:
                samples_by_prompt[p][label] = greedy_sample(model, tok, p, steps=16, device=device)

            results.append({
                "label": label,
                "mode": mode,
                "bits": bit_str,
                "weight_mb": weight_mb,
                "peak_mb": gen_peak_mb,
                "tpot_ms": bench["tpot_ms"],
                "tps": bench["decode_tps"],
                "ppl": ppl_res["ppl"],
                "ppl_std": ppl_res["ppl_std"],
            })

            del model, prompt_ids, test_chunks
            gc.collect()
            torch.cuda.empty_cache()

    print(f"Qwen3-0.6B 运行时对照（提示 {PROMPT_LEN} + 生成 {NEW_TOKENS} token，评测 {TEST_CHUNKS}×{SEQ_LEN}）：")
    print(fmt.table(
        ["运行时", "位宽", "常驻权重(MB)", "生成峰值(MB)", "ms/tok", "tok/s", "困惑度", "块标准差"],
        [
            [
                r["label"], r["bits"], f"{round_int(r['weight_mb'])}", f"{round_int(r['peak_mb'])}",
                f"{r['tpot_ms']:.2f}", f"{r['tps']:.1f}", f"{r['ppl']:.2f}", f"±{r['ppl_std']:.2f}",
            ]
            for r in results
        ],
    ))

    print("\n贪心续写抽样（16 token）：")
    sample_rows = []
    for p in PROMPTS:
        for r in results:
            sample_rows.append([p, r["label"], samples_by_prompt[p][r["label"]][:28]])
    print(fmt.table(["提示", "运行时", "续写输出"], sample_rows, align=["l", "l", "l"]))

    # 读取 31_1–31_4 的录制与输出，拼装 31.6 总表
    v1 = read_rec("31_1_rtn")
    v2 = read_rec("31_2_gptq")
    v3 = read_rec("31_3_awq_smooth")
    kv_out = read_kv_out()

    mem1 = {row[0]: float(row[4]) for row in v1["memory"]["rows"]}  # 理论总权重(MB)
    kv8 = kv_out["INT8 K通道"]
    kv4 = kv_out["INT4 含残差"]
    rt = {r["mode"]: r for r in results}

    summary_rows = [
        ["BF16 基线（实测）", "W16A16", f"{rt['bf16']['ppl']:.1f}", f"{round_int(rt['bf16']['weight_mb'])}（实测）", f"{rt['bf16']['tps']:.1f}", "无量化参照"],
        ["RTN 8位 g=128", "W8A16", f"{lookup_bar(v1['rtn'], 'int8 g=128'):.1f}", f"{round_int(mem1['int8 g=128'])}（理论）", "—", "模拟量化，几乎无损"],
        ["RTN 4位 g=128", "W4A16", f"{lookup_bar(v1['rtn'], 'int4 g=128'):.1f}", f"{round_int(mem1['int4 g=128'])}（理论）", "—", "模拟量化，最便宜"],
        ["RTN 3位 g=128", "W3A16", f"{lookup_bar(v1['rtn'], 'int3 g=128'):.1f}", f"{round_int(mem1['int3 g=128'])}（理论）", "—", "模拟量化，3位损失大"],
        ["GPTQ 4位 g=128", "W4A16", f"{lookup_bar(v2['gptq'], 'GPTQ 4位'):.1f}", f"{round_int(mem1['int4 g=128'])}（理论）", "—", "128段校准+补偿"],
        ["GPTQ 3位 g=128", "W3A16", f"{lookup_bar(v2['gptq'], 'GPTQ 3位(128段)'):.1f}", f"{round_int(mem1['int3 g=128'])}（理论）", "—", "3位显著优于RTN"],
        ["AWQ 4位 g=128", "W4A16", f"{lookup_bar(v3['awq'], 'AWQ 4位'):.1f}", f"{round_int(mem1['int4 g=128'])}（理论）", "—", "激活感知通道缩放"],
        ["SmoothQuant α=0.5", "W8A8", f"{lookup_bar(v3['awq'], 'SQ α=0.5'):.1f}", f"{round_int(sq_mem_mb)}（理论）", "—", "权重按通道、激活按token"],
        ["KV INT8（4k）", "W16 KV8", f"{kv8['ppl']:.1f}(4k)", f"KV {round_int(kv8['kv_mb'])}/峰 {round_int(kv8['peak_mb'])}", "—", "4k缓存减半"],
        ["KV INT4（4k）", "W16 KV4", f"{kv4['ppl']:.1f}(4k)", f"KV {round_int(kv4['kv_mb'])}/峰 {round_int(kv4['peak_mb'])}", "—", "4k缓存约1/3.4，含残差"],
        ["bnb INT8（真）", "W8A8+FP16", f"{rt['bnb_int8']['ppl']:.1f}", f"{round_int(rt['bnb_int8']['weight_mb'])}（实测）", f"{rt['bnb_int8']['tps']:.1f}", "LLM.int8 混合精度"],
        ["bnb NF4（真）", "W4A16", f"{rt['bnb_nf4']['ppl']:.1f}", f"{round_int(rt['bnb_nf4']['weight_mb'])}（实测）", f"{rt['bnb_nf4']['tps']:.1f}", "NF4+双重量化，真打包"],
    ]

    print(f"\n总耗时：{total_t.seconds:.1f}s")

    rec = Rec(__file__)
    rec.bar(
        "runtime",
        "Qwen3-0.6B 四种运行时的常驻权重与生成峰值显存",
        categories=[r["label"] for r in results],
        series=[
            {"name": "常驻权重(MB)", "values": [round_int(r["weight_mb"]) for r in results]},
            {"name": "生成峰值(MB)", "values": [round_int(r["peak_mb"]) for r in results]},
        ],
        y={"label": "显存（MB）", "min": 0},
        note=f"本机一次运行，提示 {PROMPT_LEN} + 生成 {NEW_TOKENS} token；模拟 RTN 仍存 bf16，bnb 为低位打包存储",
    )
    rec.table(
        "samples",
        "四种运行时的速度、困惑度与贪心续写抽样",
        columns=["运行时", "常驻(MB)", "tok/s", "困惑度", "“白日依山尽，”续写"],
        rows=[
            [
                r["label"],
                round_int(r["weight_mb"]),
                f"{r['tps']:.1f}",
                f"{r['ppl']:.1f}",
                samples_by_prompt[PROMPTS[0]][r["label"]][:22],
            ]
            for r in results
        ],
        align=["l", "r", "r", "r", "l"],
        note="本机 RTX 5060 一次运行，decode 速度取 5 次中位数，困惑度在 32×512 留出唐诗上测得",
    )
    rec.table(
        "summary",
        "第 31 章全部量化方法三张账汇总（Qwen3-0.6B）",
        columns=["方法", "位宽", "困惑度", "显存(MB)", "速度(tok/s)", "备注"],
        rows=summary_rows,
        align=["l", "l", "r", "r", "r", "l"],
        note="汇总自 31_1–31_5 实测录制；除 KV cache 在 4k 长文评测外，其余均在同 32×512 测试块评测",
    )
    rec.save()


if __name__ == "__main__":
    main()
