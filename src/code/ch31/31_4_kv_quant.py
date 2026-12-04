"""31.4 KV cache 量化：K 按通道、V 按 token 与残差窗口在 4k 上下文上的显存、速度与长文损失。"""
import math
import statistics
import time

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from ch31.quant_llm import kv_cache_bytes, make_quant_kv_cache, poem_chunks
from common import fmt, hf
from common.rec import Rec
from common.train import Timer, seed_all

CTX_LEN = 4096
BLOCK_LEN = 512
N_EVAL_SEQS = 4
DECODE_STEPS = 64
WARMUP = 1
REPS = 3


def make_cache(mode, n_layers):
    if mode == "bf16":
        return DynamicCache()
    if mode == "int8":
        return make_quant_kv_cache(n_layers, bits=8, group_size=64, residual_len=64, k_per_channel=True)
    if mode == "int4_res":
        return make_quant_kv_cache(n_layers, bits=4, group_size=64, residual_len=64, k_per_channel=True)
    if mode == "int4_nores":
        return make_quant_kv_cache(n_layers, bits=4, group_size=64, residual_len=0, k_per_channel=True)
    if mode == "int4_ktok":
        return make_quant_kv_cache(n_layers, bits=4, group_size=64, residual_len=64, k_per_channel=False)
    raise ValueError(mode)


@torch.no_grad()
def eval_long_nll(model, seqs, mode, device):
    """把 4096 token 长文切成 8 个 512 token 块顺序前向，使后块通过量化 KV cache 关注全部前文。"""
    n_layers = model.config.num_hidden_layers
    n_blocks = CTX_LEN // BLOCK_LEN
    block_sums = [0.0] * n_blocks
    block_cnts = [0] * n_blocks

    for s_idx in range(seqs.shape[0]):
        seq = seqs[s_idx : s_idx + 1].to(device)                # [1, 4096]
        cache = make_cache(mode, n_layers)
        prev_last_logit = None
        for b in range(n_blocks):
            chunk = seq[:, b * BLOCK_LEN : (b + 1) * BLOCK_LEN] # [1, 512]
            out = model(chunk, cache=cache, use_cache=True)
            logits = out.logits.float()                         # [1, 512, V]
            # 块内预测：chunk[:, :-1] -> chunk[:, 1:]
            loss_in = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                chunk[:, 1:].reshape(-1),
                reduction="sum",
            ).item()
            cnt = BLOCK_LEN - 1
            # 跨块衔接的第一个 token
            if prev_last_logit is not None:
                loss_in += F.cross_entropy(prev_last_logit, chunk[:, 0], reduction="sum").item()
                cnt += 1
            block_sums[b] += loss_in
            block_cnts[b] += cnt
            prev_last_logit = logits[:, -1, :]
        del cache

    block_nlls = [s / c for s, c in zip(block_sums, block_cnts)]
    mean_nll = sum(block_sums) / sum(block_cnts)
    return block_nlls, mean_nll, math.exp(min(mean_nll, 50.0))


@torch.no_grad()
def bench_kv_decode(model, prompt_ids, mode, device):
    """在 4096 token 提示后解码 64 步，测真实 KV cache 显存、峰值显存、每 token 耗时与贪心序列。"""
    n_layers = model.config.num_hidden_layers
    decode_times = []
    kv_mb = peak_mb = 0.0
    gen_ids = []

    for r in range(WARMUP + REPS):
        cache = make_cache(mode, n_layers)
        if r == WARMUP + REPS - 1:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        # 分块 prefill（512×8）避免单步 4096×4096 临时激活掩盖 KV cache 显存差异
        for b in range(0, prompt_ids.shape[1], BLOCK_LEN):
            out = model(prompt_ids[:, b : b + BLOCK_LEN], cache=cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        cur_ids = [int(nxt.item())]
        for _ in range(DECODE_STEPS - 1):
            out = model(nxt, cache=cache, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            cur_ids.append(int(nxt.item()))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if r == WARMUP + REPS - 1:
            kv_mb = kv_cache_bytes(cache) / (1024 * 1024)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            gen_ids = cur_ids
        del cache, out, nxt
        if r >= WARMUP:
            decode_times.append(dt)

    med_dt = statistics.median(decode_times)
    tpot_ms = med_dt / (DECODE_STEPS - 1) * 1000.0
    tps = (DECODE_STEPS - 1) / med_dt
    return {"kv_mb": kv_mb, "peak_mb": peak_mb, "tpot_ms": tpot_ms, "tps": tps, "gen_ids": gen_ids}


def main():
    seed_all(0)
    device = "cuda"
    with Timer() as total_t:
        tok, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=device)
        seqs = poem_chunks(tok, split="test", n_chunks=N_EVAL_SEQS, seq_len=CTX_LEN)
        prompt_ids = seqs[:1].to(device)                        # [1, 4096]

        modes = [
            ("BF16", "bf16"),
            ("INT8 K通道", "int8"),
            ("INT4 含残差", "int4_res"),
            ("INT4 无残差", "int4_nores"),
            ("INT4 K按tok", "int4_ktok"),
        ]

        results = []
        ref_gen = None
        for label, mode in modes:
            block_nlls, mean_nll, ppl = eval_long_nll(model, seqs, mode, device)
            bench = bench_kv_decode(model, prompt_ids, mode, device)
            if ref_gen is None:
                ref_gen = bench["gen_ids"]
            match_rate = sum(a == b for a, b in zip(bench["gen_ids"], ref_gen)) / len(ref_gen)
            results.append({
                "label": label,
                "mode": mode,
                "kv_mb": bench["kv_mb"],
                "peak_mb": bench["peak_mb"],
                "tpot_ms": bench["tpot_ms"],
                "tps": bench["tps"],
                "nll": mean_nll,
                "ppl": ppl,
                "block_nlls": block_nlls,
                "match_rate": match_rate,
            })

    print(f"Qwen3-0.6B 4k 上下文 KV cache 量化（评测 {N_EVAL_SEQS}×{CTX_LEN}，4096+64 步解码）：")
    print(fmt.table(
        ["KV 格式", "KV显存(MB)", "峰值显存(MB)", "ms/tok", "tok/s", "4k NLL", "4k PPL", "贪心一致率"],
        [
            [
                r["label"], f"{r['kv_mb']:.1f}", f"{r['peak_mb']:.0f}", f"{r['tpot_ms']:.2f}",
                f"{r['tps']:.1f}", f"{r['nll']:.4f}", f"{r['ppl']:.2f}", fmt.pct(r["match_rate"], 1),
            ]
            for r in results
        ],
    ))
    print(f"\n总耗时：{total_t.seconds:.1f}s")

    rec = Rec(__file__)
    rec.bar(
        "kv",
        "4k 上下文不同 KV cache 格式显存对比",
        categories=[r["label"] for r in results],
        series=[
            {"name": "KV缓存(MB)", "values": [r["kv_mb"] for r in results]},
            {"name": "峰值显存(MB)", "values": [round(r["peak_mb"]) for r in results]},
        ],
        y={"label": "显存（MB）", "min": 0},
        note="Qwen3-0.6B batch=1，上下文 4096+63 token 解码结束；INT4 按 2×4bit 打包进 uint8",
    )
    xs = [(b + 1) * BLOCK_LEN for b in range(CTX_LEN // BLOCK_LEN)]
    usable = [r for r in results if r["mode"] != "int4_ktok"]
    ktok = next(r for r in results if r["mode"] == "int4_ktok")
    rec.curve(
        "kv_curve",
        "4k 长唐诗逐块交叉熵损失（随上下文位置变化）",
        series=[{"name": r["label"], "x": xs, "y": r["block_nlls"]} for r in usable],
        x={"label": "上下文位置（token）"},
        y={"label": "块平均交叉熵（nat）"},
        note=f"{N_EVAL_SEQS} 段 4096 token 留出唐诗分块前向；反例 INT4 K按tok 均值为 {ktok['nll']:.2f} nat，见完整输出",
    )
    rec.save()


if __name__ == "__main__":
    main()
