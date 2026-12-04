"""第 28 章公用测量工具：构造提示、分开测 prefill/decode、测显存带宽。"""
import statistics
import time

import torch

from common.poems import load_poems


def make_prompt_ids(tok, length, batch=1, device="cuda"):
    """用全唐诗测试集拼出恰好 length 个 token 的提示，复制成 [batch, length]。"""
    ids = []
    for p in load_poems("test"):
        ids.extend(tok(p["text"] + "\n", add_special_tokens=False)["input_ids"])
        if len(ids) >= length:
            break
    while len(ids) < length:
        ids.extend(ids)
    row = torch.tensor(ids[:length], dtype=torch.long, device=device)
    return row.unsqueeze(0).expand(batch, -1).contiguous()


def model_bytes(model):
    """模型权重占的总字节数（共享参数的张量只算一次）。"""
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel() * p.element_size()
    return total


def kv_bytes_per_token(model):
    """单个序列每增加 1 个 token，全部层的 K 和 V 合计占的字节数。"""
    c = model.config
    elem = next(model.parameters()).element_size()
    return 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * elem


def _get_cache(out):
    c = getattr(out, "cache", None)
    return c if c is not None else out.past_key_values


@torch.no_grad()
def bench_generate(model, input_ids, new_tokens, warmup=3, reps=5):
    """分开计时 prefill（首 token）和 decode（后续 new_tokens-1 步），取中位数。"""
    B = input_ids.shape[0]
    decode_steps = max(1, new_tokens - 1)
    ttfts, decodes = [], []
    peak_mem = 0

    for i in range(warmup + reps):
        if i == warmup + reps - 1:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        # ANCHOR: prefill_decode
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids, use_cache=True, logits_to_keep=1)  # prefill: [B, T]
        nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)      # [B, 1]
        past = _get_cache(out)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        for _ in range(decode_steps):
            out = model(nxt, cache=past, use_cache=True, logits_to_keep=1)  # decode: [B, 1]
            nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            past = _get_cache(out)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        # ANCHOR_END: prefill_decode

        if i == warmup + reps - 1:
            peak_mem = torch.cuda.max_memory_allocated()
        del past, out, nxt
        if i >= warmup:
            ttfts.append(t1 - t0)
            decodes.append(t2 - t1)

    ttft = statistics.median(ttfts)
    dec = statistics.median(decodes)
    return {
        "ttft_ms": ttft * 1000,
        "tpot_ms": dec / decode_steps * 1000,
        "decode_ms": dec * 1000,
        "total_ms": (ttft + dec) * 1000,
        "prefill_tps": B * input_ids.shape[1] / ttft,
        "decode_tps": B * decode_steps / dec,
        "peak_bytes": peak_mem,
    }


# ANCHOR: copy_bw
def measure_copy_bandwidth(size_mb=1024, warmup=10, reps=30, device="cuda"):
    """预分配两块 size_mb MiB 的显存，用 copy_ 测读+写合计带宽（GB/s）。"""
    nbytes = size_mb * 1024 * 1024
    src = torch.empty(nbytes, dtype=torch.uint8, device=device)
    dst = torch.empty(nbytes, dtype=torch.uint8, device=device)
    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dst.copy_(src)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    dt = statistics.median(times)
    bw_gb_s = 2 * nbytes / dt / 1e9  # 一次 copy_ 读 nbytes、写 nbytes
# ANCHOR_END: copy_bw
    del src, dst
    torch.cuda.empty_cache()
    return bw_gb_s, dt * 1000
