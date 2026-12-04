"""PagedAttention 块分配模拟（64 个请求）与 Qwen3-0.6B 前缀缓存 TTFT 实测。"""
import math
import random
import statistics
import time

import torch

from common.fmt import fmt_bytes, pct, table
from common.hf import load as hf_load
from common.poems import load_poems
from common.rec import Rec
from common.train import device, seed_all

seed_all(0)
dev = device()
DTYPE = torch.bfloat16

# ---------------------------------------------------------------- 1. 分块分配模拟
NUM_REQS = 64
MAX_LEN = 512
rng = random.Random(0)
# 64 个请求的真实总长度（提示 + 输出）：对数均匀落在 [32, 480]，短请求偏多、长请求较少
REQ_LENS = [int(round(32 * ((480 / 32) ** rng.random()))) for _ in range(NUM_REQS)]


# ANCHOR: paged_alloc
class PagedAllocator:
    """极简分页 KV cache 分配器（显存管理模拟，不含注意力核函数）。"""

    def __init__(self, block_size):
        self.block_size = block_size
        self.next_phys = 0
        self.tables = {}  # req_id -> 物理块号列表

    def allocate(self, req_id, seq_len):
        n_blocks = math.ceil(seq_len / self.block_size)
        blocks = list(range(self.next_phys, self.next_phys + n_blocks))
        self.next_phys += n_blocks
        self.tables[req_id] = blocks
        return n_blocks * self.block_size
# ANCHOR_END: paged_alloc


used_slots = sum(REQ_LENS)
schemes = [("连续预留(512)", None), ("分块(块=64)", 64), ("分块(块=32)", 32), ("分块(块=16)", 16)]
paged_rows = []
waste_ratios = []
# Qwen3-0.6B bf16 下每 token KV cache = 2 * 28 层 * 8 KV头 * 128 维 * 2 字节 = 112 KiB
KV_PER_TOK = 2 * 28 * 8 * 128 * 2

for name, blk in schemes:
    if blk is None:
        alloc = NUM_REQS * MAX_LEN
        blocks_total = NUM_REQS
    else:
        mgr = PagedAllocator(blk)
        alloc = sum(mgr.allocate(i, L) for i, L in enumerate(REQ_LENS))
        blocks_total = mgr.next_phys
    wasted = alloc - used_slots
    ratio = wasted / alloc
    waste_ratios.append(ratio)
    paged_rows.append([
        name, alloc, used_slots, wasted, pct(ratio),
        fmt_bytes(alloc * KV_PER_TOK), blocks_total,
    ])

print(f"KV cache 显存分配模拟（{NUM_REQS} 个请求，最大长度 {MAX_LEN}，实际长度 {min(REQ_LENS)}–{max(REQ_LENS)}，均值 {statistics.mean(REQ_LENS):.1f}）：")
print(table(["方案", "分配槽位", "有效槽位", "浪费槽位", "浪费占比", "折合 KV 显存", "块/段数"], paged_rows))

# ---------------------------------------------------------------- 2. Qwen3-0.6B 前缀缓存实测
tok, model = hf_load("Qwen3-0.6B", dtype=DTYPE, device=dev)
poems = [p["text"] for p in load_poems("test")]


def build_token_ids(texts, length):
    ids = []
    for t in texts:
        ids.extend(tok(t + "\n", add_special_tokens=False)["input_ids"])
        if len(ids) >= length:
            break
    while len(ids) < length:
        ids.extend(ids)
    return ids[:length]


# ANCHOR: prefix_cache
def run_with_prefix(model, suffix_ids, prefix_cache, prefix_len):
    """直接复用前缀 KV cache 算后缀，结束后零拷贝裁回 prefix_len 供下条请求复用。"""
    out = model(suffix_ids, cache=prefix_cache, use_cache=True, logits_to_keep=1)
    cur = prefix_cache.get_seq_length()
    if cur > prefix_len:
        prefix_cache.crop(-(cur - prefix_len))
    return out
# ANCHOR_END: prefix_cache


def _get_cache(out):
    c = getattr(out, "cache", None)
    return c if c is not None else out.past_key_values


@torch.no_grad()
def bench_prefix(prefix_len, suffix_len=32, n_reqs=8, reps=3):
    """测 n_reqs 个共享 prefix_len token 前缀的请求，开/关前缀缓存的 TTFT。"""
    prefix_ids = torch.tensor([build_token_ids(poems[:40], prefix_len)], dtype=torch.long, device=dev)
    suffixes = [
        torch.tensor([build_token_ids(poems[50 + i * 3:53 + i * 3], suffix_len)], dtype=torch.long, device=dev)
        for i in range(n_reqs)
    ]

    # 正确性校验：开启前缀缓存和整段重算，最后一个 token 的 logits 应当一致
    full0 = torch.cat([prefix_ids, suffixes[0]], dim=1)
    lg_full = model(full0, use_cache=True, logits_to_keep=1).logits[0, -1].float()
    p_out = model(prefix_ids, use_cache=True, logits_to_keep=1)
    p_cache = _get_cache(p_out)
    lg_hit = run_with_prefix(model, suffixes[0], p_cache, prefix_len).logits[0, -1].float()
    max_diff = float((lg_full - lg_hit).abs().max())
    same_top1 = int(lg_full.argmax()) == int(lg_hit.argmax())
    del full0, p_out, p_cache, lg_full, lg_hit

    # 预热一次
    _ = model(prefix_ids, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()

    off_runs, on_runs = [], []
    for _ in range(reps):
        off_t = []
        for s in suffixes:
            full = torch.cat([prefix_ids, s], dim=1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(full, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            off_t.append((time.perf_counter() - t0) * 1000)
            del out, full
        off_runs.append(off_t)

        on_t = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_out = model(prefix_ids, use_cache=True, logits_to_keep=1)
        p_cache = _get_cache(p_out)
        out0 = model(suffixes[0], cache=p_cache, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        on_t.append((time.perf_counter() - t0) * 1000)
        p_cache.crop(-suffix_len)
        del out0
        for s in suffixes[1:]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(s, cache=p_cache, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            on_t.append((time.perf_counter() - t0) * 1000)
            p_cache.crop(-suffix_len)
            del out
        del p_out, p_cache
        on_runs.append(on_t)

    off_med = [statistics.median(r[i] for r in off_runs) for i in range(n_reqs)]
    on_med = [statistics.median(r[i] for r in on_runs) for i in range(n_reqs)]
    return off_med, on_med, max_diff, same_top1


PREFIX_LENS = [256, 512, 1024, 2048]
pref_rows = []
off_avg, on_first, on_hit_avg = [], [], []
trace_512 = None

for plen in PREFIX_LENS:
    off_t, on_t, max_diff, same_top1 = bench_prefix(plen)
    m_off = statistics.mean(off_t)
    m_on_all = statistics.mean(on_t)
    m_hit = statistics.mean(on_t[1:])
    off_avg.append(m_off)
    on_first.append(on_t[0])
    on_hit_avg.append(m_hit)
    pref_rows.append([
        plen, f"{m_off:.1f}", f"{on_t[0]:.1f}", f"{m_hit:.1f}",
        f"{m_off / m_hit:.2f}x", f"{sum(off_t) / sum(on_t):.2f}x",
        f"{max_diff:.4f} ({'同' if same_top1 else '异'})",
    ])
    if plen == 512:
        trace_512 = (off_t, on_t)

print("\nQwen3-0.6B 前缀缓存实测（8 个请求共享前缀，每条后缀 32 token，bf16）：")
print(table(["前缀长度", "关缓存均值(ms)", "开缓存首请求(ms)", "开缓存命中均值(ms)", "命中加速", "8 请求总加速", "最大差(top1)"], pref_rows))

print("\n前缀 512 token 时 8 个请求的逐条 TTFT（ms）：")
print(table(
    ["请求", "关闭缓存(ms)", "开启缓存(ms)", "单条加速"],
    [[f"请求 {i + 1}" + ("（冷）" if i == 0 else "（命中）"),
      f"{trace_512[0][i]:.1f}", f"{trace_512[1][i]:.1f}", f"{trace_512[0][i] / trace_512[1][i]:.2f}x"]
     for i in range(8)],
))

# 录制实测图
rec = Rec(__file__)
rec.bar(
    "paged",
    "连续预留与分块分配的 KV cache 浪费比例",
    [name for name, _ in schemes],
    [{"name": "浪费槽位占比", "values": waste_ratios}],
    y={"label": "浪费槽位占比", "unit": "%", "percent": True, "min": 0},
    note=f"{NUM_REQS} 个请求、最大长度 {MAX_LEN}、实际长度 {min(REQ_LENS)}–{max(REQ_LENS)} 的显存分配模拟",
)
rec.bar(
    "prefix",
    "开/关前缀缓存的首 token 延迟（TTFT）",
    [f"前缀 {p}" for p in PREFIX_LENS],
    [
        {"name": "关闭缓存（均值）", "values": [round(x, 1) for x in off_avg]},
        {"name": "开启缓存（首请求）", "values": [round(x, 1) for x in on_first]},
        {"name": "开启缓存（命中均值）", "values": [round(x, 1) for x in on_hit_avg]},
    ],
    y={"label": "首 token 延迟 TTFT（ms）", "min": 0},
    note="Qwen3-0.6B（bf16），8 个共享前缀请求、每条后缀 32 token，本机一次运行",
)
rec.save()
