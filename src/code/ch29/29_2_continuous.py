# needs: ch12/12_1_train
"""静态批处理 vs 连续批处理：用诗 GPT 服务 32 个长度 8–64 的请求，对比吞吐、延迟和 padding 浪费。"""
import random
import statistics
import time

import torch
import torch.nn.functional as F

from common.fmt import pct, table
from common.gpt import load as gpt_load
from common.paths import ckpt
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import device, seed_all

seed_all(0)
dev = device()
DTYPE = torch.bfloat16
PROMPT_LEN = 12
MAX_LEN = 128

v = vocab()
model, _ = gpt_load(ckpt("poem_gpt/base.pt"), device=dev)
model.eval().to(DTYPE)

# 构造 32 个真实唐诗提示，目标生成长度覆盖 8–64（短请求偏多、长短混合，固定随机打乱到达顺序）
TARGET_LENS = (
    list(range(8, 24))                                           # 16 个短请求：8..23
    + [25, 27, 29, 31, 34, 37, 40, 43, 46, 49, 52, 55, 58, 60, 62, 64]  # 16 个中长请求
)
rng = random.Random(0)
rng.shuffle(TARGET_LENS)

poems = [p["text"] for p in load_poems("test") if len(p["text"]) >= PROMPT_LEN]
REQUESTS = []
for i, tgt_len in enumerate(TARGET_LENS):
    ids = v.encode(poems[i][:PROMPT_LEN])
    REQUESTS.append({"id": i, "prompt": ids, "target_len": tgt_len})


@torch.no_grad()
def prefill_slots(model, prompts, k_cache, v_cache, slot_ids, valid_mask):
    """对刚进批的若干请求做一次 prefill，把 K/V 写进对应槽位。prompts: [m, P]。"""
    m, P = prompts.shape
    H = model.cfg.n_head
    hd = model.cfg.d // H
    pos = torch.arange(P, device=dev)
    x = model.tok(prompts) + model.pos(pos)
    for li, blk in enumerate(model.blocks):
        h = blk.n1(x)
        q = blk.attn.q(h).view(m, P, H, hd).transpose(1, 2)
        k = blk.attn.k(h).view(m, P, H, hd).transpose(1, 2)
        v_t = blk.attn.v(h).view(m, P, H, hd).transpose(1, 2)
        k_cache[li, slot_ids, :, :P, :] = k
        v_cache[li, slot_ids, :, :P, :] = v_t
        y = F.scaled_dot_product_attention(q, k, v_t, is_causal=True)
        y = blk.attn.o(y.transpose(1, 2).reshape(m, P, H * hd))
        x = x + y
        x = x + blk.ff(blk.n2(x))
    valid_mask[slot_ids] = False
    valid_mask[slot_ids, :, :, :P] = True
    logits = model.head(model.norm(x[:, -1]))
    return logits.argmax(dim=-1)


# ANCHOR: decode_step
@torch.no_grad()
def decode_slots(model, tok_ids, pos_ids, k_cache, v_cache, slot_ids, valid_mask):
    """活跃槽位各自前进一步：每条请求可以处在不同的序列位置。"""
    m, H = len(slot_ids), model.cfg.n_head
    hd = model.cfg.d // H
    x = model.tok(tok_ids)[:, None, :] + model.pos(pos_ids)[:, None, :]  # [m, 1, d]
    mask = valid_mask[slot_ids]                                           # [m, 1, 1, MAX_LEN]
    mask[torch.arange(m, device=dev), 0, 0, pos_ids] = True
    valid_mask[slot_ids] = mask
    for li, blk in enumerate(model.blocks):
        h = blk.n1(x)
        q = blk.attn.q(h).view(m, 1, H, hd).transpose(1, 2)              # [m, H, 1, hd]
        k = blk.attn.k(h).view(m, 1, H, hd).transpose(1, 2)
        v_t = blk.attn.v(h).view(m, 1, H, hd).transpose(1, 2)
        k_cache[li, slot_ids, :, pos_ids, :] = k.squeeze(2)
        v_cache[li, slot_ids, :, pos_ids, :] = v_t.squeeze(2)
        y = F.scaled_dot_product_attention(q, k_cache[li, slot_ids], v_cache[li, slot_ids], attn_mask=mask)
        x = x + blk.attn.o(y.transpose(1, 2).reshape(m, 1, H * hd))
        x = x + blk.ff(blk.n2(x))
    return model.head(model.norm(x[:, 0])).argmax(dim=-1)
# ANCHOR_END: decode_step


def run_static(requests, batch_size):
    """静态批处理：按批大小切块，每批必须等最长的请求结束才释放槽位。"""
    n_layer, H, hd = model.cfg.n_layer, model.cfg.n_head, model.cfg.d // model.cfg.n_head
    k_cache = torch.empty(n_layer, batch_size, H, MAX_LEN, hd, device=dev, dtype=DTYPE)
    v_cache = torch.empty_like(k_cache)
    valid_mask = torch.zeros(batch_size, 1, 1, MAX_LEN, device=dev, dtype=torch.bool)
    outputs = {}
    latencies = {}
    useful_slots = 0
    total_slots = 0
    prefill_calls = 0
    decode_steps = 0
    underfilled_steps = 0
    sched_s = 0.0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for start in range(0, len(requests), batch_size):
        ts = time.perf_counter()
        batch = requests[start:start + batch_size]
        m = len(batch)
        slot_ids = torch.arange(m, device=dev)
        prompts = torch.tensor([r["prompt"] for r in batch], dtype=torch.long, device=dev)
        sched_s += time.perf_counter() - ts
        prefill_calls += 1
        nxt = prefill_slots(model, prompts, k_cache, v_cache, slot_ids, valid_mask)
        nxt_list = nxt.tolist()
        ts = time.perf_counter()
        gen = [[tok] for tok in nxt_list]
        max_tgt = max(r["target_len"] for r in batch)
        sched_s += time.perf_counter() - ts

        for step in range(1, max_tgt):
            ts = time.perf_counter()
            pos_ids = torch.full((m,), PROMPT_LEN + step - 1, dtype=torch.long, device=dev)
            sched_s += time.perf_counter() - ts
            decode_steps += 1
            if m < batch_size:
                underfilled_steps += 1
            nxt = decode_slots(model, nxt, pos_ids, k_cache, v_cache, slot_ids, valid_mask)
            nxt_list = nxt.tolist()
            ts = time.perf_counter()
            for j, r in enumerate(batch):
                total_slots += 1
                if step < r["target_len"]:
                    gen[j].append(nxt_list[j])
                    useful_slots += 1
            sched_s += time.perf_counter() - ts

        torch.cuda.synchronize()
        done_ms = (time.perf_counter() - t0) * 1000
        for j, r in enumerate(batch):
            outputs[r["id"]] = gen[j]
            latencies[r["id"]] = done_ms

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    total_toks = sum(r["target_len"] for r in requests)
    pad_ratio = 1.0 - useful_slots / max(1, total_slots)
    return {
        "total_ms": total_s * 1000,
        "tps": total_toks / total_s,
        "avg_lat_ms": statistics.mean(latencies.values()),
        "pad_ratio": pad_ratio,
        "sched_ratio": sched_s / total_s,
        "prefill_calls": prefill_calls,
        "decode_steps": decode_steps,
        "underfilled_steps": underfilled_steps,
        "latencies": latencies,
        "outputs": outputs,
    }


def run_continuous(requests, batch_size):
    """连续批处理：每步结束后，完成的槽位立刻释放并换进队列里的下一个请求。"""
    n_layer, H, hd = model.cfg.n_layer, model.cfg.n_head, model.cfg.d // model.cfg.n_head
    k_cache = torch.empty(n_layer, batch_size, H, MAX_LEN, hd, device=dev, dtype=DTYPE)
    v_cache = torch.empty_like(k_cache)
    valid_mask = torch.zeros(batch_size, 1, 1, MAX_LEN, device=dev, dtype=torch.bool)
    queue = list(requests)
    slots = [None] * batch_size
    outputs = {}
    latencies = {}
    useful_slots = 0
    computed_slots = 0
    prefill_calls = 0
    decode_steps = 0
    underfilled_steps = 0
    sched_s = 0.0

    def admit_free_slots():
        nonlocal sched_s, prefill_calls
        ts = time.perf_counter()
        free = [i for i, s in enumerate(slots) if s is None]
        take = min(len(free), len(queue))
        if take == 0:
            sched_s += time.perf_counter() - ts
            return
        picked_slots = free[:take]
        picked_reqs = [queue.pop(0) for _ in range(take)]
        s_t = torch.tensor(picked_slots, dtype=torch.long, device=dev)
        prompts = torch.tensor([r["prompt"] for r in picked_reqs], dtype=torch.long, device=dev)
        sched_s += time.perf_counter() - ts

        prefill_calls += 1
        first = prefill_slots(model, prompts, k_cache, v_cache, s_t, valid_mask)
        first_list = first.tolist()
        ts = time.perf_counter()
        for s_idx, r, tok in zip(picked_slots, picked_reqs, first_list):
            slots[s_idx] = {"req": r, "gen": [tok], "pos": PROMPT_LEN, "last": tok}
        sched_s += time.perf_counter() - ts

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    admit_free_slots()

    while any(s is not None for s in slots):
        ts = time.perf_counter()
        active_idx = [i for i, s in enumerate(slots) if s is not None]
        toks_in = [slots[i]["last"] for i in active_idx]
        pos_in = [slots[i]["pos"] for i in active_idx]
        s_t = torch.tensor(active_idx, dtype=torch.long, device=dev)
        tok_t = torch.tensor(toks_in, dtype=torch.long, device=dev)
        pos_t = torch.tensor(pos_in, dtype=torch.long, device=dev)
        sched_s += time.perf_counter() - ts

        decode_steps += 1
        if len(active_idx) < batch_size:
            underfilled_steps += 1
        nxt = decode_slots(model, tok_t, pos_t, k_cache, v_cache, s_t, valid_mask)
        nxt_list = nxt.tolist()

        ts = time.perf_counter()
        freed = False
        for i, tok in zip(active_idx, nxt_list):
            computed_slots += 1
            useful_slots += 1
            st = slots[i]
            st["gen"].append(tok)
            st["last"] = tok
            st["pos"] += 1
            if len(st["gen"]) >= st["req"]["target_len"]:
                done_ms = (time.perf_counter() - t0) * 1000
                outputs[st["req"]["id"]] = st["gen"]
                latencies[st["req"]["id"]] = done_ms
                slots[i] = None
                freed = True
        sched_s += time.perf_counter() - ts
        if freed and queue:
            admit_free_slots()

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    total_toks = sum(r["target_len"] for r in requests)
    pad_ratio = 1.0 - useful_slots / max(1, computed_slots)
    empty_slot_ratio = 1.0 - computed_slots / max(1, decode_steps * batch_size)
    return {
        "total_ms": total_s * 1000,
        "tps": total_toks / total_s,
        "avg_lat_ms": statistics.mean(latencies.values()),
        "pad_ratio": pad_ratio,
        "empty_slot_ratio": empty_slot_ratio,
        "sched_ratio": sched_s / total_s,
        "prefill_calls": prefill_calls,
        "decode_steps": decode_steps,
        "underfilled_steps": underfilled_steps,
        "latencies": latencies,
        "outputs": outputs,
    }


def bench(fn, batch_size, warmup=1, reps=3):
    for _ in range(warmup):
        fn(REQUESTS, batch_size)
    runs = [fn(REQUESTS, batch_size) for _ in range(reps)]
    runs.sort(key=lambda r: r["total_ms"])
    return runs[len(runs) // 2]


BATCH_SIZES = [4, 8, 16]
static_tps, cont_tps = [], []
rows = []
sched_rows = []
res8_static = res8_cont = None

for B in BATCH_SIZES:
    st = bench(run_static, B)
    ct = bench(run_continuous, B)
    exact = sum(st["outputs"][r["id"]] == ct["outputs"][r["id"]] for r in REQUESTS)
    tok_same = sum(
        sum(a == b for a, b in zip(st["outputs"][r["id"]], ct["outputs"][r["id"]]))
        for r in REQUESTS
    )
    tok_total = sum(r["target_len"] for r in REQUESTS)
    static_tps.append(st["tps"])
    cont_tps.append(ct["tps"])
    rows.append([f"静态批 B={B}", f"{st['total_ms']:.1f}", f"{st['tps']:.0f}",
                 f"{st['avg_lat_ms']:.1f}", pct(st["pad_ratio"]), pct(st["sched_ratio"])])
    rows.append([f"连续批 B={B}", f"{ct['total_ms']:.1f}", f"{ct['tps']:.0f}",
                 f"{ct['avg_lat_ms']:.1f}", pct(ct["pad_ratio"]), pct(ct["sched_ratio"])])
    sched_rows.append([
        f"B={B}",
        f"{st['prefill_calls']} / {st['decode_steps']}",
        f"{ct['prefill_calls']} / {ct['decode_steps']}",
        f"{ct['underfilled_steps']}/{ct['decode_steps']}",
        pct(ct["empty_slot_ratio"]),
    ])
    if B == 8:
        res8_static, res8_cont = st, ct
        match_note = f"B=8 贪心输出完全一致 {exact}/{len(REQUESTS)} 条（逐字一致率 {pct(tok_same / tok_total)}，偶发分歧来自 bf16 批大小舍入）"

print(f"32 个请求（提示 {PROMPT_LEN} 字，输出 8–64 字，均值 {statistics.mean(TARGET_LENS):.1f} 字，共 {sum(TARGET_LENS)} 字）：")
print(table(["方案", "总耗时(ms)", "吞吐(tok/s)", "平均延迟(ms)", "padding 占比", "调度占比"], rows))
print(match_note)
print("\n调度步数与队尾空槽统计（连续批活跃张量无 padding，但队尾逐步排空会凑不满 B 槽）：")
print(table(["批大小", "静态 prefill/decode", "连续 prefill/decode", "连续不满槽步", "队尾空槽占比"], sched_rows))

# B=8 短请求（<=20 字）vs 长请求（>=45 字）平均延迟对照
short_ids = [r["id"] for r in REQUESTS if r["target_len"] <= 20]
long_ids = [r["id"] for r in REQUESTS if r["target_len"] >= 45]
s_st = statistics.mean(res8_static["latencies"][i] for i in short_ids)
s_ct = statistics.mean(res8_cont["latencies"][i] for i in short_ids)
l_st = statistics.mean(res8_static["latencies"][i] for i in long_ids)
l_ct = statistics.mean(res8_cont["latencies"][i] for i in long_ids)
print(f"\nB=8 按请求长度拆开看平均完成延迟（ms）：")
print(table(
    ["请求分组", "请求数", "静态批(ms)", "连续批(ms)", "延迟变化"],
    [
        ["短请求（8–20 字）", len(short_ids), f"{s_st:.1f}", f"{s_ct:.1f}", f"{s_ct / s_st:.2f}x"],
        ["长请求（45–64 字）", len(long_ids), f"{l_st:.1f}", f"{l_ct:.1f}", f"{l_ct / l_st:.2f}x"],
    ],
))

# 录制：1. 吞吐柱图；2. B=8 按完成次序排列的完成时刻曲线（阶梯 vs 平滑上升）
rec = Rec(__file__)
rec.bar(
    "continuous",
    "静态批处理与连续批处理的吞吐对比",
    [f"批大小 {B}" for B in BATCH_SIZES],
    [
        {"name": "静态批处理", "values": [round(x) for x in static_tps]},
        {"name": "连续批处理", "values": [round(x) for x in cont_tps]},
    ],
    y={"label": "吞吐（token/s）", "min": 0},
    note="诗 GPT（13M，bf16）服务 32 个长度 8–64 的请求，本机一次运行（3 次中位数）",
)

order = list(range(1, len(REQUESTS) + 1))
st_done = sorted(res8_static["latencies"].values())
ct_done = sorted(res8_cont["latencies"].values())
rec.curve(
    "latency",
    "批大小 8 时 32 个请求的完成时刻",
    [
        {"name": "静态批处理", "x": order, "y": st_done},
        {"name": "连续批处理", "x": order, "y": ct_done},
    ],
    x={"label": "已完成请求数（按完成先后排序）"},
    y={"label": "完成时刻（ms）", "min": 0},
    note="所有 32 个请求于 t=0 到达队列；静态批每批 8 个同时返回，连续批随写完随返回",
)
rec.save()
