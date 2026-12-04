# needs: ch12/12_1_train
# timeout: 600
"""诗 GPT 解码对比：eager 动态缓存 vs eager 静态缓存 vs torch.compile(reduce-overhead)。"""
import statistics
import time

import torch
import torch.nn.functional as F

from common.fmt import table
from common.gpt import load as gpt_load
from common.paths import ckpt
from common.poems import load_poems, vocab
from common.rec import Rec
from common.train import device, seed_all

seed_all(0)
dev = device()
DTYPE = torch.bfloat16
PROMPT_LEN = 16
GEN_TOKENS = 100
MAX_LEN = 128

v = vocab()
model, raw = gpt_load(ckpt("poem_gpt/base.pt"), device=dev)
del raw
model.eval().to(DTYPE)
torch.cuda.empty_cache()

poem = next(p["text"] for p in load_poems("test") if len(p["text"]) >= PROMPT_LEN)
prompt_ids = torch.tensor([v.encode(poem[:PROMPT_LEN])], dtype=torch.long, device=dev)
n_layer, H, hd = model.cfg.n_layer, model.cfg.n_head, model.cfg.d // model.cfg.n_head
CAUSAL_TABLE = torch.tril(torch.ones(MAX_LEN, MAX_LEN, dtype=torch.bool, device=dev))


# ANCHOR: static_step
@torch.no_grad()
def static_decode_step(tok_id, pos, k_cache, v_cache):
    """单步静态形状解码：pos 是形状 [1] 的张量，用 index_copy_ 原地写 KV cache。"""
    x = model.tok(tok_id) + model.pos(pos)[None, :, :]              # [1, 1, d]
    mask = CAUSAL_TABLE[pos].view(1, 1, 1, MAX_LEN)                 # [1, 1, 1, MAX_LEN]
    for li, blk in enumerate(model.blocks):
        h = blk.n1(x)
        q = blk.attn.q(h).view(1, 1, H, hd).transpose(1, 2)         # [1, H, 1, hd]
        k = blk.attn.k(h).view(1, 1, H, hd).transpose(1, 2)
        v_t = blk.attn.v(h).view(1, 1, H, hd).transpose(1, 2)
        k_cache[li].index_copy_(2, pos, k)                          # 原地写第 pos 槽
        v_cache[li].index_copy_(2, pos, v_t)
        y = F.scaled_dot_product_attention(q, k_cache[li], v_cache[li], attn_mask=mask)
        x = x + blk.attn.o(y.transpose(1, 2).reshape(1, 1, H * hd))
        x = x + blk.ff(blk.n2(x))
    return model.head(model.norm(x[:, -1])).argmax(dim=-1, keepdim=True)
# ANCHOR_END: static_step


@torch.no_grad()
def prefill_into_static(ids, k_cache, v_cache):
    P = ids.shape[1]
    pos = torch.arange(P, device=dev)
    x = model.tok(ids) + model.pos(pos)
    for li, blk in enumerate(model.blocks):
        h = blk.n1(x)
        q = blk.attn.q(h).view(1, P, H, hd).transpose(1, 2)
        k = blk.attn.k(h).view(1, P, H, hd).transpose(1, 2)
        v_t = blk.attn.v(h).view(1, P, H, hd).transpose(1, 2)
        k_cache[li, :, :, :P, :] = k
        v_cache[li, :, :, :P, :] = v_t
        y = F.scaled_dot_product_attention(q, k, v_t, is_causal=True)
        x = x + blk.attn.o(y.transpose(1, 2).reshape(1, P, H * hd))
        x = x + blk.ff(blk.n2(x))
    return model.head(model.norm(x[:, -1])).argmax(dim=-1, keepdim=True)


@torch.no_grad()
def decode_eager_dynamic(reps=10, warmup=3):
    """基线：common/gpt.py 默认的动态 torch.cat KV cache。"""
    def run_once():
        caches = [dict() for _ in model.blocks]
        logits, _, _ = model(prompt_ids, caches=caches)
        nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
        out_buf = [nxt]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(GEN_TOKENS - 1):
            logits, _, _ = model(nxt, caches=caches, start=PROMPT_LEN + step)
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            out_buf.append(nxt)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return [int(x) for x in out_buf], dt

    for _ in range(warmup):
        run_once()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        toks, dt = run_once()
        times.append(dt)
    alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    resv_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
    med = statistics.median(times)
    return toks, med, (GEN_TOKENS - 1) / med, alloc_mb, resv_mb


@torch.no_grad()
def decode_static(step_fn, k_cache, v_cache, mark_cg=False, reps=10, warmup=3):
    """静态预分配 KV cache，支持 eager 或 torch.compile 后的 step_fn。"""
    pos_bufs = [torch.tensor([PROMPT_LEN + i], dtype=torch.long, device=dev) for i in range(GEN_TOKENS)]

    def run_once():
        nxt = prefill_into_static(prompt_ids, k_cache, v_cache)
        out_buf = [nxt]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(GEN_TOKENS - 1):
            if mark_cg:
                torch.compiler.cudagraph_mark_step_begin()
            nxt = step_fn(nxt, pos_bufs[step], k_cache, v_cache)
            out_buf.append(nxt.clone() if mark_cg else nxt)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        toks = [int(x) for x in out_buf]
        return toks, dt

    for _ in range(warmup):
        run_once()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        toks, dt = run_once()
        times.append(dt)
    alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    resv_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
    med = statistics.median(times)
    return toks, med, (GEN_TOKENS - 1) / med, alloc_mb, resv_mb


# 1. eager 动态缓存
toks_dyn, dt_dyn, tps_dyn, alloc_dyn, resv_dyn = decode_eager_dynamic()

# 2. eager 静态缓存
k_cache = torch.zeros(n_layer, 1, H, MAX_LEN, hd, device=dev, dtype=DTYPE)
v_cache = torch.zeros_like(k_cache)
toks_sta, dt_sta, tps_sta, alloc_sta, resv_sta = decode_static(static_decode_step, k_cache, v_cache, mark_cg=False)

# 3. torch.compile(mode="reduce-overhead") + 静态缓存
compile_ok = True
compile_s = 0.0
compile_err = ""
try:
    compiled_step = torch.compile(static_decode_step, mode="reduce-overhead")
    p0 = torch.tensor([PROMPT_LEN], dtype=torch.long, device=dev)
    p1 = torch.tensor([PROMPT_LEN + 1], dtype=torch.long, device=dev)
    x0 = prefill_into_static(prompt_ids, k_cache, v_cache)
    torch.cuda.synchronize()
    t_c0 = time.perf_counter()
    # 跑两步以触发 Inductor 编译和 CUDA Graph 录制
    torch.compiler.cudagraph_mark_step_begin()
    x1 = compiled_step(x0, p0, k_cache, v_cache).clone()
    torch.compiler.cudagraph_mark_step_begin()
    _ = compiled_step(x1, p1, k_cache, v_cache).clone()
    torch.cuda.synchronize()
    compile_s = time.perf_counter() - t_c0
    toks_cmp, dt_cmp, tps_cmp, alloc_cmp, resv_cmp = decode_static(compiled_step, k_cache, v_cache, mark_cg=True)
except Exception as e:
    compile_ok = False
    compile_err = str(e).splitlines()[0][:100]
    toks_cmp, dt_cmp, tps_cmp, alloc_cmp, resv_cmp = toks_sta, dt_sta, tps_sta, alloc_sta, resv_sta

rows = [
    ["eager 动态缓存", "0.0", f"{dt_dyn * 1000:.1f}", f"{tps_dyn:.0f}", "1.00x", f"{alloc_dyn:.1f}", f"{resv_dyn:.1f}"],
    ["eager 静态缓存", "0.0", f"{dt_sta * 1000:.1f}", f"{tps_sta:.0f}", f"{tps_sta / tps_dyn:.2f}x", f"{alloc_sta:.1f}", f"{resv_sta:.1f}"],
]
cats = ["eager 动态缓存", "eager 静态缓存"]
vals = [tps_dyn, tps_sta]

if compile_ok:
    rows.append([
        "compile 静态缓存", f"{compile_s:.1f}", f"{dt_cmp * 1000:.1f}",
        f"{tps_cmp:.0f}", f"{tps_cmp / tps_dyn:.2f}x", f"{alloc_cmp:.1f}", f"{resv_cmp:.1f}",
    ])
    cats.append("compile 静态缓存")
    vals.append(tps_cmp)
    save_per_req = dt_dyn - dt_cmp
    breakeven = int(compile_s / save_per_req) + 1 if save_per_req > 0 else -1
else:
    print(f"torch.compile 失败，退回 eager：{compile_err}")
    breakeven = -1

def prefix_match(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

pm_sta = prefix_match(toks_dyn, toks_sta)
pm_cmp = prefix_match(toks_sta, toks_cmp)
print(f"诗 GPT（13M，bf16，提示 {PROMPT_LEN} 字，解码 {GEN_TOKENS} 字，10 次中位数）：")
print(table(["方案", "编译耗时(s)", "解码耗时(ms)", "速度(tok/s)", "相对动态加速", "已分配(MB)", "预留显存(MB)"], rows))
print(f"贪心一致性：eager 静态 vs 动态前 {pm_sta}/{GEN_TOKENS} 字一致；compile vs eager 静态前 {pm_cmp}/{GEN_TOKENS} 字一致")
if compile_ok and breakeven > 0:
    print(f"相对默认 eager 动态缓存：单次 100 字请求省 {(dt_dyn - dt_cmp) * 1000:.1f} ms，"
          f"需连续服务约 {breakeven} 次请求才能摊回 {compile_s:.1f} 秒编译时间。")

rec = Rec(__file__)
rec.bar(
    "compile",
    "诗 GPT 解码速度：eager 与 compile",
    cats,
    [{"name": "解码速度", "values": [round(x) for x in vals]}],
    y={"label": "解码速度（token/s）", "min": 0},
    note="诗 GPT（13M，bf16），提示 16 字、生成 100 字，不含编译时间，本机一次运行",
)
rec.save()
