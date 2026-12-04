"""投机解码：Qwen3-0.6B 给 Qwen3-1.7B 打草稿，测 k=2/4/6/8/10/12 的接受率与加速比。"""
import statistics
import time

import torch

from common.fmt import pct, table
from common.hf import chat_prompt, load as hf_load
from common.poems import load_poems, sample
from common.rec import Rec
from common.train import device, seed_all

seed_all(0)
dev = device()
DTYPE = torch.bfloat16
NEW_TOKENS = 64
K_LIST = [2, 4, 6, 8, 10, 12]

tok, draft = hf_load("Qwen3-0.6B", dtype=DTYPE, device=dev)
_, target = hf_load("Qwen3-1.7B", dtype=DTYPE, device=dev)

# 构造 20 条与唐诗相关的短中文提示（使用 Qwen3 非思考对话模板）
poems = sample(load_poems("test", {"五绝", "七绝"}), 20, seed=0)
PROMPTS = []
for p in poems:
    msg = [{"role": "user", "content": f"请用通俗的现代汉语简要赏析下面这首唐诗：《{p['title']}》：{p['text']}"}]
    text = chat_prompt(tok, msg, thinking=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    PROMPTS.append(ids)


def _get_cache(out):
    c = getattr(out, "cache", None)
    return c if c is not None else out.past_key_values


def crop_cache(cache, target_len):
    """把 DynamicCache 裁剪回 target_len（transformers 5.x 的 crop 接收负数表示移除条数）。"""
    cur = cache.get_seq_length()
    if cur > target_len:
        cache.crop(-(cur - target_len))


@torch.no_grad()
def greedy_decode(model, prompt_ids, max_new):
    """单模型标准贪心解码，返回（生成 token 列表, 总耗时秒, 纯解码耗时秒, 模型前向次数）。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(prompt_ids, use_cache=True, logits_to_keep=1)
    past = _get_cache(out)
    nxt = int(out.logits[0, -1].argmax())
    gen = [nxt]
    fwd = 1
    torch.cuda.synchronize()
    t_dec = time.perf_counter()
    for _ in range(max_new - 1):
        out = model(torch.tensor([[nxt]], device=dev), cache=past, use_cache=True, logits_to_keep=1)
        past = _get_cache(out)
        nxt = int(out.logits[0, -1].argmax())
        gen.append(nxt)
        fwd += 1
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    del past, out
    return gen, t1 - t0, t1 - t_dec, fwd


# ANCHOR: spec_round
@torch.no_grad()
def verify_and_crop(target_m, last_tok, draft_toks, t_cache, d_cache, cache_len):
    """目标模型一次前向并行验收 [last_tok, d_0, ..., d_{k-1}]，拒绝即裁剪两份缓存。"""
    k = len(draft_toks)
    verify = torch.tensor([[last_tok] + draft_toks], device=dev)  # [1, k+1]
    t_out = target_m(verify, cache=t_cache, use_cache=True)
    t_cache = _get_cache(t_out)
    t_preds = t_out.logits[0].argmax(dim=-1).tolist()             # 长度 k+1
    n = 0
    while n < k and draft_toks[n] == t_preds[n]:
        n += 1
    new_toks = draft_toks[:n] + [t_preds[n]]                      # 接受 n 个 + 纠错/奖励 1 个
    cache_len += n + 1
    crop_cache(t_cache, cache_len)
    crop_cache(d_cache, cache_len)
    draft_carry = draft_toks[-1] if n == k else None
    return new_toks, n, t_preds[n], t_cache, cache_len, draft_carry
# ANCHOR_END: spec_round


@torch.no_grad()
def speculative_decode(draft_m, target_m, prompt_ids, max_new, gamma):
    """贪心投机解码：草稿模型每轮写 gamma 个，目标模型一次前向验收，拒绝即回退缓存。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_out = target_m(prompt_ids, use_cache=True, logits_to_keep=1)
    d_out = draft_m(prompt_ids, use_cache=True, logits_to_keep=1)
    t_cache, d_cache = _get_cache(t_out), _get_cache(d_out)
    last_tok = int(t_out.logits[0, -1].argmax())
    gen = [last_tok]
    cache_len = prompt_ids.shape[1]
    draft_carry = None                  # 上轮全通过时，草稿缓存缺最后一个通过的草稿 token
    t_fwd, d_fwd = 1, 1
    proposed, accepted, rounds = 0, 0, 0
    pos_hits = [0] * gamma
    pos_props = [0] * gamma

    while len(gen) < max_new:
        k = min(gamma, max_new - len(gen))
        draft_toks = []
        # 1. 草稿模型逐个写 k 个候选 token
        first_in = [draft_carry, last_tok] if draft_carry is not None else [last_tok]
        cur = torch.tensor([first_in], device=dev)
        for _ in range(k):
            d_out = draft_m(cur, cache=d_cache, use_cache=True, logits_to_keep=1)
            d_cache = _get_cache(d_out)
            d_fwd += 1
            dtok = int(d_out.logits[0, -1].argmax())
            draft_toks.append(dtok)
            cur = torch.tensor([[dtok]], device=dev)

        # 2. 目标模型并行验收并裁剪缓存
        new_toks, n, last_tok, t_cache, cache_len, draft_carry = verify_and_crop(
            target_m, last_tok, draft_toks, t_cache, d_cache, cache_len
        )
        t_fwd += 1
        for j in range(k):
            pos_props[j] += 1
            if j < n:
                pos_hits[j] += 1
        rounds += 1
        proposed += k
        accepted += n
        gen.extend(new_toks[:max_new - len(gen)])

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del t_cache, d_cache, t_out, d_out
    return gen[:max_new], dt, t_fwd, d_fwd, proposed, accepted, rounds, pos_hits, pos_props


# 预热两个模型
_ = greedy_decode(target, PROMPTS[0], 8)
_ = greedy_decode(draft, PROMPTS[0], 8)
_ = speculative_decode(draft, target, PROMPTS[0], 12, 4)
torch.cuda.empty_cache()

# 1. 基线：目标模型与草稿模型在相同 20 条提示上单独生成（同时测纯 decode 单步耗时比 c）
ref_gens, t_times, t_dec_times, t_fwds = [], [], [], []
for ids in PROMPTS:
    g, dt, dec_dt, fw = greedy_decode(target, ids, NEW_TOKENS)
    ref_gens.append(g)
    t_times.append(dt)
    t_dec_times.append(dec_dt)
    t_fwds.append(fw)

d_times, d_dec_times = [], []
for ids in PROMPTS:
    _, dt, dec_dt, _ = greedy_decode(draft, ids, NEW_TOKENS)
    d_times.append(dt)
    d_dec_times.append(dec_dt)

# 数值核对：同一前缀上，一次并行验收 5 个 token 与逐 token 单步前向的 bf16 logits 差异
with torch.no_grad():
    p_out1 = target(PROMPTS[0], use_cache=True, logits_to_keep=1)
    p_out2 = target(PROMPTS[0], use_cache=True, logits_to_keep=1)
    c1, c2 = _get_cache(p_out1), _get_cache(p_out2)
    probe_toks = ref_gens[0][:5]
    lg_par = target(torch.tensor([probe_toks], device=dev), cache=c1, use_cache=True).logits[0].float()
    lg_seq = []
    for tk in probe_toks:
        o = target(torch.tensor([[tk]], device=dev), cache=c2, use_cache=True, logits_to_keep=1)
        c2 = _get_cache(o)
        lg_seq.append(o.logits[0, -1].float())
    verify_max_diff = float((lg_par - torch.stack(lg_seq)).abs().max())
    del p_out1, p_out2, c1, c2, lg_par, lg_seq

total_tokens = len(PROMPTS) * NEW_TOKENS
total_dec_steps = len(PROMPTS) * (NEW_TOKENS - 1)
base_s = sum(t_times)
base_tps = total_tokens / base_s
draft_tps = total_tokens / sum(d_times)
target_step_ms = sum(t_dec_times) / total_dec_steps * 1000
draft_step_ms = sum(d_dec_times) / total_dec_steps * 1000

print(f"单模型基线（20 条提示各生成 {NEW_TOKENS} token，bf16 贪心）：")
print(f"  目标 Qwen3-1.7B：{base_tps:.1f} token/s（纯解码单步 {target_step_ms:.2f} ms）")
print(f"  草稿 Qwen3-0.6B：{draft_tps:.1f} token/s（纯解码单步 {draft_step_ms:.2f} ms，单步成本比 c = {draft_step_ms / target_step_ms:.2f}）")
print(f"  bf16 数值核对（5 token 并行验收 vs 逐 token 单步）：logits 最大差 {verify_max_diff:.4f}")

# 2. 投机解码扫 k = 2, 4, 6, 12（其中 k=12 是“弄坏它”：草稿过长）
rows = [["目标单独 (1.7B)", "-", "-", f"{sum(t_fwds)}", f"{base_s:.2f}", f"{base_tps:.1f}", "1.00x", "100.0%"]]
accept_rates = []
per_round_toks = []
tps_list = [base_tps]
k_hit_last = []

for gamma in K_LIST:
    tot_dt = tot_tfwd = tot_dfwd = tot_prop = tot_acc = tot_rnd = 0
    same_toks = 0
    full_pos_hits = [0] * gamma
    full_pos_props = [0] * gamma
    for ids, ref in zip(PROMPTS, ref_gens):
        gen, dt, tf, df, prop, acc, rnd, ph, pp = speculative_decode(draft, target, ids, NEW_TOKENS, gamma)
        tot_dt += dt
        tot_tfwd += tf
        tot_dfwd += df
        tot_prop += prop
        tot_acc += acc
        tot_rnd += rnd
        same_toks += sum(a == b for a, b in zip(gen, ref))
        for j in range(gamma):
            full_pos_hits[j] += ph[j]
            full_pos_props[j] += pp[j]

    acc_rate = tot_acc / tot_prop
    toks_per_rnd = (tot_acc + tot_rnd) / tot_rnd
    tps = total_tokens / tot_dt
    sp = tps / base_tps
    match_rate = same_toks / total_tokens
    accept_rates.append(acc_rate * 100)
    per_round_toks.append(toks_per_rnd)
    tps_list.append(tps)
    k_hit_last.append(full_pos_hits[gamma - 1] / max(1, full_pos_props[gamma - 1]) * 100)

    rows.append([
        f"投机 k={gamma}", pct(acc_rate), f"{toks_per_rnd:.2f}",
        f"{tot_tfwd}", f"{tot_dt:.2f}", f"{tps:.1f}", f"{sp:.2f}x", pct(match_rate),
    ])

print("\n投机解码对照（Qwen3-0.6B 打草稿，Qwen3-1.7B 验收）：")
print(table(["设置", "接受率", "每轮产出", "目标前向次数", "总耗时(s)", "速度(tok/s)", "相对加速", "逐字一致率"], rows))

# 录制实测图
rec = Rec(__file__)
rec.curve(
    "accept",
    "草稿接受率随草稿长度 k 的变化",
    [
        {"name": "整体草稿接受率", "x": K_LIST, "y": accept_rates},
        {"name": "第 k 位通过率", "x": K_LIST, "y": k_hit_last},
    ],
    x={"label": "草稿长度 k"},
    y={"label": "比例（%）", "min": 0, "max": 100},
    note="Qwen3-0.6B 给 Qwen3-1.7B 打草稿，20 条唐诗赏析提示各 64 token，本机一次运行",
)
rec.bar(
    "speedup",
    "不同草稿长度 k 的生成速度",
    ["目标单独"] + [f"k={k}" for k in K_LIST],
    [{"name": "生成速度", "values": [round(x, 1) for x in tps_list]}],
    y={"label": "生成速度（token/s）", "min": 0},
    note="Qwen3-0.6B 草稿 + Qwen3-1.7B 验收，20 条提示各 64 token，bf16 贪心，本机一次运行",
)
rec.save()
