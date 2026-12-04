"""第 13 章共用的解码函数和重复度指标。

`common.gpt.GPT.generate` 已支持单条温度 / top-k / top-p 生成；这里补上：
- 批量采样（同一批 20 个提示一次前向，并统计每步保留的候选数）
- presence / frequency 重复惩罚
- 带 KV cache 的束搜索（可回溯胜出路径每一步的候选分布）
- distinct-2、最长不重叠重复子串、重复比例
"""
import torch

from common.poems import load_poems, sample


def test_prompts(n=20, seed=0):
    """取 n 条训练集里没出现过首句的五言首句（6 字，末尾是逗号），首条固定为第 12 章用过的那句。"""
    train_prefixes = {p["text"][:6] for p in load_poems("train") if len(p["text"]) >= 6}
    seen, cands = set(), []
    for p in load_poems("test", {"五绝", "五律"}):
        s = p["text"][:6]
        if len(s) == 6 and s[5] == "，" and s not in train_prefixes and s not in seen:
            seen.add(s)
            cands.append(s)
    anchor = "木末芙蓉花，"
    assert anchor not in train_prefixes and anchor in seen
    rest = [s for s in cands if s != anchor]
    return [anchor] + sample(rest, n - 1, seed=seed)


def special_ids(v):
    return [v.pad, v.bos, v.eos, v.unk]


def distinct_n(seq, n=2):
    """不重复 n-gram 占总 n-gram 的比例；越接近 1 越多样。"""
    if len(seq) < n:
        return 0.0
    grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
    return len(set(grams)) / len(grams)


def longest_repeat(seq):
    """不重叠地出现至少两次的最长连续片段长度。"""
    n = len(seq)
    for length in range(n // 2, 0, -1):
        first = {}
        for i in range(n - length + 1):
            g = tuple(seq[i:i + length])
            if g in first:
                if i - first[g] >= length:
                    return length
            else:
                first[g] = i
    return 0


def repeat_ratio(seq, n=4):
    """落在“之前已出现过的 n-gram”里的位置占比（第一次出现不算重复）。"""
    m = len(seq)
    if m < n:
        return 0.0
    seen = set()
    marked = [False] * m
    for i in range(m - n + 1):
        g = tuple(seq[i:i + n])
        if g in seen:
            for k in range(i, i + n):
                marked[k] = True
        else:
            seen.add(g)
    return sum(marked) / m


def punct_stats(text):
    """统计诗句格式：标点占比，以及按标点切开后长度在 5 或 7 字的句子占比。"""
    if not text:
        return 0.0, 0.0
    puncts = set("，。？！；、")
    p_ratio = sum(c in puncts for c in text) / len(text)
    clauses, cur = [], []
    for c in text:
        if c in puncts:
            if cur:
                clauses.append(len(cur))
                cur = []
        else:
            cur.append(c)
    reg = sum(L in (5, 7) for L in clauses) / len(clauses) if clauses else 0.0
    return p_ratio, reg


# ANCHOR: sample_step
def filter_probs(logits, temperature=1.0, top_k=0, top_p=1.0):
    """按温度缩放，再依次做 top-k 和 top-p 截断，返回归一化概率 [B, V]。"""
    probs = (logits.float() / temperature).softmax(-1)
    if top_k and 0 < top_k < probs.shape[-1]:
        kth = probs.topk(top_k, dim=-1).values[:, -1:]
        probs = probs.masked_fill(probs < kth, 0.0)
    if top_p < 1.0:
        sp, si = probs.sort(dim=-1, descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p
        probs = torch.zeros_like(probs).scatter(-1, si, sp * keep)
    return probs / probs.sum(-1, keepdim=True)


def sample_next(logits, temperature=1.0, top_k=0, top_p=1.0, generator=None):
    probs = filter_probs(logits, temperature, top_k, top_p)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
# ANCHOR_END: sample_step


# ANCHOR: penalty
def apply_penalty(logits, counts, presence=0.0, frequency=0.0):
    """直接改 logits：出现过减 presence，每出现一次再减 frequency。"""
    adj = logits.float()
    if presence:
        adj = adj - presence * (counts > 0).float()
    if frequency:
        adj = adj - frequency * counts.float()
    return adj
# ANCHOR_END: penalty


@torch.no_grad()
def generate_batch(model, prompt_ids, steps, temperature=1.0, top_k=0, top_p=1.0,
                   greedy=False, presence=0.0, frequency=0.0, ban_ids=None,
                   count_prompt=False, seed=0, track_margins=None):
    """批量续写 steps 个 token（带 KV cache），返回字典：
    seqs [B][steps]、mean_logprob [B]、kept [B][steps]、top1_prob [B][steps]。
    提供 track_margins（token id 集合）时，额外记录这些 token 排原始第 1 位时相对第 2 位的 logit 差。"""
    was = model.training
    model.eval()
    dev = prompt_ids.device
    B, T0 = prompt_ids.shape
    V = model.cfg.vocab
    gen = torch.Generator(device=dev).manual_seed(seed)
    caches = [dict() for _ in model.blocks]
    counts = torch.zeros(B, V, dtype=torch.long, device=dev)
    if count_prompt:
        counts.scatter_add_(1, prompt_ids, torch.ones_like(prompt_ids))

    logits, _, _ = model(prompt_ids, caches=caches)
    seqs = [[] for _ in range(B)]
    kept = [[] for _ in range(B)]
    top1 = [[] for _ in range(B)]
    margins = []
    logp_sum = torch.zeros(B, device=dev)

    for _ in range(steps):
        raw = logits[:, -1].float()                           # [B, V]
        if ban_ids:
            raw[:, ban_ids] = float("-inf")
        if track_margins is not None:
            top2 = raw.topk(2, dim=-1)
            gaps = (top2.values[:, 0] - top2.values[:, 1]).tolist()
            for tid, gap in zip(top2.indices[:, 0].tolist(), gaps):
                if tid in track_margins:
                    margins.append(float(gap))
        raw_logp = raw.log_softmax(-1)
        raw_top1 = raw_logp.exp().max(-1).values              # [B]
        adj = apply_penalty(raw, counts, presence=presence, frequency=frequency)
        if ban_ids:
            adj[:, ban_ids] = float("-inf")
        if greedy:
            nxt = adj.argmax(-1)                              # [B]
            k_step = torch.ones(B, dtype=torch.long, device=dev)
        else:
            probs = filter_probs(adj, temperature=temperature, top_k=top_k, top_p=top_p)
            k_step = (probs > 0).sum(-1)
            nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
        logp_sum += raw_logp.gather(1, nxt[:, None]).squeeze(1)
        counts.scatter_add_(1, nxt[:, None], torch.ones((B, 1), dtype=torch.long, device=dev))
        for b in range(B):
            seqs[b].append(int(nxt[b]))
            kept[b].append(int(k_step[b]))
            top1[b].append(float(raw_top1[b]))
        pos = caches[0]["k"].shape[2]
        logits, _, _ = model(nxt[:, None], caches=caches, start=pos)

    model.train(was)
    out = {
        "seqs": seqs,
        "mean_logprob": (logp_sum / steps).tolist(),
        "kept": kept,
        "top1_prob": top1,
    }
    if track_margins is not None:
        out["margins"] = margins
    return out


@torch.no_grad()
def beam_search(model, prompt_ids, steps, beam_width=5, ban_ids=None, record_k=0):
    """带 KV cache 的束搜索：每步保留累计对数概率最高的 k 条前缀。"""
    was = model.training
    model.eval()
    dev, V = prompt_ids.device, model.cfg.vocab
    caches = [dict() for _ in model.blocks]
    logits, _, _ = model(prompt_ids, caches=caches)           # [1, T0, V]
    lg = logits[0, -1].float()
    if ban_ids:
        lg[ban_ids] = float("-inf")
    logp = lg.log_softmax(-1)                                 # [V]
    k = beam_width
    scores, toks = logp.topk(k)                               # [k]
    seqs = [[int(t)] for t in toks.tolist()]
    for c in caches:                                          # 把 1 条缓存扩成 k 条
        c["k"] = c["k"].expand(k, -1, -1, -1).contiguous()
        c["v"] = c["v"].expand(k, -1, -1, -1).contiguous()

    history = None
    if record_k:
        p0 = logp.exp()
        top0 = p0.topk(record_k)
        c0 = (top0.indices.tolist(), top0.values.tolist())
        history = [[{"ids": c0[0], "probs": c0[1], "chosen": int(toks[b]),
                     "rank": b + 1, "score": float(scores[b])} for b in range(k)]]

    for _ in range(steps - 1):
        # ANCHOR: beam_step
        pos = caches[0]["k"].shape[2]
        nxt_in = torch.tensor([[s[-1]] for s in seqs], device=dev)
        logits, _, _ = model(nxt_in, caches=caches, start=pos)
        lg = logits[:, -1].float()                            # [k, V]
        if ban_ids:
            lg[:, ban_ids] = float("-inf")
        step_logp = lg.log_softmax(-1)                        # [k, V]
        cand = scores[:, None] + step_logp                    # [k, V] 累计对数概率
        scores, flat = cand.reshape(-1).topk(k)               # 从 k*V 条里挑前 k 条
        parents, toks = (flat // V).tolist(), (flat % V).tolist()
        p_idx = torch.tensor(parents, device=dev)
        for c in caches:                                      # 按父束重排 KV cache
            c["k"] = c["k"][p_idx]
            c["v"] = c["v"][p_idx]
        seqs = [seqs[p] + [t] for p, t in zip(parents, toks)]
        # ANCHOR_END: beam_step
        if record_k:
            probs = step_logp.exp()
            top = probs.topk(record_k, dim=-1)
            step_rec = []
            for b, (p, t) in enumerate(zip(parents, toks)):
                rank = int((step_logp[p] > step_logp[p, t]).sum()) + 1
                step_rec.append({
                    "parent": p,
                    "ids": top.indices[p].tolist(),
                    "probs": top.values[p].tolist(),
                    "chosen": t,
                    "rank": rank,
                    "score": float(scores[b]),
                })
            history.append(step_rec)

    model.train(was)
    trace = []
    if record_k:
        cur = 0
        for t in range(len(history) - 1, -1, -1):
            rec = history[t][cur]
            trace.append(rec)
            cur = rec.get("parent", 0)
        trace.reverse()
    return seqs[0], float(scores[0]), trace
