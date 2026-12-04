"""第 26 章共用：格律规则打分、批量采样、偏好对、奖励模型与 DPO 的小工具。"""
import torch
import torch.nn.functional as F

from ch24.sft import PROMPT_FMT, is_valid_jueju, pad_xy
from common.poems import tone_table
from common.train import lr_at

PUNCT = "，。？！；"


def poem_lines(text):
    """按标点切句，去掉标点，只留每句的字。"""
    out, cur = [], ""
    for c in text:
        if c in PUNCT:
            if cur:
                out.append(cur)
                cur = ""
        else:
            cur += c
    if cur:
        out.append(cur)
    return out


# ANCHOR: score
def score_poem(text, tones):
    """规则分：格式（四句等长绝句）、平仄（每句第 2、4 字相反）、不重复（不同字占比）。"""
    lines = poem_lines(text)
    fmt = float(is_valid_jueju(text))
    ok = sum(1 for ln in lines
             if len(ln) > 3 and tones.get(ln[1]) and tones.get(ln[3])
             and tones[ln[1]] != tones[ln[3]])
    tone = ok / max(1, len(lines))
    chars = [c for ln in lines for c in ln]
    rep = 1.0 - len(set(chars)) / max(1, len(chars))
    score = (0.5 * fmt + 0.5 * tone) * (1.0 - rep)
    return {"fmt": fmt, "tone": tone, "rep": rep,
            "score": score, "chars": len(chars)}
# ANCHOR_END: score


def score_all(texts, tones):
    return [score_poem(t, tones) for t in texts]


@torch.no_grad()
def _batched_generate(model, v, ids, max_new, temperature, top_k, gen, greedy=False):
    """同一批里所有提示等长，逐字生成到 <eos> 或 max_new；返回每条的文本。"""
    B = ids.shape[0]
    caches = [dict() for _ in model.blocks]
    logits, _, _ = model(ids, caches=caches)
    finished = torch.zeros(B, dtype=torch.bool, device=ids.device)
    outs = [[] for _ in range(B)]
    for _ in range(max_new):
        lg = logits[:, -1].float()
        if greedy:
            nxt = lg.argmax(-1)
        else:
            q = (lg / temperature).softmax(-1)
            if top_k:
                kth = q.topk(top_k, dim=-1).values[:, -1:]
                q = torch.where(q >= kth, q, torch.zeros_like(q))
            q = q / q.sum(-1, keepdim=True)
            nxt = torch.multinomial(q, 1, generator=gen).squeeze(1)
        nxt = torch.where(finished, torch.full_like(nxt, v.pad), nxt)
        for b in range(B):
            if not finished[b]:
                outs[b].append(int(nxt[b]))
                if int(nxt[b]) == v.eos:
                    finished[b] = True
        if bool(finished.all()):
            break
        pos = caches[0]["k"].shape[2]
        logits, _, _ = model(nxt[:, None], caches=caches, start=pos)
    return [v.decode(o) for o in outs]


@torch.no_grad()
def sample_poems(model, v, titles, k=4, max_new=48, temperature=0.9, top_k=50, seed=0,
                 batch=16, greedy=False):
    """每个题目采 k 首，返回 [[诗, …] × 题目]。提示按长度分组，组内批量生成。"""
    was = model.training
    model.eval()
    prompts = [PROMPT_FMT.format(title=t) for t in titles]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [[] for _ in titles]
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and len(prompts[order[j]]) == len(prompts[order[i]]):
            j += 1
        rows = [t for t in order[i:j] for _ in range(k)]
        i = j
        for b in range(0, len(rows), batch):
            idxs = rows[b:b + batch]
            ids = torch.tensor([v.encode(prompts[t]) for t in idxs],
                               device=next(model.parameters()).device)
            texts = _batched_generate(model, v, ids, max_new, temperature, top_k, gen, greedy)
            for t, txt in zip(idxs, texts):
                out[t].append(txt)
    model.train(was)
    return out


def build_pairs(titles, samples, tones):
    """每个题目取分数最高的一首为 chosen、最低的一首为 rejected。"""
    pairs = []
    for t, texts in zip(titles, samples):
        sc = score_all(texts, tones)
        hi = max(range(len(sc)), key=lambda i: sc[i]["score"])
        lo = min(range(len(sc)), key=lambda i: sc[i]["score"])
        if hi == lo:            # 四首同分：换一首当 rejected，别让 chosen 和 rejected 是同一首
            lo = (hi + 1) % len(sc)
        pairs.append({"title": t, "chosen": texts[hi], "rejected": texts[lo],
                      "s_chosen": sc[hi]["score"], "s_rejected": sc[lo]["score"],
                      "gap": sc[hi]["score"] - sc[lo]["score"]})
    return pairs


# ---------------------------------------------------------------- 奖励模型

def reward_scores(model, xs, ys, lengths):
    """奖励模型只在每条序列的最后一个真实字上给一个标量。"""
    logits, _, _ = model(xs)
    idx = (lengths - 1).to(xs.device)
    return logits[torch.arange(xs.shape[0], device=xs.device), idx, 0]


# ANCHOR: bt
def bt_loss(model, xw, yw, lw, xl, yl, ll):
    """Bradley–Terry：让 chosen 的分数高于 rejected，-log σ(r_w - r_l)。"""
    rw = reward_scores(model, xw, yw, lw)
    rl = reward_scores(model, xl, yl, ll)
    return -F.logsigmoid(rw - rl).mean(), rw, rl
# ANCHOR_END: bt


# ---------------------------------------------------------------- DPO

def encode_pair(v, title, text):
    """提示“题：…；诗：”不算损失，只对正文和 <eos> 算对数概率（与第 24 章 SFT 相同）。"""
    prompt = v.encode(PROMPT_FMT.format(title=title))
    full = prompt + v.encode(text) + [v.eos]
    x, y = full[:-1], list(full[1:])
    for i in range(len(prompt) - 1):
        y[i] = -100
    return x, y


def seq_logprob(model, x, y):
    """每条序列在答案 token 上的对数概率和，以及 token 数。"""
    logits, _, _ = model(x)
    logp = logits.float().log_softmax(-1)
    mask = y != -100
    tok = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok * mask).sum(-1), mask.sum(-1)


# ANCHOR: dpo
def dpo_loss(policy, ref, batch, beta, with_ref=True):
    """chosen 与 rejected 的隐式奖励差，过 log-sigmoid；参考模型那条路不求梯度。"""
    xw, yw, xl, yl = batch
    lw, _ = seq_logprob(policy, xw, yw)
    ll, _ = seq_logprob(policy, xl, yl)
    if with_ref:
        with torch.no_grad():
            rw, _ = seq_logprob(ref, xw, yw)
            rl, _ = seq_logprob(ref, xl, yl)
        margin = (lw - rw) - (ll - rl)
    else:                                    # 弄坏它：把参考模型整个去掉
        margin = lw - ll
    return -F.logsigmoid(beta * margin).mean(), margin
# ANCHOR_END: dpo


def pair_batch(pairs, v, pad, device, start=0, n=16):
    """取一段偏好对，编成 (xw, yw, xl, yl) 四个补齐的张量。"""
    ps = pairs[start:start + n]
    cw = [encode_pair(v, p["title"], p["chosen"]) for p in ps]
    cl = [encode_pair(v, p["title"], p["rejected"]) for p in ps]
    xw, yw = pad_xy(cw, pad, device)
    xl, yl = pad_xy(cl, pad, device)
    return xw, yw, xl, yl


@torch.no_grad()
def pair_metrics(policy, ref, pairs, v, beta, device, n=16):
    """隐式奖励差（chosen − rejected）、成对准确率、策略对参考模型的逐 token KL。"""
    reward_gap, wins, kl_sum, n_seq = 0.0, 0, 0.0, 0
    for s in range(0, len(pairs), n):
        xw, yw, xl, yl = pair_batch(pairs, v, v.pad, device, s, n)
        lw, _ = seq_logprob(policy, xw, yw)
        ll, _ = seq_logprob(policy, xl, yl)
        rw, _ = seq_logprob(ref, xw, yw)
        rl, _ = seq_logprob(ref, xl, yl)
        gap = beta * ((lw - rw) - (ll - rl))
        reward_gap += float(gap.sum())
        wins += int((gap > 0).sum())
        for x, y in ((xw, yw), (xl, yl)):
            lp, _, _ = policy(x)
            lq, _, _ = ref(x)
            p = lp.float().log_softmax(-1)
            q = lq.float().log_softmax(-1)
            kl = (p.exp() * (p - q)).sum(-1)
            mask = y != -100
            kl_sum += float((kl * mask).sum(-1).sum())      # 每条回答所有 token 的 KL 之和
            n_seq += x.shape[0]
    return {"reward_gap": reward_gap / len(pairs), "acc": wins / len(pairs),
            "kl": kl_sum / max(1, n_seq)}


@torch.no_grad()
def rule_metrics(model, v, titles, tones, k=1, greedy=True, seed=0):
    """在给定题目上生成，按规则打分：平仄对位率、用字重复率、格式合规率、平均分。"""
    texts = [t for group in sample_poems(model, v, titles, k=k, greedy=greedy, seed=seed)
             for t in group]
    sc = score_all(texts, tones)
    n = len(sc)
    return {"tone": sum(s["tone"] for s in sc) / n, "rep": sum(s["rep"] for s in sc) / n,
            "fmt": sum(s["fmt"] for s in sc) / n, "score": sum(s["score"] for s in sc) / n}, texts


def make_reward_model(sft_model):
    """把 SFT 的输出头换成标量头：词表大小的 logits → 一个分数。"""
    d = sft_model.cfg.d
    sft_model.head = torch.nn.Linear(d, 1, bias=False).to(next(sft_model.parameters()).device)
    torch.nn.init.normal_(sft_model.head.weight, std=0.02)
    return sft_model



def train_dpo(policy, ref, pairs, v, beta, steps, batch_size=8, lr=5e-5, warmup=20,
              seed=7, eval_every=50, eval_fn=None, with_ref=True, device="cuda"):
    """DPO 训练循环：同一套配方给 26_3 和 26_4 用；eval_fn(step, policy) 每 eval_every 步调用。"""
    import time

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0,
                            fused=device == "cuda")
    gen = torch.Generator().manual_seed(seed)
    hist = {"step": [], "loss": [], "evals": []}
    policy.train()
    t0 = time.perf_counter()
    for step in range(steps + 1):
        if eval_fn is not None and (step % eval_every == 0 or step == steps):
            hist["step"].append(step)
            hist["evals"].append(eval_fn(step, policy))
            policy.train()
        if step == steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup=warmup, schedule="cosine", min_ratio=0.1)
        idx = torch.randint(0, len(pairs), (batch_size,), generator=gen).tolist()
        batch = pair_batch([pairs[i] for i in idx], v, v.pad, device, 0, batch_size)
        loss, _ = dpo_loss(policy, ref, batch, beta, with_ref=with_ref)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        hist["loss"].append(float(loss))
    if device == "cuda":
        torch.cuda.synchronize()
    hist["seconds"] = time.perf_counter() - t0
    return hist
