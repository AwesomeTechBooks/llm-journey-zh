"""第 27 章共用：诗 GPT 的 GRPO 采样、规则奖励和评测。

奖励全部由规则算出，不需要人打分，也不需要奖励模型：
格式、平仄对位、多样性/重复。三个示例用同一个训练循环，只换奖励函数。
"""
import random
import re

import torch

from ch24.sft import PROMPT_FMT, generate_poem
from common.poems import tone_table

TONE = tone_table()
PAT_5 = re.compile(r"^[\u4e00-\u9fff]{5}[，。？！][\u4e00-\u9fff]{5}[，。？！]"
                   r"[\u4e00-\u9fff]{5}[，。？！][\u4e00-\u9fff]{5}[。？！]$")


def hanzi(s):
    return [c for c in s if "\u4e00" <= c <= "\u9fff"]


def lines_of(text):
    return [x for x in re.split(r"[，。？！]", text) if x]


def is_wujue(text):
    return bool(PAT_5.match(text))


def format_score(text):
    """格式的稠密分：四句各占 1/4，每句 5 字算一半、标点对算一半。
    完全合规时是 1；采样早期没有一条完全合规，这个分仍能告诉模型差在哪一句。"""
    parts = re.findall(r"([\u4e00-\u9fff]+)([，。？！])", text)
    if not parts:
        return 0.0
    score = 0.0
    for i, (body, punc) in enumerate(parts[:4]):
        ok_p = (punc in "，。？！") if i < 3 else (punc in "。？！")
        score += 0.5 * (len(body) == 5) + 0.5 * ok_p
    return score / 4


# ANCHOR: tone
def tone_checks(text):
    """两联（第 1/2 句、第 3/4 句）的第 2、4 字是否平仄相反。返回（对上的检查数，可检查数）。"""
    ls = lines_of(text)
    if len(ls) != 4:
        return 0, 0
    ok = tot = 0
    for k in (0, 2):
        a, b = hanzi(ls[k]), hanzi(ls[k + 1])
        for p in (1, 3):                       # 第 2、4 个字（从 0 数）
            if len(a) > p and len(b) > p and a[p] in TONE and b[p] in TONE:
                tot += 1
                ok += TONE[a[p]] != TONE[b[p]]
    return ok, tot


def tone_rate(text):
    """平仄对位率；格式不合法记 0，免得两句话的诗在平仄项上占便宜。"""
    if not is_wujue(text):
        return 0.0
    ok, tot = tone_checks(text)
    return ok / tot if tot else 0.0


def repeat_rate(text):
    """重复行率：四句里有几句和别的句子完全相同。0 表示四句都不一样。"""
    ls = lines_of(text)
    return 1 - len(set(ls)) / max(1, len(ls))


def distinct2(text):
    """字级二元组的去重率：不同二元组数 / 二元组总数。越低越重复。"""
    cs = hanzi(text)
    bg = ["".join(cs[i:i + 2]) for i in range(len(cs) - 1)]
    return len(set(bg)) / max(1, len(bg))


# ANCHOR: reward_terms
def reward_terms(text, mode):
    """返回（总分，格式、平仄、多样性/惩罚三项）。三种奖励只差这一处。"""
    fmt = format_score(text)
    valid = is_wujue(text)
    tone = tone_rate(text)
    if mode == "diverse":                      # 27_2：格式 0.4 + 平仄 0.5 + 多样性 0.1
        div = distinct2(text) if valid else 0.0
        return 0.4 * fmt + 0.5 * tone + 0.1 * div, fmt, tone, 0.1 * div
    if mode == "hack":                         # 27_3：只查格式和平仄
        return 0.5 * fmt + 0.5 * tone, fmt, tone, 0.0
    if mode == "fixed":                        # 27_4：加重复行惩罚和 distinct-2 下限
        div = max(0.0, min(1.0, (distinct2(text) - 0.5) / 0.4)) if valid else 0.0
        pen = -0.3 * repeat_rate(text)
        return 0.4 * fmt + 0.4 * tone + 0.2 * div + pen, fmt, tone, 0.2 * div + pen
    raise ValueError(mode)
# ANCHOR_END: reward_terms


@torch.no_grad()
def sample_group(model, v, prompt_ids, G=8, max_new=32, temperature=1.0, top_p=0.95,
                 generator=None):
    """同一批题目各采 G 条。提示必须等长（题目同长度），这样不用 padding。
    返回（完整 id [B*G, T0+L]、生成长度 [B*G]、文字 [B*G]）。"""
    B, T0 = prompt_ids.shape
    ids = prompt_ids.repeat_interleave(G, dim=0)
    caches = [dict() for _ in model.blocks]
    logits, _, _ = model(ids, caches=caches)
    logits = logits[:, -1].float()
    N = B * G
    gen = []
    done = torch.zeros(N, dtype=torch.bool, device=ids.device)
    gen_len = torch.zeros(N, dtype=torch.long, device=ids.device)
    for _ in range(max_new):
        probs = (logits / temperature).softmax(-1)
        sp, si = probs.sort(-1, descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p
        probs = torch.zeros_like(probs).scatter(-1, si, sp * keep)
        probs = probs / probs.sum(-1, keepdim=True)
        nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, v.eos), nxt)
        gen_len += (~done).long()
        done |= nxt == v.eos
        gen.append(nxt)
        # 位置编码用“追加前”的缓存长度：第一个生成 token 在位置 T0
        logits, _, _ = model(nxt[:, None], caches=caches, start=T0 + len(gen) - 1)
        logits = logits[:, -1].float()
    seq = torch.cat([ids, torch.stack(gen, dim=1)], dim=1)
    return seq, gen_len, [v.decode(seq[i, T0:T0 + gen_len[i]].tolist()) for i in range(N)]


def token_logprobs(model, seq, T0, gen_len):
    """每个生成 token 的对数概率 [B*G, L-1] 和掩码 [B*G, L-1]（教师强制重算，含 <eos>）。"""
    x, y = seq[:, :-1], seq[:, 1:]
    logits, _, _ = model(x)                              # [B*G, L-1, V]
    logp = logits.float().log_softmax(-1).gather(-1, y[..., None])[..., 0]
    pos = torch.arange(x.shape[1], device=seq.device)[None, :]
    mask = (pos >= T0 - 1) & (pos < T0 - 1 + gen_len[:, None])
    return logp, mask


def metrics(texts, mode):
    n = len(texts)
    return {"format": sum(is_wujue(t) for t in texts) / n,
            "tone": sum(tone_rate(t) for t in texts) / n,
            "repeat": sum(repeat_rate(t) for t in texts) / n,
            "distinct2": sum(distinct2(t) for t in texts) / n,
            "reward": sum(reward_terms(t, mode)[0] for t in texts) / n}


@torch.no_grad()
def eval_policy(model, v, titles, mode, max_new=32, device="cuda"):
    """固定题目、贪心生成，量格式/平仄/重复。"""
    was = model.training
    model.eval()
    texts = [generate_poem(model, v, t, max_new=max_new, device=device)[0] for t in titles]
    model.train(was)
    out = metrics(texts, mode)
    out["texts"] = texts
    return out


def title_pools(items, lengths=(2, 3, 4, 5)):
    """按题目字数分组：同一步里的 8 个题目等长，8×G 条样本可以一次生成。"""
    pools = {L: [p["title"] for p in items if len(p["title"]) == L] for L in lengths}
    return {L: ps for L, ps in pools.items() if len(ps) >= 8}


# ANCHOR: update
def grpo_loss(policy, ref, seq, T0, gen_len, adv, beta=0.04, clip=0.2):
    """GRPO 的损失：逐 token 的优势乘对数概率，KL 到参考模型。
    adv [B*G] 是每条样本的组内归一化奖励；beta 是 KL 系数，clip 是 PPO 裁剪范围。"""
    logp, mask = token_logprobs(policy, seq, T0, gen_len)         # [B*G, L-1]
    with torch.no_grad():
        ref_logp, _ = token_logprobs(ref, seq, T0, gen_len)
    log_ratio = ref_logp - logp
    kl_tok = torch.exp(log_ratio) - log_ratio - 1                  # k3 估计，逐 token
    kl = (kl_tok * mask).sum() / mask.sum()
    ratio = torch.exp(logp - logp.detach())          # .detach() 截断旧策略，ratio 恒为 1
    surr = torch.min(ratio * adv[:, None],
                     torch.clamp(ratio, 1 - clip, 1 + clip) * adv[:, None])
    loss = -(surr * mask).sum() / mask.sum() + beta * kl
    return loss, kl
# ANCHOR_END: update


def train_grpo(policy, ref, v, pools, steps, mode, G=8, B=8, lr=1e-5, beta=0.04,
               clip=0.2, seed=0, device="cuda", eval_titles=None, eval_every=50,
               log_every=10, max_new=32, temperature=0.8, top_p=0.95):
    """GRPO：同一道题采 G 条，组内均值作基线，优势乘对数概率；KL 到参考模型。
    `clip` 和 ratio 保留在代码里，但每批只更新一次，ratio 恒为 1，裁剪不会生效。"""
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95))
    g = torch.Generator(device=device).manual_seed(seed)
    rng = random.Random(seed)
    lengths = sorted(pools)
    hist = {"step": [], "reward": [], "tone": [], "format": [], "repeat": [], "kl": [],
            "eval_step": [], "eval_reward": [], "eval_tone": [], "eval_repeat": [],
            "eval_format": [], "best": {"step": 0, "reward": -1.0}}
    best_state = None
    run = {k: 0.0 for k in ("reward", "tone", "format", "repeat", "kl")}
    cnt = 0
    import time
    clock = time.perf_counter()
    policy.train()
    if eval_titles:
        # 第 0 步也在验证集上评一次，曲线从 0 开始；它同时是最佳检查点的初始候选
        ev = eval_policy(policy, v, eval_titles, mode, max_new=max_new, device=device)
        hist["eval_step"].append(0)
        for k in ("reward", "tone", "repeat", "format"):
            hist["eval_" + k].append(ev[k])
        hist["best"] = {"step": 0, "reward": ev["reward"]}
        best_state = {k: t.detach().to("cpu", copy=True) for k, t in policy.state_dict().items()}
    for step in range(1, steps + 1):
        L = lengths[step % len(lengths)]
        titles = [rng.choice(pools[L]) for _ in range(B)]
        pids = torch.tensor([v.encode(PROMPT_FMT.format(title=t)) for t in titles], device=device)
        seq, gen_len, texts = sample_group(policy, v, pids, G=G, max_new=max_new,
                                           temperature=temperature, top_p=top_p, generator=g)
        r = torch.tensor([reward_terms(t, mode)[0] for t in texts], device=device)
        adv = r.view(B, G)
        adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, unbiased=False, keepdim=True) + 1e-4)
        loss, kl = grpo_loss(policy, ref, seq, pids.shape[1], gen_len, adv.reshape(-1).detach(),
                             beta=beta, clip=clip)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        terms = [reward_terms(t, mode) for t in texts]
        for k, i in (("reward", 0), ("format", 1), ("tone", 2)):
            run[k] += sum(x[i] for x in terms) / len(terms)
        run["repeat"] += sum(repeat_rate(t) for t in texts) / len(texts)
        run["kl"] += float(kl.detach())
        cnt += 1
        if step % log_every == 0:
            hist["step"].append(step)
            for k in ("reward", "format", "tone", "repeat", "kl"):
                hist[k].append(run[k] / cnt)
            run = {k: 0.0 for k in run}
            cnt = 0
        if eval_titles and (step % eval_every == 0 or step == steps):
            ev = eval_policy(policy, v, eval_titles, mode, max_new=max_new, device=device)
            hist["eval_step"].append(step)
            for k in ("reward", "tone", "repeat", "format"):
                hist["eval_" + k].append(ev[k])
            if ev["reward"] > hist["best"]["reward"]:
                hist["best"] = {"step": step, "reward": ev["reward"]}
                best_state = {k: t.detach().to("cpu", copy=True) for k, t in policy.state_dict().items()}
    if best_state is not None:
        policy.load_state_dict(best_state)
    if device == "cuda":
        torch.cuda.synchronize()
    hist["seconds"] = time.perf_counter() - clock
    return hist


def pick_sample(texts, lowest_distinct=False):
    """挑一首用于回放的诗：优先格式合规；27_3 挑 distinct-2 最低的（用字最重复）。"""
    scored = [(distinct2(t), is_wujue(t), tone_rate(t), t, repeat_rate(t)) for t in texts]
    pool = [x for x in scored if x[1]] or scored
    if lowest_distinct:
        return min(pool, key=lambda x: (x[0], -x[2]))[3]
    exact = [x for x in pool if x[4] == 0 and x[2] == 1.0]
    return (exact or pool)[0][3]


@torch.no_grad()
def record_steps(model, v, title, k=6):
    """贪心生成一首诗并给出每一步的候选，供 rec.gen 回放。"""
    text, eos, raw = generate_poem(model, v, title, max_new=32,
                                 device=next(model.parameters()).device, record=k)
    steps = []
    for st in raw:
        cands = [[v.itos[i], pr] for i, pr in zip(st["ids"], st["probs"])]
        steps.append({"cands": cands, "chosen": v.itos[st["chosen"]]})
        if st["chosen"] == v.eos:
            break
    return text, steps
