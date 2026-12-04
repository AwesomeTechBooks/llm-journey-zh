"""第 24 章共用：诗 GPT 的 SFT 数据构造、回答掩码训练与格式评测。"""
import re
import time

import torch

from common.poems import dedup_poems, load_poems, vocab
from common.train import lr_at

FORMS = {"五绝", "七绝"}
PROMPT_FMT = "题：{title}；诗："
PAT_5 = re.compile(r"^[\u4e00-\u9fff]{5}[，。？！][\u4e00-\u9fff]{5}[，。？！]"
                   r"[\u4e00-\u9fff]{5}[，。？！][\u4e00-\u9fff]{5}[。？！]$")
PAT_7 = re.compile(r"^[\u4e00-\u9fff]{7}[，。？！][\u4e00-\u9fff]{7}[，。？！]"
                   r"[\u4e00-\u9fff]{7}[，。？！][\u4e00-\u9fff]{7}[。？！]$")


def clean_title(title):
    """去掉字表里没有的空格，保留汉字与标点。"""
    return title.replace(" ", "").strip()


def sft_poems(split, max_title=20, max_text=96):
    """先在全语料上按正文去重再按 split 切分，避免验证/测试与训练集正文重合。"""
    out = []
    for p in dedup_poems(load_poems()):
        if p["split"] != split or p["form"] not in FORMS:
            continue
        t = clean_title(p["title"])
        if 1 <= len(t) <= max_title and len(p["text"]) <= max_text:
            out.append({"title": t, "text": p["text"], "form": p["form"]})
    return out


# ANCHOR: loss_mask
def encode_sft(v, title, text, mask_prompt=True):
    """把一首诗编成 (输入 x, 目标 y)；mask_prompt=True 时只算“诗：”之后（含 <eos>）的损失。"""
    prompt_ids = v.encode(PROMPT_FMT.format(title=title))   # [Tp] 题：标题；诗：
    answer_ids = v.encode(text) + [v.eos]                  # [Ta] 诗正文 + <eos>
    full = prompt_ids + answer_ids                         # [Tp + Ta]
    x = full[:-1]                                          # [L] 错一位作为输入
    y = list(full[1:])                                     # [L] 下一个字作为目标
    if mask_prompt:
        # prompt 最后一字（“：”）预测正文第 1 字，它之前的所有目标置 -100 不算损失
        for i in range(len(prompt_ids) - 1):
            y[i] = -100
    return x, y
# ANCHOR_END: loss_mask


def encode_title_only(v, title, text):
    """只保留题目 token 的目标，其余置 -100，用来单独量模型在题目上的损失。"""
    prompt_ids = v.encode(PROMPT_FMT.format(title=title))
    answer_ids = v.encode(text) + [v.eos]
    full = prompt_ids + answer_ids
    x = full[:-1]
    y = list(full[1:])
    for i in range(len(prompt_ids) - 1, len(y)):
        y[i] = -100
    return x, y


def pad_xy(pairs, pad_id, device):
    """把变长的 (x, y) 补齐成 [B, T]，输入补 pad_id、目标补 -100。"""
    T = max(len(x) for x, _ in pairs)
    xs = torch.full((len(pairs), T), pad_id, dtype=torch.long)
    ys = torch.full((len(pairs), T), -100, dtype=torch.long)
    for i, (x, y) in enumerate(pairs):
        xs[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        ys[i, :len(y)] = torch.tensor(y, dtype=torch.long)
    return xs.to(device, non_blocking=True), ys.to(device, non_blocking=True)


@torch.no_grad()
def eval_sft_loss(model, items, v, batch_size=64, device="cuda", only_title=False):
    """计算验证/测试集的 token 平均交叉熵（默认只算回答 token，保证两种训练可比）。"""
    was = model.training
    model.eval()
    enc = [encode_title_only(v, p["title"], p["text"]) if only_title
           else encode_sft(v, p["title"], p["text"], mask_prompt=True) for p in items]
    tot_loss, tot_tok = 0.0, 0
    for i in range(0, len(enc), batch_size):
        x, y = pad_xy(enc[i:i + batch_size], v.pad, device)
        n = int((y != -100).sum())
        if n == 0:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss, _ = model(x, y)
        tot_loss += float(loss) * n
        tot_tok += n
    model.train(was)
    return tot_loss / max(1, tot_tok)


def train_sft(model, train_items, val_items, v, steps, mask_prompt=True, batch_size=64,
              lr=3e-4, warmup=40, weight_decay=0.05, clip=1.0, eval_every=50,
              seed=0, device="cuda", early_stop=False, patience=4):
    """公平的 SFT 训练循环：按相同随机序列抽批，验证统一量回答 token 损失。"""
    enc_train = [encode_sft(v, p["title"], p["text"], mask_prompt=mask_prompt) for p in train_items]
    n_train = len(enc_train)
    gen = torch.Generator().manual_seed(seed)
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=device == "cuda")
    hist = {"val": [], "train": []}
    best, best_state, bad = (0, float("inf")), None, 0
    model.train()
    t0 = time.perf_counter()
    run, cnt = 0.0, 0
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            val_loss = eval_sft_loss(model, val_items, v, batch_size=batch_size, device=device)
            hist["val"].append((step, val_loss))
            if cnt:
                hist["train"].append((step, run / cnt))
                run, cnt = 0.0, 0
            if val_loss < best[1]:
                best, bad = (step, val_loss), 0
                if early_stop:
                    best_state = {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}
            else:
                bad += 1
                if early_stop and bad >= patience:
                    break
        if step == steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup=warmup, schedule="cosine", min_ratio=0.1)
        idx = torch.randint(0, n_train, (batch_size,), generator=gen).tolist()
        x, y = pad_xy([enc_train[i] for i in idx], v.pad, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        run += float(loss)
        cnt += 1
    if device == "cuda":
        torch.cuda.synchronize()
    hist["seconds"] = time.perf_counter() - t0
    hist["best"] = {"step": best[0], "val": best[1]}
    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
    return hist


def is_valid_jueju(text):
    """是否严格符合五言或七言绝句（四句等长、带标点、无多余字符）。"""
    return bool(PAT_5.match(text) or PAT_7.match(text))


@torch.no_grad()
def generate_poem(model, v, title, max_new=48, device="cuda", record=0):
    """给定“题：标题；诗：”，贪心生成正文直到 <eos> 或达到上限。"""
    prompt = PROMPT_FMT.format(title=title)
    ids = torch.tensor([v.encode(prompt)], device=device)
    out, steps = model.generate(ids, max_new, greedy=True, record=record, stop=v.eos)
    hit_eos = bool(out and out[-1] == v.eos)
    return v.decode(out), hit_eos, steps


@torch.no_grad()
def eval_generation(model, items, v, max_new=48, device="cuda"):
    """评估格式合规率、命中 <eos> 比例、平均长度与只给“题：标题；”时首字是“诗”的比例。"""
    valid, hit_eos, lens, shi_first, samples = 0, 0, [], 0, []
    for p in items:
        text, eos, _ = generate_poem(model, v, p["title"], max_new=max_new, device=device)
        ok = eos and is_valid_jueju(text)
        valid += int(ok)
        hit_eos += int(eos)
        lens.append(len(text))
        if len(samples) < 5:
            samples.append((p["title"], text, ok, eos))
        # 只给“题：标题；”看模型下一个字贪心最想写什么
        prefix = torch.tensor([v.encode(f"题：{p['title']}；")], device=device)
        nxt = int(model(prefix)[0][0, -1].argmax())
        shi_first += int(v.itos[nxt] == "诗")
    n = len(items)
    return {
        "valid_rate": valid / n,
        "eos_rate": hit_eos / n,
        "avg_len": sum(lens) / n,
        "shi_rate": shi_first / n,
        "samples": samples,
    }


def _hanzi(s):
    return [c for c in s if "\u4e00" <= c <= "\u9fff"]


def _pick(pool, avoid, start):
    """从 pool 里按固定起点挑一个不等于 avoid 的字。"""
    for k in range(len(pool)):
        c = pool[(start + k) % len(pool)]
        if c != avoid:
            return c
    return None


def _overlap(title, text):
    """标题字在正文中出现的次数（按标题里的重复字计）。"""
    body = set(_hanzi(text))
    return sum(1 for c in _hanzi(title) if c in body)


def control_titles(items):
    """为每题构造同长度、同“标题字在正文中出现次数”的对照标题。

    从同长度的另一首诗的标题出发，只替换若干汉字，把长度和字面重字次数都调到
    与正确标题一致；这样正确/对照的损失差不能再由标题长度或“标题字出现在正文里”
    解释。没有同长度伙伴的条目在返回列表里是 None，调用方需自行过滤。
    """
    pool = sorted({c for p in items for c in _hanzi(p["title"])})
    by_len = {}
    for i, p in enumerate(items):
        by_len.setdefault(len(p["title"]), []).append(i)
    out = [None] * len(items)
    for idxs in by_len.values():
        if len(idxs) < 2:
            continue
        for a in idxs:
            pa = items[a]
            want = _overlap(pa["title"], pa["text"])
            body = set(_hanzi(pa["text"]))
            body_chars = [c for c in pool if c in body]
            other_chars = [c for c in pool if c not in body]
            # 优先从重字次数最接近的同长度标题出发，少改几个字
            cands = sorted((b for b in idxs if b != a),
                           key=lambda b: (abs(_overlap(items[b]["title"], pa["text"]) - want),
                                          items[b]["title"]))
            for b in cands:
                chars = list(items[b]["title"])
                have = sum(1 for c in chars if c in body)
                if have > want:
                    pos = [i for i, c in enumerate(chars) if c in body][:have - want]
                    for j, i in enumerate(pos):
                        chars[i] = _pick(other_chars, chars[i], a + j)
                elif have < want:
                    pos = [i for i, c in enumerate(chars) if c not in body][:want - have]
                    for j, i in enumerate(pos):
                        chars[i] = _pick(body_chars, chars[i], a + j)
                if None in chars:
                    continue
                title = "".join(chars)
                if title != pa["title"] and _overlap(title, pa["text"]) == want:
                    out[a] = {"title": title, "text": pa["text"], "form": pa["form"]}
                    break
    return out


@torch.no_grad()
def paired_title_win_rate(model, items_ok, items_shuf, v, device="cuda"):
    """逐首比较：正确题目的答案损失低于对照题目的比例。"""
    was = model.training
    model.eval()
    wins = 0
    for ok, sh in zip(items_ok, items_shuf):
        x1, y1 = pad_xy([encode_sft(v, ok["title"], ok["text"], True)], v.pad, device)
        x2, y2 = pad_xy([encode_sft(v, sh["title"], sh["text"], True)], v.pad, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, l1, _ = model(x1, y1)
            _, l2, _ = model(x2, y2)
        wins += int(float(l1) < float(l2))
    model.train(was)
    return wins / len(items_ok)
