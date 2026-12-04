"""训练示例共用的小函数：随机种子、设备、参数量、批次。"""
import math
import random
import time

import torch


def seed_all(seed=0):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def fmt_count(n):
    """参数量写成 1.2M、345K 这样。"""
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}K"
    return str(n)


def pad_batch(seqs, pad, dev=None):
    """把长短不一的 id 列表补齐成 [B, T] 的张量。"""
    T = max(len(s) for s in seqs)
    out = torch.full((len(seqs), T), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(dev) if dev else out


def batches(items, batch_size, shuffle=True, seed=0):
    """按批切分；shuffle 时每次调用用不同的种子（seed 递增），保证可复现。"""
    idx = list(range(len(items)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), batch_size):
        yield [items[j] for j in idx[i:i + batch_size]]


class Timer:
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t0


def lm_batches(tokens, batch_size, ctx, gen=None, device="cuda"):
    """从一维 id 张量里随机截 batch_size 段长 ctx+1 的窗口，返回 (输入 [B, ctx], 目标 [B, ctx])。"""
    i = torch.randint(0, len(tokens) - ctx - 1, (batch_size,), generator=gen)
    x = torch.stack([tokens[j:j + ctx] for j in i.tolist()])
    y = torch.stack([tokens[j + 1:j + ctx + 1] for j in i.tolist()])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def lm_eval(model, tokens, ctx, batch_size=64, batches_n=20, seed=1234, device="cuda"):
    """固定种子抽 batches_n 批窗口，返回平均交叉熵（nat/字）。每次调用抽到的窗口都一样。"""
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(batches_n):
        x, y = lm_batches(tokens, batch_size, ctx, g, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss, _ = model(x, y)
        total += float(getattr(model, "last_lm_loss", loss))
    model.train(was)
    return total / batches_n


def lr_at(step, steps, lr, warmup=100, schedule="cosine", min_ratio=0.1, decay_frac=0.2):
    """学习率：先线性预热；cosine 余弦降到 min_ratio×lr；wsd 平台后在最后 decay_frac 线性降；constant 不降。"""
    if step < warmup:
        return lr * (step + 1) / warmup
    if schedule == "constant":
        return lr
    if schedule == "wsd":
        start = int(steps * (1 - decay_frac))
        if step < start:
            return lr
        return lr * (1 - (1 - min_ratio) * (step - start) / max(1, steps - start))
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def train_lm(model, train_tokens, val_tokens, steps, batch_size=64, lr=1e-3, warmup=100,
             schedule="cosine", min_ratio=0.1, weight_decay=0.1, clip=1.0, eval_every=200,
             seed=0, device="cuda", amp=True, optimizer=None, on_step=None, early_stop=False, patience=3):
    """通用的语言模型训练循环（AdamW、预热+衰减、梯度裁剪、bf16 混合精度）。
    返回 {"val": [(步, 验证损失)], "train": [(步, 训练损失)], "seconds": 秒数, "best": {"step", "val"}}。
    on_step(step, model, loss) 每步调用一次（可选，用来记录额外的东西）。
    early_stop=True：验证损失连续 patience 次没有创新低就停，并把模型恢复到最好的那一步。"""
    ctx = model.cfg.ctx
    gen = torch.Generator().manual_seed(seed)
    if optimizer is None:
        decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
        no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
        optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                       {"params": no_decay, "weight_decay": 0.0}],
                                      lr=lr, betas=(0.9, 0.95), fused=device == "cuda")
    hist = {"val": [], "train": []}
    best, best_state, bad = (None, float("inf")), None, 0
    model.train()
    t0 = time.perf_counter()
    run = 0.0
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            v = lm_eval(model, val_tokens, ctx, device=device)
            hist["val"].append((step, v))
            if step:
                hist["train"].append((step, run / min(eval_every, step - hist["val"][-2][0] or 1)))
                run = 0.0
            if v < best[1]:
                best, bad = (step, v), 0
                if early_stop:
                    best_state = {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}
            else:
                bad += 1
                if early_stop and bad >= patience:
                    break
        if step == steps:
            break
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup, schedule, min_ratio)
        x, y = lm_batches(train_tokens, batch_size, ctx, gen, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device == "cuda"):
            _, loss, _ = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        run += float(getattr(model, "last_lm_loss", loss))
        if on_step:
            on_step(step, model, loss)
    if device == "cuda":
        torch.cuda.synchronize()
    hist["seconds"] = time.perf_counter() - t0
    hist["best"] = {"step": best[0], "val": best[1]}
    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
    return hist


def fit(model, loss_fn, next_batch, steps, lr=1e-3, warmup=0, schedule="constant", min_ratio=0.1,
        clip=1.0, weight_decay=0.0, eval_fn=None, eval_every=100, amp=True, device="cuda",
        optimizer=None, on_step=None):
    """给不是 GPT 的模型用的通用训练循环（第 2–5 章的 MLP、RNN、LSTM、seq2seq……）。

    loss_fn(model, batch) -> 标量损失；next_batch(step) -> 一批数据；eval_fn(model) -> 验证损失（可选）。
    clip=None 表示不裁剪梯度。每步记下裁剪前的梯度范数。
    返回 {"train": [(步, 这段的平均训练损失)], "val": [(步, 验证损失)], "grad_norm": [每步的梯度范数], "seconds"}。"""
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    hist = {"train": [], "val": [], "grad_norm": []}
    model.train()
    t0 = time.perf_counter()
    run, n = 0.0, 0
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            if eval_fn is not None:
                was = model.training
                model.eval()
                with torch.no_grad():
                    hist["val"].append((step, float(eval_fn(model))))
                model.train(was)
            if n:
                hist["train"].append((step, run / n))
                run, n = 0.0, 0
        if step == steps:
            break
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup, schedule, min_ratio) if warmup or schedule != "constant" else lr
        batch = next_batch(step)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device == "cuda"):
            loss = loss_fn(model, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf"))
        hist["grad_norm"].append(float(norm))
        optimizer.step()
        run += loss.item()
        n += 1
        if on_step:
            on_step(step, model, loss)
    if device == "cuda":
        torch.cuda.synchronize()
    hist["seconds"] = time.perf_counter() - t0
    return hist
