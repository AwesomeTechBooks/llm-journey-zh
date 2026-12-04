"""第 11 章共用模块：三种注意力的掩码、MLM 随机遮盖（80/10/10）和诗 BERT 训练循环。"""
import math
import time

import torch
import torch.nn.functional as F

from common.train import lr_at


# ANCHOR: masks
def arch_masks(T=8, src_len=4):
    """构造三种 Transformer 结构的可见掩码（True 表示允许看见，形状 [T, T]）。"""
    enc = torch.ones(T, T, dtype=torch.bool)              # 仅编码器：全双向
    dec = torch.ones(T, T, dtype=torch.bool).tril()       # 仅解码器：因果下三角
    enc_dec = torch.zeros(T, T, dtype=torch.bool)         # 编码器-解码器（前 src_len 源，后 T-src_len 目标）
    enc_dec[:src_len, :src_len] = True                    # 编码器内部：双向
    enc_dec[src_len:, :src_len] = True                    # 交叉注意力：解码器看全部编码器
    enc_dec[src_len:, src_len:] = torch.ones(T - src_len, T - src_len, dtype=torch.bool).tril()
    return {"enc": enc, "dec": dec, "enc_dec": enc_dec}
# ANCHOR_END: masks


# ANCHOR: mlm_mask
def mlm_mask(x, mask_id, vocab_size, prob=0.15, special_max=4, gen=None):
    """BERT 的 MLM 掩码：按 prob 选出普通位置，80% 换 <mask>、10% 换随机字、10% 保留原字。
    x: [B, T]；返回 (输入 x_in, 目标 targets)，未选中的位置目标为 -100（不算损失）。"""
    can = x >= special_max                                # 跳过 <pad>/<bos>/<eos>/<unk>
    chosen = (torch.rand(x.shape, generator=gen, device=x.device) < prob) & can
    targets = torch.where(chosen, x, torch.full_like(x, -100))
    r = torch.rand(x.shape, generator=gen, device=x.device)
    x_in = x.clone()
    to_mask = chosen & (r < 0.8)
    to_rand = chosen & (r >= 0.8) & (r < 0.9)
    x_in[to_mask] = mask_id
    rand_tok = torch.randint(special_max, vocab_size - 1, x.shape, generator=gen, device=x.device)
    x_in[to_rand] = rand_tok[to_rand]
    return x_in, targets, (chosen, to_mask, to_rand)
# ANCHOR_END: mlm_mask


def sample_windows(tokens, batch_size, ctx, gen, device):
    """从一维 token 流里随机截 batch_size 段长度为 ctx 的窗口，返回 [B, ctx]。"""
    starts = torch.randint(0, len(tokens) - ctx, (batch_size,), generator=gen)
    x = torch.stack([tokens[j:j + ctx] for j in starts.tolist()])
    return x.to(device, non_blocking=True)


@torch.no_grad()
def eval_mlm(model, tokens, mask_id, prob, ctx, batch_size=64, batches_n=20, seed=1234, device="cuda"):
    """固定种子评估 MLM 验证集损失（交叉熵，nat）。"""
    was = model.training
    model.eval()
    g_data = torch.Generator().manual_seed(seed)
    g_mask = torch.Generator(device=device).manual_seed(seed + 1)
    total = 0.0
    for _ in range(batches_n):
        x = sample_windows(tokens, batch_size, ctx, g_data, device)
        x_in, y, _ = mlm_mask(x, mask_id, model.cfg.vocab, prob=prob, gen=g_mask)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss, _ = model(x_in, y)
        total += float(loss)
    model.train(was)
    return total / batches_n


def train_mlm(model, train_tokens, val_tokens, mask_id, prob=0.15, steps=600,
              batch_size=64, lr=1e-3, warmup=60, eval_every=100, eval_prob=None, seed=0, device="cuda"):
    """训练字符级 MLM 模型（动态掩码、AdamW、预热+余弦衰减、bf16 混合精度）。"""
    ctx = model.cfg.ctx
    ev_prob = prob if eval_prob is None else eval_prob
    g_data = torch.Generator().manual_seed(seed)
    g_mask = torch.Generator(device=device).manual_seed(seed + 100)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=device == "cuda",
    )
    val_curve = []
    masked_sum = 0
    model.train()
    t0 = time.perf_counter()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            v = eval_mlm(model, val_tokens, mask_id, ev_prob, ctx, device=device)
            val_curve.append((step, v))
        if step == steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup=warmup, schedule="cosine", min_ratio=0.1)
        x = sample_windows(train_tokens, batch_size, ctx, g_data, device)
        x_in, y, (chosen, _, _) = mlm_mask(x, mask_id, model.cfg.vocab, prob=prob, gen=g_mask)
        masked_sum += int(chosen.sum())
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss, _ = model(x_in, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    return {
        "val": val_curve,
        "seconds": time.perf_counter() - t0,
        "masked_per_step": masked_sum / max(1, steps),
    }
