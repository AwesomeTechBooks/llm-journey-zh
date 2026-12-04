"""第 25 章共用：从零实现的 LoRA 线性层、五言对句数据与评测、显存清理。"""
from collections import Counter
import gc
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.poems import dedup_poems, load_poems, tone_table

# Qwen3-0.6B 上 LoRA 的默认目标模块（全部 7 个线性投影）
QWEN_ALL_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
QWEN_ATTN_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


# ANCHOR: lora_linear
class LoRALinear(nn.Module):
    """冻结原线性层 W，旁路加低秩更新 (alpha / r) * B @ A。"""
    def __init__(self, base: nn.Linear, r: int, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        in_f, out_f = base.in_features, base.out_features
        dev, dt = base.weight.device, base.weight.dtype
        # A 随机初始化，B 零初始化：第 0 步 ΔW = BA = 0，输出与底座完全一致
        self.A = nn.Parameter(torch.empty(r, in_f, device=dev, dtype=dt))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=dt))
        nn.init.normal_(self.A, std=1.0 / math.sqrt(in_f))
    def forward(self, x):
        # x: [B, T, in_f] -> [B, T, out_f]
        delta = F.linear(F.linear(x, self.A), self.B) * self.scale
        return self.base(x) + delta
# ANCHOR_END: lora_linear

    # ANCHOR: merge
    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """把低秩旁路合并回 W，返回普通的 nn.Linear（推理不再多算旁路）。"""
        delta_w = (self.B.float() @ self.A.float()) * self.scale
        self.base.weight.data.add_(delta_w.to(self.base.weight.dtype))
        return self.base
    # ANCHOR_END: merge


def inject_lora(model: nn.Module, r: int, alpha: float = 16.0,
                targets=("q", "k", "v", "o", "up", "down")):
    """冻结整个模型，把每个 Block 里名字匹配的 nn.Linear 换成 LoRALinear。"""
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for blk in model.blocks:
        for container in (blk.attn, blk.ff):
            for name in targets:
                sub = getattr(container, name, None)
                if isinstance(sub, nn.Linear):
                    setattr(container, name, LoRALinear(sub, r=r, alpha=alpha))
                    replaced += 1
    return replaced


def merge_lora(model: nn.Module):
    """把模型里所有 LoRALinear 合并回普通 nn.Linear。"""
    merged = 0
    for blk in model.blocks:
        for container in (blk.attn, blk.ff):
            for name, sub in list(container.named_children()):
                if isinstance(sub, LoRALinear):
                    setattr(container, name, sub.merge())
                    merged += 1
    return merged


def count_trainable(model: nn.Module):
    """返回 (可训练参数量, 总参数量)，共用的张量只算一次。"""
    seen = set()
    train_n = total_n = 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        total_n += n
        if p.requires_grad:
            train_n += n
    return train_n, total_n


# ---------------------------------------------------------------- 五言对句数据（去重切分）

def five_char_couplets(n_train=8000, n_eval=500, seed_train=0, seed_eval=42):
    """先对全唐诗按正文去重，再抽五言上句→下句，保证训练与评测集无重合上句。"""
    poems = dedup_poems(load_poems())
    train_pool, eval_pool = [], []
    for p in poems:
        lines = p["lines"]
        for k in range(len(lines) // 2):
            a, b = lines[2 * k], lines[2 * k + 1]
            if len(a) == 5 and len(b) == 5:
                item = {"src": a, "tgt": b, "form": p["form"], "title": p["title"]}
                if p["split"] == "train":
                    train_pool.append(item)
                else:
                    eval_pool.append(item)
    # 训练集按上句去重后抽样；评测集剔除训练集出现过的上句
    seen_src = set()
    uniq_train = []
    for it in train_pool:
        if it["src"] not in seen_src:
            seen_src.add(it["src"])
            uniq_train.append(it)
    rng_tr = random.Random(seed_train)
    train_items = rng_tr.sample(uniq_train, min(n_train, len(uniq_train)))
    train_srcs = {it["src"] for it in train_items}

    seen_eval = set()
    uniq_eval = []
    for it in eval_pool:
        if it["src"] not in train_srcs and it["src"] not in seen_eval:
            seen_eval.add(it["src"])
            uniq_eval.append(it)
    rng_ev = random.Random(seed_eval)
    eval_items = rng_ev.sample(uniq_eval, min(n_eval, len(uniq_eval)))
    return train_items, eval_items


def couplet_prompt(src: str) -> str:
    return f"上句：{src}\n下句："


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def eval_couplet_preds(pairs, preds):
    """统计格式合规率、平仄对位率（第 2、4 字，附覆盖率）、逐字 F1、完全匹配率。"""
    tt = tone_table()
    fmt_ok = exact = 0
    tone_ok = tone_tot = 0
    f1_sum = 0.0
    n = len(pairs)
    for item, pred in zip(pairs, preds):
        src, tgt = item["src"], item["tgt"]
        # 严格格式：恰好 5 个汉字（不含标点、换行、解释）
        if len(pred) == 5 and all(is_cjk(c) for c in pred):
            fmt_ok += 1
        if pred == tgt:
            exact += 1
        # 逐字 F1（多重集交集，多写废话会拉低精确率）
        if pred:
            common = sum((Counter(pred) & Counter(tgt)).values())
            f1_sum += 2.0 * common / (len(pred) + len(tgt))
        # 平仄对位率：取生成结果里的前 5 个汉字检查第 2、4 字（索引 1、3）
        cjk = [c for c in pred if is_cjk(c)]
        if len(cjk) >= 5:
            for pos in (1, 3):
                t_src, t_pred = tt.get(src[pos]), tt.get(cjk[pos])
                if t_src and t_pred:
                    tone_tot += 1
                    if t_src != t_pred:
                        tone_ok += 1
    max_pairs = 2 * n
    return {
        "fmt": fmt_ok / n,
        "tone": tone_ok / tone_tot if tone_tot else 0.0,
        "tone_cov": tone_tot / max_pairs,
        "f1": f1_sum / n,
        "exact": exact / n,
    }


def make_qwen_batches(items, tok, batch_size, steps, seed=0):
    """按步生成 (input_ids, attention_mask, labels)，只在下句与 <eos> 上算损失。"""
    rng = random.Random(seed)
    encoded = []
    eos = tok.eos_token_id
    for it in items:
        p_ids = tok.encode(couplet_prompt(it["src"]), add_special_tokens=False)
        t_ids = tok.encode(it["tgt"], add_special_tokens=False) + [eos]
        encoded.append((p_ids, t_ids))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos
    for _ in range(steps):
        batch = [encoded[rng.randrange(len(encoded))] for _ in range(batch_size)]
        max_len = max(len(p) + len(t) for p, t in batch)
        ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        for i, (p_ids, t_ids) in enumerate(batch):
            seq = p_ids + t_ids
            ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, :len(seq)] = 1
            labels[i, len(p_ids):len(seq)] = torch.tensor(t_ids, dtype=torch.long)
        yield ids, mask, labels


@torch.no_grad()
def batch_generate_couplets(model, tok, items, batch_size=64, max_new_tokens=16):
    """左填充批量贪心生成下句，遇到 eos 停止，返回解码后的原始生成字符串列表。"""
    was_train = model.training
    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    preds = []
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        prompts = [couplet_prompt(it["src"]) for it in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        in_len = enc.input_ids.shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for row in out:
            gen_ids = row[in_len:].tolist()
            if tok.eos_token_id in gen_ids:
                gen_ids = gen_ids[:gen_ids.index(tok.eos_token_id)]
            preds.append(tok.decode(gen_ids, skip_special_tokens=True))
    tok.padding_side = prev_side
    model.train(was_train)
    return preds


def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
