"""诗 GPT：全书共用的字符级因果语言模型。

第 12 章用默认配置（GPT-2 的做法）训练出 base；第 15–19 章打开配置里的开关，
把它一步步改成今天大模型的样子：

    pos       位置信息：learned（GPT-2）/ sin（原版 Transformer）/ rope（Llama、Qwen）/ none
    norm      layer（LayerNorm）/ rms（RMSNorm）
    prenorm   True：先归一化再进子层（GPT-2 起）；False：原版 Transformer 的 Post-LN
    mlp       gelu（两层）/ swiglu（三个矩阵，带门）
    bias      线性层和归一化要不要偏置
    tie       输出层和词嵌入共用一张表
    n_kv_head K、V 的头数：等于 n_head 是 MHA，更少是 GQA，1 是 MQA
    moe       None 或 MoE 设置（见 MoEConfig），把每层的前馈网络换成一组专家

另有几个“弄坏它”用的开关（第 7、8、21 章）：causal（因果掩码）、attn_scale（除以 √d）、
residual（残差连接）、norm="none"（不要归一化）、grad_checkpoint（激活重算）。
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoEConfig:
    experts: int = 8          # 路由专家的个数
    topk: int = 2             # 每个 token 选几个
    shared: int = 0           # 共享专家（每个 token 都经过，DeepSeekMoE）
    mult: float = 1.0         # 每个专家的隐藏层 = mult × d（细粒度专家用小的 mult、多的 experts）
    balance: str = "aux"      # aux：辅助损失（Switch）；bias：无辅助损失的偏置调节（DeepSeek-V3）；none
    aux_coef: float = 0.01
    bias_rate: float = 0.001  # balance="bias" 时偏置每步调多少
    capacity: float = 0.0     # 容量因子：每个专家最多收 ceil(N·topk/E·capacity) 个 token，多的丢掉（只走残差）；0 表示不限


@dataclass
class GPTConfig:
    vocab: int
    ctx: int = 128
    n_layer: int = 6
    n_head: int = 6
    d: int = 384
    n_kv_head: int = None
    pos: str = "learned"
    norm: str = "layer"
    prenorm: bool = True
    mlp: str = "gelu"
    mlp_mult: float = 4.0
    bias: bool = True
    tie: bool = True
    dropout: float = 0.0
    rope_base: float = 10000.0
    rope_scale: float = 1.0       # 位置插值：位置先除以它再旋转（第 16 章）
    moe: MoEConfig = None
    causal: bool = True           # False：每个位置都能看到后面的字（第 7 章“弄坏它”、第 11 章 MLM）
    attn_scale: bool = True       # False：打分不除以 √d（第 7 章）
    residual: bool = True         # False：去掉残差连接（第 8 章）
    grad_checkpoint: bool = False # 激活重算：训练时不存块内的中间结果，反向时重算（第 21 章）

    def __post_init__(self):
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if isinstance(self.moe, dict):
            self.moe = MoEConfig(**self.moe)
        assert self.d % self.n_head == 0 and self.n_head % self.n_kv_head == 0


# ---------------------------------------------------------------- 零件

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(cfg):
    if cfg.norm == "none":
        return nn.Identity()
    return RMSNorm(cfg.d) if cfg.norm == "rms" else nn.LayerNorm(cfg.d, bias=cfg.bias)


def sinusoid(T, d):
    """原版 Transformer 的正弦位置编码 [T, d]。"""
    pos = torch.arange(T, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, dtype=torch.float32)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


def rope_cache(T, hd, base, scale, device):
    """RoPE 每个位置、每对维度的旋转角的 cos 和 sin，[T, hd/2]。"""
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    pos = torch.arange(T, device=device, dtype=torch.float32) / scale
    ang = torch.outer(pos, inv)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: [B, H, T, hd]，把相邻两维 (x0, x1) 看成一个平面上的点，按位置转一个角度。"""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.hd = cfg.d // cfg.n_head
        self.q = nn.Linear(cfg.d, cfg.n_head * self.hd, bias=cfg.bias)
        self.k = nn.Linear(cfg.d, cfg.n_kv_head * self.hd, bias=cfg.bias)
        self.v = nn.Linear(cfg.d, cfg.n_kv_head * self.hd, bias=cfg.bias)
        self.o = nn.Linear(cfg.d, cfg.d, bias=cfg.bias)
        self.drop = cfg.dropout

    def forward(self, x, rope=None, cache=None, return_attn=False, start=0):
        """x: [B, T, d]。cache 是 {"k": [B, Hkv, T0, hd], "v": ...} 或 None（生成时就地追加）。
        start：没有 cache 时这段文字从第几个位置开始（RoPE 用，第 16 章把同一段文字挪到后面）。"""
        B, T, _ = x.shape
        H, Hkv, hd = self.cfg.n_head, self.cfg.n_kv_head, self.hd
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)
        k = self.k(x).view(B, T, Hkv, hd).transpose(1, 2)
        v = self.v(x).view(B, T, Hkv, hd).transpose(1, 2)
        T0 = start if cache is None or "k" not in cache else cache["k"].shape[2]
        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos[T0:T0 + T], sin[T0:T0 + T])
            k = apply_rope(k, cos[T0:T0 + T], sin[T0:T0 + T])
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        causal = self.cfg.causal
        scale = 1.0 / math.sqrt(hd) if self.cfg.attn_scale else 1.0
        gqa = Hkv != H                                 # GQA：每组 query 头共用一份 K、V
        if return_attn and gqa:                        # 手写路径为了好读才复制；SDPA 路径不复制（见下）
            k = k.repeat_interleave(H // Hkv, dim=1)
            v = v.repeat_interleave(H // Hkv, dim=1)
        if return_attn:
            att = (q @ k.transpose(-2, -1)) * scale
            if causal:
                mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
                att = att.masked_fill(~mask, float("-inf"))
            att = att.softmax(-1)
            y = att @ v
        else:
            att = None
            # enable_gqa：直接用 Hkv 份 K、V 去算，不先复制成 H 份——否则缓存虽小，计算时照样读写 H 份
            # （2026-12-04 第 17 章审读发现原来的 repeat_interleave 抵消了 GQA 的带宽收益）
            y = F.scaled_dot_product_attention(q, k, v, is_causal=causal and T == S and T > 1, scale=scale,
                                               dropout_p=self.drop if self.training else 0.0, enable_gqa=gqa)
        y = y.transpose(1, 2).reshape(B, T, H * hd)
        return self.o(y), att


class MLP(nn.Module):
    def __init__(self, cfg, hidden=None):
        super().__init__()
        h = hidden or int(cfg.mlp_mult * cfg.d)
        self.kind = cfg.mlp
        if cfg.mlp == "swiglu":
            self.gate = nn.Linear(cfg.d, h, bias=cfg.bias)
            self.up = nn.Linear(cfg.d, h, bias=cfg.bias)
            self.down = nn.Linear(h, cfg.d, bias=cfg.bias)
        else:
            self.up = nn.Linear(cfg.d, h, bias=cfg.bias)
            self.down = nn.Linear(h, cfg.d, bias=cfg.bias)

    def forward(self, x):
        if self.kind == "swiglu":
            return self.down(F.silu(self.gate(x)) * self.up(x))
        return self.down(F.gelu(self.up(x)))


class MoE(nn.Module):
    """把前馈网络换成 E 个小专家，每个 token 由路由器挑 top-k 个；可加共享专家。"""

    def __init__(self, cfg):
        super().__init__()
        m = cfg.moe
        self.m = m
        hidden = int(m.mult * cfg.d)
        self.router = nn.Linear(cfg.d, m.experts, bias=False)
        self.experts = nn.ModuleList(MLP(cfg, hidden) for _ in range(m.experts))
        self.shared = nn.ModuleList(MLP(cfg, hidden) for _ in range(m.shared))
        self.register_buffer("route_bias", torch.zeros(m.experts))   # balance="bias" 用
        self.aux_loss = torch.zeros(())
        self.last = None                                               # 最近一次的路由，供录制

    def forward(self, x):
        B, T, d = x.shape
        flat = x.reshape(-1, d)
        logits = self.router(flat).float()                             # [N, E]
        probs = logits.softmax(-1)
        score = probs + (self.route_bias if self.m.balance == "bias" else 0.0)
        idx = score.topk(self.m.topk, dim=-1).indices                  # 选谁：可以带偏置
        w = probs.gather(-1, idx)                                      # 权重：不带偏置
        w = (w / w.sum(-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(flat)
        cap = math.ceil(flat.shape[0] * self.m.topk / self.m.experts * self.m.capacity) if self.m.capacity else None
        dropped = 0
        for e, expert in enumerate(self.experts):
            rows, slot = (idx == e).nonzero(as_tuple=True)
            if cap is not None and rows.numel() > cap:       # 超出容量：按路由权重留前 cap 个，其余丢掉
                keep = w[rows, slot].float().topk(cap).indices
                dropped += rows.numel() - cap
                rows, slot = rows[keep], slot[keep]
            if rows.numel():
                out.index_add_(0, rows, expert(flat[rows]) * w[rows, slot, None])
        for s in self.shared:
            out = out + s(flat)
        load = torch.bincount(idx.flatten(), minlength=self.m.experts).float() / idx.numel()
        if self.training and self.m.balance == "aux":
            # Switch Transformer 的辅助损失：E · Σ（分到专家 i 的比例 × 路由给 i 的平均概率）
            self.aux_loss = self.m.aux_coef * self.m.experts * (load * probs.mean(0)).sum()
        else:
            self.aux_loss = torch.zeros((), device=x.device)
        if self.training and self.m.balance == "bias":
            with torch.no_grad():                                      # 分多了的专家降一点，分少了的升一点
                self.route_bias -= self.m.bias_rate * torch.sign(load - 1.0 / self.m.experts)
        self.last = {"idx": idx.view(B, T, -1).detach(), "load": load.detach(),
                     "probs": probs.view(B, T, -1).detach(), "dropped": dropped / idx.numel()}
        return out.view(B, T, d)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n1, self.n2 = make_norm(cfg), make_norm(cfg)
        self.attn = Attention(cfg)
        self.ff = MoE(cfg) if cfg.moe else MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, rope=None, cache=None, return_attn=False, start=0):
        r = 1.0 if self.cfg.residual else 0.0         # residual=False：残差支路乘 0，等于没有残差
        if self.cfg.prenorm:
            a, att = self.attn(self.n1(x), rope, cache, return_attn, start)
            x = r * x + self.drop(a)
            x = r * x + self.drop(self.ff(self.n2(x)))
        else:                                          # Post-LN：先加残差再归一化
            a, att = self.attn(x, rope, cache, return_attn, start)
            x = self.n1(r * x + self.drop(a))
            x = self.n2(r * x + self.drop(self.ff(x)))
        return x, att


# ---------------------------------------------------------------- 模型

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d)
        if cfg.pos == "learned":
            self.pos = nn.Embedding(cfg.ctx, cfg.d)
        elif cfg.pos == "sin":
            self.register_buffer("pos_table", sinusoid(4 * cfg.ctx, cfg.d), persistent=False)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = make_norm(cfg) if cfg.prenorm else nn.Identity()
        self.head = nn.Linear(cfg.d, cfg.vocab, bias=False)
        if cfg.tie:
            self.head.weight = self.tok.weight
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(self._init)
        for name, p in self.named_parameters():        # 残差支路的输出层按层数缩小（GPT-2 的做法）
            if name.endswith(("o.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self._rope = None

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def rope(self, T, device):
        need = max(T, 4 * self.cfg.ctx)
        if self._rope is None or self._rope[0].shape[0] < need or self._rope[0].device != device:
            hd = self.cfg.d // self.cfg.n_head
            self._rope = rope_cache(need, hd, self.cfg.rope_base, self.cfg.rope_scale, device)
        return self._rope

    def forward(self, idx, targets=None, return_attn=False, caches=None, start=0, return_hidden=False):
        """idx: [B, T]。返回 (logits [B, T, V], loss 或 None, 每层注意力 [B, H, T, S] 的列表或 None)。
        loss 里已经加上 MoE 的辅助损失；纯语言模型损失在 self.last_lm_loss。
        return_hidden=True 时，self.hiddens 是 [嵌入, 第 1 层输出, …, 最后一层输出（过最终归一化前）]。
        targets 里等于 -100 的位置不算损失（SFT 只在回答上算损失时用）。"""
        B, T = idx.shape
        x = self.tok(idx)
        if self.cfg.pos == "learned":
            x = x + self.pos(torch.arange(start, start + T, device=idx.device))
        elif self.cfg.pos == "sin":
            # 原版 Transformer 把词嵌入乘以 √d 再加正弦表（论文 3.4 节）。不乘的话，初始化很小（std 0.02）的
            # 词嵌入会被幅度为 1 的正弦表盖住，模型很难学（第 16 章最初的对照就吃了这个亏，2026-12-04 修）。
            x = x * math.sqrt(self.cfg.d) + self.pos_table[start:start + T].to(x.dtype)
        rope = self.rope(start + T, idx.device) if self.cfg.pos == "rope" else None
        x = self.drop(x)
        atts, hiddens = [], [x] if return_hidden else None
        ckpt = self.cfg.grad_checkpoint and self.training and not return_attn and caches is None
        for i, blk in enumerate(self.blocks):
            if ckpt:
                x, att = torch.utils.checkpoint.checkpoint(blk, x, rope, None, False, start, use_reentrant=False)
            else:
                x, att = blk(x, rope, None if caches is None else caches[i], return_attn, start)
            atts.append(att)
            if return_hidden:
                hiddens.append(x)
        self.hiddens = hiddens
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100)
            self.last_lm_loss = loss.detach()
            if self.cfg.moe:
                loss = loss + sum(b.ff.aux_loss for b in self.blocks)
        return logits, loss, (atts if return_attn else None)

    def routes(self):
        """MoE 每层最近一次的路由：[(idx [B, T, k], load [E])]。"""
        return [b.ff.last for b in self.blocks] if self.cfg.moe else []

    @torch.no_grad()
    def generate(self, idx, steps, temperature=1.0, top_k=None, top_p=None, greedy=False,
                 record=0, stop=None, generator=None, use_cache=True):
        """逐个生成 steps 个 token（带 KV cache）。idx: [1, T]。
        record>0 时返回每一步概率最高的 record 个候选（概率按 temperature 之前的分布）和 logits。
        stop：生成到这个 id 就停。返回（新 token 列表，每步记录列表）。"""
        if not self.cfg.causal:
            raise ValueError("causal=False 的模型（例如 MLM）不能逐字生成")
        was = self.training
        self.eval()
        caches = [dict() for _ in self.blocks] if use_cache else None
        ids = idx
        out, steps_rec = [], []
        logits, _, _ = self(ids, caches=caches) if use_cache else self(ids[:, -self.cfg.ctx:])
        for _ in range(steps):
            lg = logits[0, -1].float()
            p = lg.softmax(-1)
            if record:
                top = p.topk(record)
                steps_rec.append({"ids": top.indices.tolist(), "probs": top.values.tolist(),
                                  "logits": lg[top.indices].tolist()})
            if greedy:
                nxt = int(lg.argmax())
            else:
                q = (lg / temperature).softmax(-1)
                if top_k:
                    kth = q.topk(top_k).values[-1]
                    q = torch.where(q >= kth, q, torch.zeros_like(q))
                if top_p:
                    sp, si = q.sort(descending=True)
                    keep = sp.cumsum(0) - sp < top_p
                    q = torch.zeros_like(q).scatter(0, si[keep], sp[keep])
                q = q / q.sum()
                nxt = int(torch.multinomial(q, 1, generator=generator))
            out.append(nxt)
            if record:
                steps_rec[-1]["chosen"] = nxt
            if stop is not None and nxt == stop:
                break
            nxt_t = torch.tensor([[nxt]], device=idx.device)
            if use_cache:
                pos = caches[0]["k"].shape[2]
                if self.cfg.pos == "learned" and pos >= self.cfg.ctx:
                    raise ValueError("learned 位置编码不能超过训练窗口")
                logits, _, _ = self(nxt_t, caches=caches, start=pos)
            else:
                ids = torch.cat([ids, nxt_t], dim=1)
                logits, _, _ = self(ids[:, -self.cfg.ctx:])
        self.train(was)
        return out, steps_rec


def param_breakdown(model):
    """按部件数参数：{"嵌入", "注意力", "前馈", "归一化", "输出层"}。共用的张量（tie）只算一次，算在嵌入里。"""
    parts, seen = {}, set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if name.startswith(("tok.", "pos.")):
            key = "嵌入"
        elif name.startswith("head."):
            key = "输出层"
        elif ".attn." in name:
            key = "注意力"
        elif ".ff." in name:
            key = "前馈"
        else:
            key = "归一化"
        parts[key] = parts.get(key, 0) + p.numel()
    return parts


def build(cfg_or_dict, **overrides):
    cfg = cfg_or_dict if isinstance(cfg_or_dict, GPTConfig) else GPTConfig(**{**cfg_or_dict, **overrides})
    return GPT(cfg)


def save(model, path, **extra):
    """保存参数和配置，load() 能直接还原。"""
    cfg = dict(model.cfg.__dict__)
    if cfg.get("moe") is not None:
        cfg["moe"] = dict(cfg["moe"].__dict__)
    torch.save({"config": cfg, "model": model.state_dict(), **extra}, path)


def load(path, device="cuda", **overrides):
    data = torch.load(path, map_location=device)
    model = build(data["config"], **overrides).to(device)
    model.load_state_dict(data["model"])
    return model, data
