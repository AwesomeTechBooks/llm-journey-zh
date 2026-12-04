"""第 31 章共用量化工具：困惑度评测、显存拆账、GPTQ、AWQ、SmoothQuant 与 KV cache 量化。"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicLayer

from ch30.quant import quantize_asym, quantize_sym
from common import poems


def poem_chunks(tok, split="test", n_chunks=32, seq_len=512, exclude_texts=None):
    """用 poems.lm_text(split) 切出 n_chunks 段长度为 seq_len 的连续 token 块 [n_chunks, seq_len]。"""
    need = n_chunks * seq_len
    lines = poems.lm_text(split).splitlines()
    ids = []
    for line in lines:
        if not line:
            continue
        if exclude_texts and line in exclude_texts:
            continue
        ids.extend(tok(line + "\n", add_special_tokens=False)["input_ids"])
        if len(ids) >= need:
            break
    if len(ids) < need:
        raise ValueError(f"{split} 分词后只有 {len(ids)} token，不足 {need}")
    return torch.tensor(ids[:need], dtype=torch.long).reshape(n_chunks, seq_len)


def iter_decoder_linears(model):
    """遍历 Transformer 解码层里的全部线性层（跳过词嵌入与 lm_head）。"""
    for layer_idx, layer in enumerate(model.model.layers):
        for sub_name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear):
                yield f"layers.{layer_idx}.{sub_name}", mod


def clone_linear_weights(model):
    """备份各解码层线性层的原始权重到 CPU，便于多组公平对照反复恢复。"""
    return {name: mod.weight.detach().to("cpu", copy=True) for name, mod in iter_decoder_linears(model)}


@torch.no_grad()
def restore_linear_weights(model, saved):
    """把备份的原始权重拷回模型，保证下一组量化从完全相同的初值出发。"""
    for name, mod in iter_decoder_linears(model):
        mod.weight.copy_(saved[name].to(device=mod.weight.device, dtype=mod.weight.dtype))


@torch.no_grad()
def eval_ppl(model, chunks, batch_size=4, device="cuda"):
    """在固定留出块 [N, L] 上算整体困惑度 exp(mean_nll)，以及各块 NLL 和 PPL 的均值与标准差。"""
    n_chunks = chunks.shape[0]
    chunk_nlls = []
    for i in range(0, n_chunks, batch_size):
        x = chunks[i : i + batch_size].to(device)               # [b, L]
        logits = model(x, use_cache=False).logits[:, :-1, :].float()  # [b, L-1, V]
        targets = x[:, 1:]                                      # [b, L-1]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape(x.shape[0], -1)                               # [b, L-1]
        chunk_nlls.extend(loss.mean(dim=-1).cpu().tolist())
    mean_nll = sum(chunk_nlls) / len(chunk_nlls)
    var_nll = sum((v - mean_nll) ** 2 for v in chunk_nlls) / max(1, len(chunk_nlls) - 1)
    chunk_ppls = [math.exp(min(v, 50.0)) for v in chunk_nlls]
    mean_ppl = sum(chunk_ppls) / len(chunk_ppls)
    var_ppl = sum((v - mean_ppl) ** 2 for v in chunk_ppls) / max(1, len(chunk_ppls) - 1)
    return {
        "ppl": math.exp(min(mean_nll, 50.0)),
        "ppl_mean": mean_ppl,
        "ppl_std": math.sqrt(var_ppl),
        "nll_mean": mean_nll,
        "nll_std": math.sqrt(var_nll),
    }


def weight_memory_breakdown(model, bits, group_size=128, asymmetric=True):
    """按“被量化的线性层”与“未量化的嵌入/归一化层”分别估算权重显存（MB）。"""
    linear_ids = {id(mod.weight) for _, mod in iter_decoder_linears(model)}
    seen, quant_params, unquant_params, n_mats, n_rows = set(), 0, 0, 0, 0
    for _, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if id(p) in linear_ids:
            quant_params += p.numel()
            n_mats += 1
            n_rows += p.shape[0]
        else:
            unquant_params += p.numel()

    unquant_bytes = unquant_params * 2                          # bf16 / fp16：2 字节/参数
    if bits >= 16:
        quant_bytes = quant_params * 2
        meta_bytes = 0
    else:
        quant_bytes = quant_params * bits / 8.0
        bytes_per_group = 4 if asymmetric else 2                # fp16 scale (2B) + 可选 fp16 zero-point (2B)
        if group_size is None:
            meta_bytes = n_mats * bytes_per_group
        elif group_size == "channel":
            meta_bytes = n_rows * bytes_per_group
        else:
            meta_bytes = (quant_params / group_size) * bytes_per_group

    total_bytes = quant_bytes + meta_bytes + unquant_bytes
    eff_bits = (quant_bytes + meta_bytes) * 8.0 / max(1, quant_params)
    mb = 1024 * 1024
    return {
        "quant_params": quant_params,
        "unquant_params": unquant_params,
        "quant_mb": quant_bytes / mb,
        "meta_mb": meta_bytes / mb,
        "unquant_mb": unquant_bytes / mb,
        "total_mb": total_bytes / mb,
        "eff_bits": eff_bits,
    }


@torch.no_grad()
def apply_rtn(model, bits, granularity="group", group_size=128, asymmetric=True):
    """对解码层全部线性层就地做 RTN 模拟量化（复用第 30 章 quantize_asym / quantize_sym）。"""
    fn = quantize_asym if asymmetric else quantize_sym
    for _, mod in iter_decoder_linears(model):
        w = mod.weight.data.float()
        wq = fn(w, bits=bits, granularity=granularity, group_size=group_size, axis=-1)
        mod.weight.data.copy_(wq.to(mod.weight.dtype))


# ANCHOR: gptq_block
@torch.no_grad()
def gptq_quantize_weight(W, H, bits=4, group_size=128, block_size=128, damp_ratio=0.01):
    """Cholesky 分块 GPTQ：按列做非对称分组量化，用逆 Hessian 补偿剩余未量化列。"""
    W = W.float().clone()                                       # [d_out, d_in]
    H = H.float().clone()                                       # [d_in, d_in]
    d_out, d_in = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    diag_idx = torch.arange(d_in, device=W.device)
    mean_diag = torch.mean(torch.diag(H)).clamp(min=1e-6)
    Hinv = None
    for mult in (1.0, 5.0, 20.0, 100.0):                        # 数值不稳时逐级加大阻尼
        H_d = H.clone()
        H_d[diag_idx, diag_idx] += damp_ratio * mult * mean_diag
        try:
            L = torch.linalg.cholesky(H_d)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
            break
        except RuntimeError:
            continue
    if Hinv is None:
        return quantize_asym(W, bits=bits, granularity="group", group_size=group_size)

    qmax = (1 << bits) - 1
    Q = torch.zeros_like(W)
    for i1 in range(0, d_in, block_size):
        i2 = min(i1 + block_size, d_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()                                # [d_out, count]
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        s = zp = None
        # ANCHOR: gptq_core
        for i in range(count):
            col = i1 + i
            if col % group_size == 0:                           # 每组开始时用已补偿权重定刻度
                g_end = min(i + group_size, count)
                grp = W1[:, i:g_end] if g_end - i == group_size else W[:, col : min(col + group_size, d_in)]
                lo, hi = grp.amin(dim=1), grp.amax(dim=1)
                s = (hi - lo).clamp(min=1e-12) / qmax
                zp = torch.round(-lo / s).clamp(0, qmax)
            w = W1[:, i]
            q = (torch.round(w / s + zp).clamp(0, qmax) - zp) * s
            Q1[:, i] = q
            err = (w - q) / Hinv1[i, i].clamp(min=1e-12)
            Err1[:, i] = err
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)  # 块内列补偿

        Q[:, i1:i2] = Q1
        if i2 < d_in:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]                # 懒批量更新后续全部块
        # ANCHOR_END: gptq_core
    return Q
# ANCHOR_END: gptq_block


# ANCHOR: awq_search
@torch.no_grad()
def awq_search_scale(W, X_sample, act_mean, bits=4, group_size=128, n_grid=20):
    """AWQ 激活感知通道缩放：在 alpha ∈ [0, 1] 网格搜索 s = s_x^alpha，最小化层输出重构误差。"""
    W_f = W.float()                                             # [d_out, d_in]
    X_f = X_sample.float()                                      # [N, d_in]
    y_ref = X_f @ W_f.t()                                       # [N, d_out]
    s_x = act_mean.float().clamp(min=1e-5)                      # [d_in]

    best_err, best_alpha, best_s, best_wq = float("inf"), 0.0, None, None
    for k in range(n_grid + 1):
        alpha = k / n_grid
        s = s_x.pow(alpha)
        s = s / (s.max() * s.min()).sqrt().clamp(min=1e-5)      # 居中归一化避免数值溢出
        w_scaled = W_f * s.unsqueeze(0)                         # 放大显著输入通道对应的列
        wq_scaled = quantize_asym(w_scaled, bits=bits, granularity="group", group_size=group_size)
        w_eff = wq_scaled / s.unsqueeze(0)                      # 推理等价权重（或把 1/s 融合到前一层）
        err = (y_ref - X_f @ w_eff.t()).pow(2).mean().item()
        if err < best_err:
            best_err, best_alpha, best_s, best_wq = err, alpha, s, w_eff
    return best_wq, best_alpha, best_s
# ANCHOR_END: awq_search


def _pack_u4(q):
    """把形状 [..., 2*k] 的 uint8（取值 0..15）两两打包成 [..., k] 字节。"""
    even = q[..., 0::2] & 0x0F
    odd = (q[..., 1::2] & 0x0F) << 4
    return (even | odd).contiguous()


def _unpack_u4(packed):
    """把 [..., k] 打包字节解回 [..., 2*k] 的 uint8（取值 0..15）。"""
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    return torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


# ANCHOR: kv_quant_layer
class QuantizedKVLayer(DynamicLayer):
    """单层量化 KV cache：K 按通道分组（沿序列维），V 按 token 量化（沿通道维），保留尾部残差窗口。"""

    def __init__(self, bits=8, group_size=64, residual_len=64, k_per_channel=True):
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.residual_len = residual_len
        self.k_per_channel = k_per_channel
        self.qmax = (1 << bits) - 1
        self.cumulative_length = 0
        self.k_q = self.k_s = self.k_lo = None                  # 量化后的 K（整数+刻度）
        self.v_q = self.v_s = self.v_lo = None                  # 量化后的 V（整数+刻度）
        self.k_res = self.v_res = None                          # 尾部全精度残差窗口
        self._dtype = None

    # ANCHOR: kv_quant_core
    def _quant_k(self, k):  # k: [B, H, T, D]，T 与 D 均为 group_size 的整数倍
        B, H, T, D, G = *k.shape, self.group_size
        if self.k_per_channel:                                  # K 按通道：沿时间维分组
            kg, dim = k.float().reshape(B, H, T // G, G, D), 3
        else:                                                   # 对照：K 按 token 沿通道维同组长分组
            kg, dim = k.float().reshape(B, H, T, D // G, G), -1
        lo, hi = kg.amin(dim=dim, keepdim=True), kg.amax(dim=dim, keepdim=True)
        s = (hi - lo).clamp(min=1e-8) / self.qmax
        q = torch.round((kg - lo) / s).clamp(0, self.qmax).to(torch.uint8).reshape(B, H, T, D)
        return (_pack_u4(q) if self.bits == 4 else q), s.squeeze(dim).to(self._dtype), lo.squeeze(dim).to(self._dtype)

    def _quant_v(self, v):  # v: [B, H, T, D]，V 按 token 沿通道维量化
        vf = v.float()
        lo, hi = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
        s = (hi - lo).clamp(min=1e-8) / self.qmax
        q = torch.round((vf - lo) / s).clamp(0, self.qmax).to(torch.uint8)
        return (_pack_u4(q) if self.bits == 4 else q), s.to(self._dtype), lo.to(self._dtype)
    # ANCHOR_END: kv_quant_core

    def _dequant_k(self, q, s, lo):
        u = (_unpack_u4(q) if self.bits == 4 else q).to(self._dtype)
        B, H, T, D, G = *u.shape, self.group_size
        if self.k_per_channel:
            ug = u.reshape(B, H, T // G, G, D)
            return (ug * s.unsqueeze(3) + lo.unsqueeze(3)).reshape(B, H, T, D)
        ug = u.reshape(B, H, T, D // G, G)
        return (ug * s.unsqueeze(-1) + lo.unsqueeze(-1)).reshape(B, H, T, D)

    def _dequant_v(self, q, s, lo):
        u = (_unpack_u4(q) if self.bits == 4 else q).to(self._dtype)
        return u * s + lo

    def _append_quant(self, k_chunk, v_chunk):
        kq, ks, klo = self._quant_k(k_chunk)
        vq, vs, vlo = self._quant_v(v_chunk)
        if self.k_q is None:
            self.k_q, self.k_s, self.k_lo = kq, ks, klo
            self.v_q, self.v_s, self.v_lo = vq, vs, vlo
        else:
            self.k_q = torch.cat([self.k_q, kq], dim=2)
            self.k_s = torch.cat([self.k_s, ks], dim=2)
            self.k_lo = torch.cat([self.k_lo, klo], dim=2)
            self.v_q = torch.cat([self.v_q, vq], dim=2)
            self.v_s = torch.cat([self.v_s, vs], dim=2)
            self.v_lo = torch.cat([self.v_lo, vlo], dim=2)

    def update(self, key_states, value_states, *args, **kwargs):
        self._dtype = key_states.dtype
        self.device = key_states.device
        self.is_initialized = True
        self.cumulative_length += key_states.shape[-2]

        if self.k_res is None:
            self.k_res, self.v_res = key_states, value_states
        else:
            self.k_res = torch.cat([self.k_res, key_states], dim=-2)
            self.v_res = torch.cat([self.v_res, value_states], dim=-2)

        # 残差窗口超出上限时，把整组倍数的旧 token 压进量化区
        excess = self.k_res.shape[-2] - self.residual_len
        n_flush = (excess // self.group_size) * self.group_size if excess > 0 else 0
        if n_flush > 0:
            self._append_quant(self.k_res[:, :, :n_flush, :], self.v_res[:, :, :n_flush, :])
            self.k_res = self.k_res[:, :, n_flush:, :].contiguous()
            self.v_res = self.v_res[:, :, n_flush:, :].contiguous()
            if self.k_res.shape[-2] == 0:
                self.k_res = self.v_res = None

        parts_k, parts_v = [], []
        if self.k_q is not None:
            parts_k.append(self._dequant_k(self.k_q, self.k_s, self.k_lo))
            parts_v.append(self._dequant_v(self.v_q, self.v_s, self.v_lo))
        if self.k_res is not None:
            parts_k.append(self.k_res)
            parts_v.append(self.v_res)
        k_full = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=-2)
        v_full = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=-2)
        return k_full, v_full

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def nbytes(self) -> int:
        """本层当前常驻显存的 KV cache 真实字节数（含打包整数、scale/lo 与残差窗口）。"""
        total = 0
        for t in (self.k_q, self.k_s, self.k_lo, self.v_q, self.v_s, self.v_lo, self.k_res, self.v_res):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def reset(self) -> None:
        self.k_q = self.k_s = self.k_lo = None
        self.v_q = self.v_s = self.v_lo = None
        self.k_res = self.v_res = None
        self.cumulative_length = 0
        self.is_initialized = False
# ANCHOR_END: kv_quant_layer


def make_quant_kv_cache(n_layers, bits=8, group_size=64, residual_len=64, k_per_channel=True):
    """创建与 transformers 5.x 兼容的量化 KV cache 对象。"""
    layers = [
        QuantizedKVLayer(bits=bits, group_size=group_size, residual_len=residual_len, k_per_channel=k_per_channel)
        for _ in range(n_layers)
    ]
    return Cache(layers=layers)


def kv_cache_bytes(cache) -> int:
    """统计整个 Cache 对象（DynamicCache 或 QuantizedKVLayer 列表）当前常驻字节数。"""
    total = 0
    for layer in cache.layers:
        if hasattr(layer, "nbytes"):
            total += layer.nbytes()
        else:
            for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
                if t is not None:
                    total += t.numel() * t.element_size()
    return total
