"""第 30 章共用的量化模拟函数：整数对称/非对称量化、NF4、FP8（数值模拟）。"""
import torch
import torch.nn.functional as F

# QLoRA 论文（Dettmers 等 2023）附录 E 给出的 16 个 NF4 分位点
NF4_LEVELS = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]


# ANCHOR: sym_quant
def quantize_sym(x, bits, granularity="tensor", group_size=128, axis=-1, clip_max=None):
    """对称均匀量化再反量化。granularity: 'tensor' / 'channel' / 'group'。"""
    qmax = (1 << (bits - 1)) - 1                              # int8: 127, int4: 7
    if granularity == "group":
        orig = x.shape
        g = x.reshape(-1, group_size)                         # [N_groups, group_size]
        s = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
        return (torch.round(g / s).clamp(-qmax, qmax) * s).reshape(orig)
    if granularity == "channel":
        amax = x.abs().amax(dim=axis, keepdim=True)           # 权重按行(axis=-1)，激活按通道(axis=0)
    else:
        amax = torch.tensor(clip_max, device=x.device, dtype=x.dtype) if clip_max is not None else x.abs().amax()
    scale = amax.clamp(min=1e-12) / qmax
    q = torch.round(x / scale).clamp(-qmax, qmax)
    return q * scale
# ANCHOR_END: sym_quant


# ANCHOR: asym_quant
def quantize_asym(x, bits, granularity="tensor", group_size=128, axis=-1):
    """非对称（仿射）均匀量化：用 scale 和 zero-point 把 [xmin, xmax] 映射到 [0, 2^bits-1]。"""
    qmax = (1 << bits) - 1                                    # int8: 255, int4: 15
    if granularity == "group":
        orig = x.shape
        g = x.reshape(-1, group_size)
        lo, hi = g.amin(dim=-1, keepdim=True), g.amax(dim=-1, keepdim=True)
        s = (hi - lo).clamp(min=1e-12) / qmax
        zp = torch.round(-lo / s).clamp(0, qmax)
        return ((torch.round(g / s + zp).clamp(0, qmax) - zp) * s).reshape(orig)
    lo, hi = (x.amin(dim=axis, keepdim=True), x.amax(dim=axis, keepdim=True)) if granularity == "channel" else (x.amin(), x.amax())
    s = (hi - lo).clamp(min=1e-12) / qmax
    zp = torch.round(-lo / s).clamp(0, qmax)
    return (torch.round(x / s + zp).clamp(0, qmax) - zp) * s
# ANCHOR_END: asym_quant


def quantize_nf4(x, block_size=None):
    """NF4 量化再反量化：先按块（或整张量）归一化到 [-1, 1]，再落到最近的 16 个正态分位点。"""
    levels = torch.tensor(NF4_LEVELS, device=x.device, dtype=x.dtype)
    orig = x.shape
    t = x.reshape(-1, block_size) if block_size else x.reshape(1, -1)
    scale = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    norm = (t / scale).clamp(-1.0, 1.0)
    idx = (norm.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    return (levels[idx] * scale).reshape(orig)


# ANCHOR: fp8_quant
def quantize_fp8(x, dtype, scaled=True):
    """FP8 数值模拟：先可选 per-tensor 缩放到 [-fmax, fmax]，再转成 fp8 后转回 float32。"""
    fmax = torch.finfo(dtype).max                             # e4m3: 448.0, e5m2: 57344.0
    if scaled:
        scale = x.abs().amax().clamp(min=1e-12) / fmax
    else:
        scale = torch.tensor(1.0, device=x.device, dtype=x.dtype)
    sat = (x.abs() > scale * fmax).float().mean().item()
    x_hat = (x / scale).clamp(-fmax, fmax).to(dtype).float() * scale
    return x_hat, sat
# ANCHOR_END: fp8_quant


def quant_metrics(x, x_hat, sat_frac=0.0):
    """汇总量化误差指标：MSE、最大绝对误差、相对 L2 误差、余弦相似度、归零比例、饱和比例。"""
    xf, hf = x.float(), x_hat.float()
    diff = xf - hf
    mse = (diff * diff).mean().item()
    max_err = diff.abs().max().item()
    rel_l2 = (diff.norm() / xf.norm().clamp(min=1e-12)).item()
    cos = F.cosine_similarity(xf.reshape(1, -1), hf.reshape(1, -1)).item()
    zero_frac = ((xf != 0) & (hf == 0)).float().mean().item()
    return {
        "mse": mse,
        "max_err": max_err,
        "rel_l2": rel_l2,
        "cos": cos,
        "zero_frac": zero_frac,
        "sat_frac": sat_frac,
    }
