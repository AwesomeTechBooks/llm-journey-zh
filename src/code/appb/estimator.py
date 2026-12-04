"""附录 B 的估算器：参数量、FLOPs、显存四块。

所有公式都是“先算账、再和实测对”的草稿纸，不加载权重、不训练。
B.1 用 config 数部件，B.2 用四项显存公式，B.3 扫参数规模找 8 GB 的边界。
"""
import json
from pathlib import Path

from common.paths import CODE

QWEN_CONFIG = CODE / "ch35" / "configs" / "Qwen_Qwen3-0.6B.json"

# 每个 token、每层、每个隐藏维度要留的激活字节。按 common/gpt.py 的实现数：
# 块内 11 份 d 维 bf16 张量 22 B，前馈 4d 张量在 GELU 前后各一份 16 B，
# 再加 SDPA 工作区和未列的临时量约 4 B，合计 42 B。
ACT_BYTES_PER_D = 42
# 交叉熵前 logits 转 fp32 的临时张量：4 B × B × T × V。
LOGITS_BYTES = 4


def load_qwen_config(path=QWEN_CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ANCHOR: qwen_parts
def qwen_parts(cfg):
    """按 Qwen3 的结构数参数：返回 {部件: 个数}。"""
    d = cfg["hidden_size"]
    n_layer = cfg["num_hidden_layers"]
    vocab = cfg["vocab_size"]
    ffn = cfg["intermediate_size"]
    q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
    kv_dim = cfg["num_key_value_heads"] * cfg["head_dim"]
    tied = cfg.get("tie_word_embeddings", False)

    embed = vocab * d
    attn = n_layer * (2 * d * q_dim + 2 * d * kv_dim)       # q、o 用 q_dim；k、v 用 kv_dim
    mlp = n_layer * 3 * d * ffn                             # gate、up、down
    norm = 2 * n_layer * d + 2 * n_layer * cfg["head_dim"] + d   # 两个块内 LN、q/k norm、末层 LN
    out = 0 if tied else vocab * d
    return {"嵌入": embed, "注意力": attn, "前馈": mlp, "归一化": norm, "输出层": out}
# ANCHOR_END: qwen_parts


def qwen_matmul_params(parts, cfg):
    """参与矩阵乘的参数：非嵌入部分，加上输出层那张 V×d 的矩阵（共享时也要算一次）。"""
    nonemb = parts.get("合计", sum(parts.values())) - parts["嵌入"]
    if cfg.get("tie_word_embeddings", False):
        return nonemb + cfg["vocab_size"] * cfg["hidden_size"]
    return nonemb


def gpt_param_count(vocab, ctx, d, n_layer):
    """common/gpt.py 默认配置（bias=True、LayerNorm、tie=True）的参数量。"""
    return vocab * d + ctx * d + n_layer * (12 * d * d + 13 * d) + 2 * d


def gpt_nonemb_count(vocab, ctx, d, n_layer):
    return gpt_param_count(vocab, ctx, d, n_layer) - (vocab * d + ctx * d)


def state_parts(n_params, weights=4, grads=4, adam=8):
    """静态三块：参数、梯度、Adam 的 m 和 v（字节）。默认是 fp32 的 autocast 口径。"""
    return weights * n_params, grads * n_params, adam * n_params


# 8 GB 卡上常见的几种静态写法（字节/参数）。LoRA 假设可训练参数占 1%。
def bytes_per_param(mode):
    table = {"autocast": 16.0, "no_master": 12.0, "pure_bf16": 8.0,
             "lora": 2.0 + 16 * 0.01, "qlora": 0.5 + 16 * 0.01}
    return table[mode]


# ANCHOR: activation
def activation_bytes(batch, ctx, n_layer, d, vocab, c=ACT_BYTES_PER_D, recompute=1.0):
    """激活 = 块内保存的中间张量 + 输出 logits；recompute=0.25 表示只留块边界。"""
    block = c * batch * ctx * n_layer * d
    logits = LOGITS_BYTES * batch * ctx * vocab
    return block * recompute + logits
# ANCHOR_END: activation


def model_bytes(n_params, batch, ctx, n_layer, d, vocab, state_b=16.0,
                c=ACT_BYTES_PER_D, recompute=1.0):
    return state_b * n_params + activation_bytes(batch, ctx, n_layer, d, vocab, c, recompute)


def family(layers):
    """诗 GPT 的参数家族：d = 64 × 层数，头和层的数目相同（和 common/gpt.py 的四个尺寸同族）。"""
    return 64 * layers, layers


# ANCHOR: find_max
def find_max(state_b, batch, ctx, vocab, budget_gb=7.5, recompute=1.0,
             max_layers=40, c=ACT_BYTES_PER_D):
    """在 d=64L 的家族里找能塞进预算的最大层数；返回最后一档和它的显存。"""
    gb = 1024 ** 3
    best = None
    for layers in range(1, max_layers + 1):
        d, n_layer = family(layers)
        n = gpt_param_count(vocab, ctx, d, n_layer)
        mem = model_bytes(n, batch, ctx, n_layer, d, vocab, state_b, c, recompute)
        if mem > budget_gb * gb:
            break
        best = {"layers": layers, "d": d, "n": n, "mem": mem / gb}
    return best
# ANCHOR_END: find_max


def scan_curve(state_b, batch, ctx, vocab, recompute=1.0, max_layers=25, c=ACT_BYTES_PER_D):
    """给曲线用：返回 (x 参数/M, y GB)。"""
    gb = 1024 ** 3
    xs, ys = [], []
    for layers in range(1, max_layers + 1):
        d, n_layer = family(layers)
        n = gpt_param_count(vocab, ctx, d, n_layer)
        mem = model_bytes(n, batch, ctx, n_layer, d, vocab, state_b, c, recompute)
        xs.append(n / 1e6)
        ys.append(mem / gb)
    return xs, ys


def parse_size(text):
    """把 '847.06 MB' / '3.21 GB' 换成字节数。"""
    num, unit = text.split()
    scale = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}[unit]
    return float(num) * scale


def fmt_flops(x):
    if x >= 1e21:
        return f"{x / 1e21:.2f}e21"
    if x >= 1e18:
        return f"{x / 1e18:.2f}e18"
    if x >= 1e15:
        return f"{x / 1e15:.2f}e15"
    if x >= 1e12:
        return f"{x / 1e12:.2f}e12"
    if x >= 1e9:
        return f"{x / 1e9:.2f}e9"
    return f"{x:.0f}"
