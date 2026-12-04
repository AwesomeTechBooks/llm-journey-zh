"""第 35 章共用：读主流模型的 config.json，归一化字段，按结构算总参数和激活参数。

字段名各家不一样（Qwen3.5 嵌在 text_config、Kimi 用 n_routed_experts、gpt-oss 和
Mixtral 用 num_local_experts、OLMoE 用 num_experts），这里先归一化，再按四种结构算：

    dense      标准 q/k/v/o + SwiGLU 前馈
    moe        前馈换成 E 个专家，每 token 选 top-k（可带共享专家）
    mla        DeepSeek 的 MLA：K/V 压到低秩 latent，再存一份带 RoPE 的小 key
    hybrid     每 4 层 3 层线性注意力 + 1 层全注意力（Qwen3.5 / Qwen3-Next）

只算文本主干：不含 MTP 层、视觉塔和量化配置。公开数字的“总参数”一般含输出层，
“激活参数”通常不含输出层，函数把两个数都返回，正文里再解释这个差别。
"""
import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "configs"

# (显示名, 文件名, 论文/来源里报告的总参数和激活参数，用来对照；None 表示没有公开的激活数)
CONFIGS = [
    ("Qwen3-0.6B", "Qwen_Qwen3-0.6B.json", 0.6, None),
    ("Qwen3.5-0.8B", "Qwen_Qwen3.5-0.8B.json", 0.8, None),
    ("OLMoE-1B-7B", "allenai_OLMoE-1B-7B-0125.json", 6.9, 1.3),
    ("Llama-3.1-8B", "NousResearch_Meta-Llama-3.1-8B.json", 8.0, None),
    ("gpt-oss-20b", "openai_gpt-oss-20b.json", 20.9, 3.6),
    ("Qwen3-30B-A3B", "Qwen_Qwen3-30B-A3B.json", 30.0, 3.0),
    ("Qwen3.5-35B-A3B", "Qwen_Qwen3.5-35B-A3B.json", 35.0, 3.0),
    ("Mixtral-8x7B", "mistralai_Mixtral-8x7B-v0.1.json", 46.7, 13.0),
    ("Llama-3.1-70B", "NousResearch_Meta-Llama-3.1-70B.json", 70.0, None),
    ("Qwen3-Next-80B", "Qwen_Qwen3-Next-80B-A3B-Instruct.json", 80.0, 3.0),
    ("gpt-oss-120b", "openai_gpt-oss-120b.json", 116.8, 5.1),
    ("Qwen3-235B-A22B", "Qwen_Qwen3-235B-A22B.json", 235.0, 22.0),
    ("DeepSeek-V3", "deepseek-ai_DeepSeek-V3.json", 671.0, 37.0),
    ("Kimi-K2", "moonshotai_Kimi-K2-Instruct.json", 1000.0, 32.0),
]

# 35.3 要加载的三个本机模型：(显示名, common.hf.load 用的名字, config 快照)
LOCAL = [
    ("Qwen3-0.6B", "Qwen3-0.6B", "Qwen_Qwen3-0.6B.json"),
    ("Qwen3.5-0.8B", "Qwen3.5-0.8B", "Qwen_Qwen3.5-0.8B.json"),
    ("Granite 1B-A400M", "granite-3.1-1b-a400m-instruct",
     "ibm-granite_granite-3.1-1b-a400m-instruct.json"),
]


def read(filename):
    """读一个 config 文件，把多模态模型的 text_config 提到外面；其他字段原样保留。"""
    raw = json.loads((CONFIG_DIR / filename).read_text(encoding="utf-8"))
    return dict(raw.get("text_config", raw))


def _experts(c):
    """归一化专家数的三个字段名。"""
    return c.get("n_routed_experts") or c.get("num_experts") or c.get("num_local_experts") or 0


def _topk(c):
    return c.get("num_experts_per_tok") or c.get("experts_per_token") or 0


def _linear_layers(c):
    """返回（线性注意力层数，全注意力层数）。Qwen3.5 显式写 layer_types；
    Qwen3-Next 只写 full_attention_interval（每 4 层 1 层全注意力）。"""
    L = c["num_hidden_layers"]
    types = c.get("layer_types")
    if types and "linear_attention" in types:
        n_lin = sum(1 for t in types if t == "linear_attention")
        return n_lin, L - n_lin
    interval = c.get("full_attention_interval")
    if interval:
        n_full = sum(1 for i in range(L) if (i + 1) % int(interval) == 0)
        return L - n_full, n_full
    return 0, L


# ANCHOR: layer_params
def layer_params(c, layer_type="full"):
    """一层的参数量。d=隐藏维，H=注意力头数，Hkv=KV 头数，hd=每头维度，h=前馈中间维。"""
    d = c["hidden_size"]
    H = c["num_attention_heads"]
    Hkv = c.get("num_key_value_heads", H)
    hd = c.get("head_dim", d // H)

    if layer_type == "linear":                       # Qwen3.5 / Qwen3-Next 的 Gated DeltaNet
        k = c["linear_num_key_heads"] * c["linear_key_head_dim"]
        v = c["linear_num_value_heads"] * c["linear_value_head_dim"]
        nv = c["linear_num_value_heads"]
        # in_proj_qkvz + in_proj_ba + 短卷积 + dt_bias/A_log + 门控归一化 + out_proj
        return d * (2 * k + 2 * v + 2 * nv) + 4 * (2 * k + v) + 2 * nv + c["linear_value_head_dim"] + v * d

    if c.get("kv_lora_rank"):                        # MLA（DeepSeek-V3 / Kimi-K2）
        ql, kvl = c.get("q_lora_rank"), c["kv_lora_rank"]
        nope, rope, vd = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        n = (d * ql + ql * H * (nope + rope) + ql) if ql else d * H * (nope + rope)
        return n + d * (kvl + rope) + kvl * H * (nope + vd) + H * vd * d + kvl

    # ANCHOR: attn_params
    gate = 2 if c.get("attn_output_gate") or c.get("model_type") == "qwen3_next" else 1
                                                      # Qwen3.5 的 q 投影多出一份门控
    n = gate * d * H * hd + 2 * d * Hkv * hd + H * hd * d
    if c.get("attention_bias"):                      # gpt-oss 的 q/k/v/o 都带偏置
        n += H * hd + 2 * Hkv * hd + d
    if str(c.get("model_type", "")).startswith("qwen3"):
        n += 2 * hd                                  # QK-Norm：q_norm 和 k_norm
    return n
    # ANCHOR_END: attn_params
# ANCHOR_END: layer_params


# ANCHOR: params
def params(c):
    """返回 {"total", "active", "dense", ...}：参数量按“所有参数 / 每个 token 用到的参数”算。"""
    d, V = c["hidden_size"], c["vocab_size"]
    L = c["num_hidden_layers"]
    tie = c.get("tie_word_embeddings", False)
    total = V * d + (0 if tie else V * d) + d + L * 2 * d      # 嵌入、输出层、最终归一化、每层两个归一化

    n_lin, n_full = _linear_layers(c)
    if n_lin:
        total += n_lin * layer_params(c, "linear")
    total += n_full * layer_params(c, "full")

    # ANCHOR: moe_active
    E, k = _experts(c), _topk(c)
    if E:
        nd = min(c.get("first_k_dense_replace", 0), L)        # 前几层不换专家（DeepSeek / Kimi）
        hdense = c.get("intermediate_size")
        if nd and hdense:
            total += nd * 3 * d * hdense
        he = c.get("moe_intermediate_size") or c.get("intermediate_size")
        total += (L - nd) * (E * 3 * d * he + d * E)          # 全部专家 + 路由器
        hs = c.get("shared_expert_intermediate_size")         # 一个共享专家（Qwen3.5 / Qwen3-Next）
        if hs:
            total += (L - nd) * 3 * d * hs
        else:
            total += (L - nd) * c.get("n_shared_experts", 0) * 3 * d * he
        active = total - (L - nd) * (E - k) * 3 * d * he      # 没被选中的专家不参与这次前向
    else:
        total += L * 3 * d * c["intermediate_size"]
        active = total
    # ANCHOR_END: moe_active
    return {"total": total, "active": active,
            # 减掉一个 Vd：数值上等于减去词嵌入或减去输出层（非共享时各一份）
            "active_no_vd": active - (0 if tie else V * d),
            "active_no_two": active - (0 if tie else 2 * V * d),
            "layers": L, "d": d, "heads": c["num_attention_heads"],
            "kv_heads": c.get("num_key_value_heads", c["num_attention_heads"]),
            "experts": E, "topk": k, "ctx": c["max_position_embeddings"],
            "dense": E == 0, "mla": bool(c.get("kv_lora_rank")),
            "hybrid": n_lin > 0}
# ANCHOR_END: params


def bill(c):
    """一个模型的账：嵌入、注意力、前馈/专家、归一化、输出各多少。用来解释表里的总数。"""
    d, V = c["hidden_size"], c["vocab_size"]
    L = c["num_hidden_layers"]
    tie = c.get("tie_word_embeddings", False)
    n_lin, n_full = _linear_layers(c)
    attn = n_full * layer_params(c, "full")
    if n_lin:
        attn += n_lin * layer_params(c, "linear")
    E = _experts(c)
    if E:
        nd = min(c.get("first_k_dense_replace", 0), L)
        he = c.get("moe_intermediate_size") or c.get("intermediate_size")
        ff = nd * 3 * d * c.get("intermediate_size", 0) + (L - nd) * (E * 3 * d * he + d * E)
        ff += (L - nd) * (3 * d * c["shared_expert_intermediate_size"]
                          if c.get("shared_expert_intermediate_size")
                          else c.get("n_shared_experts", 0) * 3 * d * he)
    else:
        ff = L * 3 * d * c["intermediate_size"]
    return {"嵌入": V * d, "注意力": attn, "前馈": ff, "归一化": (L * 2 + 1) * d,
            "输出": 0 if tie else V * d}
