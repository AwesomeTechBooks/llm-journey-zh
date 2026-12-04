# timeout: 300
# expect: 596.0M
"""B.1：读 Qwen3-0.6B 的 config，数参数、算 FLOPs，再和 params_by_part 对账。"""
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from common.fmt import table
from common.hf import params_by_part
from common.rec import Rec
from common.train import fmt_count
from estimator import (QWEN_CONFIG, fmt_flops, load_qwen_config, qwen_matmul_params,
                       qwen_parts)

cfg = load_qwen_config()
d = cfg["hidden_size"]
n_layer = cfg["num_hidden_layers"]
vocab_size = cfg["vocab_size"]
parts = qwen_parts(cfg)
total = sum(parts.values())
nonemb = total - parts["嵌入"]
n_matmul = qwen_matmul_params(parts, cfg)
tokens = 1e12

# 按 config 在 meta 设备上搭出同名模型，拿到和真实权重一样的参数形状；不读 1.5 GB 权重
config = AutoConfig.from_pretrained(QWEN_CONFIG)
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(config)
actual = params_by_part(model)
actual["合计"] = sum(actual.values())

print(f"Qwen3-0.6B：{n_layer} 层，d={d}，{cfg['num_attention_heads']} 个查询头 / "
      f"{cfg['num_key_value_heads']} 个 KV 头，ffn={cfg['intermediate_size']}，词表 {vocab_size:,}")
print("按 config 在 meta 设备上搭出参数骨架，不加载权重")

rows = [
    ["嵌入", "V·d", fmt_count(parts["嵌入"]), fmt_count(actual["嵌入"])],
    ["注意力", "L·(2d·q_dim + 2d·kv_dim)", fmt_count(parts["注意力"]), fmt_count(actual["注意力"])],
    ["前馈", "L·3·d·ffn", fmt_count(parts["前馈"]), fmt_count(actual["前馈"])],
    ["归一化", "2Ld + 2L·hd + d", fmt_count(parts["归一化"]), fmt_count(actual["归一化"])],
    ["输出层", "与嵌入共享" if cfg.get("tie_word_embeddings") else "V·d",
     fmt_count(parts["输出层"]), fmt_count(actual.get("输出层", 0))],
    ["合计", "", fmt_count(total), fmt_count(actual["合计"])],
    ["非嵌入", "合计 − 嵌入", fmt_count(nonemb), "—"],
    ["每 token 前向", "2 × 矩阵乘参数", fmt_flops(2 * n_matmul) + " FLOPs", "—"],
    ["每 token 训练", "6 × 矩阵乘参数", fmt_flops(6 * n_matmul) + " FLOPs", "—"],
    ["1T token 算力", "6 × 矩阵乘参数 × 1T", fmt_flops(6 * n_matmul * tokens) + " FLOPs", "—"],
    ["1T token（非嵌入）", "6 × 非嵌入 × 1T", fmt_flops(6 * nonemb * tokens) + " FLOPs", "—"],
]
header = ["项目", "公式", "计算", "实测"]
print(table(header, rows, align=["l", "l", "r", "r"]))
print(f"逐项最大差：{max(abs(parts[k] - actual.get(k, 0)) for k in parts)} 个参数")
print(f"按 0.6B × 6 × 1T 算是 {fmt_flops(0.6e9 * 6 * tokens)}；"
      f"6ND 用非嵌入 N 算是 {fmt_flops(6 * nonemb * tokens)}")
q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
ratio = n_layer * 4096 * q_dim / n_matmul
print(f"T=4096 时，注意力矩阵 QKᵀ 和 AV 再加约 {ratio * 100:.0f}% 的 6N")

rec = Rec(__file__)
rec.table(
    "calc",
    "Qwen3-0.6B 的参数量和训练算力",
    header,
    rows,
    align=["l", "l", "r", "r"],
    note="前七行是参数量，后四行是 FLOPs；1T token，矩阵乘参数 = 非嵌入 + 输出层",
)
rec.save()
