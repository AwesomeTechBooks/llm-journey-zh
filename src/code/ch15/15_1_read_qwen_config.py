"""读 Qwen3-0.6B 的 config.json 并逐字段映射到 GPTConfig，按部件对比 Qwen3 与诗 GPT 的参数占比。"""
import json
from pathlib import Path

from common.fmt import pct, table
from common.gpt import GPTConfig, build, param_breakdown
from common.hf import load, params_by_part
from common.paths import model_path
from common.poems import vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count

dev = device()
v = vocab()

# 1. 读真实 config.json，并加载模型核对张量形状和部件参数
cfg_path = Path(model_path("Qwen3-0.6B")) / "config.json"
qcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
_, qwen = load("Qwen3-0.6B", device=dev)
q_parts = params_by_part(qwen)
q_total = count_params(qwen)

# 2. 按第 12 章配置构造诗 GPT（不训练，只数参数）
pcfg = GPTConfig(vocab=len(v), ctx=128, n_layer=6, n_head=6, d=384)
poem = build(pcfg)
p_parts = param_breakdown(poem)
p_total = count_params(poem)

# ANCHOR: config_map
config_rows = [
    ["num_hidden_layers", str(qcfg["num_hidden_layers"]), str(pcfg.n_layer), "n_layer"],
    ["hidden_size", str(qcfg["hidden_size"]), str(pcfg.d), "d"],
    ["num_attention_heads", str(qcfg["num_attention_heads"]), str(pcfg.n_head), "n_head"],
    ["num_key_value_heads", str(qcfg["num_key_value_heads"]), str(pcfg.n_kv_head), "n_kv_head"],
    ["head_dim", str(qcfg["head_dim"]), str(pcfg.d // pcfg.n_head), "d // n_head"],
    ["intermediate_size", str(qcfg["intermediate_size"]), str(int(pcfg.mlp_mult * pcfg.d)), "mlp_mult * d"],
    ["hidden_act", f"{qcfg['hidden_act']} (SwiGLU)", pcfg.mlp, "mlp"],
    ["rms_norm_eps", f"RMSNorm ({qcfg['rms_norm_eps']})", "LayerNorm", "norm"],
    ["attention_bias", str(qcfg["attention_bias"]), str(pcfg.bias), "bias"],
    ["rope_theta", f"RoPE ({qcfg['rope_theta']:g})", pcfg.pos, "pos / rope_base"],
    ["tie_word_embeddings", str(qcfg["tie_word_embeddings"]), str(pcfg.tie), "tie"],
    ["vocab_size", str(qcfg["vocab_size"]), str(pcfg.vocab), "vocab"],
    ["max_position_embeddings", str(qcfg["max_position_embeddings"]), str(pcfg.ctx), "ctx"],
]
# ANCHOR_END: config_map

print(f"Qwen3-0.6B config.json 共 {len(qcfg)} 个字段")
print(table(["config.json 字段", "Qwen3-0.6B", "诗 GPT (第12章)", "GPTConfig 开关"],
            config_rows, align=["l", "r", "r", "l"]))

# 核对真实层里的关键形状（head_dim × n_head != hidden_size，以及 QK-Norm）
attn0 = qwen.model.layers[0].self_attn
q_tied = qwen.lm_head.weight is qwen.model.embed_tokens.weight
print(f"\n第 0 层注意力权重形状：q_proj {tuple(attn0.q_proj.weight.shape)}，"
      f"k_proj {tuple(attn0.k_proj.weight.shape)}，o_proj {tuple(attn0.o_proj.weight.shape)}")
print(f"QK-Norm 权重形状：q_norm {tuple(attn0.q_norm.weight.shape)}，"
      f"k_norm {tuple(attn0.k_norm.weight.shape)}；词嵌入与输出层共享：{q_tied}")

PARTS = ["嵌入", "注意力", "前馈", "归一化", "输出层"]
part_rows = []
for name in PARTS:
    qn, pn = q_parts.get(name, 0), p_parts.get(name, 0)
    part_rows.append([name, fmt_count(qn), pct(qn / q_total), fmt_count(pn), pct(pn / p_total)])
part_rows.append(["合计", fmt_count(q_total), "100.0%", fmt_count(p_total), "100.0%"])

print(f"\n精确总参数：Qwen3-0.6B = {q_total:,}，诗 GPT = {p_total:,}")
print(table(["部件", "Qwen3 参数", "Qwen3 占比", "诗 GPT 参数", "诗 GPT 占比"], part_rows))
print(f"Qwen3 词嵌入：{qcfg['vocab_size']}×{qcfg['hidden_size']} = "
      f"{qcfg['vocab_size'] * qcfg['hidden_size']:,}（{pct(q_parts['嵌入'] / q_total)}）")
print(f"诗 GPT 字嵌入：{pcfg.vocab}×{pcfg.d} = {pcfg.vocab * pcfg.d:,}，"
      f"位置嵌入：{pcfg.ctx}×{pcfg.d} = {pcfg.ctx * pcfg.d:,}")

BAR_PARTS = ["嵌入", "注意力", "前馈", "归一化"]
rec = Rec(__file__)
rec.table("config", "Qwen3-0.6B 配置字段与诗 GPT 的对应关系",
          ["config.json 字段", "Qwen3-0.6B", "诗 GPT (第12章)", "GPTConfig 对应"],
          config_rows, align=["l", "r", "r", "l"],
          note="直接读自本机 Qwen3-0.6B 的 config.json（共 26 个字段）；诗 GPT 采用第 12 章配置")
rec.bar("param_share", "Qwen3-0.6B 与诗 GPT 的参数占比", BAR_PARTS,
        [{"name": "Qwen3-0.6B", "values": [round(q_parts.get(k, 0) / q_total, 4) for k in BAR_PARTS]},
         {"name": "诗 GPT", "values": [round(p_parts.get(k, 0) / p_total, 4) for k in BAR_PARTS]}],
        y={"label": "参数占比", "unit": "%", "percent": True, "min": 0},
        note="两者均开启词嵌入共享（tie=True），输出层不额外计入参数；Qwen3 的 QK-Norm 计入归一化")
rec.save()
