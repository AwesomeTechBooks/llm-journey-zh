# timeout: 120
"""35.2 读 14 个开源模型的 config.json，按统一公式算总参数和激活参数，画 total-active 散点。"""
from ch35.config_zoo import CONFIGS, bill, params, read
from common.fmt import table
from common.rec import Rec

def fmt_b(x):
    """表里的 B 用 4 位有效数字写成字符串：rec 会把浮点数压到 4 位，1026.4 会变成 1026。"""
    return f"{x:.1f}" if x >= 100 else (f"{x:.2f}" if x >= 10 else f"{x:.3f}")


SHORT = {"OLMoE-1B-7B": "OLMoE", "Llama-3.1-8B": "Llama-8B", "Llama-3.1-70B": "Llama-70B",
         "Qwen3-30B-A3B": "Qwen3-30B", "Qwen3.5-35B-A3B": "Qwen3.5-35B",
         "Qwen3-Next-80B": "Qwen3-Next", "Qwen3-235B-A22B": "Qwen3-235B", "Mixtral-8x7B": "Mixtral"}
rows, points, lines = [], [], []
for name, fname, pub_total, pub_active in CONFIGS:
    c = read(fname)
    p = params(c)
    heads = f"{p['heads']}/{p['kv_heads']}" if not p["mla"] else f"{p['heads']}/MLA"
    experts = "—" if p["dense"] else f"{p['experts']}/{p['topk']}"
    rows.append([name, p["layers"], p["d"], heads, experts,
                 fmt_b(p["total"] / 1e9), fmt_b(p["active"] / 1e9), f"{p['ctx'] / 1024:.0f}K"])
    points.append({"x": p["total"] / 1e9, "y": p["active"] / 1e9, "label": SHORT.get(name, name),
                   "group": "dense" if p["dense"] else "MoE"})
    lines.append((name, p["total"] / 1e9, pub_total, p["active"] / 1e9, p["active_no_vd"] / 1e9,
                  p["active_no_two"] / 1e9, pub_active))

print("14 个 config，按结构算参数（文本主干，不含多 token 预测层和视觉编码器）：")
print(table(["模型", "层", "d", "头/KV", "专家", "总/B", "激活/B", "上下文"], rows,
            align=["l", "r", "r", "c", "c", "r", "r", "r"]))

# 和公开数字对：总参数的偏差用百分比，激活参数的两种口径分别列出
dev = sorted(lines, key=lambda x: abs(x[1] / x[2] - 1))
print(f"\n总参数最接近公开数字的三个："
      + "；".join(f"{n} {fmt_b(t)}B vs {pub:g}B" for n, t, pub, *_ in dev[:3]))
print(f"偏差最大的两个："
      + "；".join(f"{n} {fmt_b(t)}B vs {pub:g}B（{100 * (t / pub - 1):+.1f}%）"
                  for n, t, pub, *_ in dev[-2:]))

c = read("Qwen_Qwen3-30B-A3B.json")
b, p = bill(c), params(c)
print("\nQwen3-30B-A3B 的账（M）：" + "  ".join(f"{k} {v / 1e6:.1f}" for k, v in b.items()))
print(f"  总参数 {p['total'] / 1e9:.2f}B；激活 = 总参数 - (128-8) 个没选中的专家"
      f" = {p['active'] / 1e9:.2f}B（含输出层）")

mla = read("deepseek-ai_DeepSeek-V3.json")
cache = mla["kv_lora_rank"] + mla["qk_rope_head_dim"]
print(f"DeepSeek-V3 的 MLA：kv_lora_rank {mla['kv_lora_rank']} + qk_rope_head_dim "
      f"{mla['qk_rope_head_dim']} = {cache} 个数/层/token（MHA 128 头 × 128 维要 32768 个）")

print("\n激活参数的口径（B）：表里含词嵌入和输出层；名字里的数可能减掉一个或两个 Vd")
moes = [x for x in lines if x[6] is not None]
arows = []
for n, total, pub, a, ah, a2, pa in moes:
    arows.append([n, a, ah, a2, f"{pa:g}"])
print(table(["模型", "含两层", "减一个 Vd", "减两个 Vd", "名字"], arows,
            align=["l", "r", "r", "r", "r"]))
print("gpt-oss 模型卡的原话：Unembedding parameters are counted towards active, but not embeddings.")

rec = Rec(__file__)
rec.table("zoo", "14 个开源模型的结构与参数量（从 config 算）",
          ["模型", "层", "d", "头/KV", "专家", "总/B", "激活/B", "上下文"], rows,
          align=["l", "r", "r", "c", "c", "r", "r", "r"],
          note="config 快照读自各模型仓库；文本主干，不含多 token 预测（MTP）层和视觉编码器")
rec.scatter("params", "总参数与激活参数（双对数）", points, groups=["dense", "MoE"],
            x={"label": "总参数（B）", "log": True}, y={"label": "激活参数（B）", "log": True},
            note="同一批 config；对角线上的点是 dense，MoE 都在对角线下方")
rec.save()
