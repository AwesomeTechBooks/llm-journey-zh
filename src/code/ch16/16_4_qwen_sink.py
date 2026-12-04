"""真实模型 Qwen3-0.6B 的 attention sink：统计 28 层 × 16 头给第 0 个 token 的注意力份额。"""
import torch

from common import fmt, hf, poems, train
from common.rec import Rec

SEQ_LEN = 1024
Q_START = 768       # 仅在后 256 个查询位置统计，确保第 0/1/2/512/t-1/t 都处于因果可见范围内

dev = train.device()
tok, model = hf.load("Qwen3-0.6B", dtype=torch.bfloat16, device=dev, attn_implementation="eager")

# 用测试集唐诗拼出正好 1024 个 token（不加特殊起始符）
text = "\n".join(p["text"] for p in poems.load_poems("test")[:120])
ids_list = tok(text, add_special_tokens=False)["input_ids"][:SEQ_LEN]
assert len(ids_list) == SEQ_LEN
ids = torch.tensor([ids_list], device=dev)

n_layers = model.config.num_hidden_layers
n_heads = model.config.num_attention_heads
bytes_bf16 = n_layers * n_heads * SEQ_LEN * SEQ_LEN * 2
bytes_fp32 = n_layers * n_heads * SEQ_LEN * SEQ_LEN * 4

# ANCHOR: hook_sink
sink_mat = []
pos_sums = {k: 0.0 for k in ("pos0", "pos1", "pos2", "pos512", "prev", "self")}
q_idx = torch.arange(Q_START, SEQ_LEN, device=dev)


def make_hook():
    def hook(_module, _inp, output):
        if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
            return output
        w = output[1][0].float()                        # [H, T, T]
        sub = w[:, Q_START:, :]                         # [H, 256, T]
        sink_mat.append(sub[:, :, 0].mean(dim=-1).cpu().tolist())
        pos_sums["pos0"] += float(sub[:, :, 0].mean())
        pos_sums["pos1"] += float(sub[:, :, 1].mean())
        pos_sums["pos2"] += float(sub[:, :, 2].mean())
        pos_sums["pos512"] += float(sub[:, :, 512].mean())
        pos_sums["prev"] += float(w[:, q_idx, q_idx - 1].mean())
        pos_sums["self"] += float(w[:, q_idx, q_idx].mean())
        return (output[0], None) + output[2:]           # 统计完立即释放本层注意力张量
    return hook
# ANCHOR_END: hook_sink


handles = [layer.self_attn.register_forward_hook(make_hook()) for layer in model.model.layers]
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    out = model(ids, output_attentions=True, use_cache=False)
for h in handles:
    h.remove()
peak_gb = torch.cuda.max_memory_allocated() / 1024**3

# 兜底：若 hook 未拦截到注意力权重，从 out.attentions 读取
if len(sink_mat) != n_layers and getattr(out, "attentions", None):
    sink_mat.clear()
    for k in pos_sums:
        pos_sums[k] = 0.0
    for attn in out.attentions:
        w = attn[0].float()
        sub = w[:, Q_START:, :]
        sink_mat.append(sub[:, :, 0].mean(dim=-1).cpu().tolist())
        pos_sums["pos0"] += float(sub[:, :, 0].mean())
        pos_sums["pos1"] += float(sub[:, :, 1].mean())
        pos_sums["pos2"] += float(sub[:, :, 2].mean())
        pos_sums["pos512"] += float(sub[:, :, 512].mean())
        pos_sums["prev"] += float(w[:, q_idx, q_idx - 1].mean())
        pos_sums["self"] += float(w[:, q_idx, q_idx].mean())

assert len(sink_mat) == n_layers, f"只收集到 {len(sink_mat)} 层注意力，期望 {n_layers}"

flat = [v for row in sink_mat for v in row]
n_total = len(flat)
mean_sink = sum(flat) / n_total
gt20 = sum(v >= 0.2 for v in flat)
gt50 = sum(v >= 0.5 for v in flat)
max_v = max(flat)
max_idx = flat.index(max_v)
max_l, max_h = divmod(max_idx, n_heads)
layer_means = [sum(row) / n_heads for row in sink_mat]

first5 = [tok.decode([i]) for i in ids_list[:5]]
print(f"模型：Qwen3-0.6B（{n_layers} 层 × {n_heads} 头，共 {n_total} 个头），序列长度 {SEQ_LEN}")
print(f"前 5 个 token：{first5}（第 0 个不是特殊起始符）")
print(f"全层注意力张量理论大小：bf16 {fmt.fmt_bytes(bytes_bf16)}，fp32 {fmt.fmt_bytes(bytes_fp32)}；逐层 hook 峰值显存：{peak_gb:.2f} GB")
print(f"第 0 token 份额（查询 {Q_START}–{SEQ_LEN - 1}）：均值 {fmt.pct(mean_sink)}，最大 {fmt.pct(max_v)}（L{max_l} H{max_h}）")
print(f"份额 ≥20% 的头：{gt20}/{n_total}（{fmt.pct(gt20 / n_total)}）；份额 ≥50% 的头：{gt50}/{n_total}（{fmt.pct(gt50 / n_total)}）")
print(f"按层均值：第 0 层 {fmt.pct(layer_means[0])}，第 1 层 {fmt.pct(layer_means[1])}，中段(L2–L25) {fmt.pct(sum(layer_means[2:26]) / 24)}，末层(L27) {fmt.pct(layer_means[-1])}")

comp_labels = ["第 0 个", "第 1 个", "第 2 个", "第 512 个", "前一个 (t-1)", "自己 (t)"]
comp_keys = ["pos0", "pos1", "pos2", "pos512", "prev", "self"]
comp_vals = [pos_sums[k] / n_layers for k in comp_keys]
print("\n不同键位置的平均注意力份额（全部 448 个头、查询 768–1023 平均）：")
print(fmt.table(["键位置", "平均注意力份额"], [[l, fmt.pct(v, 2)] for l, v in zip(comp_labels, comp_vals)]))

rec = Rec(__file__)
rec.heat("sink", "Qwen3 各层各头给第 0 个 token 的份额",
         [{"name": "1024 token 中文唐诗",
           "rows": [f"L{i}" for i in range(n_layers)],
           "cols": [f"H{j}" for j in range(n_heads)],
           "values": sink_mat}],
         row_label="层", col_label="注意力头", range=[0, 1],
         note=f"查询位置 {Q_START}–{SEQ_LEN - 1} 平均；全模型均值 {fmt.pct(mean_sink)}")
rec.bar("sink_compare", "不同键位置分到的平均注意力份额",
        comp_labels, [{"name": "448 个头平均", "values": comp_vals}],
        y={"label": "平均注意力份额", "percent": True, "min": 0},
        note=f"Qwen3-0.6B，长度 {SEQ_LEN}，统计查询位置 {Q_START}–{SEQ_LEN - 1}")
rec.save()
