# needs: ch12/12_1_train
"""数诗 GPT base 的参数：按嵌入、注意力、前馈、归一化、输出层分组。"""
from common.fmt import table
from common.gpt import load, param_breakdown
from common.paths import ckpt
from common.poems import vocab
from common.rec import Rec
from common.train import count_params, device, fmt_count

PARTS = ["嵌入", "注意力", "前馈", "归一化", "输出层"]

v, dev = vocab(), device()
model, data = load(ckpt("poem_gpt/base.pt"), device=dev)
model.eval()
parts = param_breakdown(model)
total = count_params(model)
rows = []
for name in PARTS:
    n = parts.get(name, 0)
    rows.append([name, fmt_count(n), f"{100 * n / total:.1f}%"])

print(f"诗 GPT base：第 {data.get('step')} 步，验证损失 {data.get('val'):.3f}，"
      f"共 {total:,} 参数")
print(table(["部件", "参数", "占比"], rows))
print(f"输出层和字嵌入共用同一张表（tie=True），只算在嵌入里，所以是 0。")
print(f"字嵌入 {len(v)}×{model.cfg.d} = {len(v) * model.cfg.d:,}，"
      f"位置嵌入 {model.cfg.ctx}×{model.cfg.d} = {model.cfg.ctx * model.cfg.d:,}")
final_norm = sum(p.numel() for n, p in model.named_parameters() if n.startswith("norm."))
block_total = parts["注意力"] + parts["前馈"] + parts["归一化"] - final_norm
per_block = block_total // model.cfg.n_layer
print(f"6 层块共 {block_total:,}，平均一层 {per_block:,}")
print(f"归一化共 {parts['归一化'] // 768} 个（6 层块 12 个 + 输出前 1 个），共 {parts['归一化']:,} 参数")
print(f"嵌入占 {100 * parts['嵌入'] / total:.1f}%，前馈占 {100 * parts['前馈'] / total:.1f}%，"
      f"注意力占 {100 * parts['注意力'] / total:.1f}%")

rec = Rec(__file__)
rec.table("table", "诗 GPT 的参数按部件分", ["部件", "参数", "占比"], rows,
          align=["l", "r", "r"],
          note="13M 的模型：字嵌入和输出层共用一张表，前馈占了超过一半")
rec.save()
