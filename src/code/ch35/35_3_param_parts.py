# timeout: 300
"""35.3 真正加载本机的三个模型，用 hf.params_by_part 按部件数参数，和 config 估算对照。"""
import gc

import torch

from ch35.config_zoo import LOCAL, params, read
from common import hf
from common.fmt import table
from common.rec import Rec
from common.train import count_params, device, seed_all

seed_all(0)
dev = device()
rows, shares, extra, diffs = [], [], "", []
for display, name, cfg_file in LOCAL:
    _, model = hf.load(name, dtype=torch.bfloat16, device=dev)
    total = count_params(model)
    parts = hf.params_by_part(model)
    pcfg = params(read(cfg_file))
    est = pcfg["total"]
    diff = 100 * (total / est - 1)
    diffs.append(diff)
    rows.append([display, f"{total / 1e6:.1f}", f"{est / 1e6:.1f}", f"{diff:.1f}",
                 f"{parts.get('嵌入', 0) / 1e6:.1f}", f"{parts.get('注意力', 0) / 1e6:.1f}",
                 f"{parts.get('前馈', 0) / 1e6:.1f}", f"{parts.get('归一化', 0) / 1e6:.2f}",
                 f"{parts.get('输出层', 0) / 1e6:.1f}"])
    shares.append([parts.get(k, 0) / total for k in ("嵌入", "注意力", "前馈", "归一化")])
    if display.startswith("Granite"):
        # 精确公式：前馈里只有 8/32 个专家参与，路由器和其余部分照算
        active = pcfg["active"]
        extra = f"Granite 按 8/32 个专家加路由器算，激活参数 {active / 1e6:.1f}M（名字里的 A400M）"
    del model
    gc.collect()
    torch.cuda.empty_cache()

print("三个本机模型，按部件数参数（M）：")
print(table(["模型", "实测", "config", "差%", "嵌入", "注意力", "前馈", "归一化", "输出"], rows,
            align=["l", "r", "r", "r", "r", "r", "r", "r", "r"]))
print(f"\nconfig 估算和实测的最大差：{max(abs(d) for d in diffs):.1f}%")
print(extra)

rec = Rec(__file__)
rec.table("parts", "三个本机模型的参数按部件拆开",
          ["模型", "实测", "config", "差%", "嵌入", "注意力", "前馈", "归一化", "输出"], rows,
          align=["l", "r", "r", "r", "r", "r", "r", "r", "r"],
          note="真实加载后按 hf.params_by_part 数；单位 M，config 一列是用 35.2 的公式从 config 算的")
rec.bar("share", "三个本机模型的参数都花在哪",
        [d for d, _, _ in LOCAL],
        [{"name": "嵌入", "values": [s[0] for s in shares]},
         {"name": "注意力", "values": [s[1] for s in shares]},
         {"name": "前馈（专家加路由）", "values": [s[2] for s in shares]}],
        y={"label": "占总参数的比例", "unit": "%", "percent": True, "min": 0},
        note="归一化不到 0.1%，输出层三个模型都共享，图中不单列；数值见上表")
rec.save()
