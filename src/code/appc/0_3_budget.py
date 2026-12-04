"""测量不同视图、不同数组规模的 JSON 字节数，对比取整前后并摸清 300 KB 预算。"""
import json

import torch

from common.fmt import fmt_bytes, pct, table
from common.rec import MAX_BYTES, Rec, _round
from common.train import seed_all

seed_all(0)


def json_bytes(obj, rounded=True):
    payload = _round(obj) if rounded else obj
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def make_heat(n_rows, n_cols, n_slices=None):
    rows = [f"r{i}" for i in range(n_rows)]
    cols = [f"c{j}" for j in range(n_cols)]
    if n_slices is None:
        vals = torch.softmax(torch.randn(n_rows, n_cols), dim=-1).tolist()
        return {"kind": "heat", "title": "h", "samples": [{"name": "s0", "rows": rows, "cols": cols, "values": vals}]}
    vals = torch.softmax(torch.randn(n_slices, n_rows, n_cols), dim=-1).tolist()
    return {"kind": "heat", "title": "h", "slices": [f"s{k}" for k in range(n_slices)],
            "samples": [{"name": "s0", "rows": rows, "cols": cols, "values": vals}]}


def make_strip(n_tok, n_tracks):
    toks = ["月"] * n_tok
    tracks = [{"name": f"t{k}", "values": torch.tanh(torch.randn(n_tok)).tolist()} for k in range(n_tracks)]
    return {"kind": "strip", "title": "s", "tokens": toks, "tracks": tracks}


def make_curve(n_series, n_pts):
    xs = list(range(n_pts))
    series = [{"name": f"c{k}", "x": xs, "y": (torch.rand(n_pts) * 5 + 1).tolist()} for k in range(n_series)]
    return {"kind": "curve", "title": "c", "x": {"label": "x"}, "y": {"label": "y"}, "series": series}


def make_gen(n_steps, top_k, sampling=False):
    steps = []
    for _ in range(n_steps):
        if sampling:
            pairs = [[f"字", float(v)] for v in (torch.randn(top_k) * 3).tolist()]
            steps.append({"logits": pairs, "chosen": "字"})
        else:
            probs = torch.softmax(torch.randn(top_k), dim=0).tolist()
            steps.append({"cands": [[f"字", p] for p in probs], "chosen": "字"})
    return {"kind": "gen", "title": "g", "prompt": ["床", "前"], "steps": steps, "sampling": sampling}


def make_scatter(n_pts):
    xs = torch.randn(n_pts).tolist()
    ys = torch.randn(n_pts).tolist()
    pts = [{"x": x, "y": y, "label": "字"} for x, y in zip(xs, ys)]
    return {"kind": "scatter", "title": "sc", "x": {"label": "x"}, "y": {"label": "y"}, "points": pts}


# 1. 全量张量 vs 单样本切片
full_elems = 64 * 128 * 384
full_bf16 = full_elems * 2
one_sample = torch.randn(128, 384).tolist()
one_sample_r = json_bytes(one_sample, rounded=True)
one_sample_raw = json_bytes(one_sample, rounded=False)
print(f"整批隐状态 [64, 128, 384]：bf16 二进制 {fmt_bytes(full_bf16)}（{full_elems:,} 个数）")
print(f"只取 1 个样本 [128, 384]：4 位有效数字 JSON {fmt_bytes(one_sample_r)}，原始 float64 {fmt_bytes(one_sample_raw)}")

# 2. 按视图类型分别测量常见规模与结构上限
specs = [
    ("heat",    "16×16（1 切片）",    16 * 16,      make_heat(16, 16)),
    ("heat",    "32×32（1 切片）",    32 * 32,      make_heat(32, 32)),
    ("heat",    "64×64（1 切片）",    64 * 64,      make_heat(64, 64)),
    ("heat",    "64×64×8 切片",       64 * 64 * 8,  make_heat(64, 64, 8)),
    ("heat",    "64×64×16 切片（上限）", 64 * 64 * 16, make_heat(64, 64, 16)),
    ("strip",   "200 字×2 轨",        400,          make_strip(200, 2)),
    ("strip",   "1500 字×1 轨",       1500,         make_strip(1500, 1)),
    ("strip",   "1500 字×12 轨（上限）", 18000,        make_strip(1500, 12)),
    ("curve",   "2 线×50 点",         100,          make_curve(2, 50)),
    ("curve",   "8 线×2000 点（上限）", 16000,        make_curve(8, 2000)),
    ("gen",     "16 步×top-10",       160,          make_gen(16, 10, False)),
    ("gen",     "32 步×top-50 logits", 1600,         make_gen(32, 50, True)),
    ("scatter", "300 点",             300,          make_scatter(300)),
    ("scatter", "3000 点（上限）",     3000,         make_scatter(3000)),
]

# 找出 64×64 heat 在 300,000 字节内最多能塞几个切片
max_heat_slices = 0
for k in range(1, 17):
    if json_bytes(make_heat(64, 64, k), rounded=True) <= MAX_BYTES:
        max_heat_slices = k
print(f"64×64 热力图在 {MAX_BYTES} 字节内最多装下 {max_heat_slices} 个切片（结构上限是 16）")
print()

rows = []
for kind, desc, elems, obj in specs:
    br = json_bytes(obj, rounded=True)
    braw = json_bytes(obj, rounded=False)
    flag = "超限" if br > MAX_BYTES else "通过"
    rows.append([kind, desc, elems, fmt_bytes(br), fmt_bytes(braw), pct(br / MAX_BYTES), flag])

cols = ["视图", "规模", "元素数", "4位取整", "原始float64", "占上限", "结果"]
align = ["l", "l", "r", "r", "r", "r", "l"]
print(table(cols, rows, align=align))

# 柱状图：挑出每种视图偏大的代表配置，比较 4 位取整与原始 float64（单位 KB，按 1024）
bar_picks = [
    ("heat 64×64×1",   specs[2][3]),
    ("heat 64×64×8",   specs[3][3]),
    ("strip 1500×12",  specs[7][3]),
    ("curve 8×2000",   specs[9][3]),
    ("scatter 3000",   specs[13][3]),
    ("gen 32×top-50",  specs[11][3]),
]
cats = [label for label, _ in bar_picks]
kb_rounded = [json_bytes(obj, True) / 1024 for _, obj in bar_picks]
kb_raw = [json_bytes(obj, False) / 1024 for _, obj in bar_picks]

rec = Rec(__file__)
rec.table("budget", "各视图在不同规模下的 JSON 大小", cols, rows, align=align,
          note="Rec 紧凑 JSON 实测；占比按 Rec 300,000 字节上限算（1 KB = 1024 B）")
rec.bar("bytes", "取整前后各视图的 JSON 大小（KB）", cats,
        [{"name": "4 位有效数字", "values": kb_rounded},
         {"name": "原始 float64", "values": kb_raw}],
        y={"label": "文件大小（KB）", "unit": "KB", "min": 0}, horizontal=True,
        note="随机合成数据，固定种子 0；1 KB = 1024 字节")
rec.save()
