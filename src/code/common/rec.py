"""录制器：把要在页面上回放的数据写进 <示例>.rec.json。格式见 notes/viz.md。

    rec = Rec(__file__)
    rec.curve("loss", "验证集损失", series=[...], x={"label": "步数"}, y={"label": "损失"})
    rec.save()
"""
import json
import math
from pathlib import Path

from .paths import CODE

MAX_BYTES = 300_000


def _round(v):
    """浮点数保留 4 位有效数字；张量、numpy 数组先转成 Python 列表。"""
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            raise ValueError("录制的数据里有 NaN 或 inf")
        return float(f"{v:.4g}")
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    return v


class Rec:
    def __init__(self, example_file):
        path = Path(example_file).resolve()
        self.path = path.with_suffix(".rec.json")
        self.example = path.relative_to(CODE).with_suffix("").as_posix()
        self.views = {}

    def _add(self, name, kind, title, note, **fields):
        if name in self.views:
            raise ValueError(f"视图 {name} 录了两次")
        view = {"kind": kind, "title": title}
        if note:
            view["note"] = note
        view.update({k: v for k, v in fields.items() if v is not None})
        self.views[name] = _round(view)
        return self.views[name]

    def heat(self, name, title, samples, row_label=None, col_label=None, slices=None,
             range=None, diverging=None, play=None, note=None, samples_label=None, slices_label=None):
        """samples: [{"name", "rows", "cols", "values"}]，有 slices 时 values 是 [切片][行][列]。"""
        for s in samples:
            mats = s["values"] if slices else [s["values"]]
            for m in mats:
                if len(m) != len(s["rows"]) or any(len(r) != len(s["cols"]) for r in m):
                    raise ValueError(f"heat {name}/{s['name']}: values 的形状和 rows/cols 不一致")
        return self._add(name, "heat", title, note, rowLabel=row_label, colLabel=col_label,
                         slices=slices, range=range, diverging=diverging, play=play, samples=samples,
                         samplesLabel=samples_label, slicesLabel=slices_label)

    def curve(self, name, title, series, x=None, y=None, marks=None, note=None):
        """series: [{"name", "x": [...], "y": [...]}]。"""
        for s in series:
            if len(s["x"]) != len(s["y"]):
                raise ValueError(f"curve {name}/{s['name']}: x 和 y 不等长")
        return self._add(name, "curve", title, note, x=x, y=y, series=series, marks=marks)

    def bar(self, name, title, categories, series, y=None, horizontal=None, note=None):
        for s in series:
            if len(s["values"]) != len(categories):
                raise ValueError(f"bar {name}/{s['name']}: values 和 categories 不等长")
        return self._add(name, "bar", title, note, categories=categories, series=series,
                         y=y, horizontal=horizontal)

    def gen(self, name, title, prompt, steps, src=None, sampling=None, note=None, src_label=None):
        """steps: [{"cands": [[字, 概率], ...], "chosen": 字, "attn": [...]?}]，sampling 时用 "logits"。"""
        return self._add(name, "gen", title, note, prompt=prompt, src=src, steps=steps, sampling=sampling,
                         srcLabel=src_label)

    def strip(self, name, title, tokens, tracks, note=None):
        for t in tracks:
            vals = t.get("values", t.get("cats"))
            if len(vals) != len(tokens):
                raise ValueError(f"strip {name}/{t['name']}: 轨道长度和 tokens 不一致")
        return self._add(name, "strip", title, note, tokens=tokens, tracks=tracks)

    def tokens(self, name, title, samples, note=None):
        return self._add(name, "tokens", title, note, samples=samples)

    def hist(self, name, title, edges, series, x=None, y=None, marks=None, note=None):
        for s in series:
            if len(s["counts"]) != len(edges) - 1:
                raise ValueError(f"hist {name}/{s['name']}: edges 应比 counts 多一个")
        return self._add(name, "hist", title, note, edges=edges, series=series, x=x, y=y, marks=marks)

    def scatter(self, name, title, points, groups=None, x=None, y=None, labels=None, note=None):
        """points: [{"x", "y", "label", "group"?, "show"?}]；labels: "auto"/"all"/"none"。"""
        if groups:
            bad = [p for p in points if p.get("group") not in groups]
            if bad:
                raise ValueError(f"scatter {name}: 点的 group 不在 groups 里：{bad[0]}")
        return self._add(name, "scatter", title, note, points=points, groups=groups, x=x, y=y, labels=labels)

    def table(self, name, title, columns, rows, align=None, note=None):
        for r in rows:
            if len(r) != len(columns):
                raise ValueError(f"table {name}: 每行的格数要和 columns 一样")
        return self._add(name, "table", title, note, columns=columns, rows=rows, align=align)

    def save(self):
        data = {"version": 1, "example": self.example, "views": self.views}
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if len(text.encode()) > MAX_BYTES:
            raise ValueError(f"{self.path.name} 有 {len(text.encode())} 字节，超过 {MAX_BYTES}：少录一些")
        self.path.write_text(text, encoding="utf-8")
