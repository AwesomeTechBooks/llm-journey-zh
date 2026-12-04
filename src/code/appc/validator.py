"""录制文件（.rec.json）的独立校验器：检查版本、大小、NaN/inf 与各视图形状上限。"""
import json
import math
from pathlib import Path

MAX_PREPROC_BYTES = 300 * 1024
KINDS = {"heat", "curve", "bar", "gen", "strip", "tokens", "hist", "table", "scatter"}


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_finite(obj, where):
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"{where}: 含非法数值 {obj}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{where}[{i}]")


# ANCHOR: check_heat
def _check_heat(view, where):
    samples = view.get("samples")
    if not isinstance(samples, list) or not 1 <= len(samples) <= 12:
        raise ValueError(f"{where}: samples 须为 1–12 个样本")
    slices = view.get("slices")
    if slices is not None and (not isinstance(slices, list) or not 1 <= len(slices) <= 16):
        raise ValueError(f"{where}: slices 须为 1–16 个切片")
    for idx, s in enumerate(samples):
        rows, cols, vals = (s.get("rows"), s.get("cols"), s.get("values")) if isinstance(s, dict) else (None, None, None)
        if not (isinstance(rows, list) and 1 <= len(rows) <= 64 and isinstance(cols, list) and 1 <= len(cols) <= 64):
            raise ValueError(f"{where}/样本 {idx}: rows 与 cols 须各有 1–64 项")
        if slices is not None and (not isinstance(vals, list) or len(vals) != len(slices)):
            raise ValueError(f"{where}/样本 {idx}: values 切片数和 slices（{len(slices)}）不一致")
        for mat in (vals if slices is not None else [vals]):
            if not isinstance(mat, list) or len(mat) != len(rows):
                raise ValueError(f"{where}/样本 {idx}: values 行数和 rows（{len(rows)}）不一致")
            for r_i, row in enumerate(mat):
                if not isinstance(row, list) or len(row) != len(cols):
                    got = len(row) if isinstance(row, list) else type(row).__name__
                    raise ValueError(f"{where}/样本 {idx}: values[{r_i}] 长度（{got}）和 cols（{len(cols)}）不一致")
                if not all(_is_num(v) for v in row):
                    raise ValueError(f"{where}/样本 {idx}: values[{r_i}] 含非数值元素")
# ANCHOR_END: check_heat


def _check_view(name, view, where):
    if not isinstance(view, dict):
        raise ValueError(f"{where}: 视图须为 JSON 对象")
    kind = view.get("kind")
    if kind not in KINDS:
        raise ValueError(f"{where}: 未知视图类型 {kind!r}")
    title = view.get("title")
    if not isinstance(title, str) or not title.strip() or len(title) > 30:
        raise ValueError(f"{where}: title 须为 1–30 字的非空字符串")
    note = view.get("note")
    if note is not None and (not isinstance(note, str) or len(note) > 80):
        raise ValueError(f"{where}: note 超过 80 字")
    _check_finite(view, where)

    if kind == "heat":
        _check_heat(view, where)
    elif kind == "curve":
        if not isinstance(view.get("x"), dict) or not isinstance(view.get("y"), dict):
            raise ValueError(f"{where}: curve 须包含坐标轴对象 x 与 y")
        series = view.get("series")
        if not isinstance(series, list) or not 1 <= len(series) <= 8:
            raise ValueError(f"{where}: curve.series 须为 1–8 条线")
        for s in series:
            if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"].strip():
                raise ValueError(f"{where}: curve.series 每项须有非空 name")
            xs, ys = s.get("x"), s.get("y")
            if not isinstance(xs, list) or not 1 <= len(xs) <= 2000 or not isinstance(ys, list) or len(xs) != len(ys):
                raise ValueError(f"{where}/{s.get('name')}: x 与 y 须等长且为 1–2000 点")
            if not (all(_is_num(v) for v in xs) and all(_is_num(v) for v in ys)):
                raise ValueError(f"{where}/{s.get('name')}: x 与 y 须全部为有限数值")
    elif kind == "bar":
        cats, series = view.get("categories"), view.get("series")
        if not isinstance(cats, list) or not 1 <= len(cats) <= 24:
            raise ValueError(f"{where}: bar.categories 须为 1–24 项")
        if not isinstance(series, list) or not 1 <= len(series) <= 6:
            raise ValueError(f"{where}: bar.series 须为 1–6 个系列")
        for s in series:
            if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"].strip():
                raise ValueError(f"{where}: bar.series 每项须有非空 name")
            vals = s.get("values")
            if not isinstance(vals, list) or len(vals) != len(cats) or not all(_is_num(v) for v in vals):
                raise ValueError(f"{where}/{s.get('name')}: values 须与 categories 等长且全为有限数值")
    elif kind == "strip":
        tokens, tracks = view.get("tokens"), view.get("tracks")
        if not isinstance(tokens, list) or not 1 <= len(tokens) <= 1500:
            raise ValueError(f"{where}: strip.tokens 须为 1–1500 个")
        if not isinstance(tracks, list) or not 1 <= len(tracks) <= 12:
            raise ValueError(f"{where}: strip.tracks 须为 1–12 条")
        for t in tracks:
            if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"].strip():
                raise ValueError(f"{where}: strip.tracks 每项须有非空 name")
            has_vals, has_cats = t.get("values") is not None, t.get("cats") is not None
            if has_vals == has_cats:
                raise ValueError(f"{where}/{t.get('name')}: 须二选一提供 values 或 cats")
            if has_vals:
                vals = t["values"]
                if not isinstance(vals, list) or len(vals) != len(tokens) or not all(_is_num(v) for v in vals):
                    raise ValueError(f"{where}/{t.get('name')}: values 须与 tokens 等长且全为有限数值")
            else:
                cats, cat_names = t["cats"], t.get("catNames")
                if not isinstance(cat_names, list) or not 1 <= len(cat_names) <= 16:
                    raise ValueError(f"{where}/{t.get('name')}: catNames 须为 1–16 类")
                if not isinstance(cats, list) or len(cats) != len(tokens):
                    raise ValueError(f"{where}/{t.get('name')}: cats 长度和 tokens 不一致")
                if any(not isinstance(c, int) or isinstance(c, bool) or not 0 <= c < len(cat_names) for c in cats):
                    raise ValueError(f"{where}/{t.get('name')}: cats 元素须为合法类别下标")
    elif kind == "gen":
        steps = view.get("steps")
        if not isinstance(view.get("prompt"), list) or not view["prompt"] or not isinstance(steps, list) or not steps:
            raise ValueError(f"{where}: gen 须有非空 prompt 与 steps")
        sampling = bool(view.get("sampling", False))
        src = view.get("src")
        for i, st in enumerate(steps):
            if not isinstance(st, dict) or not isinstance(st.get("chosen"), str):
                raise ValueError(f"{where}/steps[{i}]: 须为对象且含字符串 chosen")
            key, hi = ("logits", 50) if sampling else ("cands", 20)
            items = st.get(key)
            if not isinstance(items, list) or not 1 <= len(items) <= hi:
                raise ValueError(f"{where}/steps[{i}]: {key} 须为 1–{hi} 项")
            for pair in items:
                if not (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str) and _is_num(pair[1])):
                    raise ValueError(f"{where}/steps[{i}]: {key} 每项须为 [字符串, 有限数值]")
                if not sampling and not 0 <= float(pair[1]) <= 1:
                    raise ValueError(f"{where}/steps[{i}]: 概率 {pair[1]!r} 不在 [0, 1]")
            attn = st.get("attn")
            if attn is not None:
                if not isinstance(src, list) or not isinstance(attn, list) or len(attn) != len(src) or not all(_is_num(v) for v in attn):
                    raise ValueError(f"{where}/steps[{i}]: attn 须与 src 等长且全为有限数值")
    elif kind == "hist":
        if not isinstance(view.get("x"), dict) or not isinstance(view.get("y"), dict):
            raise ValueError(f"{where}: hist 须包含坐标轴对象 x 与 y")
        edges, series = view.get("edges"), view.get("series")
        if not isinstance(edges, list) or len(edges) < 2 or not all(_is_num(e) for e in edges):
            raise ValueError(f"{where}: hist.edges 须为至少 2 个有限数值边界")
        if any(float(edges[i - 1]) >= float(edges[i]) for i in range(1, len(edges))):
            raise ValueError(f"{where}: hist.edges 必须严格递增")
        if not isinstance(series, list) or not 1 <= len(series) <= 4:
            raise ValueError(f"{where}: hist.series 须为 1–4 个系列")
        for s in series:
            if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"].strip():
                raise ValueError(f"{where}: hist.series 每项须有非空 name")
            counts = s.get("counts")
            if not isinstance(counts, list) or len(counts) != len(edges) - 1 or not all(_is_num(c) and float(c) >= 0 for c in counts):
                raise ValueError(f"{where}/{s.get('name')}: counts 须比 edges 少一个且全为非负有限数")
    elif kind == "table":
        cols, rows = view.get("columns"), view.get("rows")
        if not isinstance(cols, list) or not cols or not isinstance(rows, list) or not rows:
            raise ValueError(f"{where}: table 须有非空 columns 与 rows")
        for r_i, r in enumerate(rows):
            if not isinstance(r, list) or len(r) != len(cols):
                raise ValueError(f"{where}/rows[{r_i}]: 列数和 columns 不一致")
            if any(not (isinstance(c, str) or _is_num(c)) for c in r):
                raise ValueError(f"{where}/rows[{r_i}]: 单元格须为字符串或有限数值")
    elif kind == "tokens":
        samples = view.get("samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"{where}: tokens.samples 不能为空")
        for s in samples:
            if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"].strip():
                raise ValueError(f"{where}: tokens.samples 每项须有非空 name")
            pieces = s.get("pieces")
            if not isinstance(pieces, list) or not pieces:
                raise ValueError(f"{where}: tokens.pieces 不能为空")
            for p in pieces:
                if not isinstance(p, dict) or not isinstance(p.get("text"), str) or not _is_num(p.get("id")):
                    raise ValueError(f"{where}: tokens.pieces 每项须含字符串 text 与数值 id")
    elif kind == "scatter":
        if not isinstance(view.get("x"), dict) or not isinstance(view.get("y"), dict):
            raise ValueError(f"{where}: scatter 须包含坐标轴对象 x 与 y")
        pts = view.get("points")
        if not isinstance(pts, list) or not 1 <= len(pts) <= 3000:
            raise ValueError(f"{where}: scatter.points 须为 1–3000 个点")
        groups = view.get("groups")
        if groups is not None and (not isinstance(groups, list) or not 1 <= len(groups) <= 8 or not all(isinstance(g, str) and g.strip() for g in groups)):
            raise ValueError(f"{where}: scatter.groups 须为 1–8 个非空字符串")
        for i, p in enumerate(pts):
            if not isinstance(p, dict) or not (_is_num(p.get("x")) and _is_num(p.get("y")) and isinstance(p.get("label"), str)):
                raise ValueError(f"{where}/points[{i}]: 须有数值 x、y 和字符串 label")
            if groups is not None and p.get("group") not in groups:
                raise ValueError(f"{where}/points[{i}]: group 不在 groups 里")


# ANCHOR: check_core
def _reject_const(token):
    raise ValueError(f"JSON 里出现非法数值常量 {token!r}")


def check_text(raw, label="<内存>"):
    raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(raw_bytes) > MAX_PREPROC_BYTES:
        raise ValueError(f"{label}: {len(raw_bytes)} 字节，超过上限 {MAX_PREPROC_BYTES}")
    data = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_const)
    if not isinstance(data, dict) or data.get("version") != 1 or isinstance(data.get("version"), bool):
        raise ValueError(f"{label}: 顶层须为对象且 version 必须为 1")
    views = data.get("views")
    if not isinstance(views, dict) or not views:
        raise ValueError(f"{label}: views 须为非空对象")
    for name, view in views.items():
        _check_view(name, view, f"{label} / {name}")
    return data, len(raw_bytes)
# ANCHOR_END: check_core


def check_file(path, label=None):
    p = Path(path)
    tag = label or p.name
    if not p.is_file():
        raise FileNotFoundError(f"{tag}: 录制文件不存在")
    return check_text(p.read_bytes(), tag)


def view_scale(view):
    """用简短文字概括一个视图的数据规模。"""
    kind = view["kind"]
    if kind == "heat":
        n = len(view["samples"])
        max_r = max(len(s["rows"]) for s in view["samples"])
        max_c = max(len(s["cols"]) for s in view["samples"])
        sl = view.get("slices")
        return f"{n} 样本，{len(sl)} 切片×{max_r}×{max_c}" if sl else f"{n} 样本，最大 {max_r}×{max_c}"
    if kind == "curve":
        lens = [len(s["x"]) for s in view["series"]]
        return f"{len(lens)} 线×{max(lens)} 点" if len(set(lens)) == 1 else f"{len(lens)} 线，{min(lens)}–{max(lens)} 点"
    if kind == "bar":
        return f"{len(view['categories'])} 类×{len(view['series'])} 系列"
    if kind == "strip":
        return f"{len(view['tokens'])} 字×{len(view['tracks'])} 轨"
    if kind == "table":
        return f"{len(view['rows'])} 行×{len(view['columns'])} 列"
    if kind == "gen":
        return f"{len(view['steps'])} 步"
    if kind == "hist":
        return f"{len(view['edges']) - 1} 桶×{len(view['series'])} 系列"
    if kind == "scatter":
        return f"{len(view['points'])} 点"
    if kind == "tokens":
        return f"{len(view['samples'])} 样本"
    return "-"
