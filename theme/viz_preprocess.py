#!/usr/bin/env python3
"""mdBook 预处理器：把 {{#viz ...}} 换成实测图，把 {{#vizref ...}} 换成链接。

只使用 Python 标准库。浏览器里的绘制交给 theme/viz.js；这里负责读取录制
文件、检查数据、编号、生成无障碍外壳、给打印/阅读器用的文字版，以及
不需要 JS 的 table 视图。
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import sys
from decimal import Decimal, InvalidOperation

VIZ_RE = re.compile(
    r"\{\{#viz\s+([^\s{}|]+)\s+([^\s{}|]+)(?:\s*\|\s*([^{}]*?))?\s*\}\}"
)
VIZREF_RE = re.compile(r"\{\{#vizref\s+([^\s{}|]+)\s+([^\s{}|]+)\s*\}\}")

KINDS = {"heat", "curve", "bar", "gen", "strip", "tokens", "hist", "table", "scatter"}
MAX_FILE_BYTES = 300 * 1024
MAX_TITLE = 30
MAX_NOTE = 80


class VizError(Exception):
    """带章节和行号的错误。"""


def escape(text: object) -> str:
    return html.escape(str(text), quote=False)


def escape_attr(text: object) -> str:
    return html.escape(str(text), quote=True)


def is_number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def num_text(value: object) -> str:
    """数字显示：整数不带小数点，小数最多 4 位有效数字。"""
    if not is_number(value):
        return str(value)
    value = float(value)
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return format(value, ".4g")


def need(condition: bool, where: str, message: str) -> None:
    if not condition:
        raise VizError(where + ": " + message)


def need_str(value: object, where: str, name: str, allow_empty: bool = False) -> str:
    need(isinstance(value, str), where, name + " must be a string")
    if not allow_empty:
        need(bool(value.strip()), where, name + " must not be empty")
    return value


def need_num_list(value: object, where: str, name: str, minimum: int = 0,
                  maximum: int | None = None) -> list:
    need(isinstance(value, list), where, name + " must be an array")
    need(len(value) >= minimum, where, name + " has too few entries")
    if maximum is not None:
        need(len(value) <= maximum, where, name + " has too many entries")
    for index, item in enumerate(value):
        need(is_number(item), where, f"{name}[{index}] must be a finite number")
    return value


def need_obj(value: object, where: str, name: str) -> dict:
    need(isinstance(value, dict), where, name + " must be an object")
    return value


def need_bool(value: object, where: str, name: str) -> bool:
    need(isinstance(value, bool), where, name + " must be true or false")
    return value


# ---------------------------------------------------------------------------
# 找出代码块和行内代码，避免替换其中的指令（与 fig_preprocess.py 同一策略）
# ---------------------------------------------------------------------------

def _mask(chars: list[str], start: int, end: int) -> None:
    for k in range(start, end):
        if chars[k] != "\n":
            chars[k] = " "


def _code_close(body: str, start: int, run: int) -> int:
    i = start
    while i < len(body):
        if body[i] != "`":
            i += 1
            continue
        j = i
        while j < len(body) and body[j] == "`":
            j += 1
        if j - i == run:
            return i
        i = j
    return -1


def mask_code(text: str) -> str:
    """把围栏代码块和行内代码里的字符换成空格，保留换行和长度。"""
    chars = list(text)
    lines = text.splitlines(keepends=True)
    starts: list[int] = []
    pos = 0
    for line in lines:
        starts.append(pos)
        pos += len(line)
    starts.append(pos)

    fenced: set[int] = set()
    i = 0
    while i < len(lines):
        body = lines[i].rstrip("\r\n")
        opening = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", body)
        if not opening:
            i += 1
            continue
        marker, info = opening.group(1), opening.group(2)
        if marker[0] == "`" and "`" in info:
            i += 1
            continue
        closing = re.compile(
            r"^ {0,3}" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}\s*$"
        )
        j = i + 1
        while j < len(lines) and not closing.match(lines[j].rstrip("\r\n")):
            j += 1
        stop = j + 1 if j < len(lines) else len(lines)
        _mask(chars, starts[i], starts[stop])
        for k in range(i, stop):
            fenced.add(k)
        i = stop

    for lineno, line in enumerate(lines):
        if lineno in fenced:
            continue
        base = starts[lineno]
        k = 0
        body = line.rstrip("\r\n")
        while k < len(body):
            if body[k] != "`":
                k += 1
                continue
            run = 1
            while k + run < len(body) and body[k + run] == "`":
                run += 1
            close = _code_close(body, k + run, run)
            if close < 0:
                k += run
                continue
            _mask(chars, base + k, base + close + run)
            k = close + run
    return "".join(chars)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def chapter_number(path: str) -> str | None:
    base = os.path.basename(path or "")
    match = re.fullmatch(r"ch(\d+)\.md", base)
    if match:
        return str(int(match.group(1)))
    match = re.fullmatch(r"app([A-Za-z0-9]+)\.md", base)
    if match:
        return match.group(1).upper()
    match = re.fullmatch(r"appendix-([A-Za-z0-9]+).*\.md", base)
    if match:
        return match.group(1).upper()
    return None


def safe_id(example: str, view: str) -> str:
    raw = example + "-" + view
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-")
    return "viz-" + (safe or "viz")


def link_path(from_path: str, to_path: str) -> str:
    start = os.path.dirname(from_path or "")
    rel = os.path.relpath(to_path or "", start) if start else (to_path or "")
    return rel.replace(os.sep, "/")


def iter_chapters(items):
    for item in items:
        if "Chapter" in item:
            chapter = item["Chapter"]
            yield chapter
            yield from iter_chapters(chapter.get("sub_items", []))
        elif "PartTitle" in item:
            yield from iter_chapters(item.get("sub_items", []))


# ---------------------------------------------------------------------------
# 校验：notes/viz.md 第 5 节
# ---------------------------------------------------------------------------

def check_common(view: dict, where: str) -> None:
    title = view.get("title")
    need_str(title, where, "title")
    # 按显示宽度算：汉字 1、ASCII 0.6（和 check_figs.py 一样）；“presence penalty”这种英文术语不该按字数吃满限额
    width = sum(0.6 if ord(c) < 128 else 1.0 for c in title)
    need(width <= MAX_TITLE, where, f"title is wider than {MAX_TITLE} characters (CJK=1, ASCII=0.6)")
    if "note" in view and view["note"] is not None:
        note = need_str(view["note"], where, "note", allow_empty=True)
        nwidth = sum(0.6 if ord(c) < 128 else 1.0 for c in note)
        need(nwidth <= MAX_NOTE, where, f"note is wider than {MAX_NOTE} characters (CJK=1, ASCII=0.6)")


def check_heat(view: dict, where: str) -> None:
    samples = view.get("samples")
    need(isinstance(samples, list), where, "heat.samples must be an array")
    need(1 <= len(samples) <= 12, where, "heat.samples must have 1 to 12 entries")

    slices = view.get("slices")
    if slices is not None:
        need(isinstance(slices, list), where, "heat.slices must be an array")
        need(1 <= len(slices) <= 16, where, "heat.slices must have 1 to 16 entries")
        for index, item in enumerate(slices):
            need_str(item, where, f"heat.slices[{index}]")

    if "range" in view and view["range"] is not None:
        span = need_num_list(view["range"], where, "heat.range", 2, 2)
        need(float(span[0]) <= float(span[1]), where, "heat.range must be [min, max]")
    for key in ("diverging", "play", "causal"):
        if key in view:
            need_bool(view[key], where, "heat." + key)
    for key in ("rowLabel", "colLabel", "samplesLabel", "slicesLabel"):
        if key in view and view[key] is not None:
            need_str(view[key], where, "heat." + key, allow_empty=True)

    for sample_index, sample in enumerate(samples):
        tag = f"heat.samples[{sample_index}]"
        need_obj(sample, where, tag)
        need_str(sample.get("name"), where, tag + ".name")
        rows = sample.get("rows")
        cols = sample.get("cols")
        need(isinstance(rows, list) and 1 <= len(rows) <= 64,
             where, tag + ".rows must have 1 to 64 entries")
        need(isinstance(cols, list) and 1 <= len(cols) <= 64,
             where, tag + ".cols must have 1 to 64 entries")
        for index, item in enumerate(rows):
            need_str(item, where, f"{tag}.rows[{index}]", allow_empty=True)
        for index, item in enumerate(cols):
            need_str(item, where, f"{tag}.cols[{index}]", allow_empty=True)
        values = sample.get("values")
        need(isinstance(values, list), where, tag + ".values must be an array")
        if slices is None:
            need(len(values) == len(rows), where, tag + ".values row count does not match rows")
            for row_index, row in enumerate(values):
                need(isinstance(row, list) and len(row) == len(cols),
                     where, f"{tag}.values[{row_index}] must have {len(cols)} columns")
                for col_index, value in enumerate(row):
                    need(is_number(value), where,
                         f"{tag}.values[{row_index}][{col_index}] must be a finite number")
        else:
            need(len(values) == len(slices),
                 where, tag + ".values slice count does not match slices")
            for slice_index, plane in enumerate(values):
                need(isinstance(plane, list) and len(plane) == len(rows),
                     where, f"{tag}.values[{slice_index}] must have {len(rows)} rows")
                for row_index, row in enumerate(plane):
                    need(isinstance(row, list) and len(row) == len(cols),
                         where, f"{tag}.values[{slice_index}][{row_index}] must have {len(cols)} columns")
                    for col_index, value in enumerate(row):
                        need(is_number(value), where,
                             f"{tag}.values[{slice_index}][{row_index}][{col_index}] "
                             "must be a finite number")


def check_axis(view: dict, where: str, name: str) -> dict:
    axis = view.get(name)
    need_obj(axis, where, name)
    if "label" in axis and axis["label"] is not None:
        need_str(axis["label"], where, name + ".label", allow_empty=True)
    if "log" in axis:
        need_bool(axis["log"], where, name + ".log")
    return axis


def check_curve(view: dict, where: str) -> None:
    x = check_axis(view, where, "x")
    y = check_axis(view, where, "y")
    for key in ("min", "max"):
        if key in y and y[key] is not None:
            need(is_number(y[key]), where, "y." + key + " must be a number or null")
    if y.get("min") is not None and y.get("max") is not None:
        need(float(y["min"]) < float(y["max"]), where, "y.min must be less than y.max")
    if y.get("log"):
        for key in ("min", "max"):
            if y.get(key) is not None:
                need(float(y[key]) > 0, where, "y." + key + " must be positive for a log axis")

    series = view.get("series")
    need(isinstance(series, list), where, "curve.series must be an array")
    need(1 <= len(series) <= 8, where, "curve.series must have 1 to 8 entries")
    for series_index, item in enumerate(series):
        tag = f"curve.series[{series_index}]"
        need_obj(item, where, tag)
        need_str(item.get("name"), where, tag + ".name")
        if "dash" in item and item["dash"] is not None:
            need_bool(item["dash"], where, tag + ".dash")
        xs = item.get("x")
        ys = item.get("y")
        need(isinstance(xs, list) and 1 <= len(xs) <= 2000,
             where, tag + ".x must have 1 to 2000 entries")
        need(isinstance(ys, list) and len(ys) == len(xs),
             where, tag + ".y must have the same length as x")
        for index, value in enumerate(xs):
            need(is_number(value), where, f"{tag}.x[{index}] must be a finite number")
        for index, value in enumerate(ys):
            need(is_number(value), where, f"{tag}.y[{index}] must be a finite number")
        if x.get("log"):
            need(all(float(value) > 0 for value in xs), where, tag + ".x must be positive for a log axis")
        if y.get("log"):
            need(all(float(value) > 0 for value in ys), where, tag + ".y must be positive for a log axis")

    marks = view.get("marks", [])
    if marks is not None:
        need(isinstance(marks, list), where, "curve.marks must be an array")
        for index, mark in enumerate(marks):
            tag = f"curve.marks[{index}]"
            need_obj(mark, where, tag)
            need(is_number(mark.get("x")), where, tag + ".x must be a finite number")
            need_str(mark.get("label"), where, tag + ".label")
    refs = view.get("y", {}).get("ref", [])
    if refs is not None:
        need(isinstance(refs, list), where, "y.ref must be an array")
        for index, ref in enumerate(refs):
            tag = f"y.ref[{index}]"
            need_obj(ref, where, tag)
            need(is_number(ref.get("y")), where, tag + ".y must be a finite number")
            need_str(ref.get("label"), where, tag + ".label")


def check_bar(view: dict, where: str) -> None:
    categories = view.get("categories")
    need(isinstance(categories, list), where, "bar.categories must be an array")
    need(1 <= len(categories) <= 24, where, "bar.categories must have 1 to 24 entries")
    for index, item in enumerate(categories):
        need_str(item, where, f"bar.categories[{index}]", allow_empty=True)
    series = view.get("series")
    need(isinstance(series, list), where, "bar.series must be an array")
    need(1 <= len(series) <= 6, where, "bar.series must have 1 to 6 entries")
    for series_index, item in enumerate(series):
        tag = f"bar.series[{series_index}]"
        need_obj(item, where, tag)
        need_str(item.get("name"), where, tag + ".name")
        values = item.get("values")
        need(isinstance(values, list) and len(values) == len(categories),
             where, tag + ".values must have the same length as categories")
        for index, value in enumerate(values):
            need(is_number(value), where, f"{tag}.values[{index}] must be a finite number")
    y = view.get("y", {})
    if y is not None:
        need_obj(y, where, "bar.y")
        if "label" in y and y["label"] is not None:
            need_str(y["label"], where, "bar.y.label", allow_empty=True)
        if "unit" in y and y["unit"] is not None:
            need_str(y["unit"], where, "bar.y.unit", allow_empty=True)
        if "percent" in y:
            need_bool(y["percent"], where, "bar.y.percent")
        if "log" in y:
            need_bool(y["log"], where, "bar.y.log")
        if "min" in y and y["min"] is not None:
            need(is_number(y["min"]), where, "bar.y.min must be a number or null")
        if "max" in y and y["max"] is not None:
            need(is_number(y["max"]), where, "bar.y.max must be a number or null")
        if y.get("min") is not None and y.get("max") is not None:
            need(float(y["min"]) < float(y["max"]), where, "bar.y.min must be less than bar.y.max")
        if y.get("log"):
            for key in ("min", "max"):
                if y.get(key) is not None:
                    need(float(y[key]) > 0, where, "bar.y." + key + " must be positive for a log axis")
    if y and y.get("percent"):
        for series_index, item in enumerate(series):
            for index, value in enumerate(item["values"]):
                need(0 <= float(value) <= 1, where,
                     f"bar.series[{series_index}].values[{index}] must be between 0 and 1 "
                     "when y.percent is true")
    if y and y.get("log"):
        for series_index, item in enumerate(series):
            for index, value in enumerate(item["values"]):
                need(float(value) > 0, where,
                     f"bar.series[{series_index}].values[{index}] must be positive for a log axis")
    for key in ("horizontal",):
        if key in view:
            need_bool(view[key], where, "bar." + key)


def check_gen(view: dict, where: str) -> None:
    prompt = view.get("prompt")
    need(isinstance(prompt, list) and len(prompt) >= 1,
         where, "gen.prompt must be a non-empty array")
    for index, item in enumerate(prompt):
        need_str(item, where, f"gen.prompt[{index}]", allow_empty=True)
    src = view.get("src")
    if src is not None:
        need(isinstance(src, list) and len(src) >= 1,
             where, "gen.src must be a non-empty array")
        for index, item in enumerate(src):
            need_str(item, where, f"gen.src[{index}]", allow_empty=True)
    if "srcLabel" in view and view["srcLabel"] is not None:
        need_str(view["srcLabel"], where, "gen.srcLabel", allow_empty=True)
    sampling = view.get("sampling", False)
    if "sampling" in view:
        need_bool(sampling, where, "gen.sampling")
    steps = view.get("steps")
    need(isinstance(steps, list) and len(steps) >= 1,
         where, "gen.steps must be a non-empty array")
    for step_index, step in enumerate(steps):
        tag = f"gen.steps[{step_index}]"
        need_obj(step, where, tag)
        need_str(step.get("chosen"), where, tag + ".chosen", allow_empty=True)
        if sampling:
            logits = step.get("logits")
            need(isinstance(logits, list) and 1 <= len(logits) <= 50,
                 where, tag + ".logits must have 1 to 50 entries")
            for index, pair in enumerate(logits):
                need(isinstance(pair, list) and len(pair) == 2,
                     where, f"{tag}.logits[{index}] must be [token, value]")
                need_str(pair[0], where, f"{tag}.logits[{index}][0]", allow_empty=True)
                need(is_number(pair[1]), where, f"{tag}.logits[{index}][1] must be a finite number")
            if "rest" in step and step["rest"] is not None:
                rest = step["rest"]
                need(is_number(rest), where, tag + ".rest must be a finite number")
                need(0 <= float(rest) < 1, where, tag + ".rest must be in [0, 1)")
        else:
            need("rest" not in step or step["rest"] is None,
                 where, tag + ".rest requires gen.sampling to be true")
            cands = step.get("cands")
            need(isinstance(cands, list) and 1 <= len(cands) <= 20,
                 where, tag + ".cands must have 1 to 20 entries")
            for index, pair in enumerate(cands):
                need(isinstance(pair, list) and len(pair) == 2,
                     where, f"{tag}.cands[{index}] must be [token, probability]")
                need_str(pair[0], where, f"{tag}.cands[{index}][0]", allow_empty=True)
                need(is_number(pair[1]), where, f"{tag}.cands[{index}][1] must be a finite number")
                need(0 <= float(pair[1]) <= 1, where,
                     f"{tag}.cands[{index}][1] must be between 0 and 1")
        attn = step.get("attn")
        if attn is not None:
            need(src is not None, where, tag + ".attn needs gen.src")
            need(isinstance(attn, list) and len(attn) == len(src),
                 where, tag + ".attn must have the same length as src")
            for index, value in enumerate(attn):
                need(is_number(value), where, f"{tag}.attn[{index}] must be a finite number")
        if "info" in step and step["info"] is not None:
            info = need_str(step["info"], where, tag + ".info", allow_empty=True)
            need(len(info) <= 40, where, tag + ".info is longer than 40 characters")


def check_strip(view: dict, where: str) -> None:
    tokens = view.get("tokens")
    need(isinstance(tokens, list) and 1 <= len(tokens) <= 1500,
         where, "strip.tokens must have 1 to 1500 entries")
    for index, item in enumerate(tokens):
        need_str(item, where, f"strip.tokens[{index}]", allow_empty=True)
    tracks = view.get("tracks")
    need(isinstance(tracks, list) and 1 <= len(tracks) <= 12,
         where, "strip.tracks must have 1 to 12 entries")
    for track_index, track in enumerate(tracks):
        tag = f"strip.tracks[{track_index}]"
        need_obj(track, where, tag)
        need_str(track.get("name"), where, tag + ".name")
        has_values = "values" in track and track.get("values") is not None
        has_cats = "cats" in track and track.get("cats") is not None
        need(has_values != has_cats, where, tag + " needs exactly one of values/cats")
        if has_values:
            values = need_num_list(track["values"], where, tag + ".values", len(tokens), len(tokens))
            if "range" in track and track["range"] is not None:
                span = need_num_list(track["range"], where, tag + ".range", 2, 2)
                need(float(span[0]) < float(span[1]), where, tag + ".range must be [min, max]")
            if "diverging" in track:
                need_bool(track["diverging"], where, tag + ".diverging")
        else:
            cats = track["cats"]
            need(isinstance(cats, list) and len(cats) == len(tokens),
                 where, tag + ".cats must have the same length as tokens")
            names = track.get("catNames")
            need(isinstance(names, list) and 1 <= len(names) <= 16,
                 where, tag + ".catNames must have 1 to 16 entries")
            for index, item in enumerate(names):
                need_str(item, where, f"{tag}.catNames[{index}]")
            for index, value in enumerate(cats):
                need(isinstance(value, int) and not isinstance(value, bool),
                     where, f"{tag}.cats[{index}] must be an integer")
                need(0 <= value < len(names), where, f"{tag}.cats[{index}] is out of range")


def check_tokens(view: dict, where: str) -> None:
    samples = view.get("samples")
    need(isinstance(samples, list) and len(samples) >= 1,
         where, "tokens.samples must be a non-empty array")
    for sample_index, sample in enumerate(samples):
        tag = f"tokens.samples[{sample_index}]"
        need_obj(sample, where, tag)
        need_str(sample.get("name"), where, tag + ".name")
        pieces = sample.get("pieces")
        need(isinstance(pieces, list) and len(pieces) >= 1,
             where, tag + ".pieces must be a non-empty array")
        for index, piece in enumerate(pieces):
            ptag = f"{tag}.pieces[{index}]"
            need_obj(piece, where, ptag)
            need_str(piece.get("text"), where, ptag + ".text", allow_empty=True)
            need(is_number(piece.get("id")), where, ptag + ".id must be a finite number")
            if "bytes" in piece and piece["bytes"] is not None:
                need_str(piece["bytes"], where, ptag + ".bytes")


def check_hist(view: dict, where: str) -> None:
    edges = need_num_list(view.get("edges"), where, "hist.edges", 2)
    for index in range(1, len(edges)):
        need(float(edges[index - 1]) < float(edges[index]),
             where, "hist.edges must be strictly increasing")
    bins = len(edges) - 1
    series = view.get("series")
    need(isinstance(series, list) and 1 <= len(series) <= 4,
         where, "hist.series must have 1 to 4 entries")
    for series_index, item in enumerate(series):
        tag = f"hist.series[{series_index}]"
        need_obj(item, where, tag)
        need_str(item.get("name"), where, tag + ".name")
        counts = item.get("counts")
        need(isinstance(counts, list) and len(counts) == bins,
             where, tag + ".counts must have exactly len(edges)-1 entries")
        for index, value in enumerate(counts):
            need(is_number(value) and float(value) >= 0,
                 where, f"{tag}.counts[{index}] must be a non-negative number")
    check_axis(view, where, "x")
    y = check_axis(view, where, "y")
    marks = view.get("marks", []) or []
    need(isinstance(marks, list), where, "hist.marks must be an array")
    for index, mark in enumerate(marks):
        tag = f"hist.marks[{index}]"
        need_obj(mark, where, tag)
        need(is_number(mark.get("x")), where, tag + ".x must be a finite number")
        need_str(mark.get("label"), where, tag + ".label")


def check_table(view: dict, where: str) -> None:
    columns = view.get("columns")
    need(isinstance(columns, list) and len(columns) >= 1,
         where, "table.columns must be a non-empty array")
    for index, item in enumerate(columns):
        need_str(item, where, f"table.columns[{index}]", allow_empty=True)
    rows = view.get("rows")
    need(isinstance(rows, list) and len(rows) >= 1,
         where, "table.rows must be a non-empty array")
    for row_index, row in enumerate(rows):
        need(isinstance(row, list) and len(row) == len(columns),
             where, f"table.rows[{row_index}] must have {len(columns)} cells")
        for col_index, cell in enumerate(row):
            need(isinstance(cell, (str, int, float)) and not isinstance(cell, bool),
                 where, f"table.rows[{row_index}][{col_index}] must be a string or number")
            if isinstance(cell, float):
                need(math.isfinite(cell), where,
                     f"table.rows[{row_index}][{col_index}] must be finite")
    align = view.get("align")
    if align is not None:
        need(isinstance(align, list) and len(align) == len(columns),
             where, "table.align must have the same length as columns")
        for index, item in enumerate(align):
            need(item in ("l", "r", "c"), where, f"table.align[{index}] must be l, r or c")


def check_scatter(view: dict, where: str) -> None:
    x = check_axis(view, where, "x")
    y = check_axis(view, where, "y")

    groups = view.get("groups")
    if groups is not None:
        need(isinstance(groups, list) and 1 <= len(groups) <= 8,
             where, "scatter.groups must have 1 to 8 entries")
        for index, item in enumerate(groups):
            need_str(item, where, f"scatter.groups[{index}]")
        need(len(set(groups)) == len(groups), where, "scatter.groups must be unique")

    labels = view.get("labels", "auto")
    need(labels in ("all", "none", "auto"),
         where, 'scatter.labels must be "all", "none" or "auto"')

    points = view.get("points")
    need(isinstance(points, list) and 1 <= len(points) <= 3000,
         where, "scatter.points must have 1 to 3000 entries")
    for index, point in enumerate(points):
        tag = f"scatter.points[{index}]"
        need_obj(point, where, tag)
        need_str(point.get("label"), where, tag + ".label")
        xv = point.get("x")
        yv = point.get("y")
        need(is_number(xv), where, tag + ".x must be a finite number")
        need(is_number(yv), where, tag + ".y must be a finite number")
        if groups is not None:
            group = point.get("group")
            need_str(group, where, tag + ".group")
            need(group in groups, where, tag + ".group must be one of scatter.groups")
        elif "group" in point and point["group"] is not None:
            need(False, where, tag + ".group needs scatter.groups")
        if "show" in point and point["show"] is not None:
            need_bool(point["show"], where, tag + ".show")
        if x.get("log"):
            need(float(xv) > 0, where, tag + ".x must be positive for a log axis")
        if y.get("log"):
            need(float(yv) > 0, where, tag + ".y must be positive for a log axis")


CHECKERS = {
    "heat": check_heat,
    "curve": check_curve,
    "bar": check_bar,
    "gen": check_gen,
    "strip": check_strip,
    "tokens": check_tokens,
    "hist": check_hist,
    "table": check_table,
    "scatter": check_scatter,
}


# ---------------------------------------------------------------------------
# 文字版
# ---------------------------------------------------------------------------

def _decimal_places(value: object) -> int:
    """一个数字写成平时的小数时有几位小数（2.0 算 1 位，整数算 0 位）。"""
    if isinstance(value, int) and not isinstance(value, bool):
        return 0
    text = str(value)
    try:
        exponent = Decimal(text).as_tuple().exponent
    except (InvalidOperation, ValueError):
        return 0
    return max(0, -int(exponent))


NUMERIC_CELL_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:\s*(?:%|K|M|B|T|k|m|b|t|ms|s|x|×))?$"
)


def _is_numeric_cell(value: object) -> bool:
    if is_number(value):
        return True
    if isinstance(value, str):
        s = value.strip()
        if s and NUMERIC_CELL_RE.fullmatch(s):
            return True
    return False


def _fixed_number(value: object, places: int) -> str:
    return format(float(value), "." + str(places) + "f")


def table_html(columns, rows, align=None, cls: str = "viz-table") -> str:
    rows = [list(row) for row in rows]
    align = list(align or (["l"] + ["r"] * (len(columns) - 1)))
    numeric = []
    places = []
    for index in range(len(columns)):
        values = [row[index] for row in rows if index < len(row)]
        is_numeric = bool(values) and all(is_number(value) for value in values)
        numeric.append(is_numeric)
        places.append(max((_decimal_places(value) for value in values), default=0)
                      if is_numeric else 0)
    # 一列全是数字时统一补零并右对齐，不管调用方原来写的对齐方式。
    for index in range(len(columns)):
        if numeric[index]:
            align[index] = "r"
    head = "".join(
        '<th class="viz-align-' + escape_attr(a) + '">' + escape(c) + "</th>"
        for c, a in zip(columns, align)
    )
    body = []
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            a = align[index] if index < len(align) else "l"
            is_numeric = index < len(numeric) and numeric[index]
            shown = _fixed_number(value, places[index]) if is_numeric else str(value)
            cell_cls = "viz-align-" + escape_attr(a)
            if is_numeric or _is_numeric_cell(value):
                cell_cls += " viz-num-cell"
            cells.append(
                '<td class="' + cell_cls + '">'
                + escape(shown) + "</td>"
            )
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<table class="' + escape_attr(cls) + '"><thead><tr>' + head
        + "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def text_heat(view: dict) -> str:
    rows_out = []
    slices = view.get("slices")
    for sample in view.get("samples", []):
        planes = sample.get("values", [])
        if slices is None:
            planes = [planes]
        for slice_index, plane in enumerate(planes):
            for row_index, row in enumerate(plane):
                if not row:
                    continue
                col_index = max(range(len(row)), key=lambda i: float(row[i]))
                label = sample.get("rows", [""] * len(plane))[row_index]
                col = sample.get("cols", [""] * len(row))[col_index]
                rows_out.append([
                    sample.get("name", ""),
                    slices[slice_index] if slices is not None else "",
                    label,
                    col,
                    num_text(row[col_index]),
                ])
    columns = ["样本"] + (["切片"] if slices is not None else []) + ["行", "最大列", "值"]
    return table_html(columns, rows_out)


def text_curve(view: dict) -> str:
    x_label = view.get("x", {}).get("label", "x")
    y_label = view.get("y", {}).get("label", "y")
    rows_out = []
    for series in view.get("series", []):
        xs, ys = series.get("x", []), series.get("y", [])
        count = len(xs)
        if not count:
            continue
        indices = []
        for k in range(10):
            index = round(k * (count - 1) / 9) if count > 1 else 0
            if index not in indices:
                indices.append(index)
        for index in indices:
            rows_out.append([series.get("name", ""), num_text(xs[index]), num_text(ys[index])])
    return table_html(["系列", x_label, y_label], rows_out)


def text_bar(view: dict) -> str:
    percent = bool((view.get("y") or {}).get("percent"))
    columns = ["类别"] + [item.get("name", "") for item in view.get("series", [])]
    rows_out = []
    for index, category in enumerate(view.get("categories", [])):
        row = [category]
        for series in view.get("series", []):
            value = series.get("values", [])[index]
            row.append((format(float(value) * 100, ".4g") + "%") if percent else num_text(value))
        rows_out.append(row)
    return table_html(columns, rows_out)


def text_gen(view: dict) -> str:
    sampling = bool(view.get("sampling"))
    items = []
    for index, step in enumerate(view.get("steps", [])):
        chosen = str(step.get("chosen", ""))
        if sampling:
            logits = [(str(pair[0]), float(pair[1])) for pair in (step.get("logits") or [])]
            rest_raw = step.get("rest")
            rest_val = float(rest_raw) if is_number(rest_raw) and 0 <= float(rest_raw) < 1 else None
            # 文字版按默认温度 1 还原 softmax；有 rest 时把它算进分母，页面上的滑块可以再改。
            if logits:
                top = max(value for _, value in logits)
                weights = [(token, math.exp(value - top)) for token, value in logits]
                total = sum(weight for _, weight in weights) or 1.0
                scale = (1.0 - rest_val) if rest_val is not None else 1.0
                probs = [(token, (weight / total) * scale) for token, weight in weights]
            else:
                probs = []
            chosen_prob = next((value for token, value in probs if token == chosen), None)
            detail = "、".join(
                token + " (" + format(value * 100, ".4g") + "%)"
                for token, value in probs if token != chosen
            )
            text = f"第 {index + 1} 步：选中的字“{chosen}”"
            if chosen_prob is not None:
                text += "（" + format(chosen_prob * 100, ".4g") + "%）"
            text += "；其他候选：" + detail
            if rest_val is not None and rest_val > 0:
                text += "；其余未录候选合计 " + format(rest_val * 100, ".4g") + "%"
            elif rest_val is None and logits:
                text += f"（只按前 {len(logits)} 个候选重新归一化）"
        else:
            cands = step.get("cands") or []
            chosen_prob = next((v for token, v in cands if token == chosen), None)
            text = f"第 {index + 1} 步：选中的字“{chosen}”"
            if chosen_prob is not None:
                text += "（" + format(float(chosen_prob) * 100, ".4g") + "%）"
            others = "、".join(
                str(token) + " (" + format(float(value) * 100, ".4g") + "%)"
                for token, value in cands if token != chosen
            )
            if others:
                text += "；其他候选：" + others
        info = step.get("info")
        if info:
            text += "；" + str(info)
        items.append("<li>" + escape(text) + "</li>")
    return "<ol>" + "".join(items) + "</ol>"


def text_strip(view: dict) -> str:
    tracks = view.get("tracks", [])
    columns = ["#", "字"] + [track.get("name", "") for track in tracks]
    rows_out = []
    for index, token in enumerate(view.get("tokens", [])[:200]):
        row = [str(index + 1), "\\n" if token == "\n" else token]
        for track in tracks:
            if track.get("cats") is not None:
                cat = track["cats"][index]
                names = track.get("catNames") or []
                row.append(names[cat] if cat < len(names) else str(cat))
            else:
                row.append(num_text(track.get("values", [])[index]))
        rows_out.append(row)
    return table_html(columns, rows_out)


def text_tokens(view: dict) -> str:
    rows_out = []
    for sample in view.get("samples", []):
        for piece in sample.get("pieces", []):
            rows_out.append([
                sample.get("name", ""),
                piece.get("text", ""),
                num_text(piece.get("id", "")),
                piece.get("bytes", ""),
            ])
    return table_html(["样本", "文本", "id", "字节"], rows_out)


def text_hist(view: dict) -> str:
    edges = view.get("edges", [])
    series = view.get("series", [])
    columns = ["区间"] + [item.get("name", "") for item in series]
    rows_out = []
    for index in range(max(0, len(edges) - 1)):
        row = [num_text(edges[index]) + " – " + num_text(edges[index + 1])]
        for item in series:
            row.append(num_text(item.get("counts", [])[index]))
        rows_out.append(row)
    return table_html(columns, rows_out)


def text_scatter(view: dict) -> str:
    """按组列出前 30 个点（整体最多 30 行，保持数据里的顺序）。"""
    groups = view.get("groups")
    points = view.get("points", [])
    picked = []
    for point in points:
        if len(picked) >= 30:
            break
        picked.append(point)
    rows_out = []
    if groups is not None:
        for group in groups:
            for point in picked:
                if point.get("group") != group:
                    continue
                rows_out.append([
                    group,
                    point.get("label", ""),
                    num_text(point.get("x", "")),
                    num_text(point.get("y", "")),
                ])
    else:
        for point in picked:
            rows_out.append([
                point.get("label", ""),
                num_text(point.get("x", "")),
                num_text(point.get("y", "")),
            ])
    x_label = view.get("x", {}).get("label", "x")
    y_label = view.get("y", {}).get("label", "y")
    if groups is not None:
        return table_html(["分组", "点", x_label, y_label], rows_out, ["l", "l", "r", "r"])
    return table_html(["点", x_label, y_label], rows_out, ["l", "r", "r"])


def text_version(view: dict) -> str:
    kind = view.get("kind")
    if kind == "heat":
        return text_heat(view)
    if kind == "curve":
        return text_curve(view)
    if kind == "bar":
        return text_bar(view)
    if kind == "gen":
        return text_gen(view)
    if kind == "strip":
        return text_strip(view)
    if kind == "tokens":
        return text_tokens(view)
    if kind == "hist":
        return text_hist(view)
    if kind == "table":
        return table_html(view.get("columns", []), view.get("rows", []), view.get("align"))
    if kind == "scatter":
        return text_scatter(view)
    return ""


# ---------------------------------------------------------------------------
# 读文件
# ---------------------------------------------------------------------------

def load_recording(src_dir: str, example: str, where: str) -> dict:
    filename = os.path.normpath(os.path.join(src_dir, "code", *example.split("/"))) + ".rec.json"
    if not os.path.isfile(filename):
        raise VizError(where + ": recording file not found: " + filename)
    try:
        size = os.path.getsize(filename)
    except OSError as exc:
        raise VizError(where + ": cannot stat " + filename + ": " + str(exc))
    if size > MAX_FILE_BYTES:
        raise VizError(
            where + ": recording file is " + str(size) + " bytes (limit "
            + str(MAX_FILE_BYTES) + "): " + filename
        )
    try:
        with open(filename, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise VizError(where + ": invalid JSON in " + filename + ": " + str(exc))
    except OSError as exc:
        raise VizError(where + ": cannot read " + filename + ": " + str(exc))
    need_obj(data, where, "recording")
    version = data.get("version")
    need(isinstance(version, int) and not isinstance(version, bool) and version == 1,
         where, "recording version must be 1, got " + repr(version))
    need(isinstance(data.get("views"), dict), where, "recording views must be an object")
    return data


def figure_html(view: dict, example: str, name: str, num: str | None,
                title: str, note: str) -> str:
    fid = safe_id(example, name)
    kind = view["kind"]
    caption = ""
    if num is not None:
        caption += '<span class="viz-num">实测 ' + escape(num) + "</span> "
    caption += '<span class="viz-title">' + escape(title) + "</span>"
    if note:
        caption += '<span class="viz-note">' + escape(note) + "</span>"
    stage_inner = ""
    if kind == "table":
        stage_inner = table_html(view.get("columns", []), view.get("rows", []), view.get("align"))
    serialized = json.dumps(view, ensure_ascii=False, separators=(",", ":"))
    serialized = serialized.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    html_out = (
        '<figure class="viz" id="' + escape_attr(fid) + '" data-kind="' + escape_attr(kind)
        + '" data-example="' + escape_attr(example) + '" data-view="' + escape_attr(name)
        + '" tabindex="0">'
        '<div class="viz-stage" tabindex="0" role="img" aria-label="'
        + escape_attr(title + ("。" + note if note else "")) + '">' + stage_inner + "</div>"
        '<script type="application/json" class="viz-spec">' + serialized + "</script>"
        "<figcaption>" + caption + "</figcaption>"
        '<details class="viz-text"><summary>文字版</summary>'
        + text_version(view) + "</details>"
        "</figure>"
    )
    # 整个图必须是一个不含空行的 HTML 块：CommonMark 遇到空行就结束 HTML 块，后面的标签会被当成正文。
    # 文字版里的 token 可能带换行（例如候选是 "\n\n"），把换行写成字符引用。
    return html_out.replace("\r", "&#13;").replace("\n", "&#10;")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run(root: str, config: dict, book: dict) -> None:
    src = config.get("book", {}).get("src", "src")
    src_dir = os.path.join(root, src)
    chapters = list(iter_chapters(book.get("items", [])))

    used: dict[tuple[str, str], dict] = {}
    recording_cache: dict[str, dict] = {}
    per_chapter: dict[int, list[dict]] = {}

    # 第一遍：读数据、校验、编号、查重复。
    for chapter_index, chapter in enumerate(chapters):
        path = chapter.get("path") or chapter.get("source_path") or ""
        content = chapter.get("content", "")
        masked = mask_code(content)
        number = chapter_number(path)
        counter = 0
        records = []
        for match in VIZ_RE.finditer(masked):
            pos = match.start()
            line = line_of(masked, pos)
            where = f"{path or chapter.get('name', '?')}:{line}"
            line_start = masked.rfind("\n", 0, pos) + 1
            line_end = masked.find("\n", pos)
            if line_end < 0:
                line_end = len(masked)
            need(masked[line_start:line_end].strip() == match.group(0), where,
                 "{{#viz}} must be alone on its line")
            example, view_name = match.group(1), match.group(2)
            override = match.group(3)
            parts = example.split("/")
            need(not example.startswith("/") and all(part not in ("", ".", "..") for part in parts),
                 where, "invalid example path " + repr(example))
            key = (example, view_name)
            if key in used:
                raise VizError(
                    where + ": view " + example + " " + view_name
                    + " is used more than once (first at " + used[key]["where"] + ")"
                )
            if example not in recording_cache:
                recording_cache[example] = load_recording(src_dir, example, where)
            recording = recording_cache[example]
            views = recording["views"]
            need(view_name in views, where,
                 "recording " + example + " has no view " + repr(view_name))
            view = need_obj(views[view_name], where, "view " + view_name)
            check_common(view, where)
            kind = view.get("kind")
            need(kind in KINDS, where, "unknown view kind " + repr(kind))
            CHECKERS[kind](view, where)
            title = view["title"]
            if override is not None and override.strip():
                title = override.strip()
                need(len(title) <= MAX_TITLE, where,
                     f"caption title is longer than {MAX_TITLE} characters")
            note = view.get("note") or ""
            num = None
            if number is not None:
                counter += 1
                num = number + "-" + str(counter)
            record = {
                "where": where,
                "chapter_index": chapter_index,
                "chapter_path": path,
                "start": line_start,
                "end": line_end,
                "example": example,
                "view": view_name,
                "num": num,
                "title": title,
                "html": figure_html(view, example, view_name, num, title, note),
            }
            records.append(record)
            used[key] = record
        per_chapter[chapter_index] = records

    # 第二遍：{{#vizref}} 必须指向已经出现的视图。
    for chapter_index, chapter in enumerate(chapters):
        path = chapter.get("path") or chapter.get("source_path") or ""
        masked = mask_code(chapter.get("content", ""))
        for match in VIZREF_RE.finditer(masked):
            example, view_name = match.group(1), match.group(2)
            if (example, view_name) not in used:
                line = line_of(masked, match.start())
                raise VizError(
                    f"{path or chapter.get('name', '?')}:{line}: "
                    "{{#vizref}} points to unknown view " + example + " " + view_name
                )

    # 第三遍：替换，同一章内从后往前。
    for chapter_index, chapter in enumerate(chapters):
        path = chapter.get("path") or chapter.get("source_path") or ""
        content = chapter.get("content", "")
        masked = mask_code(content)
        replacements: list[tuple[int, int, str]] = []
        for record in per_chapter[chapter_index]:
            before = content[:record["start"]]
            after = content[record["end"]:]
            prefix = "" if record["start"] == 0 or before.endswith("\n\n") else "\n"
            suffix = "" if record["end"] == len(content) or after.startswith("\n\n") else "\n"
            replacements.append((record["start"], record["end"], prefix + record["html"] + suffix))
        for match in VIZREF_RE.finditer(masked):
            target = used[(match.group(1), match.group(2))]
            if target["num"] is not None:
                label = "实测 " + target["num"]
            else:
                label = target["title"]
            target_path = target["chapter_path"]
            href = link_path(path, target_path) + "#" + safe_id(target["example"], target["view"])
            label_md = label.replace("\\", "\\\\").replace("]", "\\]")
            href_md = href.replace(" ", "%20").replace(")", "%29")
            replacements.append((match.start(), match.end(), f"[{label_md}]({href_md})"))
        replacements.sort(key=lambda item: item[0], reverse=True)
        for start, end, replacement in replacements:
            content = content[:start] + replacement + content[end:]
        chapter["content"] = content


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "supports":
        return 0 if len(sys.argv) > 2 and sys.argv[2] == "html" else 1
    try:
        context, book = json.load(sys.stdin)
    except Exception as exc:
        print(f"viz_preprocess: cannot read mdBook JSON: {exc}", file=sys.stderr)
        return 1
    root = context.get("root", ".")
    try:
        run(root, context.get("config", {}), book)
    except VizError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    json.dump(book, sys.stdout, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
