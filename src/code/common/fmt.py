"""打印对齐的表格（按中文显示宽度对齐）。示例输出里的表都用它，读起来整齐。"""
import unicodedata


def width(s):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def cell(v, digits=3):
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def table(header, rows, align=None, digits=3):
    """header: 列名；rows: 每行一个列表；align: 每列 "l" 或 "r"（默认第一列左对齐，其余右对齐）。返回字符串。"""
    cols = len(header)
    align = align or ["l"] + ["r"] * (cols - 1)
    text = [[cell(v, digits) for v in r] for r in [header] + list(rows)]
    w = [max(width(r[i]) for r in text) for i in range(cols)]
    lines = []
    for r in text:
        parts = []
        for i, v in enumerate(r):
            pad = " " * (w[i] - width(v))
            parts.append(v + pad if align[i] == "l" else pad + v)
        lines.append("  ".join(parts).rstrip())
    return "\n".join(lines)


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def fmt_bytes(n):
    """字节数写成 KB/MB/GB（按 1024 进位）。"""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024
