"""附录 D 共用模块：读取、清洗、校验并排序 108 篇论文快照。"""
import csv
import re
from pathlib import Path

PAPERS_TSV = Path(__file__).resolve().parent / "papers.tsv"
ARXIV_RE = re.compile(r"^(\d{2})(\d{2})\.(\d{4,5})$")

# 主题顺序与对应正文章节（与 papers/ 子目录一一对应）
TOPIC_META = {
    "01-rnn": ("RNN 与词向量", "第 1–5 章"),
    "02-attention-transformer": ("注意力与 Transformer", "第 6–10、15–17、33 章"),
    "03-bert-gpt": ("BERT、GPT 与大模型", "第 11–15、17、35 章"),
    "04-moe": ("MoE 混合专家", "第 18–19 章"),
    "05-pretrain": ("预训练与并行", "第 20–23 章"),
    "06-posttrain": ("后训练与推理模型", "第 24–27 章"),
    "07-inference": ("推理系统与加速", "第 28–29 章"),
    "08-quant": ("量化与低精度", "第 30–31 章"),
    "09-eval": ("评测与基准", "第 32 章"),
    "10-beyond": ("线性注意力与新结构", "第 34 章"),
}
TOPICS = list(TOPIC_META.keys())

# 3 篇非 arXiv 论文的公开发布月（JMLR 出版月或官网报告发布月），避免当年排序倒置
NON_ARXIV_MONTH = {
    "2003-neural-lm-bengio.pdf": 2,
    "2018-gpt1-radford.pdf": 6,
    "2019-gpt2-radford.pdf": 2,
}


def clean_title(raw: str) -> str:
    """去掉标题中的换行和多余空白，保留单个空格。"""
    return re.sub(r"\s+", " ", (raw or "").replace("\r", " ").replace("\n", " ")).strip()


def read_raw_rows(path: Path = PAPERS_TSV) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _check_arxiv(idx: int, year: int, arxiv: str, fname: str, seen: set[str]) -> int:
    m = ARXIV_RE.match(arxiv)
    if not m or not (1 <= int(m.group(2)) <= 12):
        raise ValueError(f"第 {idx} 行 arXiv 编号格式错误：{arxiv!r}")
    if arxiv in seen:
        raise ValueError(f"第 {idx} 行编号重复：{arxiv}")
    if int(m.group(1)) != year % 100:
        raise ValueError(f"第 {idx} 行年份 {year} 与 arXiv 编号 {arxiv} 不一致")
    if arxiv not in fname:
        raise ValueError(f"第 {idx} 行文件名与 arXiv 编号不一致：{fname}")
    seen.add(arxiv)
    return int(m.group(2))


# ANCHOR: validate
def validate_rows(rows: list[dict]) -> list[dict]:
    """校验年份范围、主题、标题、文件名唯一性与 arXiv 编号一致性。"""
    seen_arxiv, seen_file, cleaned = set(), set(), []
    for idx, r in enumerate(rows, 1):
        raw_year = (r.get("year") or "").strip()
        if not raw_year.isdigit() or not (2000 <= int(raw_year) <= 2026):
            raise ValueError(f"第 {idx} 行年份不在 2000–2026：{raw_year!r}")
        year, topic = int(raw_year), (r.get("topic") or "").strip()
        if topic not in TOPIC_META:
            raise ValueError(f"第 {idx} 行未知主题：{topic!r}")
        title, fname = clean_title(r.get("title", "")), (r.get("file") or "").strip()
        if not title or not fname or fname in seen_file:
            raise ValueError(f"第 {idx} 行标题缺失或文件名重复：{fname!r}")
        seen_file.add(fname)
        arxiv = (r.get("arxiv") or "").strip()
        month = _check_arxiv(idx, year, arxiv, fname, seen_arxiv) if arxiv else NON_ARXIV_MONTH.get(fname, 0)
        ym = f"{year}-{month:02d}" if month else f"{year}"
        cleaned.append({"year": year, "month": month, "ym": ym, "arxiv": arxiv,
                        "title": title, "topic": topic, "file": fname})
    return cleaned
# ANCHOR_END: validate


def load_papers(path: Path = PAPERS_TSV) -> list[dict]:
    """读取快照、校验并按 arXiv 首次提交年月排序。"""
    rows = validate_rows(read_raw_rows(path))
    return sorted(rows, key=lambda r: (r["year"], r["month"], r["arxiv"], r["file"]))
