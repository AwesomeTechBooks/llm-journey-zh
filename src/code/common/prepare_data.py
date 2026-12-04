"""把 chinese-poetry 的全唐诗整理成本书用的语料。

用法（只需运行一次）：
    git clone --depth 1 --filter=blob:none --sparse https://github.com/chinese-poetry/chinese-poetry.git
    cd chinese-poetry && git sparse-checkout set --no-cone '/全唐诗/poet.tang.*.json' '/strains/json/poet.tang.*.json' && cd ..
    python common/prepare_data.py --src chinese-poetry --out $LLMBOOK_DATA

输出 poems.jsonl：一行一首诗（简体），字段
    id, title, author, text（带标点的全文）, lines（不带标点的句子列表）,
    form（五绝/七绝/五律/七律/其他）, strains（逐句平仄，没有就是 null）, split（train/val/test）
"""
import argparse
import glob
import hashlib
import json
import os
import re

import opencc

PUNCT = "，。？！；："
# 方括号、圆括号、花括号里多是校勘注释或异体字说明，整段去掉
BRACKETS = re.compile(r"（[^（）]*）|\([^()]*\)|\[[^\[\]]*\]|〖[^〖〗]*〗|\{[^{}]*\}|〈[^〈〉]*〉")


def is_cjk(c):
    return "一" <= c <= "鿿"


def clean(text):
    """去掉注释和引号；含缺字（□○●）或其他异常字符的整首丢弃（返回 None）。"""
    text = BRACKETS.sub("", text)
    text = re.sub(r"[「」『』《》“”‘’]", "", text)
    text = text.replace("、", "，").replace("…", "")
    if any(not is_cjk(c) and c not in PUNCT for c in text):
        return None
    # 去掉注释后会留下“。。”“！。”这样的连续标点：只保留第一个；开头的标点去掉
    text = re.sub("([" + PUNCT + "])[" + PUNCT + "]+", r"\1", text).lstrip(PUNCT)
    return text or None


def split_lines(text):
    return [s for s in re.split("[" + PUNCT + "]", text) if s]


def form_of(lines):
    if not lines or len({len(s) for s in lines}) != 1:
        return "其他"
    n, k = len(lines), len(lines[0])
    if k not in (5, 7):
        return "其他"
    word = "五" if k == 5 else "七"
    if n == 4:
        return word + "绝"
    if n == 8:
        return word + "律"
    return "其他"


def split_of(pid):
    h = int(hashlib.md5(pid.encode()).hexdigest()[:8], 16) % 1000
    return "val" if h < 25 else "test" if h < 50 else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="chinese-poetry 仓库目录")
    ap.add_argument("--out", required=True, help="输出目录")
    args = ap.parse_args()
    cc = opencc.OpenCC("t2s")

    strains = {}
    for f in glob.glob(os.path.join(args.src, "strains", "json", "poet.tang.*.json")):
        for item in json.load(open(f, encoding="utf-8")):
            strains[item["id"]] = item["strains"]

    os.makedirs(args.out, exist_ok=True)
    kept = dropped = 0
    forms = {}
    with open(os.path.join(args.out, "poems.jsonl"), "w", encoding="utf-8") as out:
        files = sorted(glob.glob(os.path.join(args.src, "全唐诗", "poet.tang.*.json")),
                       key=lambda f: int(f.rsplit(".", 2)[1]))
        for f in files:
            for p in json.load(open(f, encoding="utf-8")):
                text = clean(cc.convert("".join(p["paragraphs"])))
                if not text:
                    dropped += 1
                    continue
                lines = split_lines(text)
                form = form_of(lines)
                st = strains.get(p["id"])
                if st is not None:
                    st = split_lines("".join(st))
                    if [len(s) for s in st] != [len(s) for s in lines]:
                        st = None
                rec = {"id": p["id"], "title": cc.convert(p.get("title", "")),
                       "author": cc.convert(p.get("author", "")), "text": text,
                       "lines": lines, "form": form, "strains": st, "split": split_of(p["id"])}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
                forms[form] = forms.get(form, 0) + 1
    print(f"kept {kept} poems, dropped {dropped}")
    print("forms:", dict(sorted(forms.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
