"""PDF -> 구절(chunk) 분할. 쪽 단위로 텍스트를 뽑고, 쪽 안에서 겹치는 창으로 자른다.

출력: data/chunks.jsonl  (chunk_id, doc_id, category, page, text)
쪽 번호를 보존해야 답변에 '문서명 p.N' 근거를 붙일 수 있다.
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).parent))
from sources import SOURCES

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "chunks.jsonl"
SIZE, OVERLAP, MIN_LEN = 900, 150, 80


def clean(t: str) -> str:
    t = t.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    t = re.sub(r"-\n(?=[a-z])", "", t)          # 줄끝 하이픈 연결
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t)
    return t.strip()


def windows(text: str):
    if len(text) <= SIZE:
        yield text
        return
    start = 0
    while start < len(text):
        end = min(len(text), start + SIZE)
        if end < len(text):                       # 문장/줄 경계에서 끊기
            cut = max(text.rfind("\n", start + SIZE // 2, end), text.rfind(". ", start + SIZE // 2, end))
            if cut > 0:
                end = cut + 1
        yield text[start:end].strip()
        if end >= len(text):
            break
        start = end - OVERLAP


def main():
    rows = []
    for doc_id, (cat, title, _) in SOURCES.items():
        doc = pymupdf.open(RAW / f"{doc_id}.pdf")
        for pno, page in enumerate(doc, start=1):
            text = clean(page.get_text())
            for k, w in enumerate(windows(text)):
                if len(w) < MIN_LEN:
                    continue
                rows.append({"chunk_id": f"{doc_id}#p{pno}-{k}", "doc_id": doc_id, "category": cat,
                             "title": title, "page": pno, "text": w})
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} chunks from {len(SOURCES)} documents -> {OUT}")


if __name__ == "__main__":
    main()
