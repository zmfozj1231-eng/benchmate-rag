"""Step 3 데이터 확장 ①: PDF 표를 행 단위 문장으로 바꿔 구절을 추가한다.

PyMuPDF 텍스트 추출은 표를 한 줄의 나열로 풀어 버려 행·열 대응이 사라진다(Step 2 Q04 오류의 원인).
여기서는 find_tables()로 표를 찾아, 각 행을 '행 이름 | 열 머리글 = 값; ...' 형태로 직렬화한다.
출력: data/chunks_v2.jsonl = 기존 구절(chunks.jsonl) + 표 구절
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
MAXLEN = 900


def cell(x):
    if x is None:
        return None
    x = re.sub(r"\s+", " ", str(x).replace("", "π")).strip()
    return x


def has_num(x):
    return bool(x) and bool(re.search(r"\d", x))


def linearize(rows):
    rows = [[cell(c) for c in r] for r in rows]
    rows = [r for r in rows if sum(1 for c in r if c) >= 2]
    if len(rows) < 2 or len(rows[0]) < 2:
        return []
    ncol = len(rows[0])
    # 머리글: 숫자가 든 셀이 절반 미만인 앞쪽 행들
    nh = 0
    while nh < len(rows) - 1 and sum(has_num(c) for c in rows[nh][1:]) < max(1, (ncol - 1) / 2):
        nh += 1
    nh = max(nh, 1)
    while nh < len(rows) - 1 and not rows[nh][0]:   # 행 이름이 빈 행 = 두 번째 머리글 (예: 모델 번호 -01, -02)
        nh += 1
    heads = [""] * ncol
    for hi, r in enumerate(rows[:nh]):
        last = None
        for j, c in enumerate(r):
            if hi == 0:                                  # 첫 머리글 행의 병합 셀만 왼쪽 값을 이어받음
                c = c if c else (last if j > 0 else None)
                last = c
            if c and c not in heads[j]:
                heads[j] = (heads[j] + " " + c).strip()
    numeric = lambda h: bool(re.fullmatch(r"[\d\s.,×x/λϕ±%\-]*", h))
    if sum(1 for h in heads[1:] if h and not numeric(h)) < (ncol - 1) / 2:
        return []                                    # 머리글을 못 찾은 표(그림 속 숫자 등)는 버림
    out = []
    for r in rows[nh:]:
        label = r[0] or ""
        parts = [f"{heads[j] or f'col{j}'} = {r[j]}" for j in range(1, ncol) if r[j] and r[j] not in ("–", "-", "—")]
        if parts:
            out.append(f"{label} | " + "; ".join(parts))
    return out


def main():
    base = [json.loads(l) for l in (ROOT / "data" / "chunks.jsonl").open(encoding="utf-8")]
    added = []
    for doc_id, (cat, title, _) in SOURCES.items():
        doc = pymupdf.open(RAW / f"{doc_id}.pdf")
        for pno, page in enumerate(doc, start=1):
            for ti, t in enumerate(page.find_tables().tables):
                lines = linearize(t.extract())
                if len(lines) < 1:
                    continue
                buf, k = [], 0
                for ln in lines + [None]:
                    if ln is None or (buf and len("\n".join(buf + [ln])) > MAXLEN):
                        if buf:
                            added.append({"chunk_id": f"{doc_id}#p{pno}-t{ti}-{k}", "doc_id": doc_id, "category": cat,
                                          "title": title, "page": pno, "kind": "table",
                                          "text": f"[표] {title} p.{pno}\n" + "\n".join(buf)})
                            k += 1
                        buf = []
                    if ln is not None:
                        buf.append(ln)
    with (ROOT / "data" / "chunks_v2.jsonl").open("w", encoding="utf-8") as f:
        for r in base + added:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"base {len(base)} + table chunks {len(added)} = {len(base) + len(added)}")


if __name__ == "__main__":
    main()
