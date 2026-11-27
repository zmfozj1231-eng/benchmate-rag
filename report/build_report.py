"""results/ 의 표를 읽어 report.html 의 빈칸을 채우고, Edge 로 PDF 를 만든다.

  python report/build_report.py <GitHub URL>
"""
import html
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pymupdf

R = Path(__file__).resolve().parent
ROOT = R.parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from sources import SOURCES  # noqa: E402
from report_text import ABSTRACT, CONCLUSION, DISCUSSION, results_html  # noqa: E402

GITHUB_URL = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/________/benchmate-rag"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

t = (R / "report.html").read_text(encoding="utf-8")

# 표 1: 문서
chunks = [json.loads(l) for l in (ROOT / "data" / "chunks.jsonl").open(encoding="utf-8")]
nchunk = Counter(c["doc_id"] for c in chunks)
rows = []
for d, (cat, title, _) in SOURCES.items():
    pages = len(pymupdf.open(ROOT / "data" / "raw" / f"{d}.pdf"))
    rows.append(f'<tr><td class="l">{cat}</td><td class="l">{html.escape(title)} <code>{d}</code></td>'
                f"<td>{pages}</td><td>{nchunk[d]}</td></tr>")
rows.append(f'<tr><td class="l" colspan="2"><b>합계</b></td><td><b>{sum(len(pymupdf.open(ROOT / "data" / "raw" / f"{d}.pdf")) for d in SOURCES)}</b></td>'
            f"<td><b>{len(chunks)}</b></td></tr>")
t = t.replace("{{TABLE_DOCS}}", "\n".join(rows))

qa = [json.loads(l) for l in (ROOT / "data" / "qa_eval.jsonl").open(encoding="utf-8")]
ty = Counter(q["type"] for q in qa)
for k, v in {"N_SPEC": "spec", "N_PROC": "procedure", "N_TROUBLE": "troubleshoot", "N_CONCEPT": "concept"}.items():
    t = t.replace("{{" + k + "}}", str(ty[v]))

t = t.replace("{{GITHUB_URL}}", html.escape(GITHUB_URL))
t = t.replace("{{ABSTRACT}}", ABSTRACT)
t = t.replace("{{RESULTS}}", results_html())
t = t.replace("{{DISCUSSION}}", DISCUSSION)
t = t.replace("{{CONCLUSION}}", CONCLUSION)
assert "{{" not in t, "빈칸이 남아 있음"

out_html = R / "report_filled.html"
out_html.write_text(t, encoding="utf-8")
out_pdf = R / "1102643012.pdf"
import tempfile  # noqa: E402

with tempfile.TemporaryDirectory() as prof:  # 이미 열린 Edge 창과 분리된 프로필
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                    f"--print-to-pdf={out_pdf}", out_html.as_uri()], timeout=180)
print("PDF:", out_pdf, len(pymupdf.open(out_pdf)), "pages")
