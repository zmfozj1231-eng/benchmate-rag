"""sources.py 의 공개 PDF를 data/raw/ 로 내려받는다."""
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
from sources import SOURCES

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for doc_id, (_, title, url) in SOURCES.items():
        out = RAW / f"{doc_id}.pdf"
        if out.exists():
            continue
        r = requests.get(url, headers={"User-Agent": UA}, timeout=120)
        if not r.content.startswith(b"%PDF"):
            print("FAIL (not a PDF):", doc_id, url)
            continue
        out.write_bytes(r.content)
        print(f"OK {doc_id} {len(r.content):,} bytes")


if __name__ == "__main__":
    main()
