"""검색기 세 종류: BM25(키워드), Dense(다국어 임베딩), Hybrid(RRF 결합)."""
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
EMB_MODEL = "intfloat/multilingual-e5-small"


def load_chunks():
    return [json.loads(l) for l in (ROOT / "data" / "chunks.jsonl").open(encoding="utf-8")]


def tokenize(t: str):
    t = t.lower().replace("µ", "μ").replace("×", "x")
    return re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*|[가-힣]+|[μλπ°%]", t)


class BM25:
    name = "bm25"

    def __init__(self, chunks):
        self.chunks = chunks
        self.bm = BM25Okapi([tokenize(c["title"] + " " + c["text"]) for c in chunks])

    def search(self, query, k=10):
        s = self.bm.get_scores(tokenize(query))
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]


class Dense:
    name = "dense"

    def __init__(self, chunks, model_name=EMB_MODEL, cache=ROOT / "data" / "emb_e5small.npy"):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(model_name, device="cpu")
        if cache.exists() and np.load(cache).shape[0] == len(chunks):
            self.emb = np.load(cache)
        else:
            texts = ["passage: " + c["title"] + "\n" + c["text"] for c in chunks]
            self.emb = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            np.save(cache, self.emb)

    def search(self, query, k=10):
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        s = self.emb @ q
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]


def rrf(result_lists, k=10, c=60):
    """Reciprocal Rank Fusion: 순위만으로 여러 검색 결과를 합친다."""
    score = {}
    for res in result_lists:
        for rank, (i, _) in enumerate(res):
            score[i] = score.get(i, 0.0) + 1.0 / (c + rank + 1)
    return sorted(score.items(), key=lambda x: -x[1])[:k]
