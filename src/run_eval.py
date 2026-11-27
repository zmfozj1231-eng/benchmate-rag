"""실험 실행.

  python src/run_eval.py translate        # 한국어 질문 -> 영어 검색어 (LLM)
  python src/run_eval.py retrieval        # 검색기 비교 (Hit@1, Hit@5, MRR@10)
  python src/run_eval.py generate closed  # 문서 없이 LLM만
  python src/run_eval.py generate rag     # 검색 + 근거 답변
  python src/run_eval.py score            # 답변 채점, 표 저장

각 단계 결과는 results/ 에 캐시되어, 중간에 끊겨도 이어서 돌릴 수 있다.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from retrieve import BM25, Dense, load_chunks, rrf

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
TOPK_CTX = 4


def load_qa():
    return [json.loads(l) for l in (ROOT / "data" / "qa_eval.jsonl").open(encoding="utf-8")]


def jload(p, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def jsave(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------- 1. 질의 번역 ----------------
def stage_translate():
    from llm import LLM
    p = RES / "translations.json"
    tr = jload(p, {})
    llm = LLM()
    for q in load_qa():
        if q["qid"] in tr:
            continue
        tr[q["qid"]] = llm.translate(q["question"])
        print(q["qid"], q["question"], "->", tr[q["qid"]], flush=True)
        jsave(p, tr)


# ---------------- 2. 검색 평가 ----------------
def build_retrievers(chunks):
    return BM25(chunks), Dense(chunks)


def run_retrievers(qa, chunks, bm, de, tr, k=10):
    """질문마다 5가지 설정의 상위 k 구절 인덱스를 반환."""
    out = {}
    for q in qa:
        ko, en = q["question"], tr.get(q["qid"], q["question"])
        r = {
            "BM25 (한국어 질문)": bm.search(ko, k),
            "BM25 (영어 번역 질문)": bm.search(en, k),
            "Dense (한국어 질문)": de.search(ko, k),
            "Dense (영어 번역 질문)": de.search(en, k),
        }
        r["Hybrid (BM25-영어 + Dense-한국어)"] = rrf([r["BM25 (영어 번역 질문)"], r["Dense (한국어 질문)"]], k)
        out[q["qid"]] = {name: [i for i, _ in res] for name, res in r.items()}
    return out


def gold_rank(ids, chunks, gold):
    g = {tuple(x) for x in gold}
    for rank, i in enumerate(ids, 1):
        if (chunks[i]["doc_id"], chunks[i]["page"]) in g:
            return rank
    return None


def stage_retrieval():
    chunks, qa = load_chunks(), load_qa()
    tr = jload(RES / "translations.json", {})
    bm, de = build_retrievers(chunks)
    runs = run_retrievers(qa, chunks, bm, de, tr)
    jsave(RES / "retrieval_runs.json", runs)
    rows, per_q = [], []
    for name in next(iter(runs.values())):
        ranks = [gold_rank(runs[q["qid"]][name], chunks, q["gold"]) for q in qa if q["gold"]]
        rows.append({"retriever": name,
                     "Hit@1": sum(r == 1 for r in ranks) / len(ranks),
                     "Hit@4": sum(r is not None and r <= 4 for r in ranks) / len(ranks),
                     "Hit@10": sum(r is not None for r in ranks) / len(ranks),
                     "MRR@10": sum(1 / r for r in ranks if r) / len(ranks)})
        for q, r in zip([q for q in qa if q["gold"]], ranks):
            per_q.append({"qid": q["qid"], "type": q["type"], "retriever": name, "rank": r})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "retrieval.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_q).to_csv(RES / "retrieval_per_question.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


# ---------------- 3. 답변 생성 ----------------
def best_retriever():
    """검색 평가에서 Hit@4 (동점이면 MRR@10) 가 가장 높은 설정을 RAG 에 쓴다."""
    r = pd.read_csv(RES / "retrieval.csv").sort_values(["Hit@4", "MRR@10"], ascending=False)
    return r.retriever.iloc[0]


MODELS = {"1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "3b": "Qwen/Qwen2.5-3B-Instruct"}


def stage_generate(mode, size="1.5b"):
    if (RES / f"skip_{mode}_{size}").exists():   # 시간 제약으로 생략한 설정 (보고서에 명시)
        print("skip", mode, size)
        return
    from llm import LLM
    chunks, qa = load_chunks(), load_qa()
    p = RES / f"answers_{mode}_{size}.json"
    ans = jload(p, {})
    llm = LLM(MODELS[size])
    runs = jload(RES / "retrieval_runs.json", {})
    RAG_RETRIEVER = best_retriever()
    (RES / "rag_retriever.txt").write_text(RAG_RETRIEVER, encoding="utf-8")
    print("RAG retriever:", RAG_RETRIEVER, flush=True)
    for q in qa:
        if q["qid"] in ans:
            continue
        if mode == "closed":
            text, sec, ntok = llm.answer_closed(q["question"])
            ctx = []
        else:
            ctx = runs[q["qid"]][RAG_RETRIEVER][:TOPK_CTX]
            text, sec, ntok = llm.answer_rag(q["question"], [chunks[i] for i in ctx])
        ans[q["qid"]] = {"answer": text, "ctx": ctx, "sec": round(sec, 1), "prompt_tokens": ntok}
        print(f"{q['qid']} ({sec:.0f}s) {q['question']}\n  -> {text[:160]}", flush=True)
        jsave(p, ans)


# ---------------- 4. 채점 ----------------
def norm(s):
    s = s.lower().replace("µ", "μ").replace("×", "x").replace("−", "-").replace("–", "-")
    return re.sub(r"\s+", "", s)


REFUSE_RE = re.compile(r"찾을\s*수\s*없|문서에\s*(없|나와\s*있지\s*않|언급)|알\s*수\s*없|정보가\s*없|제공되지\s*않")


def is_refusal(a):
    return bool(REFUSE_RE.search(a))


def key_match(a, keys):
    na = norm(a)
    return all(any(norm(k) in na for k in grp) for grp in keys)


def stage_score():
    chunks, qa = load_chunks(), load_qa()
    rows, detail = [], []
    for mode, size in [("closed", "1.5b"), ("rag", "1.5b"), ("closed", "3b"), ("rag", "3b")]:
        ans = jload(RES / f"answers_{mode}_{size}.json", {})
        if len(ans) < 50:
            continue
        from llm import cited_ids
        A = [q for q in qa if q["gold"] and q["qid"] in ans]
        U = [q for q in qa if not q["gold"] and q["qid"] in ans]
        correct = [key_match(ans[q["qid"]]["answer"], q["keys"]) and not is_refusal(ans[q["qid"]]["answer"]) for q in A]
        false_ref = [is_refusal(ans[q["qid"]]["answer"]) for q in A]
        right_ref = [is_refusal(ans[q["qid"]]["answer"]) for q in U]
        cite_ok, cite_any = [], []
        for q in A:
            a = ans[q["qid"]]
            if mode != "rag":
                continue
            c = [a["ctx"][i - 1] for i in cited_ids(a["answer"]) if 0 < i <= len(a["ctx"])]
            cite_any.append(bool(c))
            g = {tuple(x) for x in q["gold"]}
            cite_ok.append(any((chunks[i]["doc_id"], chunks[i]["page"]) in g for i in c))
        rows.append({
            "model": f"Qwen2.5-{size.upper()}",
            "mode": "LLM 단독 (문서 없음)" if mode == "closed" else f"RAG (top-{TOPK_CTX})",
            "정답률 (답 있는 40문항)": sum(correct) / len(A),
            "잘못된 거부율 (답 있는 40문항)": sum(false_ref) / len(A),
            "올바른 거부율 (답 없는 10문항)": sum(right_ref) / len(U) if U else None,
            "근거 표기율": sum(cite_any) / len(cite_any) if cite_any else None,
            "근거 정확도": sum(cite_ok) / len(cite_ok) if cite_ok else None,
            "평균 생성 시간(s)": sum(ans[q]["sec"] for q in ans) / len(ans),
        })
        for q in qa:
            if q["qid"] not in ans:
                continue
            a = ans[q["qid"]]["answer"]
            detail.append({"qid": q["qid"], "type": q["type"], "model": size, "mode": mode, "question": q["question"],
                           "answer": a, "correct": key_match(a, q["keys"]) and not is_refusal(a) if q["gold"] else None,
                           "refusal": is_refusal(a)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "generation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(detail).to_csv(RES / "generation_per_question.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    stage = sys.argv[1]
    if stage == "translate":
        stage_translate()
    elif stage == "retrieval":
        stage_retrieval()
    elif stage == "generate":
        stage_generate(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "1.5b")
    elif stage == "score":
        stage_score()
