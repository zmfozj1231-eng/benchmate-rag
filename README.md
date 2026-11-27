# 벤치메이트 (BenchMate): 광학 장비 문서 기반 RAG 실험 도우미 — Prototype

숭실대학교 대학원 자연어처리 Term Project #2, Step 2 (Prototype) — 이재영

SLM 셋업을 처음 맡은 광학 연구실 신입 연구자가 **한국어로 질문하면**, 영어로 된 장비 매뉴얼·데이터시트에서
근거 구절을 찾아 **문서명과 쪽 번호를 붙여** 답하는 RAG 파이프라인의 프로토타입이다.
유료 API와 GPU 없이 CPU만으로 전체 실험을 재현할 수 있다.

## 파이프라인

```
한국어 질문 ─┬─ (LLM 번역) 영어 검색어 ─ BM25 ─┐
             └─ 다국어 임베딩(e5-small) ────────┴─ RRF 결합 ─ 상위 4개 구절 ─ Qwen2.5-1.5B-Instruct ─ 근거 표기 답변 / "문서에서 찾을 수 없습니다"
```

## 실행

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/download.py               # 공개 PDF 9종 -> data/raw/
python src/ingest.py                 # 쪽 단위 구절 분할 -> data/chunks.jsonl (344 구절)
python src/run_eval.py translate     # 한국어 질문 -> 영어 검색어
python src/run_eval.py retrieval     # 검색기 5종 비교
python src/run_eval.py generate rag  # RAG 답변
python src/run_eval.py generate closed  # 비교군: 문서 없이 LLM만
python src/run_eval.py score         # 채점 -> results/
python src/make_figures.py           # 그림
```

모델(Hugging Face에서 자동 다운로드): `intfloat/multilingual-e5-small`, `Qwen/Qwen2.5-1.5B-Instruct`.

## 구성

| 경로 | 내용 |
|---|---|
| `src/sources.py` | 말뭉치로 쓰는 공개 문서 9종 목록과 URL |
| `src/download.py`, `src/ingest.py` | 수집, 쪽 단위 구절 분할(900자, 150자 겹침) |
| `src/retrieve.py` | BM25, Dense(다국어 임베딩), RRF Hybrid |
| `src/llm.py` | 번역·답변 프롬프트, 근거 번호 파싱 |
| `src/run_eval.py` | 실험 단계별 실행과 채점 |
| `data/qa_eval.jsonl` | 평가 세트 50문항 (답 있음 40 + 문서에 답 없음 10), 정답 문서·쪽, 채점 키워드 |
| `results/` | 결과 표(csv), 질문별 답변(json), 그림 |
| `report/` | 기술 보고서 |

## 데이터 저작권

장비 문서는 각 제조사의 저작물이므로 PDF와 추출 텍스트는 저장소에 포함하지 않는다.
`src/sources.py`의 공개 URL에서 `src/download.py`로 다시 받을 수 있다.
