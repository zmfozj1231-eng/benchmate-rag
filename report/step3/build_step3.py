"""Step 3 기술 보고서: results/step3/ 의 표를 읽어 HTML 을 만들고 Edge 로 PDF 를 만든다.

  python report/step3/build_step3.py <GitHub URL>
"""
import html
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import pymupdf

R = Path(__file__).resolve().parent
ROOT = R.parents[1]
RES = ROOT / "results" / "step3"
sys.path.insert(0, str(ROOT / "src"))
from run_eval import is_refusal, key_match  # noqa: E402

URL = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/zmfozj1231-eng/benchmate-rag"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

pct = lambda x: "–" if pd.isna(x) else f"{x * 100:.1f}%"
f3 = lambda x: f"{x:.3f}"
qa = {json.loads(l)["qid"]: json.loads(l) for l in (ROOT / "data" / "qa_eval.jsonl").open(encoding="utf-8")}
ch_v2 = [json.loads(l) for l in (ROOT / "data" / "chunks_v2.jsonl").open(encoding="utf-8")]
n_tab = sum(1 for c in ch_v2 if c.get("kind") == "table")
syn = [json.loads(l) for l in (ROOT / "data" / "synth_train.jsonl").open(encoding="utf-8")]
sft = [json.loads(l) for l in (ROOT / "data" / "sft_train.jsonl").open(encoding="utf-8")]
sft_k = Counter(d["kind"] for d in sft)
ret = pd.read_csv(RES / "retrieval.csv").set_index("setting")
RAG_RET = (RES / "rag_retriever.txt").read_text(encoding="utf-8").strip()
gen = pd.read_csv(RES / "generation.csv").set_index("setting") if (RES / "generation.csv").exists() else pd.DataFrame()
HAS_GEN = len(gen) >= 4
lg = pd.read_csv(RES / "lora_train_log.csv") if (RES / "lora_train_log.csv").exists() else pd.DataFrame()

S2_15, S2_3 = "Step 2: Qwen2.5-1.5B RAG (v1 말뭉치, 기본 e5)", "Step 2: Qwen2.5-3B RAG (v1 말뭉치, 기본 e5)"
S3_B, S3_L = "Step 3: Qwen2.5-1.5B RAG (v2 말뭉치, 튜닝 e5)", "Step 3: Qwen2.5-1.5B + LoRA RAG (v2, 튜닝 e5)"
H = lambda s, c: ret.loc[s, c]
G = lambda s, c: gen.loc[s, c]
ACC, FREF, RREF, CITE, CACC = "정답률", "잘못된 거부율", "올바른 거부율", "근거 표기율", "근거 정확도"
NQ = int(gen["답 있는 문항 수"].iloc[0]) if HAS_GEN else 0


def table_retrieval():
    best = ret["Hit@4"].max()
    rows = []
    for s, r in ret.iterrows():
        b = ' class="best"' if r["Hit@4"] == best else ""
        rows.append(f'<tr{b}><td>{r.corpus}</td><td class="l">{s.split(" · ")[1]}</td><td>{f3(r["Hit@1"])}</td>'
                    f'<td>{f3(r["Hit@4"])}</td><td>{f3(r["Hit@10"])}</td><td>{f3(r["MRR@10"])}</td></tr>')
    return ('<table><tr><th>말뭉치</th><th class="l">검색 설정</th><th>Hit@1</th><th>Hit@4</th><th>Hit@10</th><th>MRR@10</th></tr>'
            + "\n".join(rows) + "</table>")


def table_rank_examples():
    pq = pd.read_csv(RES / "retrieval_per_question.csv").pivot(index="qid", columns="setting", values="rank")
    cols = ["v1 · Dense 기본 e5 (한국어)", "v2 · Dense 기본 e5 (한국어)", "v2 · Dense 튜닝 e5 (한국어)", "v2 · Hybrid (BM25 영어 + 튜닝 e5)"]
    rk = lambda q, c: "–" if pd.isna(pq.loc[q, c]) else str(int(pq.loc[q, c]))
    ex = [("Q06", "표에만 있는 수치(픽셀 피치 17 × 17 µm)"), ("Q10", "표의 특정 행·열(UHSP 532 nm)"),
          ("Q21", "본문 문장(권장 빔 지름)"), ("Q28", "본문 문장(위상 요동과 구동 주파수)"), ("Q38", "본문 문장(GPIO 전원)")]
    rows = [f'<tr><td>{q}</td><td class="l">{d}</td>' + "".join(f"<td>{rk(q, c)}</td>" for c in cols) + "</tr>" for q, d in ex]
    return ('<table class="ex"><tr><th>문항</th><th class="l">정답이 있는 곳</th><th>v1·기본 e5</th><th>v2·기본 e5</th><th>v2·튜닝 e5</th>'
            '<th>v2·Hybrid(튜닝)</th></tr>' + "\n".join(rows) + "</table>")


def table_generation():
    cols = [ACC, FREF, RREF, CITE, CACC, "평균 생성 시간(s)"]
    order = [S2_15, S2_3, S3_B, S3_L]
    rows = []
    for s in order:
        if s not in gen.index:
            continue
        r = gen.loc[s]
        cells = ["–" if pd.isna(r[c]) else (f"{r[c]:.0f}" if "시간" in c else pct(r[c])) for c in cols]
        b = ' class="best"' if s == S3_L else ""
        rows.append(f'<tr{b}><td class="l">{s.split(": ")[0]}</td><td class="l">{html.escape(s.split(": ")[1])}</td>'
                    + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "".join(f"<th>{c.replace(' (', '<br>(')}</th>" for c in cols)
    return f'<table><tr><th class="l">단계</th><th class="l">설정</th>{head}</tr>' + "\n".join(rows) + "</table>"


def hit_split(which):
    d = pd.read_csv(RES / "generation_per_question.csv")
    d = d[(d.setting == which) & d["hit@4"].notna()]
    h = d[d["hit@4"] == True]  # noqa: E712
    return len(h), h.correct.astype(bool).mean(), h.refusal.astype(bool).mean()


def ans(which, q):
    a = json.load(open(RES / f"answers_{which}.json", encoding="utf-8"))[q]["answer"]
    a = " ".join(a.split())
    return html.escape(a if len(a) < 150 else a[:150] + " …")


def table_examples():
    d = pd.read_csv(RES / "generation_per_question.csv")
    w = d.pivot(index="qid", columns="setting", values="correct")
    rf = d.pivot(index="qid", columns="setting", values="refusal")
    pick = []
    fixed = [q for q in w.index if q.startswith("Q") and w.loc[q, "lora"] == True and w.loc[q, "base"] != True]  # noqa: E712
    broke = [q for q in w.index if q.startswith("Q") and w.loc[q, "lora"] != True and w.loc[q, "base"] == True]  # noqa: E712
    unans = [q for q in w.index if q.startswith("U") and rf.loc[q, "lora"] != True]  # noqa: E712
    pick += [(q, "LoRA 후 정답") for q in fixed[:3]] + [(q, "LoRA 후 오답") for q in broke[:2]] + [(q, "답 없는데 답함") for q in unans[:1]]
    rows = [f'<tr><td>{q}</td><td class="l">{html.escape(qa[q]["question"])}</td><td class="l">{ans("base", q)}</td>'
            f'<td class="l">{ans("lora", q)}</td><td class="l">{n}</td></tr>' for q, n in pick]
    return ('<table class="ex"><tr><th>문항</th><th class="l">질문</th><th class="l">1.5B (검색 개선)</th><th class="l">1.5B + LoRA</th>'
            '<th class="l">구분</th></tr>' + "\n".join(rows) + "</table>"), len(fixed), len(broke)


def gen_section():
    if not HAS_GEN:
        return "<p>(생성 실험 진행 중)</p>"
    nb, ab, rb = hit_split("base")
    nl, al, rl = hit_split("lora")
    ex, nfix, nbroke = table_examples()
    loss_txt = ""
    if len(lg):
        first, last = lg.loss.head(10).mean(), lg.loss.tail(10).mean()
        loss_txt = (f"LoRA 학습은 {len(lg)}단계(예시 {len(sft)}개, 1 epoch)에 {lg.sec.iloc[-1] / 60:.0f}분이 걸렸고, "
                    f"처음 10단계 평균 손실 {first:.2f}가 마지막 10단계 평균 {last:.2f}로 내려갔다(그림 6).")
    return f"""
<p>표 6과 그림 5는 Step 2의 결과와 Step 3의 두 조건을 비교한 것이다. CPU를 다른 시뮬레이션과 함께 쓰는 환경에서 문항당 생성 시간이 최대 200초를 넘어, Step 3의 "검색 개선" 조건은 제출 기한 안에 Q01–Q{NQ:02d}까지만 생성하였다. 따라서 표 6의 정답률·잘못된 거부율·근거 지표는 네 조건 모두 같은 답 있는 {NQ}문항으로 다시 계산하였고(Step 2 보고서의 40문항 수치와 조금 다르다), 올바른 거부율은 답 없는 10문항을 생성한 조건만 표시하였다. "검색 개선"은 생성 모델을 그대로 두고 말뭉치(v2)와 검색기({html.escape(RAG_RET)})만 바꾼 조건이고,
"LoRA"는 여기에 생성 모델 미세 튜닝을 더한 조건이다. {loss_txt}</p>
{table_generation()}
<p class="cap">표 6. 단계별 RAG 생성 결과(답 있는 {NQ}문항, 답 없는 10문항). 정답률은 채점 키워드 자동 판정. 생성 시간은 CPU 공유 상황에 따라 크게 달라져 비교 의미가 작다. 근거 정확도는 답의 [n] 표기 중 정답 쪽을 가리키는 것이 있는 비율. 굵은 행은 LoRA 조건.</p>
<figure><img src="../../results/step3/figures/fig5_generation.png" style="width:90%"><div class="cap">그림 5. 단계별 정답률, 거부율, 근거 표기율.</div></figure>
<p>검색만 개선했을 때 1.5B 모델의 정답률은 {pct(G(S2_15, ACC))}에서 {pct(G(S3_B, ACC))}로 바뀌었다. LoRA를 더하면 정답률 {pct(G(S3_L, ACC))},
잘못된 거부율 {pct(G(S3_L, FREF))}(검색 개선만: {pct(G(S3_B, FREF))}), 근거 표기율 {pct(G(S3_L, CITE))}(검색 개선만: {pct(G(S3_B, CITE))}), 근거 정확도 {pct(G(S3_L, CACC))}였고,
답 없는 질문의 올바른 거부율은 {pct(G(S3_L, RREF))}였다. 즉 검색 지표의 개선(Hit@4 {f3(H('v1 · Dense 기본 e5 (한국어)', 'Hit@4'))} → {f3(H(RAG_RET, 'Hit@4'))})이 생성 정답률 개선으로 이어지지 않았고, LoRA는 거의 모든 질문을 거부하는 쪽으로 무너졌다. 참고로 Step 2에서 모델을 3B로 키운 경우의 정답률은 {pct(G(S2_3, ACC))}, 거부율은 {pct(G(S2_3, FREF))}였다.</p>
<p>검색과 생성의 몫을 나누기 위해 정답 쪽이 상위 4개 안에 들어간 문항만 따로 보면, 검색 개선 조건은 {nb}문항 중 정답률 {pct(ab)}·거부율 {pct(rb)},
LoRA 조건은 {nl}문항 중 정답률 {pct(al)}·거부율 {pct(rl)}였다. 정답 구절을 받고도 원래 모델이 절반 가까이 거부한다는 점에서, 이 규모(1.5B)에서는 검색보다 생성 모델의 근거 활용 능력이 병목이다. 문항 단위로는 LoRA 후 새로 맞힌 문항이 {nfix}개, 새로 틀린 문항이 {nbroke}개였다(표 7).</p>
{ex}
<p class="cap">표 7. LoRA 전후 답변 사례. 답변은 길이에 맞춰 일부 생략.</p>
<figure><img src="../../results/step3/figures/fig6_lora_loss.png" style="width:60%"><div class="cap">그림 6. LoRA 학습 손실.</div></figure>
"""


ABSTRACT = (f"Step 2에서 구현한 광학 장비 문서 RAG 도우미 '벤치메이트'의 두 병목, 즉 표 수치를 못 읽는 문제와 근거가 있어도 답을 거부하는 문제를 데이터 확장과 미세 튜닝으로 개선하고자 하였다. "
            f"데이터는 두 방향으로 확장하였다. PDF 표를 행 단위 문장으로 바꾼 표 구절 {n_tab}개를 추가해 말뭉치를 344개에서 {len(ch_v2)}개 구절로 늘렸고, "
            f"평가 문항의 정답 쪽을 제외한 구절에서 LLM으로 한국어 질문·근거 답 {len(syn)}쌍을 합성하였다. "
            f"이 쌍으로 다국어 임베딩(multilingual-e5-small)을 대조 학습하고, 근거 답변 {sft_k['answer']}개와 거부 {sft_k['refuse']}개로 Qwen2.5-1.5B를 LoRA로 미세 튜닝하였다. "
            f"검색에서는 표 구절을 넣자 기본 임베딩의 Hit@4가 {f3(H('v1 · Dense 기본 e5 (한국어)', 'Hit@4'))}에서 {f3(H('v2 · Dense 기본 e5 (한국어)', 'Hit@4'))}로 떨어졌으나, "
            f"튜닝 임베딩은 {f3(H('v2 · Dense 튜닝 e5 (한국어)', 'Hit@4'))}로 회복했고, BM25와 결합한 Hybrid는 {f3(H(RAG_RET, 'Hit@4'))}로 전 단계 최고치를 넘었다. ")
if HAS_GEN:
    ABSTRACT += (f"생성에서는 같은 1.5B 모델의 정답률이 Step 2의 {pct(G(S2_15, ACC))}에서 검색 개선 후 {pct(G(S3_B, ACC))}, LoRA 후 {pct(G(S3_L, ACC))}가 되었고, "
                 f"잘못된 거부율은 {pct(G(S2_15, FREF))}에서 {pct(G(S3_L, FREF))}로 높아졌다(시간 제약으로 답 있는 {NQ}문항 기준). 검색 개선이 생성 개선으로 이어지지 않았고, 소규모 LoRA는 과잉 거부로 무너졌다는 부정적 결과와 그 원인을 분석하였다. ")
ABSTRACT += "모든 실험은 유료 API와 GPU 없이 연구실 PC의 CPU에서 수행하였다."

DISC = f"""
<p><b>표 구절은 양날의 검이다.</b> 표를 행 단위로 바꾸자 표에만 있던 수치(Q06의 17 × 17 µm, Q10의 UHSP 532 nm 응답 시간)가 1위로 검색되었다. 그러나 기본 임베딩에서는 "[표] … = …" 형태의 구절이
질문과 관계없이 위로 올라와 본문 문장이 정답인 증상·원인 질문을 밀어냈다(표 5의 Q21, Q28, Q38). 같은 정보를 다른 형식으로 하나 더 넣는 데이터 확장은 검색기가 그 형식을 학습하지 않으면 오히려 해가 될 수 있다.
합성 질문 중 표 구절을 정답으로 하는 쌍이 포함된 튜닝 임베딩은 이 형식에 적응하여 v2 말뭉치에서 성능을 회복하였다.</p>
<p><b>작은 합성 데이터의 미세 튜닝은 범위가 좁다.</b> 튜닝 임베딩은 v2 말뭉치에서는 기본 모델보다 나았지만, 표 구절이 없는 v1 말뭉치에서는 Hit@4가 {f3(H('v1 · Dense 기본 e5 (한국어)', 'Hit@4'))}에서 {f3(H('v1 · Dense 튜닝 e5 (한국어)', 'Hit@4'))}로 떨어졌다.
{len(syn)}쌍, 4 epoch의 학습이 v2 말뭉치의 구절 분포에 맞춰진 것으로 보인다. 최종 성능의 상당 부분은 서로 다른 방식으로 틀리는 BM25(번역 질문)와 임베딩을 RRF로 합친 데서 나왔다.
학습 설정(epoch 수 등)을 평가 50문항으로 고르면 평가가 오염되므로, 본 보고서에서는 한 가지 설정만 시험하였다. 합성 데이터에서 검증 세트를 따로 떼어 설정을 고르는 것이 다음 개선 과제이다.</p>
<p><b>평가의 한계.</b> 평가 세트는 Step 2와 같은 50문항으로, 학습 데이터에는 이 문항들의 정답 쪽을 넣지 않았다. 다만 합성 질문과 평가 질문을 같은 사람(LLM 보조)이 만들었으므로 말투가 비슷할 수 있고,
40문항(생성은 {NQ}문항) 규모에서 1문항은 약 2.5–2.7%p에 해당하므로 몇 %p의 차이는 우연일 수 있다. 키워드 자동 채점의 한계(Step 2 보고서 4장)도 그대로 남아 있다.
합성 질문·답은 Claude(Anthropic의 LLM)를 이용해 문서 구절에서 만들었고, 답에 쓰인 수치가 원문 구절에 있는지 스크립트로 대조하였다.</p>
""" + (f"""<p><b>LoRA는 '거부'를 과하게 배웠다.</b> LoRA 모델의 잘못된 거부율은 {pct(G(S3_L, FREF))}로, 같은 검색 결과를 쓴 원래 모델({pct(G(S3_B, FREF))})보다 크게 높았다.
학습 예시 {sft_k['answer'] + sft_k['refuse']}개 중 거부가 {sft_k['refuse']}개({sft_k['refuse'] / (sft_k['answer'] + sft_k['refuse']):.0%})였고, 거부 예시의 문맥은 정답 구절만 빠졌을 뿐 같은 문서의 비슷한 구절이라
"근거가 있는가"를 구별하기 어려웠다. 1 epoch, 104개 예시로는 이 구별을 배우지 못하고, 손실을 가장 쉽게 줄이는 짧은 거부 문장을 기본 답으로 택한 것으로 보인다(학습 손실도 충분히 내려가지 않았다, 그림 6).
즉 RQ3에 대한 답은 부정적이며, 생성 모델 튜닝에는 거부 비율을 평가 분포(답 있음 80%)에 가깝게 낮추고, 예시 수와 epoch을 늘리며, 검증 세트로 거부율을 확인하는 절차가 필요하다.
CPU 환경에서 학습 1회에 3시간이 걸려 이번 기한 안에는 재학습하지 못하였다.</p>
""" if HAS_GEN and G(S3_L, FREF) > G(S3_B, FREF) + 0.15 else "") + f"""<p><b>실용성.</b> CPU에서 LoRA 학습은 예시 1개에 1분 이상 걸렸다(연구실의 다른 시뮬레이션과 CPU를 함께 사용). 그럼에도 학습 가능한 파라미터가 약 218만 개(전체의 0.14%)에 불과해
어댑터 파일은 수 MB 수준이며, 연구실 PC 안에서 학습과 추론이 모두 끝난다. 실험 노트나 내부 문서를 외부 API로 보내지 않아도 된다는 점은 연구실 도구로서의 장점이다.</p>
"""

CONC = f"""
<p>Term Project #2는 세 단계에 걸쳐 광학 연구실 신입 연구자를 위한 장비 문서 도우미를 만들었다. Step 1에서 사용자와 불편함을 정의하였고, Step 2에서 공개 문서 9종과 평가 50문항으로
RAG 프로토타입을 구현해 다국어 임베딩이 한국어 질문으로 영어 문서를 찾을 수 있으며 문서 근거가 환각을 막는다는 것을 확인하였다. Step 3에서는 Step 2가 찾아낸 병목을 겨냥해
표 구절 추가와 합성 질문으로 데이터를 확장하고, 검색 모델과 생성 모델을 각각 미세 튜닝하였다. 그 결과 검색 Hit@4는 {f3(H('v1 · Dense 기본 e5 (한국어)', 'Hit@4'))}에서 {f3(H(RAG_RET, 'Hit@4'))}로 올랐다.
""" + (f"""그러나 생성 정답률은 같은 1.5B 모델 기준 {pct(G(S2_15, ACC))}에서 검색 개선 후 {pct(G(S3_B, ACC))}, LoRA 후 {pct(G(S3_L, ACC))}로 오히려 낮아졌다. 검색이 좋아져도 작은 생성 모델이 근거를 활용하지 못하면 최종 답이 나아지지 않으며,
적은 데이터로 한 LoRA 튜닝은 거부 쪽으로 쏠렸다. 이 부정적 결과는 다음 개선의 우선순위(생성 모델 쪽 데이터 비율과 학습량, 검증 절차)를 분명히 해 준다.""" if HAS_GEN else "") + """
남은 과제는 연구실이 실제로 쓰는 장비 문서(Thorlabs 등)를 추가하는 것, 실제 사용자의 질문을 모아 평가 세트를 넓히는 것, 그리고 합성 데이터에 검증 세트를 두어 학습 설정을 체계적으로 고르는 것이다.</p>
"""

body = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Term Project 2 Step 3 보고서</title>
<style>
@page {{ size: A4; margin: 18mm 17mm; }}
body {{ font-family: "Malgun Gothic", sans-serif; font-size: 10pt; line-height: 1.62; color: #000; }}
h1 {{ font-size: 16pt; margin: 0 0 4px; line-height: 1.35; }} .sub {{ font-size: 9.5pt; margin-bottom: 14px; }}
h2 {{ font-size: 12.5pt; margin: 20px 0 8px; }} h3 {{ font-size: 10.5pt; margin: 14px 0 4px; }}
p {{ margin: 5px 0; text-align: justify; }} .abstract {{ font-size: 9.5pt; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6px 0 4px; page-break-inside: avoid; }}
th, td {{ border-top: 1px solid #000; border-bottom: 1px solid #000; padding: 3px 6px; text-align: center; vertical-align: top; }}
td.l, th.l {{ text-align: left; }} tr.best td {{ font-weight: bold; }} .cap {{ font-size: 8.8pt; margin: 2px 0 10px; }}
figure {{ margin: 8px 0 10px; text-align: center; page-break-inside: avoid; }} figure img {{ max-width: 100%; }}
h2, h3 {{ page-break-after: avoid; }} ul {{ margin: 4px 0 4px 18px; padding: 0; }} li {{ margin: 2px 0; }}
.ref p {{ font-size: 8.8pt; padding-left: 18px; text-indent: -18px; margin: 2px 0; }} code {{ font-family: Consolas, monospace; font-size: 8.6pt; }}
.ex td {{ font-size: 8.3pt; }} pre.flow {{ font-family: Consolas, "Malgun Gothic", monospace; font-size: 8.3pt; border: 1px solid #000; padding: 6px 8px; line-height: 1.45; white-space: pre-wrap; }}
</style></head><body>
<h1>벤치메이트 고도화: 표 구절·합성 질문으로 데이터를 확장하고 검색·생성 모델을 미세 튜닝한 광학 장비 문서 RAG</h1>
<div class="sub">자연어처리 Term Project #2 Step 3 (서비스 고도화) · 이재영 (학번: 1102643012) · 2026. 12. 11.<br>GitHub: {html.escape(URL)}</div>

<h2>요약</h2><div class="abstract">{ABSTRACT}</div>

<h2>1. 서론</h2>
<p>벤치메이트는 SLM 셋업을 처음 맡은 광학 연구실 석사 신입생이 한국어로 질문하면, 영어 장비 매뉴얼과 데이터시트에서 근거 구절을 찾아 문서명·쪽 번호와 함께 답하는 RAG(Lewis et al., 2020) 도우미이다.
Step 2 프로토타입은 공개 문서 9종(151쪽)과 평가 50문항(답 있음 40, 문서에 답 없음 10)으로 평가했으며, 다음 결과를 얻었다.
다국어 임베딩만으로 정답 쪽을 상위 4개 안에 85%까지 찾았고, 문서 근거를 주자 LLM 단독에서 나타난 환각이 사라졌다(답 없는 질문 10개 모두 거부).
반면 생성 모델(Qwen2.5-1.5B)의 정답률은 25%에 그쳤다. 정답 구절을 받고도 표에서 다른 행의 값을 읽거나, 답을 거부하는 경우(40%)가 많았고, 근거 번호를 붙인 답은 15%뿐이었다.</p>
<p>Step 3의 과제는 데이터셋 확장과 모델 미세 튜닝이다. Step 2 보고서에서 세운 계획에 따라 다음 세 가지를 확인하였다.</p>
<ul>
<li><b>RQ1.</b> PDF 표를 행 단위 문장으로 바꿔 넣는 데이터 확장이 검색에 어떤 영향을 주는가</li>
<li><b>RQ2.</b> 합성 한국어 질문으로 다국어 임베딩을 미세 튜닝하면 검색이 나아지는가</li>
<li><b>RQ3.</b> 근거 표기와 거부 기준을 담은 데이터로 생성 모델을 LoRA 튜닝하면 정답률, 근거 표기, 과잉 거부가 개선되는가</li>
</ul>

<h2>2. 방법</h2>
<h3>2.1 데이터 확장 ①: 표 구절</h3>
<p>PyMuPDF의 기본 텍스트 추출은 표를 한 줄의 나열로 풀어 버려 행과 열의 대응이 사라진다(Step 2의 Q04 오류). 이를 해결하기 위해 <code>find_tables()</code>로 각 쪽의 표를 찾고,
머리글 행(숫자가 적은 앞쪽 행과 행 이름이 빈 두 번째 머리글 행)을 열 이름으로 합친 뒤, 각 데이터 행을 "행 이름 | 열 이름 = 값; …" 형태로 직렬화하였다.
머리글을 찾지 못한 표(그림 속 숫자 등)는 버렸다. 예를 들어 Meadowlark 응답 시간 표의 한 행은 다음과 같이 바뀐다.</p>
<pre class="flow">532 nm | STANDARD SPEED Liquid Crystal Response Time AR Coating Range 400 – 800 nm = ≤ 15.0 ms; … AR Coating Range 500 – 1200 nm = ≤ 19.0 ms; Calibrated Wavefront Distortion = λ/7</pre>
<p>이렇게 만든 표 구절 {n_tab}개를 기존 구절에 더해 말뭉치를 344개에서 <b>{len(ch_v2)}개</b>로 늘렸다(v2). 원래 말뭉치를 v1이라 부른다.</p>

<h3>2.2 데이터 확장 ②: 합성 학습 데이터</h3>
<p>학습용 질문은 평가 50문항의 정답 쪽을 <b>제외한</b> 구절에서만 만들었다. 숫자가 8개 이상 들어 있고 목차·연락처·저작권 문구가 아닌 구절 155개 중 문서별로 최대 16개(FLIR은 22개)를 무작위로 골라,
각 구절에 대해 신입 연구자 말투의 한국어 질문과 구절에 근거한 짧은 한국어 답을 LLM(Claude)으로 생성하였다. 정답 유출 2쌍을 제거한 최종 {len(syn)}쌍은 답에 쓰인 수치가 모두 원문 구절에 있는지 스크립트로 확인하였다.
생성 모델용 SFT 데이터는 이 쌍에서 두 종류로 만들었다.</p>
<ul>
<li><b>근거 답변 {sft_k['answer']}개:</b> 튜닝 임베딩으로 검색한 다른 구절 3개와 정답 구절을 섞어 4개 문맥을 만들고(정답 위치는 무작위), 목표 출력은 "답 [n]".</li>
<li><b>거부 {sft_k['refuse']}개:</b> 정답 쪽의 구절을 모두 뺀 4개 문맥을 주고, 목표 출력은 "문서에서 찾을 수 없습니다."</li>
</ul>

<h3>2.3 검색 모델 미세 튜닝</h3>
<p>multilingual-e5-small(Wang et al., 2024)을 sentence-transformers(Reimers &amp; Gurevych, 2019)의 MultipleNegativesRankingLoss로 학습하였다. 이 손실은 (질문, 정답 구절) 쌍에서 같은 배치의 다른 구절을 오답으로 삼는 대조 학습이다.
배치 16, 학습률 2e-5, 4 epoch, warmup 10%로 설정했으며 CPU에서 약 5분이 걸렸다. 검색은 v1·v2 말뭉치 각각에서 BM25(LLM 번역 질문), Dense(한국어 질문, 기본/튜닝 임베딩),
그리고 BM25와 Dense를 RRF(Cormack et al., 2009)로 결합한 Hybrid를 비교하였다. 생성에는 표 구절이 있는 v2 말뭉치에서 Hit@4가 가장 높은 설정을 미리 정한 규칙(동점이면 MRR)에 따라 골라 사용하였다.</p>

<h3>2.4 생성 모델 LoRA 미세 튜닝</h3>
<p>Qwen2.5-1.5B-Instruct(Qwen Team, 2024)의 어텐션 투영(q, k, v, o)에 LoRA(Hu et al., 2021; r=8, α=16, dropout 0.05)를 붙여, 학습 파라미터를 약 218만 개(0.14%)로 제한하였다.
시스템 프롬프트와 입력 형식은 추론 때와 똑같이 두고, 손실은 목표 출력 부분에만 걸었다. 학습률 2e-4, gradient accumulation 4, 1 epoch로 학습하였다.
CPU 시간 제약(예시 1개에 약 1분) 때문에 epoch 수와 같은 설정은 하나만 시험하였다. 3B 모델 대신 1.5B를 튜닝한 것은 Step 2에서 3B의 답변 1개에 평균 146초가 걸렸기 때문이다.</p>

<h3>2.5 평가</h3>
<p>Step 2와 같은 50문항과 지표(Hit@k, MRR@10, 키워드 정답률, 근거 표기율·정확도, 올바른/잘못된 거부율)를 사용하였다(생성 실험은 시간 제약으로 일부 문항만, 3.2절 참고). 재현을 위해 모든 무작위 과정의 시드를 13으로 고정하였다.</p>

<h2>3. 결과</h2>
<h3>3.1 검색 (RQ1, RQ2)</h3>
<p>표 4와 그림 4는 말뭉치와 검색기 조합별 성능이다. 표 구절을 추가하자 BM25의 Hit@4는 {f3(H('v1 · BM25 (영어 번역)', 'Hit@4'))}에서 {f3(H('v2 · BM25 (영어 번역)', 'Hit@4'))}로 올랐지만,
기본 임베딩은 {f3(H('v1 · Dense 기본 e5 (한국어)', 'Hit@4'))}에서 {f3(H('v2 · Dense 기본 e5 (한국어)', 'Hit@4'))}로 크게 떨어졌다. 튜닝 임베딩은 v2에서 {f3(H('v2 · Dense 튜닝 e5 (한국어)', 'Hit@4'))}로 기본 모델보다 높았지만,
v1에서는 {f3(H('v1 · Dense 튜닝 e5 (한국어)', 'Hit@4'))}로 오히려 낮았다. 가장 좋은 설정은 v2에서 BM25와 튜닝 임베딩을 합친 Hybrid로, Hit@4 {f3(H(RAG_RET, 'Hit@4'))}, Hit@10 {f3(H(RAG_RET, 'Hit@10'))}를 기록해
Step 2의 최고치(Hit@4 {f3(H('v1 · Dense 기본 e5 (한국어)', 'Hit@4'))})를 넘었다.</p>
{table_retrieval()}
<p class="cap">표 4. 말뭉치·검색기별 검색 성능 (답이 있는 40문항, 정답은 문서·쪽 단위로 판정). 굵은 행은 Hit@4 최고값이며 생성 실험에 사용.</p>
<figure><img src="../../results/step3/figures/fig4_retrieval.png" style="width:86%"><div class="cap">그림 4. 말뭉치(v1/v2)와 검색기별 Hit@4.</div></figure>
<p>표 5는 문항별 정답 순위 변화의 예이다. 표에만 수치가 있는 질문은 표 구절 덕분에 1위로 올라왔지만, 본문 문장이 정답인 질문은 기본 임베딩에서 10위 밖으로 밀려났다. 튜닝 임베딩과 Hybrid는 이 손실을 상당 부분 되찾았다.</p>
{table_rank_examples()}
<p class="cap">표 5. 문항별 정답 쪽의 검색 순위 (– 는 10위 밖).</p>

<h3>3.2 생성 (RQ3)</h3>
{gen_section()}

<h2>4. 논의</h2>{DISC}
<h2>5. 결론</h2>{CONC}

<h2>참고문헌</h2><div class="ref">
<p>Cormack, G. V., Clarke, C. L. A., &amp; Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. <i>Proceedings of SIGIR 2009</i>, 758–759.</p>
<p>Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2021). LoRA: Low-rank adaptation of large language models. <i>arXiv:2106.09685</i>.</p>
<p>Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., &amp; Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. <i>Advances in Neural Information Processing Systems 33</i>.</p>
<p>Qwen Team. (2024). Qwen2.5 technical report. <i>arXiv:2412.15115</i>.</p>
<p>Reimers, N., &amp; Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. <i>Proceedings of EMNLP-IJCNLP 2019</i>, 3982–3992.</p>
<p>Robertson, S., &amp; Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. <i>Foundations and Trends in Information Retrieval, 3</i>(4), 333–389.</p>
<p>Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., &amp; Wei, F. (2024). Multilingual E5 text embeddings: A technical report. <i>arXiv:2402.05672</i>.</p>
</div></body></html>"""

out = R / "report_step3.html"
out.write_text(body, encoding="utf-8")
pdf = R / "1102643012.pdf"
pdf.unlink(missing_ok=True)
import time  # noqa: E402

prof = tempfile.mkdtemp()
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                f"--print-to-pdf={pdf}", out.as_uri()], timeout=180)
for _ in range(60):                      # Edge 가 명령 종료 뒤에 파일을 마저 쓰는 경우가 있어 기다린다
    if pdf.exists() and pdf.stat().st_size > 0:
        time.sleep(2)
        break
    time.sleep(1)
print("PDF:", pdf, len(pymupdf.open(pdf)), "pages")
