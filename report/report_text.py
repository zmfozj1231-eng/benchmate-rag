"""보고서 본문 중 결과에 따라 달라지는 부분. build_report.py 가 불러 쓴다."""
import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def pct(x):
    return f"{x * 100:.1f}%"


def f3(x):
    return f"{x:.3f}"


ret = pd.read_csv(RES / "retrieval.csv")
R = ret.set_index("retriever")
best_hit4 = ret["Hit@4"].max()
RAG_RET = (RES / "rag_retriever.txt").read_text(encoding="utf-8").strip()
gen = pd.read_csv(RES / "generation.csv") if (RES / "generation.csv").exists() else pd.DataFrame()
gq = pd.read_csv(RES / "generation_per_question.csv") if (RES / "generation_per_question.csv").exists() else pd.DataFrame()
qa = {json.loads(l)["qid"]: json.loads(l) for l in (ROOT / "data" / "qa_eval.jsonl").open(encoding="utf-8")}
tr = json.load(open(RES / "translations.json", encoding="utf-8"))


def G(model, mode, col):
    row = gen[(gen.model == model) & (gen["mode"].str.startswith(mode))]
    return row[col].iloc[0]


def table_retrieval():
    rows = []
    for _, r in ret.iterrows():
        cls = ' class="best"' if r["Hit@4"] == best_hit4 else ""
        rows.append(f'<tr{cls}><td class="l">{r.retriever}</td><td>{f3(r["Hit@1"])}</td><td>{f3(r["Hit@4"])}</td>'
                    f'<td>{f3(r["Hit@10"])}</td><td>{f3(r["MRR@10"])}</td></tr>')
    return ('<table><tr><th class="l">검색 설정</th><th>Hit@1</th><th>Hit@4</th><th>Hit@10</th><th>MRR@10</th></tr>'
            + "\n".join(rows) + "</table>")


def table_translation():
    ex = [("Q29", "유전체 미러", "genetic mirror"), ("Q27", "위상 분포 / 위상 영상", "position distribution / pose image"),
          ("Q35", "브루스터 창", "Bruiser nozzle"), ("Q12", "LETO", "LEO"), ("Q25", "평균 몇 W", "in microwatts (mW)")]
    pq = pd.read_csv(RES / "retrieval_per_question.csv").pivot(index="qid", columns="retriever", values="rank")
    rk = lambda q, c: "10위 밖" if pd.isna(pq.loc[q, c]) else f"{int(pq.loc[q, c])}위"
    rows = [f'<tr><td>{q}</td><td class="l">{ko}</td><td class="l">{html.escape(en)}</td>'
            f'<td>{rk(q, "BM25 (영어 번역 질문)")}</td><td>{rk(q, "Dense (한국어 질문)")}</td></tr>' for q, ko, en in ex]
    return ('<table class="ex"><tr><th>문항</th><th class="l">원문 용어</th><th class="l">LLM 번역</th>'
            '<th>BM25(번역)<br>정답 순위</th><th>Dense(한국어)<br>정답 순위</th></tr>' + "\n".join(rows) + "</table>")


def results_html():
    bk, be = R.loc["BM25 (한국어 질문)"], R.loc["BM25 (영어 번역 질문)"]
    dk, de, hy = R.loc["Dense (한국어 질문)"], R.loc["Dense (영어 번역 질문)"], R.loc["Hybrid (BM25-영어 + Dense-한국어)"]
    s = f"""
<h3>3.1 한국어 질문으로 영어 문서 찾기 (RQ1)</h3>
<p>표 2와 그림 1은 답이 있는 40문항에 대한 검색 성능이다. 한국어 질문을 그대로 BM25에 넣으면 Hit@4가 {f3(bk["Hit@4"])}로 가장 낮았다.
질문에 섞인 제품명과 숫자(예: Meadowlark, 1920x1200, X15213)만 영어 문서와 겹치기 때문이다. 같은 질문을 LLM으로 번역하면 BM25의 Hit@4가 {f3(be["Hit@4"])}, MRR이 {f3(bk["MRR@10"])}에서 {f3(be["MRR@10"])}로 올랐다.
다국어 임베딩(Dense)은 번역 없이 한국어 질문만으로 Hit@4 {f3(dk["Hit@4"])}를 기록해, 번역을 거친 BM25보다 높았다. Dense에 번역 질문을 넣어도 Hit@4는 {f3(de["Hit@4"])}로 같았고, MRR만 {f3(dk["MRR@10"])}에서 {f3(de["MRR@10"])}로 소폭 올랐다.
두 방식을 합친 Hybrid는 Hit@4({f3(hy["Hit@4"])})는 Dense보다 조금 낮았으나, 정답이 1순위로 올라오는 비율(Hit@1 {f3(hy["Hit@1"])})과 MRR({f3(hy["MRR@10"])})은 가장 높았다.
RAG에는 LLM에 실제로 전달되는 범위인 Hit@4가 가장 높은 설정을 미리 정한 규칙(동점이면 MRR)에 따라 골랐으며, 그 결과 <b>{RAG_RET}</b>를 사용하였다.</p>
{table_retrieval()}
<p class="cap">표 2. 검색 설정별 성능 (답이 있는 40문항, 정답은 문서·쪽 단위로 판정). 굵은 행은 Hit@4 최고값.</p>
<figure><img src="../results/figures/fig1_retrieval.png" style="width:86%"><div class="cap">그림 1. 검색 설정별 Hit@4와 MRR@10.</div></figure>

<p>질문 번역은 평균적으로 BM25를 크게 도왔지만, 문항별로 보면 1.5B 모델이 광학 전문 용어를 잘못 번역해 오히려 검색을 망친 경우가 있었다(표 3).
"유전체 미러"는 "genetic mirror"로, "위상"은 "position"이나 "pose"로, "브루스터 창"은 "Bruiser nozzle"로 번역되었다. 이 문항들에서 번역 질문을 쓴 BM25는 정답 쪽을 10위 안에 찾지 못했지만, 한국어 질문을 그대로 쓴 Dense는 대부분 상위권에서 찾았다.
번역이라는 중간 단계를 거치면 전문 용어 번역 오류가 검색 오류로 이어지는 반면, 다국어 임베딩은 이 단계를 생략한다.</p>
{table_translation()}
<p class="cap">표 3. 전문 용어 번역 오류 사례와 정답 쪽의 검색 순위.</p>
<figure><img src="../results/figures/fig2_by_type.png" style="width:86%"><div class="cap">그림 2. 질문 유형별 Hit@4. BM25와 Dense 모두 한국어 질문을 그대로 사용.</div></figure>
<p>질문 유형별로 보면(그림 2) 제품명과 수치가 들어가는 사양 질문에서는 BM25도 어느 정도 작동했지만, 절차·방법이나 증상·원인 질문에서는 차이가 컸다.
"브루스터 창은 어떻게 닦아?"처럼 질문에 문서와 겹치는 영어 단어가 거의 없는 질문은 의미 기반 검색이 아니면 찾기 어렵다. 이는 Step 1에서 정의한 불편함 P1(영어 문서)과 P3(증상만 알고 원인 용어를 모름)이 키워드 검색으로는 해결되지 않는다는 점을 보여 준다.
다만 증상·원인(n=7)과 절차·방법(n=4)은 문항 수가 적어, 유형별 수치는 경향을 보는 정도로만 해석해야 한다.</p>
"""
    return s + generation_html()


def hit_split(size):
    """RAG 답변을 '정답 쪽이 상위 4개 안에 있었는가'로 나눠 정답률·거부율을 구한다."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from run_eval import is_refusal, key_match
    chunks = [json.loads(l) for l in (ROOT / "data" / "chunks.jsonl").open(encoding="utf-8")]
    a = json.load(open(RES / f"answers_rag_{size}.json", encoding="utf-8"))
    rows = []
    for q in qa.values():
        if not q["gold"]:
            continue
        x, g = a[q["qid"]], {tuple(t) for t in q["gold"]}
        rows.append({"hit": any((chunks[i]["doc_id"], chunks[i]["page"]) in g for i in x["ctx"]),
                     "correct": key_match(x["answer"], q["keys"]) and not is_refusal(x["answer"]),
                     "refuse": is_refusal(x["answer"])})
    d = pd.DataFrame(rows)
    h = d[d.hit]
    return len(h), h.correct.mean(), h.refuse.mean()


MODELS = [m for m in ["Qwen2.5-1.5B", "Qwen2.5-3B"] if not gen.empty and (gen.model == m).sum() >= 1]
HAS3B = "Qwen2.5-3B" in MODELS          # 3B 는 시간 제약으로 RAG 조건만 실행


def table_generation():
    cols = ["정답률 (답 있는 40문항)", "잘못된 거부율 (답 있는 40문항)", "올바른 거부율 (답 없는 10문항)", "근거 표기율", "근거 정확도", "평균 생성 시간(s)"]
    rows = []
    for _, r in gen[gen.model.isin(MODELS)].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append("–" if pd.isna(v) else (f"{v:.1f}" if "시간" in c else pct(v)))
        rows.append(f'<tr><td class="l">{r.model}</td><td class="l">{r["mode"]}</td>' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "".join(f"<th>{c.replace(' (', '<br>(')}</th>" for c in cols)
    return f'<table><tr><th class="l">모델</th><th class="l">조건</th>{head}</tr>' + "\n".join(rows) + "</table>"


def ans(size, mode, qid):
    a = json.load(open(RES / f"answers_{mode}_{size}.json", encoding="utf-8"))[qid]["answer"]
    a = " ".join(a.split())
    return html.escape(a if len(a) < 170 else a[:170] + " …")


def table_examples():
    ex = [("U08", "문서에 없는 정보", "closed"), ("U08", "", "rag"),
          ("Q01", "표에서 수치 추출 성공", "rag"), ("Q04", "표의 다른 행을 읽음", "rag"),
          ("Q07", "근거가 있는데 거부", "rag"), ("Q32", "문서 내부 불일치", "rag")]
    rows = []
    for q, note, mode in ex:
        cond = "LLM 단독" if mode == "closed" else "RAG"
        rows.append(f'<tr><td>{q}</td><td class="l">{html.escape(qa[q]["question"]) if note else "″"}</td>'
                    f'<td class="l">{cond}: {ans("1.5b", mode, q)}</td><td class="l">{note}</td></tr>')
    return ('<table class="ex"><tr><th>문항</th><th class="l">질문</th><th class="l">Qwen2.5-1.5B 답변</th><th class="l">관찰</th></tr>'
            + "\n".join(rows) + "</table>")


def generation_html():
    c15, r15 = "Qwen2.5-1.5B", "Qwen2.5-1.5B"
    n_hit, acc_hit, ref_hit = hit_split("1.5b")
    s = f"""
<h3>3.2 문서 근거가 답변에 미치는 영향 (RQ2, RQ3)</h3>
<p>표 4와 그림 3은 같은 모델에 문서 없이 질문만 준 경우(LLM 단독)와 검색한 구절 4개를 함께 준 경우(RAG)를 비교한 것이다.
Qwen2.5-1.5B 단독의 정답률은 {pct(G(c15, "LLM", "정답률 (답 있는 40문항)"))}에 그쳤다. 장비 사양처럼 제품마다 다른 수치는 모델 내부 지식으로 맞히기 어렵다.
RAG를 적용하면 정답률이 {pct(G(r15, "RAG", "정답률 (답 있는 40문항)"))}로 올랐다.
더 뚜렷한 차이는 답이 없는 질문에서 나타났다. LLM 단독은 10문항 모두에 그럴듯한 수치나 제품명을 만들어 답했다. 예를 들어 존재하지 않는 Thorlabs 제어 소프트웨어를 "EXUControl"이라고 답하였다(표 5).
RAG는 같은 10문항에서 {pct(G(r15, "RAG", "올바른 거부율 (답 없는 10문항)"))}를 "문서에서 찾을 수 없습니다"로 거부하였다. Step 1에서 제기한 P4(출처 없는 그럴듯한 답)를 RAG 구조가 직접 막는다는 점이 확인되었다.</p>
{table_generation()}
<p class="cap">표 4. 생성 조건별 결과. 정답률은 채점 키워드 포함 여부로 자동 판정. 근거 정확도는 답변의 [n] 표기 중 정답 쪽을 가리키는 것이 있는 비율(답 있는 40문항 기준). 평균 생성 시간은 다른 연구 작업과 CPU를 함께 쓰는 환경에서 측정.</p>
<figure><img src="../results/figures/fig3_generation.png" style="width:62%"><div class="cap">그림 3. Qwen2.5-1.5B의 LLM 단독과 RAG 비교.</div></figure>
<p>그러나 1.5B 모델은 반대 방향의 실패도 많았다. 답이 있는 40문항 중 {pct(G(r15, "RAG", "잘못된 거부율 (답 있는 40문항)"))}를 거부했고, 근거 번호를 붙인 답변은 {pct(G(r15, "RAG", "근거 표기율"))}에 불과했다.
실패의 원인을 검색과 생성으로 나누기 위해, 정답 쪽이 상위 4개 구절 안에 실제로 들어간 {n_hit}문항만 따로 보았다. 이 문항들에서도 정답률은 {pct(acc_hit)}였고 {pct(ref_hit)}는 거부였다.
즉 프로토타입의 병목은 검색이 아니라, 주어진 구절에서 답을 읽어 내는 생성 단계에 있다.
표 5의 사례처럼 1.5B 모델은 데이터시트의 표가 한 줄로 풀린 텍스트에서 다른 행의 값을 옮기거나(Q04), 근거가 있는데도 거부하였다(Q07).</p>
{gen_3b_paragraph()}
<h3>3.3 사례 분석</h3>
{table_examples()}
<p class="cap">표 5. 답변 사례 (Qwen2.5-1.5B). 답변은 길이에 맞춰 일부 생략.</p>
<p>Q32는 시스템 오류라기보다 문서의 문제를 드러낸 사례이다. HeNe 키트 매뉴얼은 9쪽의 경고 라벨 설명에 "623[nm] / 10[mW]"로, 10쪽의 사양표에 "632.8 nm, Up to 5mW"로 서로 다른 값을 적고 있다. 모델은 라벨 쪽의 값을 그대로 옮겼다.
실제 사용자가 이런 답을 받으면 근거 쪽을 열어 확인할 수 있어야 하며, 이는 근거 표기가 왜 필요한지를 보여 준다.</p>
"""
    return s


def gen_3b_paragraph():
    if not HAS3B:
        return ""
    n_hit, acc_hit, ref_hit = hit_split("3b")
    g3 = lambda c: G("Qwen2.5-3B", "RAG", c)
    g1 = lambda c: G("Qwen2.5-1.5B", "RAG", c)
    return f"""<p>모델 크기의 효과를 보기 위해 같은 검색 결과를 쓰고 생성 모델만 Qwen2.5-3B-Instruct로 바꿔 실험하였다(답변당 평균 {g3("평균 생성 시간(s)"):.0f}초가 걸려, 3B의 LLM 단독 조건은 시간 제약으로 생략하였다).
3B 모델의 RAG 정답률은 {pct(g3("정답률 (답 있는 40문항)"))}(1.5B: {pct(g1("정답률 (답 있는 40문항)"))}), 잘못된 거부율은 {pct(g3("잘못된 거부율 (답 있는 40문항)"))}(1.5B: {pct(g1("잘못된 거부율 (답 있는 40문항)"))}),
답 없는 질문의 올바른 거부율은 {pct(g3("올바른 거부율 (답 없는 10문항)"))}, 근거 표기율은 {pct(g3("근거 표기율"))}, 근거 정확도는 {pct(g3("근거 정확도"))}였다.
정답 쪽이 검색된 {n_hit}문항만 보면 3B의 정답률은 {pct(acc_hit)}, 거부율은 {pct(ref_hit)}였다. {GEN3B_COMMENT}</p>"""


GEN3B_COMMENT = ("모델을 키우면 표에서 수치를 읽는 능력과 근거 표기가 뚜렷하게 좋아졌다(Q04의 532 nm 응답 시간을 3B는 맞혔다). "
    "그러나 거부율은 줄지 않고 오히려 늘어, 과잉 거부는 모델 크기만으로 해결되지 않는다. 거부 기준을 데이터로 가르치는 미세 튜닝이 필요한 이유이다.")


DISCUSSION = f"""
<p><b>검색: 번역보다 다국어 임베딩.</b> 한국어 질문과 영어 문서 사이의 언어 차이는 다국어 임베딩만으로 상당 부분 해소되었다(Hit@4 {f3(R.loc["Dense (한국어 질문)", "Hit@4"])}).
질문을 먼저 번역하는 방식은 BM25를 크게 끌어올렸지만, 작은 LLM이 "유전체", "위상", "브루스터 창" 같은 광학 용어를 일반 어휘로 잘못 옮기면 그 오류가 그대로 검색 실패로 이어졌다.
사용자가 신입 연구자라는 점을 생각하면, 질문에 정확한 영어 용어가 들어 있으리라고 기대하기도 어렵다. 따라서 Step 3에서는 번역 단계를 강화하기보다,
광학 문서 구절에서 LLM으로 한국어 질문을 합성하여 (질문, 정답 구절) 쌍을 만들고 다국어 임베딩 모델을 미세 튜닝하는 방향이 적절하다고 판단하였다. 이는 Step 1 제안서의 계획과도 일치한다.</p>
<p><b>생성: 병목은 표 읽기와 과잉 거부.</b> 정답 구절이 주어졌는데도 틀리거나 거부한 경우가 많았다. 장비 데이터시트의 핵심 수치는 대부분 표에 있는데, PDF 텍스트 추출 과정에서 표가 한 줄의 나열로 풀리면서 행과 열의 대응이 사라진다.
Q04에서 모델이 405 nm 행의 값을 532 nm의 답으로 옮긴 것이 대표적이다. 개선 방향은 두 가지이다. 하나는 표를 행 단위 문장("532 nm: ≤ 15.0 ms")으로 바꿔 색인하는 전처리이고,
다른 하나는 (구절, 질문, 근거 번호가 붙은 답) 형식의 데이터로 생성 모델을 미세 튜닝하여 거부 기준과 근거 표기 형식을 학습시키는 것이다. 후자는 Step 3의 "모델 fine-tuning" 과제에 해당한다.</p>
<p><b>평가의 한계.</b> 평가 세트 50문항은 작성자가 문서를 읽고 직접 만들었으므로, 실제 신입 연구자의 질문보다 문서 표현에 가까울 수 있다. 또 키워드 자동 채점은 양방향으로 오차가 있다.
의미는 맞지만 키워드가 다른 답("稳定性", "브레스트 창문")은 오답으로, 값의 일부만 맞은 답(Q32의 LLM 단독 답변은 파장만 맞고 출력은 틀림)은 정답으로 처리되었다.
Q10은 질문에 AR 코팅 범위를 명시하지 않아, 문서의 다른 열 값(0.7 ms)도 정당한 답이 될 수 있었다. 따라서 표 4의 정답률은 대략적인 비교용으로 해석해야 하며, Step 3에서는 수작업 판정을 함께 보고할 계획이다.
문서 범위도 제한적이다. 작성자 연구실이 실제로 쓰는 Thorlabs 장비 문서는 자동 수집이 막혀 포함하지 못했다.</p>
<p><b>실용성.</b> CPU만으로 답변 하나에 30초 이상 걸렸다(다른 연구 시뮬레이션과 CPU를 함께 쓰는 조건). 실험 중 질문을 던져 두고 결과를 받는 용도로는 쓸 수 있지만, 대화형 도우미로 쓰려면 양자화나 GPU 서버가 필요하다.
반면 유료 API 없이 연구실 PC 안에서 문서와 질문이 처리되므로, 공개되지 않은 실험 노트나 내부 문서를 넣어도 외부로 나가지 않는다는 장점이 있다.</p>
"""

CONCLUSION = f"""
<p>본 Step 2에서는 광학 장비 공개 문서 9종(151쪽, 344구절)과 평가 질문 50문항으로 toy dataset을 구축하고, 다국어 임베딩 검색과 Qwen2.5 생성 모델을 결합한 RAG 프로토타입을 CPU 환경에서 구현하였다.
한국어 질문으로 영어 문서를 찾는 문제는 다국어 임베딩만으로 상위 4개 안에 정답 쪽을 {pct(R.loc["Dense (한국어 질문)", "Hit@4"])} 포함시킬 수 있었고, 문서 근거를 주면 LLM 단독에서 나타난 환각이 문서에 없는 질문에 대한 거부로 바뀌었다.
반면 작은 생성 모델은 근거가 있어도 표를 잘못 읽거나 답을 거부하는 경우가 많아, 현재 프로토타입의 병목은 생성 단계에 있다.
Step 3에서는 (1) 표를 행 단위로 바꾸는 전처리와 Thorlabs 등 연구실 장비 문서 추가로 데이터를 확장하고, (2) 합성 한국어 질문으로 다국어 임베딩을, 근거 표기 답변 데이터로 생성 모델을 미세 튜닝하여 각각의 개선 효과를 측정할 계획이다.</p>
"""

def _abstract():
    g = lambda m, mode, c: pct(G(m, mode, c))
    s = (f"광학 연구실 신입 연구자가 한국어로 질문하면 영어 장비 문서에서 근거를 찾아 문서명·쪽 번호와 함께 답하는 RAG 프로토타입 '벤치메이트'를 구현하였다. "
         f"Hamamatsu·Meadowlark·HOLOEYE의 SLM 문서, HeNe 레이저 매뉴얼, FLIR 카메라 설치 가이드 등 공개 PDF 9종(151쪽)을 쪽 번호가 보존된 344개 구절로 나누고, "
         f"작성자가 만든 평가 질문 50문항(답 있음 40, 문서에 답 없음 10)으로 평가하였다. "
         f"검색에서는 한국어 질문을 그대로 쓴 BM25의 Hit@4가 {f3(R.loc['BM25 (한국어 질문)', 'Hit@4'])}였던 반면, 다국어 임베딩(multilingual-e5-small)은 번역 없이 {f3(R.loc['Dense (한국어 질문)', 'Hit@4'])}를 기록하였다. "
         f"LLM으로 질문을 번역하면 BM25가 {f3(R.loc['BM25 (영어 번역 질문)', 'Hit@4'])}까지 올랐으나, '유전체 미러'를 'genetic mirror'로 옮기는 등 전문 용어 번역 오류가 검색 실패로 이어졌다. "
         f"생성에는 유료 API 없이 CPU에서 동작하는 Qwen2.5-Instruct를 사용하였다. 1.5B 모델 단독은 답 없는 질문 10개 모두에 수치나 제품명을 지어냈으나, RAG에서는 {g('Qwen2.5-1.5B', 'RAG', '올바른 거부율 (답 없는 10문항)')}를 거부하였고, "
         f"정답률은 {g('Qwen2.5-1.5B', 'LLM', '정답률 (답 있는 40문항)')}에서 {g('Qwen2.5-1.5B', 'RAG', '정답률 (답 있는 40문항)')}로 올랐다. "
         f"그러나 정답 구절이 검색된 경우에도 표를 잘못 읽거나 답을 거부하는 경우가 많아, 병목이 생성 단계에 있음을 확인하였다. ")
    if HAS3B:
        s += (f"생성 모델을 3B로 키우면 RAG 정답률이 {g('Qwen2.5-3B', 'RAG', '정답률 (답 있는 40문항)')}, 잘못된 거부율이 {g('Qwen2.5-3B', 'RAG', '잘못된 거부율 (답 있는 40문항)')}였다. ")
    s += "이 결과를 바탕으로 Step 3에서는 표 전처리와 문서 확장, 다국어 임베딩과 생성 모델의 미세 튜닝을 진행할 계획이다."
    return s


ABSTRACT = _abstract()
