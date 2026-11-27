"""results/*.csv -> results/figures/*.png"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
C1, C2 = "#2a78d6", "#eb6834"          # categorical slot 1, 2
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 9, "axes.unicode_minus": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def grouped_barh(ax, labels, a, b, na, nb, xmax=1.0):
    y = range(len(labels))
    h = 0.36
    ba = ax.barh([i - h / 2 - 0.01 for i in y], a, height=h, color=C1, label=na)
    bb = ax.barh([i + h / 2 + 0.01 for i in y], b, height=h, color=C2, label=nb)
    for bars in (ba, bb):
        for r in bars:
            ax.text(r.get_width() + 0.01 * xmax, r.get_y() + r.get_height() / 2, f"{r.get_width():.2f}",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.12)
    style(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8,
              handlelength=1.2, borderaxespad=0.2)


# 그림 1: 검색기 비교
r = pd.read_csv(RES / "retrieval.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
grouped_barh(ax, r.retriever.tolist(), r["Hit@4"], r["MRR@10"], "Hit@4 (상위 4개 안에 정답 쪽)", "MRR@10")
ax.set_xlabel("점수 (답이 있는 40문항)")
fig.tight_layout()
fig.savefig(FIG / "fig1_retrieval.png")

# 그림 2: 질문 유형별 Hit@4 (BM25 한국어 vs Dense 한국어)
pq = pd.read_csv(RES / "retrieval_per_question.csv")
pq["hit4"] = pq["rank"].fillna(99) <= 4
names = {"spec": "사양 수치", "procedure": "절차·방법", "troubleshoot": "증상·원인", "concept": "개념"}
t = pq.pivot_table(index="type", columns="retriever", values="hit4", aggfunc="mean").reindex(list(names))
n = pq[pq.retriever == pq.retriever.iloc[0]].groupby("type").size().reindex(list(names))
fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=200)
grouped_barh(ax, [f"{names[k]} (n={n[k]})" for k in names], t["BM25 (한국어 질문)"], t["Dense (한국어 질문)"],
             "BM25 (한국어 질문)", "Dense (한국어 질문)")
ax.set_xlabel("Hit@4")
fig.tight_layout()
fig.savefig(FIG / "fig2_by_type.png")

# 그림 3: LLM 단독 vs RAG, 모델 크기별 소형 다중 그림 (축 공유)
g = pd.read_csv(RES / "generation.csv") if (RES / "generation.csv").exists() else pd.DataFrame(columns=["model", "mode"])
metrics = ["정답률 (답 있는 40문항)", "올바른 거부율 (답 없는 10문항)", "잘못된 거부율 (답 있는 40문항)"]
models = [m for m in ["Qwen2.5-1.5B", "Qwen2.5-3B"] if set(g[g.model == m]["mode"]) >= {"LLM 단독 (문서 없음)", "RAG (top-4)"}]
if models:
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 2.4), dpi=200, sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        sub = g[g.model == m].set_index("mode")
        closed, rag = sub.loc["LLM 단독 (문서 없음)"], sub.loc["RAG (top-4)"]
        grouped_barh(ax, [x.split(" (")[0] + "\n(" + x.split(" (")[1] for x in metrics],
                     [closed[x] for x in metrics], [rag[x] for x in metrics], "LLM 단독", "RAG")
        ax.set_title(m, fontsize=9, color=INK)
        ax.set_xlabel("비율")
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8, handlelength=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "fig3_generation.png")
print("figures ->", FIG)
