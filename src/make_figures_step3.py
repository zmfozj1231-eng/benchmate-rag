"""results/step3/*.csv -> results/step3/figures/*.png"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "step3"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # categorical slots 1-4, fixed order
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 9, "axes.unicode_minus": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def barh_groups(ax, groups, series, values, xmax=1.0):
    n = len(series)
    h = 0.8 / n
    for k, (name, col) in enumerate(zip(series, PAL)):
        ys = [i - 0.4 + h * (k + 0.5) for i in range(len(groups))]
        bars = ax.barh(ys, values[k], height=h * 0.92, color=col, label=name)
        for r in bars:
            ax.text(r.get_width() + 0.01, r.get_y() + r.get_height() / 2, f"{r.get_width() + 1e-9:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.13)
    style(ax)


# 그림 4: 말뭉치(v1/v2) x 검색기 Hit@4
r = pd.read_csv(RES / "retrieval.csv")
kinds = ["BM25 (영어 번역)", "Dense 기본 e5 (한국어)", "Dense 튜닝 e5 (한국어)", "Hybrid (BM25 영어 + 기본 e5)", "Hybrid (BM25 영어 + 튜닝 e5)"]
val = {v: [r[r.setting == f"{v} · {k}"]["Hit@4"].iloc[0] for k in kinds] for v in ["v1", "v2"]}
fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
barh_groups(ax, kinds, ["v1: 원래 말뭉치 (344구절)", "v2: 표 구절 추가 (450구절)"], [val["v1"], val["v2"]])
ax.set_xlabel("Hit@4 (답이 있는 40문항)")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, handlelength=1.2)
fig.tight_layout()
fig.savefig(FIG / "fig4_retrieval.png")

# 그림 5: 단계별 생성 결과
g = pd.read_csv(RES / "generation.csv") if (RES / "generation.csv").exists() else pd.DataFrame()
if len(g) >= 3:
    metrics = ["정답률 (답 있는 40문항)", "잘못된 거부율 (답 있는 40문항)", "올바른 거부율 (답 없는 10문항)", "근거 표기율"]
    short = {"Step 2: Qwen2.5-1.5B RAG (v1 말뭉치, 기본 e5)": "Step 2 · 1.5B",
             "Step 2: Qwen2.5-3B RAG (v1 말뭉치, 기본 e5)": "Step 2 · 3B",
             "Step 3: Qwen2.5-1.5B RAG (v2 말뭉치, 튜닝 e5)": "Step 3 · 1.5B (검색 개선)",
             "Step 3: Qwen2.5-1.5B + LoRA RAG (v2, 튜닝 e5)": "Step 3 · 1.5B + LoRA"}
    g = g[g.setting.isin(short)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    barh_groups(ax, [m.replace(" (", "\n(") for m in metrics], [short[s] for s in g.setting],
                [[row[m] for m in metrics] for _, row in g.iterrows()])
    ax.set_xlabel("비율")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_generation.png")

# 그림 6: LoRA 학습 손실
lg = RES / "lora_train_log.csv"
if lg.exists():
    d = pd.read_csv(lg)
    d["ma"] = d.loss.rolling(8, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(4.6, 2.2), dpi=200)
    ax.plot(d.step, d.loss, color=PAL[0], alpha=0.25, lw=1)
    ax.plot(d.step, d.ma, color=PAL[0], lw=2)
    ax.set_xlabel("학습 단계 (예시 1개 = 1단계)")
    ax.set_ylabel("손실")
    ax.set_title("Qwen2.5-1.5B LoRA 학습 손실 (8단계 이동평균)", fontsize=9, color=INK)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_lora_loss.png")
print("figures ->", FIG)
