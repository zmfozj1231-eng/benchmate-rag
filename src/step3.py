"""Step 3: 데이터 확장 + 미세 튜닝.

  python src/step3.py emb_train          # 합성 질문으로 multilingual-e5-small 미세 튜닝
  python src/step3.py retrieval          # 검색 비교 (말뭉치 v1/v2 x 기본/튜닝 임베딩)
  python src/step3.py sft_data           # 생성 모델 SFT 데이터 (근거 답변 + 거부)
  python src/step3.py lora_train         # Qwen2.5-1.5B LoRA 학습
  python src/step3.py generate base|lora # 50문항 RAG 답변 (v2 말뭉치 + 튜닝 검색기)
  python src/step3.py score

평가 50문항의 정답 쪽은 학습 데이터에서 제외했다 (synth_train.jsonl 작성 시 확인).
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from retrieve import BM25, EMB_MODEL  # noqa: E402
from run_eval import gold_rank, is_refusal, jload, jsave, key_match, load_qa  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "step3"
RES.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"
EMB_FT = MODELS / "e5-small-optics"
LORA_DIR = MODELS / "qwen1.5b-benchmate-lora"
GEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TOPK = 4
SEED = 13


def load_chunks(v="v2"):
    f = "chunks_v2.jsonl" if v == "v2" else "chunks.jsonl"
    return [json.loads(l) for l in (ROOT / "data" / f).open(encoding="utf-8")]


def load_synth():
    return [json.loads(l) for l in (ROOT / "data" / "synth_train.jsonl").open(encoding="utf-8")]


def passage(c):
    return "passage: " + c["title"] + "\n" + c["text"]


class Dense:
    def __init__(self, chunks, model_path):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(str(model_path), device="cpu")
        self.emb = self.model.encode([passage(c) for c in chunks], batch_size=32, normalize_embeddings=True)

    def search(self, q, k=10):
        v = self.model.encode(["query: " + q], normalize_embeddings=True)[0]
        s = self.emb @ v
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]


# ---------------- 1. 임베딩 미세 튜닝 ----------------
def stage_emb_train():
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    ch = {c["chunk_id"]: c for c in load_chunks("v2")}
    syn = load_synth()
    ds = Dataset.from_dict({"anchor": ["query: " + s["question"] for s in syn],
                            "positive": [passage(ch[s["chunk_id"]]) for s in syn]})
    model = SentenceTransformer(EMB_MODEL, device="cpu")
    args = SentenceTransformerTrainingArguments(
        output_dir=str(MODELS / "_emb_tmp"), num_train_epochs=4, per_device_train_batch_size=16,
        learning_rate=2e-5, warmup_ratio=0.1, seed=SEED, logging_steps=5, save_strategy="no", report_to=[],
        batch_sampler="no_duplicates")
    t0 = time.time()
    SentenceTransformerTrainer(model=model, args=args, train_dataset=ds,
                               loss=MultipleNegativesRankingLoss(model)).train()
    model.save(str(EMB_FT))
    print(f"saved {EMB_FT} ({time.time() - t0:.0f}s, {len(syn)} pairs)")


# ---------------- 2. 검색 비교 ----------------
def stage_retrieval():
    qa = load_qa()
    tr = jload(ROOT / "results" / "translations.json", {})
    from retrieve import rrf
    rows, per_q, all_runs = [], [], {}

    def add(name, v, emb, runs, chunks):
        rk = [gold_rank(runs[q["qid"]], chunks, q["gold"]) for q in qa if q["gold"]]
        rows.append(dict(setting=name, corpus=v, emb=emb,
                         **{"Hit@1": np.mean([r == 1 for r in rk]), "Hit@4": np.mean([r is not None and r <= 4 for r in rk]),
                            "Hit@10": np.mean([r is not None for r in rk]), "MRR@10": np.mean([1 / r if r else 0 for r in rk])}))
        for q, r in zip([q for q in qa if q["gold"]], rk):
            per_q.append(dict(qid=q["qid"], type=q["type"], setting=name, rank=r))
        all_runs[name] = {qid: [chunks[i]["chunk_id"] for i in ids] for qid, ids in runs.items()}

    for v in ["v1", "v2"]:
        chunks = load_chunks(v)
        bm = BM25(chunks)
        bm_runs = {q["qid"]: bm.search(tr.get(q["qid"], q["question"]), 10) for q in qa}
        add(f"{v} · BM25 (영어 번역)", v, "BM25", {k: [i for i, _ in x] for k, x in bm_runs.items()}, chunks)
        for emb_name, path in [("기본 e5", EMB_MODEL), ("튜닝 e5", EMB_FT)]:
            de = Dense(chunks, path)
            d_runs = {q["qid"]: de.search(q["question"], 10) for q in qa}
            add(f"{v} · Dense {emb_name} (한국어)", v, emb_name, {k: [i for i, _ in x] for k, x in d_runs.items()}, chunks)
            add(f"{v} · Hybrid (BM25 영어 + {emb_name})", v, emb_name,
                {k: [i for i, _ in rrf([bm_runs[k], d_runs[k]], 10)] for k in d_runs}, chunks)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "retrieval.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_q).to_csv(RES / "retrieval_per_question.csv", index=False, encoding="utf-8-sig")
    # 생성에는 표 구절이 들어간 v2 말뭉치에서 Hit@4 (동점이면 MRR) 가 가장 높은 설정을 쓴다
    best = df[df.corpus == "v2"].sort_values(["Hit@4", "MRR@10"], ascending=False).setting.iloc[0]
    (RES / "rag_retriever.txt").write_text(best, encoding="utf-8")
    jsave(RES / "runs_v2_ft.json", all_runs[best])
    print(df.to_string(index=False))
    print("RAG retriever:", best)


# ---------------- 3. SFT 데이터 ----------------
def ctx_text(ps):
    return "\n\n".join(f"[{i + 1}] ({p['title']}, p.{p['page']})\n{p['text']}" for i, p in enumerate(ps))


def stage_sft_data():
    from llm import REFUSAL
    rnd = random.Random(SEED)
    chunks = load_chunks("v2")
    ch = {c["chunk_id"]: c for c in chunks}
    de = Dense(chunks, EMB_FT)
    syn = load_synth()
    data = []
    for s in syn:
        pos = ch[s["chunk_id"]]
        cand = [chunks[i] for i, _ in de.search(s["question"], 12)]
        others = [c for c in cand if (c["doc_id"], c["page"]) != (pos["doc_id"], pos["page"])]
        # (a) 근거 답변: 정답 구절을 무작위 위치에 넣고 나머지는 검색된 다른 구절
        ps = others[:TOPK - 1]
        k = rnd.randrange(TOPK)
        ps.insert(k, pos)
        data.append({"kind": "answer", "question": s["question"], "ctx": [p["chunk_id"] for p in ps],
                     "target": f"{s['answer']} [{k + 1}]"})
    # (b) 거부: 정답 쪽 구절을 모두 뺀 문맥 -> 거부 (전체의 약 30%)
    for s in rnd.sample(syn, 30):
        pos = ch[s["chunk_id"]]
        cand = [chunks[i] for i, _ in de.search(s["question"], 12)]
        ps = [c for c in cand if (c["doc_id"], c["page"]) != (pos["doc_id"], pos["page"])][:TOPK]
        data.append({"kind": "refuse", "question": s["question"], "ctx": [p["chunk_id"] for p in ps], "target": f"{REFUSAL}."})
    rnd.shuffle(data)
    with (ROOT / "data" / "sft_train.jsonl").open("w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(len(data), "SFT examples", pd.Series([d["kind"] for d in data]).value_counts().to_dict())


# ---------------- 4. LoRA 학습 ----------------
def build_prompt(tok, question, ps):
    from llm import SYS_RAG
    msgs = [{"role": "system", "content": SYS_RAG},
            {"role": "user", "content": f"[문서]\n{ctx_text(ps)}\n\n[질문]\n{question}"}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def stage_lora_train(epochs=2, max_steps=None):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    ch = {c["chunk_id"]: c for c in load_chunks("v2")}
    data = [json.loads(l) for l in (ROOT / "data" / "sft_train.jsonl").open(encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, dtype=torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    exs = []
    for d in data:
        p_ids = tok(build_prompt(tok, d["question"], [ch[c] for c in d["ctx"]]), add_special_tokens=False)["input_ids"]
        t_ids = tok(d["target"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        exs.append((p_ids, t_ids))
    total = len(exs) * epochs if max_steps is None else max_steps
    accum, step, log = 4, 0, []
    model.train()
    t0 = time.time()
    rnd = random.Random(SEED)
    for ep in range(epochs):
        order = list(range(len(exs)))
        rnd.shuffle(order)
        for j, i in enumerate(order):
            p_ids, t_ids = exs[i]
            ids = torch.tensor([p_ids + t_ids])
            labels = torch.tensor([[-100] * len(p_ids) + t_ids])     # 답 부분에만 손실
            loss = model(input_ids=ids, labels=labels).loss / accum
            loss.backward()
            step += 1
            if step % accum == 0 or step == total:
                opt.step()
                opt.zero_grad()
            log.append({"step": step, "epoch": ep, "loss": loss.item() * accum, "sec": time.time() - t0})
            if step % 5 == 0:
                print(f"step {step}/{total} loss {np.mean([x['loss'] for x in log[-5:]]):.3f} ({time.time() - t0:.0f}s)", flush=True)
            if max_steps and step >= max_steps:
                break
        if max_steps and step >= max_steps:
            break
    model.save_pretrained(str(LORA_DIR))
    pd.DataFrame(log).to_csv(RES / "lora_train_log.csv", index=False)
    print(f"saved {LORA_DIR} in {time.time() - t0:.0f}s")


# ---------------- 5. 생성 ----------------
def stage_generate(which):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import os; torch.set_num_threads(int(os.environ.get("NT", "8")))
    ch = {c["chunk_id"]: c for c in load_chunks("v2")}
    runs = jload(RES / "runs_v2_ft.json", {})
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, dtype=torch.float32)
    if which == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(LORA_DIR))
    model.eval()
    p = RES / f"answers_{which}.json"
    ans = jload(p, {})
    for q in load_qa():
        if q["qid"] in ans:
            continue
        ps = [ch[c] for c in runs[q["qid"]][:TOPK]]
        enc = tok(build_prompt(tok, q["question"], ps), return_tensors="pt", add_special_tokens=False)
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ans[q["qid"]] = {"answer": text, "ctx": runs[q["qid"]][:TOPK], "sec": round(time.time() - t0, 1)}
        print(f"{q['qid']} ({time.time() - t0:.0f}s) {text[:120]}", flush=True)
        jsave(p, ans)


# ---------------- 6. 채점 ----------------
def stage_score():
    """네 조건을 같은 문항 집합으로 채점한다.
    Step 3 원래 모델(base)은 시간 제약으로 앞쪽 일부 문항만 생성했으므로, 답 있는 문항은 base가 생성한 문항으로 맞춘다.
    답 없는 문항(U01-U10)은 생성된 조건만 채점한다."""
    import re
    ch = {c["chunk_id"]: c for c in load_chunks("v2")}
    qa = load_qa()
    R = ROOT / "results"
    sets = [("s2_1.5b", "Step 2: Qwen2.5-1.5B RAG (v1 말뭉치, 기본 e5)", R / "answers_rag_1.5b.json"),
            ("s2_3b", "Step 2: Qwen2.5-3B RAG (v1 말뭉치, 기본 e5)", R / "answers_rag_3b.json"),
            ("base", "Step 3: Qwen2.5-1.5B RAG (v2 말뭉치, 튜닝 e5)", RES / "answers_base.json"),
            ("lora", "Step 3: Qwen2.5-1.5B + LoRA RAG (v2, 튜닝 e5)", RES / "answers_lora.json")]
    allans = {k: jload(f, {}) for k, _, f in sets}
    v1 = [c["chunk_id"] for c in load_chunks("v1")]
    for v in allans.values():  # Step 2 답변의 ctx는 v1 구절 번호(int)로 저장되어 있다
        for a in v.values():
            a["ctx"] = [v1[x] if isinstance(x, int) else x for x in a["ctx"]]
    A = [q for q in qa if q["gold"] and all(q["qid"] in v for v in allans.values())]
    U = [q for q in qa if not q["gold"]]
    rows, detail = [], []
    for which, label, _ in sets:
        ans = allans[which]
        cor = [key_match(ans[q["qid"]]["answer"], q["keys"]) and not is_refusal(ans[q["qid"]]["answer"]) for q in A]
        cite_any, cite_ok = [], []
        for q in A:
            a = ans[q["qid"]]
            ids = sorted({int(x) for x in re.findall(r"\[(\d)\]", a["answer"])})
            c = [a["ctx"][i - 1] for i in ids if 0 < i <= len(a["ctx"])]
            cite_any.append(bool(c))
            g = {tuple(x) for x in q["gold"]}
            cite_ok.append(any(x in ch and (ch[x]["doc_id"], ch[x]["page"]) in g for x in c))
        Uw = [q for q in U if q["qid"] in ans]
        rows.append({"setting": label, "답 있는 문항 수": len(A), "답 없는 문항 수": len(Uw),
                     "정답률": np.mean(cor),
                     "잘못된 거부율": np.mean([is_refusal(ans[q["qid"]]["answer"]) for q in A]),
                     "올바른 거부율": np.mean([is_refusal(ans[q["qid"]]["answer"]) for q in Uw]) if Uw else np.nan,
                     "근거 표기율": np.mean(cite_any), "근거 정확도": np.mean(cite_ok),
                     "평균 생성 시간(s)": np.mean([ans[q["qid"]]["sec"] for q in A])})
        if which in ("base", "lora"):
            for q in A + Uw:
                a = ans[q["qid"]]["answer"]
                g = {tuple(x) for x in q["gold"]}
                hit = any((ch[x]["doc_id"], ch[x]["page"]) in g for x in ans[q["qid"]]["ctx"]) if q["gold"] else None
                detail.append({"qid": q["qid"], "type": q["type"], "setting": which, "hit@4": hit, "question": q["question"], "answer": a,
                               "correct": (key_match(a, q["keys"]) and not is_refusal(a)) if q["gold"] else None, "refusal": is_refusal(a)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "generation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(detail).to_csv(RES / "generation_per_question.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    st = sys.argv[1]
    if st == "emb_train":
        stage_emb_train()
    elif st == "retrieval":
        stage_retrieval()
    elif st == "sft_data":
        stage_sft_data()
    elif st == "lora_train":
        stage_lora_train(epochs=1, max_steps=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif st == "generate":
        stage_generate(sys.argv[2])
    elif st == "score":
        stage_score()
