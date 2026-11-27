"""생성 모델 래퍼: Qwen2.5-1.5B-Instruct 를 CPU에서 greedy decoding 으로 돌린다 (유료 API 없음)."""
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REFUSAL = "문서에서 찾을 수 없습니다"

SYS_RAG = (
    "너는 광학 실험실의 장비 문서 도우미다. 아래 [문서] 구절에 적힌 내용만 근거로 한국어로 짧게 답하라.\n"
    "규칙:\n"
    "1. 수치와 단위는 문서에 적힌 그대로 옮긴다.\n"
    "2. 답의 끝에 근거로 쓴 구절 번호를 [1], [2] 처럼 붙인다.\n"
    f"3. 구절에 답이 없으면 추측하지 말고 정확히 '{REFUSAL}.' 라고만 답한다."
)
SYS_CLOSED = "너는 광학 실험 장비 전문가다. 질문에 한국어로 짧게 답하라. 수치가 있으면 단위와 함께 적어라."
SYS_TRANS = ("Translate the Korean question into a short English search query for equipment manuals. "
             "Keep product names, model numbers and numbers unchanged. Output only the English query.")


class LLM:
    def __init__(self, name=GEN_MODEL, threads=8):
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        self.model.eval()

    @torch.inference_mode()
    def chat(self, system, user, max_new_tokens=160):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"]
        t0 = time.time()
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        return text, time.time() - t0, int(ids.shape[1])

    def translate(self, q):
        return self.chat(SYS_TRANS, q, max_new_tokens=48)[0].splitlines()[0].strip().strip('"')

    def answer_closed(self, q):
        return self.chat(SYS_CLOSED, q)

    def answer_rag(self, q, passages):
        ctx = "\n\n".join(f"[{i + 1}] ({p['title']}, p.{p['page']})\n{p['text']}" for i, p in enumerate(passages))
        return self.chat(SYS_RAG, f"[문서]\n{ctx}\n\n[질문]\n{q}")


def cited_ids(answer):
    return sorted({int(x) for x in re.findall(r"\[(\d)\]", answer)})
