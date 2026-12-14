"""노트 사용 학습 전후 비교 평가 (2026-12-15 방향 전환).

같은 처음 보는 문제(seed로 새로 생성, 학습 자료에 있는 질문은 제외)를
세 조건으로 풀어 정답 대조+표 형식으로 채점한다.
  bare         맨몸: 노트 없이
  note         노트만: 학습 전 베이스 + 관련 노트
  adapter_note 학습 후: 베이스+어댑터 + 관련 노트
프롬프트 형식은 학습 자료(lora_data.to_chat)와 같게 맞춘다:
시스템 지시 + [관련 노트] + [질문]. 맨몸만 노트 절이 없다.
세 조건 모두 같은 베이스 모델·탐욕 디코딩으로 돌려 조건 차이만 본다.

학습이 도는 동안에는 실행하지 않는다(학습과 추론 동시 금지).
Ollama 모델이 상주해 있으면 중단한다.

실행 예 (PC, F:\\python3.10\\python.exe):
  python lora_eval.py --seeds 3 --base F:\\CacheAgentTrain\\base-Qwen3.5-9B ^
      --adapter F:\\CacheAgentTrain\\adapter-v2
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import bench
from lora_collect import verify
from lora_train import ollama_resident

BASE = Path(__file__).resolve().parent
TRAIN_DATA = BASE / "lora_train.jsonl"
OUT = BASE / "lora_eval_last.json"
CONDITIONS = ("bare", "note", "adapter_note")
SYSTEM = ("관련 노트를 펼쳐 표 절차(단계|입력값|중간값|판정)로 적용해 풀고, "
          "마지막에 정답을 쓴다. 표는 최대 6행, 행마다 연산 하나만 한다.")


def train_questions(path=TRAIN_DATA):
    """학습 자료에 들어간 질문 해시 집합 (평가에서 제외해 암기를 막는다)."""
    seen = set()
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            user = json.loads(line)["messages"][1]["content"]
            q = user.split("[질문]\n", 1)[-1].strip()
            seen.add(hashlib.sha256(q.encode()).hexdigest())
    return seen


def build_problems(seeds, seen=None):
    """seed별 새 문제 목록. 학습 자료와 겹치는 질문은 빼고 개수를 센다."""
    seen = train_questions() if seen is None else seen
    problems, excluded = [], 0
    for seed in seeds:
        for cat, question, patterns, expected, procedure in \
                bench.generate_generalization(seed):
            if hashlib.sha256(question.encode()).hexdigest() in seen:
                excluded += 1
                continue
            problems.append({"seed": seed, "category": cat,
                             "question": question, "patterns": patterns,
                             "expected": expected, "procedure": procedure})
    return problems, excluded


def messages_for(condition, problem):
    note = (f"[{problem['category']}] {problem['procedure']}\n"
            "확인 방법: 중간값을 표에 적고 마지막 정답과 대조한다")
    if condition == "bare":
        user = f"[질문]\n{problem['question']}"
    else:
        user = f"[관련 노트]\n{note}\n\n[질문]\n{problem['question']}"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


def close_think(prompt):
    """생성 프롬프트가 <think>를 열어 두면 바로 닫는다.

    학습(lora_train.encode_example)은 생각 블록을 닫은 뒤 표 풀이를
    배우게 했다. 평가에서 열어 두면 세 조건 모두 영어 사고 과정으로
    512토큰을 써 표를 못 내는 것을 실측했다(2026-12-15 부분 결과
    24행 표 형식 0건). 세 조건 모두 같은 형식으로 닫아 조건 차이만 본다.
    """
    if prompt.rstrip().endswith("<think>"):
        return prompt + "\n</think>\n\n"
    return prompt


def summarize(rows):
    summary = {}
    for condition in CONDITIONS:
        mine = [r for r in rows if r["condition"] == condition]
        summary[condition] = {
            "correct": sum(r["correct"] for r in mine),
            "table_ok": sum(r["table_ok"] for r in mine),
            "total": len(mine),
            "elapsed_s": round(sum(r["elapsed_s"] for r in mine), 1)}
    return summary


def evaluate(problems, generate_fn, progress_fn=None):
    """generate_fn(condition, messages) -> 답 문자열. 조건별 집계와 행 반환."""
    rows = []
    for problem in problems:
        for condition in CONDITIONS:
            started = time.perf_counter()
            try:
                answer = generate_fn(condition,
                                     messages_for(condition, problem))
                error = ""
            except Exception as e:  # 한 조건 실패가 전체를 죽이지 않게
                answer, error = "", str(e)
            ok, reason = verify(answer, problem["patterns"])
            rows.append({
                "seed": problem["seed"], "category": problem["category"],
                "question": problem["question"],
                "expected": problem["expected"], "condition": condition,
                "correct": bench.check_final(answer, problem["patterns"]),
                "table_ok": ok, "reject_reason": reason, "error": error,
                "elapsed_s": round(time.perf_counter() - started, 1),
                "answer": answer})
            if progress_fn is not None:
                progress_fn(rows)
    return summarize(rows), rows


def hf_generate_fn(base, adapter, max_new_tokens=512):
    """베이스 4bit를 한 번만 올리고 어댑터를 켜고 끄며 세 조건을 돈다."""
    import torch
    from peft import PeftModel
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    tokenizer = AutoTokenizer.from_pretrained(base)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        base, quantization_config=bnb, dtype=torch.bfloat16,
        device_map="auto")
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    print(f"vram_after_load_mib="
          f"{round(torch.cuda.memory_allocated() / 2**20)}", flush=True)

    def generate(condition, messages):
        prompt = close_think(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True))
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False,
                      pad_token_id=tokenizer.eos_token_id)
        with torch.no_grad():
            if condition == "adapter_note":
                out = model.generate(**inputs, **kwargs)
            else:
                with model.disable_adapter():
                    out = model.generate(**inputs, **kwargs)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    return generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", type=int, default=3,
                   help="기준 seed부터 연속으로 돌릴 seed 개수 (seed당 12문제)")
    p.add_argument("--base", default=r"F:\CacheAgentTrain\base-Qwen3.5-9B")
    p.add_argument("--adapter", default=r"F:\CacheAgentTrain\adapter-v2")
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    if not Path(a.adapter).exists():
        print(f"어댑터가 없어 중단한다: {a.adapter}")
        return 2
    resident = ollama_resident()
    if resident:
        print(f"Ollama 모델 상주 중 {resident}: 평가와 추론을 겹치지 않는다. "
              "먼저 모델을 내리고 다시 실행할 것")
        return 3
    base_seed = a.seed if a.seed is not None else int(time.time())
    seeds = [base_seed + i for i in range(a.seeds)]
    problems, excluded = build_problems(seeds)
    print(f"seeds={seeds} problems={len(problems)} "
          f"excluded_train_overlap={excluded}", flush=True)
    started = time.perf_counter()

    def save(rows, done=False):
        # 긴 평가가 중간에 죽어도 행 단위로 남긴다 (부분 결과 표시 포함)
        result = {"date": time.strftime("%Y-%m-%d %H:%M"), "seeds": seeds,
                  "excluded_train_overlap": excluded, "base": a.base,
                  "adapter": a.adapter, "summary": summarize(rows),
                  "elapsed_s": round(time.perf_counter() - started, 1),
                  "done": done, "rows": rows}
        Path(a.out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8")

    summary, rows = evaluate(problems, hf_generate_fn(a.base, a.adapter),
                             progress_fn=lambda r: save(r))
    save(rows, done=True)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
