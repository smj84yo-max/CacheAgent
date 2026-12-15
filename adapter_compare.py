#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""연결 전후 비교: 맨몸 Ollama vs 어댑터+좁힌 노트 (실제 ask 경로).

같은 처음 보는 문제(seed로 새로 생성, 학습 자료 겹침 제외)를 두 조건으로
푼다. 캐시·도구·문서·승격·저장은 끄고 모델 경로만 본다.
  bare    backend=ollama, 기술 주입 없음
  adapter backend=adapter, 문제 절차를 관련 노트 1개로 명시
          (코딩 질문은 cache_agent.select_note가 노트를 버린다 — 실측상
          어댑터+노트 코딩이 맨몸보다 낮았기 때문. 버린 건수는 기록한다)
두 조건 모두 같은 질문 문장(정답 형식 지시 포함)을 쓴다.
채점은 bench.check_final(마지막 정답 줄 대조).

어댑터는 llama-server(18768, GGUF 어댑터)를 cache_agent가 자동 기동한다.
맨몸 단계를 먼저 끝낸 뒤 어댑터 단계에서 Ollama 모델을 내리고 로딩한다.

실행 (PC):
  python adapter_compare.py --seeds 2
"""
import argparse
import json
import time
from pathlib import Path

import bench
import cache_agent
from lora_eval import build_problems

BASE = Path(__file__).resolve().parent
OUT = BASE / "adapter_compare_last.json"


def run_condition(condition, problems):
    rows = []
    for i, prob in enumerate(problems, 1):
        question = prob["question"] + bench.GEN_SUFFIX
        started = time.perf_counter()
        try:
            if condition == "bare":
                r = cache_agent.ask(
                    question, use_cache=False, use_tools=False,
                    use_docs=False, use_escalation=False, save_cache=False,
                    use_skills=False, backend="ollama")
            else:
                note = ("[%s] %s\n확인 방법: 중간값을 표에 적고 "
                        "마지막 정답과 대조한다"
                        % (prob["category"], prob["procedure"]))
                r = cache_agent.ask(
                    question, use_cache=False, use_tools=False,
                    use_docs=False, use_escalation=False, save_cache=False,
                    use_skills=False, backend="adapter", note=note)
            answer, source = r["answer"], r["source"]
            note_used = bool(r.get("note_used"))
            note_dropped = r.get("note_dropped")
            error = r.get("adapter_error") or ""
        except Exception as e:
            answer, source, note_used, note_dropped = "", "error", False, None
            error = str(e)[:300]
        correct = bench.check_final(answer, prob["patterns"])
        rows.append({
            "category": prob["category"], "question": prob["question"],
            "expected": prob["expected"], "condition": condition,
            "correct": correct, "source": source, "note_used": note_used,
            "note_dropped": note_dropped, "error": error,
            "elapsed_s": round(time.perf_counter() - started, 1),
            "answer": answer})
        print("[%s %d/%d] %s %s expected=%s" % (
            condition, i, len(problems), "OK " if correct else "MISS",
            source, prob["expected"]), flush=True)
    return rows


def summarize(rows):
    summary = {}
    for condition in ("bare", "adapter"):
        mine = [r for r in rows if r["condition"] == condition]
        by_cat = {}
        for r in mine:
            cat = r["category"].split("-")[-1]
            by_cat.setdefault(cat, [0, 0])
            by_cat[cat][1] += 1
            by_cat[cat][0] += 1 if r["correct"] else 0
        summary[condition] = {
            "correct": sum(r["correct"] for r in mine),
            "total": len(mine),
            "by_category": {k: "%d/%d" % tuple(v) for k, v in by_cat.items()},
            "note_used": sum(r["note_used"] for r in mine),
            "note_dropped": sum(1 for r in mine if r["note_dropped"]),
            "errors": sum(1 for r in mine if r["error"]),
            "elapsed_s": round(sum(r["elapsed_s"] for r in mine), 1)}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    base_seed = args.seed if args.seed is not None else int(time.time())
    seeds = [base_seed + i for i in range(args.seeds)]
    problems, excluded = build_problems(seeds)
    print("seeds=%s problems=%d excluded_train_overlap=%d"
          % (seeds, len(problems), excluded), flush=True)
    started = time.perf_counter()
    rows = run_condition("bare", problems)
    rows += run_condition("adapter", problems)
    result = {"date": time.strftime("%Y-%m-%d %H:%M"), "seeds": seeds,
              "excluded_train_overlap": excluded,
              "summary": summarize(rows),
              "elapsed_s": round(time.perf_counter() - started, 1),
              "rows": rows}
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
