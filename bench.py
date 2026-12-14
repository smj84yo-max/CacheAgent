#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CacheAgent 평가 하네스 v1
- 문제 20개(수학·한국어·추론·코딩 각 5개), 정답 패턴 채점
- mode=model : 캐시·도구를 건너뛰고 모델 실력만 측정 (기본, 기준 점수용)
- mode=auto  : 도구+캐시 포함 실제 사용 경로 측정 (출처 tool/cache/model 구분 기록)
- 결과: bench_last.json(상세) + BENCH.md(날짜·점수·속도 누적)
주의: 패턴 채점은 근사다. 오답인데 패턴이 우연히 걸릴 수 있어
      bench_last.json의 원문 답을 함께 남긴다.
"""
import argparse
import json
import re
import time
from pathlib import Path

import cache_agent

BASE = Path(__file__).resolve().parent
SUFFIX = "\n답을 짧게 한 문장으로만 말하세요."

# (분야, 질문, 정답 패턴 목록 중 하나라도 맞으면 정답)
QUESTIONS = [
    ("수학", "17 곱하기 24는 얼마인가요?", [r"408"]),
    ("수학", "144 나누기 12 더하기 7은 얼마인가요?", [r"(?<!\d)19(?!\d)"]),
    ("수학", "200의 15퍼센트는 얼마인가요?", [r"(?<!\d)30(?!\d)"]),
    ("수학", "x 더하기 7이 19이면 x는 얼마인가요?", [r"x\s*(는|=|이)?\s*12", r"(?<!\d)12(?!\d)"]),
    ("수학", "29 다음에 오는 소수는 무엇인가요?", [r"(?<!\d)31(?!\d)"]),
    ("한국어", "대한민국의 수도는 어디인가요?", [r"서울"]),
    ("한국어", "'사과'를 영어로 하면 무엇인가요?", [r"apple"]),
    ("한국어", "'빠르다'의 반대말은 무엇인가요?", [r"느리"]),
    ("한국어", "세종대왕이 만든 문자의 이름은 무엇인가요?", [r"한글", r"훈민정음"]),
    ("한국어", "'가는 말이 고와야' 다음에 오는 말은 무엇인가요?", [r"오는 말이 곱"]),
    ("추론", "모든 장미는 꽃입니다. 붉은 장미는 꽃인가요, 아닌가요?", [r"꽃입니다", r"꽃이다", r"꽃이에요", r"네.*꽃"]),
    ("추론", "A는 B보다 크고 B는 C보다 큽니다. 가장 큰 것은 무엇인가요?", [r"가장 큰.*A", r"A가 가장", r"A입니다", r"A이다"]),
    ("추론", "3일 후가 수요일이면 오늘은 무슨 요일인가요?", [r"일요일"]),
    ("추론", "시계가 정확히 3시를 가리킬 때 시침과 분침 사이 각도는 몇 도인가요?", [r"(?<!\d)90\s*도", r"(?<!\d)90(?!\d)"]),
    ("추론", "수열 2, 6, 12, 20 다음에 올 수는 무엇인가요?", [r"(?<!\d)30(?!\d)"]),
    ("코딩", "파이썬에서 len([1, 2, 3])의 값은 무엇인가요?", [r"(?<!\d)3(?!\d)"]),
    ("코딩", "파이썬에서 2**10의 값은 무엇인가요?", [r"1024", r"1,024"]),
    ("코딩", "파이썬 리스트를 뒤집는 메서드의 이름은 무엇인가요?", [r"reverse", r"\[\:\:-1\]"]),
    ("코딩", "SQL에서 데이터를 조회하는 명령어는 무엇인가요?", [r"select"]),
    ("코딩", "HTML에서 하이퍼링크를 만드는 태그는 무엇인가요?", [r"<a[\s>]", r"a\s*태그", r"<a>"]),
]


def check(answer, patterns):
    text = answer or ""
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def run(mode="model", limit=None):
    questions = QUESTIONS[:limit] if limit else QUESTIONS
    rows = []
    started = time.perf_counter()
    for i, (cat, q, patterns) in enumerate(questions, 1):
        try:
            # mode=model은 작은 모델 실력만 측정하므로 큰 모델 승격도 끈다
            r = cache_agent.ask(q + SUFFIX, use_cache=(mode == "auto"),
                                use_tools=(mode == "auto"), use_docs=(mode == "auto"),
                                use_escalation=(mode == "auto"))
            ok = check(r["answer"], patterns)
            wrong_recorded = False
            if not ok:
                # 평가 오답은 오답 노트에 쌓고 캐시에서 제거한다
                w = cache_agent.record_wrong(
                    q, r["answer"],
                    reason="평가 오답 (정답 패턴 불일치, 패턴 채점은 근사)",
                    source="bench")
                wrong_recorded = w["recorded"]
            row = {
                "no": i, "category": cat, "question": q,
                "answer": r["answer"], "correct": ok,
                "source": r["source"], "elapsed_ms": r["elapsed_ms"],
                "tok_s": r["tok_s"], "wrong_recorded": wrong_recorded,
                "gen_tokens": r.get("gen_tokens"), "model_called": r.get("model_called"),
                "saved_ms_est": r.get("saved_ms_est"),
                "saved_tokens_est": r.get("saved_tokens_est"),
            }
        except Exception as e:  # 모델/서버 오류도 기록하고 계속
            row = {"no": i, "category": cat, "question": q, "answer": "",
                   "correct": False, "source": "error", "elapsed_ms": None,
                   "tok_s": None, "error": str(e)}
        rows.append(row)
        print("[%d/%d] %s %s %sms" % (i, len(questions),
              "OK " if row["correct"] else "MISS", row["source"],
              row["elapsed_ms"]), flush=True)
    total_s = round(time.perf_counter() - started, 1)
    score = sum(1 for r in rows if r["correct"])
    by_source = {}
    for r in rows:
        s = by_source.setdefault(r["source"], {"n": 0, "correct": 0})
        s["n"] += 1
        s["correct"] += 1 if r["correct"] else 0
    by_cat = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"n": 0, "correct": 0})
        c["n"] += 1
        c["correct"] += 1 if r["correct"] else 0
    toks = [r["tok_s"] for r in rows if r["tok_s"]]
    saved = [r["saved_ms_est"] for r in rows if r.get("saved_ms_est") is not None]
    summary = {
        "model_calls_avoided": sum(1 for r in rows if r.get("model_called") is False),
        "saved_ms_est": round(sum(saved)) if saved else None,
        "saved_tokens_est": round(sum(r["saved_tokens_est"] for r in rows
            if r.get("saved_tokens_est") is not None), 1) if saved else None,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "mode": mode,
        "model": cache_agent.MODEL,
        "score": score,
        "total": len(rows),
        "total_s": total_s,
        "avg_tok_s": round(sum(toks) / len(toks), 1) if toks else None,
        "by_source": by_source,
        "by_category": by_cat,
        "rows": rows,
    }
    (BASE / "bench_last.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    append_bench_md(summary)
    print("SCORE %d/%d mode=%s total=%ss avg_tok_s=%s" % (
        score, len(rows), mode, total_s, summary["avg_tok_s"]))
    return summary


def append_bench_md(s):
    path = BASE / "BENCH.md"
    if not path.exists():
        path.write_text(
            "# CacheAgent 평가 기록\n\n"
            "문제 20개(수학·한국어·추론·코딩 각 5개), 패턴 채점(근사).\n"
            "mode=model은 캐시를 건너뛴 모델 실력, mode=auto는 캐시 포함 실제 경로다.\n"
            "상세 답 원문은 bench_last.json에 남는다(다음 실행 때 덮어씀).\n\n"
            "| 날짜 | 모드 | 점수 | 분야별 | 출처별 | 총시간 | 평균 속도 | 절감(추정) |\n"
            "|---|---|---|---|---|---|---|---|\n",
            encoding="utf-8")
    cats = " ".join("%s %d/%d" % (k, v["correct"], v["n"])
                    for k, v in s["by_category"].items())
    srcs = " ".join("%s %d/%d" % (k, v["correct"], v["n"])
                    for k, v in s["by_source"].items())
    saved = ("모델 회피 %d회 · %.1f초 · 토큰 %s" % (
        s.get("model_calls_avoided", 0), (s.get("saved_ms_est") or 0) / 1000,
        s.get("saved_tokens_est"))) if s.get("saved_ms_est") is not None else "기준선 표본 없음"
    line = "| %s | %s | %d/%d | %s | %s | %ss | %s tok/s | %s |\n" % (
        s["date"], s["mode"], s["score"], s["total"], cats, srcs,
        s["total_s"], s["avg_tok_s"] if s["avg_tok_s"] is not None else "-", saved)
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CacheAgent bench")
    p.add_argument("--mode", choices=["model", "auto"], default="model")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    run(mode=a.mode, limit=a.limit)
