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
import random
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
    saved = ("seed %s · 코칭 후보 %d건" % (s.get("seed"), s.get("coaching_candidates", 0))) if s.get("mode") == "generalize" else ("모델 회피 %d회 · %.1f초 · 토큰 %s" % (
        s.get("model_calls_avoided", 0), (s.get("saved_ms_est") or 0) / 1000,
        s.get("saved_tokens_est"))) if s.get("saved_ms_est") is not None else "기준선 표본 없음"
    line = "| %s | %s | %d/%d | %s | %s | %ss | %s tok/s | %s |\n" % (
        s["date"], s["mode"], s["score"], s["total"], cats, srcs,
        s["total_s"], s["avg_tok_s"] if s["avg_tok_s"] is not None else "-", saved)
    with path.open("a", encoding="utf-8") as f:
        f.write(line)



# ---------- 일반화 평가 (절차 이해 측정) ----------
# 캐시에 없는 처음 보는 조합 문제를 매번 새로 생성한다. 캐시·도구·문서·승격을
# 모두 끄고 답도 캐시에 저장하지 않으므로, 점수는 암기가 아니라 절차 적용이다.
GEN_SUFFIX = "\n중간 과정을 짧게 적고, 마지막 줄에 '정답: <값>' 형식으로 답하세요."

def _num_pat(n):
    return [r"(?<!\d)%s(?!\d)" % format(n, ","), r"(?<!\d)%d(?!\d)" % n]

def generate_generalization(seed):
    """seed로 재현 가능한 새 문제 12개. 각 항목: 분야, 질문, 패턴, 정답, 절차."""
    rng = random.Random(seed)
    qs = []
    # 1) 자리올림/받아내림/곱셈 절차 (4)
    for _ in range(2):
        a, b = rng.randint(2789, 9876), rng.randint(1789, 8976)
        qs.append(("일반화-산술", "%d 더하기 %d는 얼마인가요?" % (a, b),
                   _num_pat(a + b), str(a + b), "자리올림 덧셈: 일의 자리부터 더하고 10 넘으면 다음 자리로 올린다"))
    a, b = rng.randint(5123, 9876), rng.randint(1789, 4987)
    qs.append(("일반화-산술", "%d 빼기 %d는 얼마인가요?" % (a, b),
               _num_pat(a - b), str(a - b), "받아내림 뺄셈: 자리마다 모자라면 윗자리에서 10을 빌린다"))
    a, b = rng.randint(127, 987), rng.randint(23, 97)
    qs.append(("일반화-산술", "%d 곱하기 %d는 얼마인가요?" % (a, b),
               _num_pat(a * b), str(a * b), "곱셈: 한 자리씩 곱한 부분곱을 자리수 맞춰 더한다"))
    # 2) 아는 부품의 새 조합 코딩 (4)
    n, m = rng.randint(6, 12), rng.randint(2, 4)
    val = sum(x * x for x in range(1, n + 1) if x % m == 0)
    qs.append(("일반화-코딩",
               "파이썬에서 sum(x*x for x in range(1, %d) if x %% %d == 0)의 값은 무엇인가요?" % (n + 1, m),
               _num_pat(val), str(val), "조건에 맞는 수만 골라 제곱해 합산한다"))
    word = rng.choice(["cacheagent", "synapse", "generalize", "procedure"])
    i, j = rng.randint(1, 3), rng.randint(5, len(word) - 1)
    ans = word[i:j].upper()
    qs.append(("일반화-코딩",
               "파이썬에서 '%s'[%d:%d].upper()의 값은 무엇인가요?" % (word, i, j),
               [re.escape(ans)], ans, "슬라이싱으로 부분 문자열을 자른 뒤 대문자로 바꾼다"))
    base = rng.sample(range(2, 30), 6)
    extra = rng.sample(range(2, 30), 4)
    val = len(set(base) & set(extra))
    qs.append(("일반화-코딩",
               "파이썬에서 len(set(%s) & set(%s))의 값은 무엇인가요?" % (base, extra),
               _num_pat(val), str(val), "두 집합의 교집합을 구해 원소 수를 센다"))
    k = rng.randint(3, 9)
    val = sum(range(k)) * 2 - k
    qs.append(("일반화-코딩",
               "파이썬에서 sum(range(%d)) * 2 - %d의 값은 무엇인가요?" % (k, k),
               _num_pat(val), str(val), "range 합을 구한 뒤 연산자 우선순위대로 계산한다"))
    # 3) 규칙을 바꾼 추론 (4)
    a, b = rng.randint(3, 19), rng.randint(3, 19)
    val = a * b - (a + b)
    qs.append(("일반화-규칙",
               "새 연산 a⊕b를 a×b-(a+b)로 정의합니다. %d⊕%d는 얼마인가요?" % (a, b),
               _num_pat(val), str(val), "정의된 규칙에 숫자를 그대로 대입해 계산한다"))
    start, mul, sub = rng.randint(2, 9), rng.randint(2, 3), rng.randint(1, 7)
    seq = [start]
    for _ in range(3):
        seq.append(seq[-1] * mul - sub)
    qs.append(("일반화-규칙",
               "수열 %s 다음에 올 수는 무엇인가요? (규칙: 앞 수에 %d를 곱하고 %d를 뺀다)"
               % (", ".join(map(str, seq)), mul, sub),
               _num_pat(seq[-1] * mul - sub), str(seq[-1] * mul - sub),
               "주어진 점화 규칙을 마지막 항에 적용한다"))
    days = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
    today, offset = rng.randint(0, 6), rng.choice([9, 10, 15, 23, 30])
    ans = days[(today + offset) % 7]
    qs.append(("일반화-규칙",
               "오늘이 %s이면 %d일 후는 무슨 요일인가요?" % (days[today], offset),
               [ans], ans, "7일 주기로 나눈 나머지만큼 요일을 민다"))
    a, b, c = rng.sample(["민준", "서연", "지훈", "하은", "도윤"], 3)
    qs.append(("일반화-규칙",
               "%s는 %s보다 키가 크고, %s는 %s보다 키가 큽니다. 가장 작은 사람은 누구인가요?"
               % (a, b, b, c),
               [re.escape(c)], c, "크기 관계를 이어 붙여 순서를 정한다"))
    return qs

def check_final(answer, patterns):
    """마지막 '정답:' 줄만 채점한다. 중간 과정의 우연한 숫자로 맞히지 않게."""
    lines = [ln for ln in (answer or "").splitlines() if "정답" in ln]
    target = lines[-1] if lines else (answer or "")
    return check(target, patterns)

def run_generalize(seed=None, limit=None):
    if seed is None:
        seed = int(time.time())
    questions = generate_generalization(seed)
    if limit:
        questions = questions[:limit]
    rows = []
    started = time.perf_counter()
    for i, (cat, q, patterns, expected, procedure) in enumerate(questions, 1):
        try:
            r = cache_agent.ask(q + GEN_SUFFIX, use_cache=False, use_tools=False,
                                use_docs=False, use_escalation=False,
                                save_cache=False)
            ok = check_final(r["answer"], patterns) and r["source"] == "model"
            row = {"no": i, "category": cat, "question": q, "expected": expected,
                   "procedure": procedure, "answer": r["answer"], "correct": ok,
                   "source": r["source"], "elapsed_ms": r["elapsed_ms"],
                   "tok_s": r["tok_s"], "gen_tokens": r.get("gen_tokens"),
                   "cached": r.get("cached"),
                   "coaching_candidate": not ok}
        except Exception as e:
            row = {"no": i, "category": cat, "question": q, "expected": expected,
                   "procedure": procedure, "answer": "", "correct": False,
                   "source": "error", "elapsed_ms": None, "tok_s": None,
                   "error": str(e), "coaching_candidate": True}
        rows.append(row)
        print("[%d/%d] %s %s %sms expected=%s" % (i, len(questions),
              "OK " if row["correct"] else "MISS", row["source"],
              row["elapsed_ms"], expected), flush=True)
    total_s = round(time.perf_counter() - started, 1)
    score = sum(1 for r in rows if r["correct"])
    by_cat, by_source = {}, {}
    for r in rows:
        for d, key in ((by_cat, r["category"]), (by_source, r["source"])):
            e = d.setdefault(key, {"n": 0, "correct": 0})
            e["n"] += 1
            e["correct"] += 1 if r["correct"] else 0
    toks = [r["tok_s"] for r in rows if r["tok_s"]]
    summary = {"date": time.strftime("%Y-%m-%d %H:%M"), "mode": "generalize",
               "seed": seed, "model": cache_agent.MODEL, "score": score,
               "total": len(rows), "total_s": total_s,
               "avg_tok_s": round(sum(toks) / len(toks), 1) if toks else None,
               "by_category": by_cat, "by_source": by_source,
               "coaching_candidates": sum(1 for r in rows if r["coaching_candidate"]),
               "model_calls_avoided": 0, "saved_ms_est": None,
               "saved_tokens_est": None, "rows": rows}
    (BASE / "bench_generalize_last.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    append_bench_md(summary)
    print("GENERALIZE %d/%d seed=%s total=%ss coaching=%d" % (
        score, len(rows), seed, total_s, summary["coaching_candidates"]))
    return summary

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CacheAgent bench")
    p.add_argument("--mode", choices=["model", "auto", "generalize"], default="model")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    run_generalize(seed=a.seed, limit=a.limit) if a.mode == "generalize" else run(mode=a.mode, limit=a.limit)
