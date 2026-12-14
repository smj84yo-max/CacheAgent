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
                                use_escalation=(mode == "auto"),
                                use_skills=(mode == "auto"))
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
    saved = ("seed %s · %s · 기술주입 %d건 · 코칭 후보 %d건" % (s.get("seed"), s.get("level", ""), s.get("skills_used", 0), s.get("coaching_candidates", 0))) if s.get("mode") == "generalize" else ("모델 회피 %d회 · %.1f초 · 토큰 %s" % (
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
    """seed로 재현 가능한 새 문제 12개 (hard-v2). 각 항목: 분야, 질문, 패턴, 정답, 절차.
    v1 12/12라 변별력이 없어 자릿수·연산 단계·조합 깊이를 올렸다."""
    rng = random.Random(seed)
    qs = []
    # 1) 산술 절차 (4): 6자리 덧셈, 3자리x3자리, 연산 연결, 나눗셈 나머지
    a, b = rng.randint(278914, 987654), rng.randint(178925, 897654)
    qs.append(("일반화-산술", "%d 더하기 %d는 얼마인가요?" % (a, b),
               _num_pat(a + b), str(a + b), "6자리 자리올림 덧셈: 일의 자리부터 자리마다 올림을 기록한다"))
    a, b = rng.randint(127, 987), rng.randint(123, 987)
    qs.append(("일반화-산술", "%d 곱하기 %d는 얼마인가요?" % (a, b),
               _num_pat(a * b), str(a * b), "3자리x3자리 곱셈: 부분곱 3개를 자리수 맞춰 더한다"))
    a, b, c, d = rng.randint(128, 987), rng.randint(127, 876), rng.randint(7, 29), rng.randint(111, 999)
    val = (a + b) * c - d
    qs.append(("일반화-산술", "(%d + %d) × %d - %d는 얼마인가요?" % (a, b, c, d),
               _num_pat(val), str(val), "괄호 먼저, 곱셈 다음, 뺄셈 마지막 순서로 단계별 기록한다"))
    a, b = rng.randint(12345, 98765), rng.randint(37, 97)
    qs.append(("일반화-산술", "%d를 %d로 나눈 나머지는 얼마인가요?" % (a, b),
               _num_pat(a % b), str(a % b), "몫을 구해 곱한 값을 빼고 나머지가 나누는 수보다 작은지 확인한다"))
    # 2) 코딩 새 조합 (4): 중첩 조건, 딕셔너리+리스트, 정렬 키, 문자열 필터
    n, m, k = rng.randint(18, 30), rng.randint(2, 4), rng.randint(3, 7)
    val = sum(x for x in range(1, n + 1) if x % m == 0 and x % k != 0)
    qs.append(("일반화-코딩",
               "파이썬에서 sum(x for x in range(1, %d) if x %% %d == 0 and x %% %d != 0)의 값은 무엇인가요?" % (n + 1, m, k),
               _num_pat(val), str(val), "range 끝값은 포함되지 않는다. 첫 조건의 배수를 작은 수부터 전부 나열하고, 둘째 조건에 걸리는 수를 지워 남은 수를 다시 나열한 뒤, 남은 수를 차례로 더하며 누적합을 적는다"))
    keys = rng.sample(["사과", "배", "포도", "감", "귤", "복숭아"], 5)
    # 5 이상과 미만이 섞이게 해 답이 0으로 퇴화하지 않게 한다
    vals = [rng.randint(5, 9), rng.randint(5, 9), rng.randint(2, 4), rng.randint(2, 9), rng.randint(2, 9)]
    rng.shuffle(vals)
    dct = dict(zip(keys, vals))
    val = sum(v * v for v in dct.values() if v >= 5)
    qs.append(("일반화-코딩",
               "파이썬에서 d = %s 일 때 sum(v*v for v in d.values() if v >= 5)의 값은 무엇인가요?" % (dct,),
               _num_pat(val), str(val), "키는 무시하고 값 5개를 순서대로 나열한다. 5 미만인 값을 지우고 남은 값마다 제곱을 나열한 뒤, 제곱들을 차례로 더하며 누적합을 적는다"))
    pairs = [(name, rng.randint(11, 99)) for name in rng.sample(["민준", "서연", "지훈", "하은", "도윤", "수아"], 5)]
    # 동점 시 원래 순서 유지(안정 정렬)를 그대로 계산에 반영
    ans = sorted(pairs, key=lambda p: p[1])[1][0]
    qs.append(("일반화-코딩",
               "파이썬에서 sorted(%s, key=lambda p: p[1])[1][0]의 값은 무엇인가요?" % (pairs,),
               [re.escape(ans)], ans, "점수 오름차순(작은 점수부터, 동점은 원래 순서 유지)으로 이름과 점수를 나열하고 인덱스 0,1,2를 표시한다. 인덱스 1은 두 번째로 작은 점수의 이름이다"))
    word = rng.choice(["cacheagent", "synapse", "generalize", "procedure", "escalation"])
    vowels = set("aeiou")
    ans = "".join(ch for ch in word if ch not in vowels).upper()
    qs.append(("일반화-코딩",
               "파이썬에서 ''.join(c for c in '%s' if c not in 'aeiou').upper()의 값은 무엇인가요?" % word,
               [r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(ans)], ans,
               "글자를 왼쪽부터 2~3자씩 묶어 행마다 모음 aeiou인지 판정하고 지금까지 모은 문자열을 적는다. 모든 글자를 빠짐없이 한 번씩 검사하고, 마지막에 모은 문자열을 대문자로 바꾼다"))
    # 3) 규칙 바꾼 추론 (4): 중첩 연산, 2단계 점화, 나머지 요일+역방향, 4명 순서
    a, b, c = rng.randint(3, 19), rng.randint(3, 19), rng.randint(3, 19)
    inner = b * c - (b + c)
    val = a * inner - (a + inner)
    qs.append(("일반화-규칙",
               "새 연산 a⊕b를 a×b-(a+b)로 정의합니다. %d⊕(%d⊕%d)는 얼마인가요?" % (a, b, c),
               _num_pat(val), str(val), "괄호 안부터 a×b-(a+b)에 실제 숫자를 대입해 곱과 합을 따로 적고 빼서 중간값을 구한다. 그 중간값을 바깥 연산의 b 자리에 넣어 같은 방식으로 계산한다"))
    start, mul, add = rng.randint(2, 9), rng.randint(2, 3), rng.randint(1, 9)
    seq = [start]
    for _ in range(4):
        seq.append(seq[-1] * mul + add if len(seq) % 2 == 1 else seq[-1] - add)
    nxt = seq[-1] * mul + add if len(seq) % 2 == 1 else seq[-1] - add
    qs.append(("일반화-규칙",
               "수열 %s 다음에 올 수는 무엇인가요? (규칙: ×%d+%d와 -%d를 번갈아 적용, 첫 단계는 ×%d+%d)"
               % (", ".join(map(str, seq)), mul, add, add, mul, add),
               _num_pat(nxt), str(nxt), "주어진 항 사이 화살표 4개에 규칙을 번갈아 표시한다(1번째와 3번째가 첫 규칙, 2번째와 4번째가 둘째 규칙). 다음 화살표는 5번째라 첫 규칙을 마지막 항에 적용한다"))
    days = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
    today, offset = rng.randint(0, 6), rng.choice([37, 50, 65, 100, 123])
    ans = days[(today - offset) % 7]
    qs.append(("일반화-규칙",
               "오늘이 %s이면 %d일 전은 무슨 요일인가요?" % (days[today], offset),
               [ans], ans, "일수를 7로 나눈 나머지를 먼저 구한다. 오늘 요일에서 그 나머지 수만큼 하루씩 거꾸로 세어 요일을 나열하고 마지막 요일을 고른다. 나머지가 0이면 오늘과 같은 요일이다"))
    a, b, c, d = rng.sample(["민준", "서연", "지훈", "하은", "도윤", "수아"], 4)
    # a>b, c>b, b>d, a>c -> 가장 큰 a, 두 번째 c
    qs.append(("일반화-규칙",
               "%s는 %s보다 크고, %s는 %s보다 크고, %s는 %s보다 크고, %s는 %s보다 큽니다. 두 번째로 큰 사람은 누구인가요?"
               % (a, b, c, b, b, d, a, c),
               [re.escape(c)], c, "비교 관계를 모두 이어 전체 순서를 만든 뒤 두 번째를 고른다"))
    return qs

def check_final(answer, patterns):
    """마지막 '정답:' 줄만 채점한다. 중간 과정의 우연한 숫자로 맞히지 않게."""
    lines = [ln for ln in (answer or "").splitlines() if "정답" in ln]
    target = lines[-1] if lines else (answer or "")
    return check(target, patterns)

def run_generalize(seed=None, limit=None, use_skills=False, only=None,
                   record=True):
    if seed is None:
        seed = int(time.time())
    questions = generate_generalization(seed)
    if only:
        questions = [q for q in questions if only in q[0] or only in q[1]]
    if limit:
        questions = questions[:limit]
    rows = []
    started = time.perf_counter()
    for i, (cat, q, patterns, expected, procedure) in enumerate(questions, 1):
        skills = cache_agent.search_skills(q) if use_skills else []
        prompt = q + GEN_SUFFIX
        if skills:
            prompt = cache_agent._skill_prompt(skills) + "\n\n" + prompt
        try:
            r = cache_agent.ask(prompt, use_cache=False, use_tools=False,
                                use_docs=False, use_escalation=False,
                                save_cache=False, use_skills=False)
            ok = check_final(r["answer"], patterns) and r["source"] == "model"
            for s in skills:
                cache_agent.record_skill_result(s["name"], ok)
            row = {"no": i, "category": cat, "question": q, "expected": expected,
                   "procedure": procedure, "answer": r["answer"], "correct": ok,
                   "skills_used": [s["name"] for s in skills],
                   "source": r["source"], "elapsed_ms": r["elapsed_ms"],
                   "tok_s": r["tok_s"], "gen_tokens": r.get("gen_tokens"),
                   "cached": r.get("cached"),
                   "coaching_candidate": not ok}
        except Exception as e:
            row = {"no": i, "category": cat, "question": q, "expected": expected,
                   "procedure": procedure, "answer": "", "correct": False,
                   "skills_used": [s["name"] for s in skills],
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
               "seed": seed, "level": "hard-v2+skills" if use_skills else "hard-v2",
               "only": only, "skills_used": sum(1 for r in rows if r.get("skills_used")),
               "model": cache_agent.MODEL, "score": score,
               "total": len(rows), "total_s": total_s,
               "avg_tok_s": round(sum(toks) / len(toks), 1) if toks else None,
               "by_category": by_cat, "by_source": by_source,
               "coaching_candidates": sum(1 for r in rows if r["coaching_candidate"]),
               "model_calls_avoided": 0, "saved_ms_est": None,
               "saved_tokens_est": None, "rows": rows}
    if record:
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
    p.add_argument("--skills", action="store_true",
                   help="기술 라이브러리 절차를 주입해 측정")
    p.add_argument("--only", default=None, help="질문·분야에 이 문자열이 있는 문제만")
    a = p.parse_args()
    run_generalize(seed=a.seed, limit=a.limit, use_skills=a.skills,
                   only=a.only) if a.mode == "generalize" else run(mode=a.mode, limit=a.limit)
