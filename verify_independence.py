#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""검증 독립성 실험 (2026-12-15 12:29 송만종님 제안).

핵심: 9B가 답과 테스트를 같은 논리로 만들면 오답이 검증을 통과할 수 있다.
검증 횟수보다 검증의 독립성이 중요하다.

실험군 (후보 3개는 B/C/D가 공유해 검증 방식 차이만 분리):
  A 단일 응답 (온도 0)
  B 후보 3개 + 공개 예시 검증으로 선택
  C 후보 3개 + 9B 자체 생성 테스트로 선택
  D 후보 3개 + 독립 프로그램 검증(경계·반례 입력을 프로그램이 생성,
    기대값은 완전탐색 기준 구현, 후보 간 교차 일치 포함)
  E D + 축적된 해결 알고리즘 재사용(knowledge/ 골격 주입 후 후보 생성)

측정: 정답률(숨은 테스트), 오답 통과율(검증 인증됐으나 숨은 테스트 실패),
토큰, 시간, 승격률(검증이 인증 못 해 상위 모델이 필요한 비율).
STATE/BENCH/README는 건드리지 않는다.
결과: verify_independence_last.json, verify_independence_summary.md
"""
import json
import random
import re
import time
from pathlib import Path

import bench_coding
import cache_agent

BASE = Path(__file__).resolve().parent
OUT = BASE / "verify_independence_last.json"
SUMMARY = BASE / "verify_independence_summary.md"
SUFFIX = "\n\n설명 없이 solve 함수만 담은 ```python 코드 블록 하나만 내세요."


# ---------- 새 종류 문제 (이전 추론 깊이 실험 6종과 겹치지 않음) ----------
def _edit(rng):
    def ref(a, b):  # 완전탐색 재귀 (독립 기준)
        from functools import lru_cache
        @lru_cache(None)
        def go(i, j):
            if i == len(a):
                return len(b) - j
            if j == len(b):
                return len(a) - i
            if a[i] == b[j]:
                return go(i + 1, j + 1)
            return 1 + min(go(i + 1, j), go(i, j + 1), go(i + 1, j + 1))
        return go(0, 0)
    def rnd(n):
        return "".join(rng.choice("abc") for _ in range(n))
    tests = [[rnd(rng.randint(0, 7)), rnd(rng.randint(0, 7))]
             for _ in range(6)]
    verify = [["", ""], ["", "abc"], ["abc", ""], ["aaa", "aaa"],
              ["abc", "cba"], ["ab", "ba"], [rnd(5), rnd(5)]]
    return {"family": "편집 거리", "knowledge": "편집거리.md",
            "statement": "함수 solve(a, b)를 작성하세요. 문자열 a를 b로 "
                         "바꾸는 최소 연산 횟수를 반환하세요. 연산은 문자 "
                         "삽입, 삭제, 교체 각 1회입니다.",
            "tests": tests, "expected": [ref(*t) for t in tests],
            "verify": verify, "verify_expected": [ref(*t) for t in verify],
            "public": [["kitten", "sitting"], 3]}


def _knapsack(rng):
    def make(n):
        items = [[rng.randint(1, 9), rng.randint(1, 15)] for _ in range(n)]
        return [items, rng.randint(5, 25)]
    def ref(items, cap):  # 완전탐색 부분집합
        best = 0
        for mask in range(1 << len(items)):
            w = sum(items[i][0] for i in range(len(items)) if mask >> i & 1)
            v = sum(items[i][1] for i in range(len(items)) if mask >> i & 1)
            if w <= cap:
                best = max(best, v)
        return best
    tests = [make(rng.randint(6, 10)) for _ in range(6)]
    verify = [[[], 10], [[[5, 10]], 4], [[[5, 10]], 5],
              [[[2, 3], [3, 4], [4, 5]], 5], make(7)]
    return {"family": "배낭 최대 가치", "knowledge": "DP_배낭.md",
            "statement": "함수 solve(items, cap)를 작성하세요. items는 "
                         "[무게, 가치] 리스트이고 각 물건은 한 번만 넣을 수 "
                         "있습니다. 무게 합이 cap 이하일 때 가치 합의 "
                         "최대값을 반환하세요.",
            "tests": tests, "expected": [ref(*t) for t in tests],
            "verify": verify, "verify_expected": [ref(*t) for t in verify],
            "public": [[[[2, 3], [3, 4], [4, 5], [5, 6]], 5], 7]}


def _rooms(rng):
    def make(n):
        out = []
        for _ in range(n):
            s = rng.randint(0, 18)
            out.append([s, s + rng.randint(1, 7)])
        return [out]
    def ref(meetings):  # 완전탐색: 최대 동시 겹침
        if not meetings:
            return 0
        best = 0
        for t in range(0, 30):
            best = max(best, sum(1 for s, e in meetings if s <= t < e))
        return best
    tests = [make(rng.randint(5, 9)) for _ in range(6)]
    verify = [[[]], [[[0, 5]]], [[[0, 5], [5, 10]]],
              [[[0, 10], [1, 2], [2, 3]]], make(7)]
    return {"family": "회의실 최소 개수", "knowledge": "구간겹침_병합.md",
            "statement": "함수 solve(meetings)를 작성하세요. meetings는 "
                         "[시작, 끝] 구간 리스트입니다. 모든 회의를 열려면 "
                         "필요한 회의실의 최소 개수를 반환하세요. 한 회의가 "
                         "끝나는 시각에 다른 회의가 시작하면 같은 회의실을 "
                         "쓸 수 있습니다.",
            "tests": tests, "expected": [ref(*t) for t in tests],
            "verify": verify, "verify_expected": [ref(*t) for t in verify],
            "public": [[[[0, 30], [5, 10], [15, 20]]], 2]}


def _pal_partition(rng):
    def ref(s):  # 완전탐색 분할
        if not s:
            return 0
        best = len(s)
        for i in range(1, len(s) + 1):
            if s[:i] == s[:i][::-1]:
                best = min(best, 1 + ref(s[i:]))
        return best
    def rnd(n):
        return "".join(rng.choice("ab") for _ in range(n))
    tests = [[rnd(rng.randint(1, 9))] for _ in range(6)]
    verify = [[""], ["a"], ["aa"], ["ab"], ["aba"], ["abca"], [rnd(8)]]
    return {"family": "회문 분할 최소 개수", "knowledge": "DP_구간.md",
            "statement": "함수 solve(s)를 작성하세요. 문자열 s를 회문인 "
                         "조각들로 나눌 때 필요한 조각 개수의 최소값을 "
                         "반환하세요. 빈 문자열이면 0입니다.",
            "tests": tests, "expected": [ref(*t) for t in tests],
            "verify": verify, "verify_expected": [ref(*t) for t in verify],
            "public": [["aab"], 2]}


def _grid_cost(rng):
    def make(h, w):
        return [[[rng.randint(0, 9) for _ in range(w)] for _ in range(h)]]
    def ref(grid):  # 완전탐색 경로
        h, w = len(grid), len(grid[0])
        best = [10 ** 9]
        def go(x, y, acc):
            acc += grid[x][y]
            if acc >= best[0]:
                return
            if x == h - 1 and y == w - 1:
                best[0] = acc
                return
            if x + 1 < h:
                go(x + 1, y, acc)
            if y + 1 < w:
                go(x, y + 1, acc)
        go(0, 0, 0)
        return best[0]
    tests = [make(rng.randint(3, 5), rng.randint(3, 5)) for _ in range(6)]
    verify = [[[[5]]], [[[1, 2, 3]]], [[[1], [2], [3]]],
              [[[1, 100], [1, 1]]], make(4, 4)]
    return {"family": "격자 최소 비용 경로", "knowledge": "격자_탐색.md",
            "statement": "함수 solve(grid)를 작성하세요. grid는 음이 아닌 "
                         "정수 격자입니다. 왼쪽 위에서 오른쪽 아래까지 "
                         "오른쪽 또는 아래로만 이동할 때 지나간 칸 값 합의 "
                         "최소값을 반환하세요. 시작과 끝 칸도 포함합니다.",
            "tests": tests, "expected": [ref(*t) for t in tests],
            "verify": verify, "verify_expected": [ref(*t) for t in verify],
            "public": [[[[1, 3, 1], [1, 5, 1], [4, 2, 1]]], 7]}


def _rain(rng):
    def make(n):
        return [[rng.randint(0, 5) for _ in range(n)]]
    def ref(h):  # 정의대로 칸마다 계산
        total = 0
        for i in range(len(h)):
            left = max(h[:i + 1])
            right = max(h[i:])
            total += min(left, right) - h[i]
        return total
    tests = [make(rng.randint(6, 12)) for _ in range(6)]
    # plateau·먼 쪽 최대값 보강 (2026-12-15 plateau_verify 뮤턴트 측정:
    # nearest-greater·adjacent-min 변형이 기존 입력은 통과하고 보강
    # 입력에서 거부됨)
    from plateau_verify import PLATEAU_VERIFY
    verify = ([[[]], [[3]], [[3, 0, 3]], [[0, 1, 0, 2]],
               [[5, 4, 3, 2, 1]], [[1, 2, 3, 4, 5]]]
              + [[h] for h in PLATEAU_VERIFY] + [make(9)])
    return {"family": "빗물 가두기", "knowledge": "스택_단조스택.md",
            "statement": "함수 solve(h)를 작성하세요. h는 막대 높이 "
                         "리스트입니다. 비가 온 뒤 막대 사이에 고이는 물의 "
                         "총량을 반환하세요.",
            "tests": tests, "expected": [ref(*t) for t in tests],
            "verify": verify, "verify_expected": [ref(*t) for t in verify],
            "public": [[[0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]], 6]}


GENERATORS = (_edit, _knapsack, _rooms, _pal_partition, _grid_cost, _rain)


def generate(seed):
    rng = random.Random(seed)
    out = []
    for gen in GENERATORS:
        p = gen(rng)
        p["id"] = "%s-%s" % (seed, p["family"])
        out.append(p)
    return out


# ---------- 생성/검증 ----------
def gen(prompt, temperature=0.0):
    text, _tok_s, tokens = cache_agent._generate_prompt(
        prompt, temperature=temperature, num_predict=768)
    return text, tokens


def question(p):
    args, exp = p["public"]
    return (p["statement"] + "\n공개 예시: solve(%s) == %s"
            % (", ".join(repr(a) for a in args), repr(exp)))


def run_on(code, inputs, expected):
    probe = {"tests": inputs, "expected": expected}
    return bench_coding.grade_code(code, probe)


def score_candidates(codes, inputs, expected):
    """각 후보의 검증 입력 통과 개수."""
    scores = []
    for code in codes:
        g = run_on(code, inputs, expected)
        scores.append(sum(1 for r in g["results"] if r.get("ok")))
    return scores


def pick(codes, scores, total):
    best = max(range(len(codes)), key=lambda i: scores[i])
    return best, scores[best] == total  # 인증 = 검증 입력 전부 통과


def self_tests(p):
    """C: 9B가 테스트 입력과 기대값을 스스로 생성."""
    prompt = (question(p) + "\n\n위 문제의 테스트 케이스를 5개 만드세요. "
              "경계 조건을 포함하세요. 형식은 JSON 리스트만 내세요: "
              '[[[인자...], 기대값], ...] 예: [[[1,2]], 3]')
    text, tok = gen(prompt, temperature=0.3)
    m = re.search(r"\[.*\]", text or "", re.DOTALL)
    inputs, expected = [], []
    if m:
        try:
            data = json.loads(m.group(0))
            for args, exp in data:
                if isinstance(args, list):
                    inputs.append(args)
                    expected.append(exp)
        except (ValueError, TypeError):
            pass
    return inputs, expected, tok


def knowledge_text(p):
    path = BASE / "knowledge" / p["knowledge"]
    if path.exists():
        return path.read_text(encoding="utf-8")[:3000]
    return ""


def main():
    cache_agent.ensure_ollama()
    seed = int(time.time())
    problems = generate(seed) + generate(seed + 1)
    rows = []
    for p in problems:
        q = question(p)
        # A 단일
        t0 = time.time()
        text, tok_a = gen(q + SUFFIX)
        code_a = bench_coding.extract_code(text)
        # 후보 3개 (B/C/D 공유)
        codes, tok_cand = [], 0
        for _ in range(3):
            text, t = gen(q + SUFFIX, temperature=0.7)
            tok_cand += t
            codes.append(bench_coding.extract_code(text))
        elapsed_cand = time.time() - t0

        results = {}
        # A: 공개 예시 통과 여부로 인증/승격 판정
        g = run_on(code_a, [p["public"][0]], [p["public"][1]])
        results["A_single"] = (code_a, g["passed"], tok_a, 1)
        # B: 공개 예시
        scores = score_candidates(codes, [p["public"][0]], [p["public"][1]])
        idx, certified = pick(codes, scores, 1)
        results["B_public"] = (codes[idx], certified, tok_cand, 3)
        # C: 9B 자체 생성 테스트
        t0 = time.time()
        inputs, expected, tok_test = self_tests(p)
        if inputs:
            scores = score_candidates(codes, inputs, expected)
            idx, certified = pick(codes, scores, len(inputs))
        else:
            idx, certified = 0, False
        results["C_selftest"] = (codes[idx], certified,
                                 tok_cand + tok_test, 4)
        # D: 독립 프로그램 검증 (경계·반례 + 완전탐색 기대값)
        scores = score_candidates(codes, p["verify"], p["verify_expected"])
        idx, certified = pick(codes, scores, len(p["verify"]))
        results["D_program"] = (codes[idx], certified, tok_cand, 3)
        # E: 지식 골격 주입 후 후보 생성 + D 검증
        t0 = time.time()
        know = knowledge_text(p)
        codes_e, tok_e = [], 0
        prompt_e = ("[축적된 해결 골격]\n%s\n\n[문제]\n%s%s"
                    % (know, q, SUFFIX)) if know else q + SUFFIX
        for _ in range(3):
            text, t = gen(prompt_e, temperature=0.7)
            tok_e += t
            codes_e.append(bench_coding.extract_code(text))
        scores = score_candidates(codes_e, p["verify"], p["verify_expected"])
        idx, certified = pick(codes_e, scores, len(p["verify"]))
        results["E_program_knowledge"] = (codes_e[idx], certified, tok_e, 3)
        elapsed_e = time.time() - t0

        for name, (code, certified, tok, calls) in results.items():
            hidden = run_on(code, p["tests"], p["expected"])
            rows.append({
                "problem_id": p["id"], "family": p["family"],
                "condition": name, "passed": hidden["passed"],
                "certified": certified,
                "false_pass": bool(certified and not hidden["passed"]),
                "escalate": not certified,
                "tokens": tok, "calls": calls,
                "elapsed_s": round(elapsed_e if name.startswith("E")
                                   else elapsed_cand, 1),
                "code": code})
            print(p["family"], name, "pass", hidden["passed"],
                  "cert", certified, flush=True)
        OUT.write_text(json.dumps({"seed": seed, "rows": rows},
                                  ensure_ascii=False, indent=1),
                       encoding="utf-8")

    summary = {}
    for name in ("A_single", "B_public", "C_selftest", "D_program",
                 "E_program_knowledge"):
        mine = [r for r in rows if r["condition"] == name]
        cert = [r for r in mine if r["certified"]]
        summary[name] = {
            "passed": sum(r["passed"] for r in mine), "total": len(mine),
            "certified": len(cert),
            "false_pass": sum(r["false_pass"] for r in mine),
            "false_pass_rate": (round(sum(r["false_pass"] for r in mine)
                                      / len(cert), 3) if cert else None),
            "escalate": sum(r["escalate"] for r in mine),
            "tokens": sum(r["tokens"] for r in mine),
            "calls": sum(r["calls"] for r in mine),
            "by_family": {f: "%d/%d" % (
                sum(r["passed"] for r in mine if r["family"] == f),
                sum(1 for r in mine if r["family"] == f))
                for f in sorted({r["family"] for r in mine})}}
    OUT.write_text(json.dumps({"seed": seed, "summary": summary,
                               "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    lines = ["# 검증 독립성 실험 요약", "",
             "seed %s, 새 종류 6종 x 2 = 12문제, 숨은 테스트 실행 채점. "
             "후보 3개는 B/C/D 공유. 인증=검증 입력 전부 통과, "
             "오답 통과=인증됐으나 숨은 테스트 실패, 승격=인증 실패." % seed,
             ""]
    for name, s in summary.items():
        lines.append(
            "- %s: 정답 %d/%d, 인증 %d, 오답 통과 %d (인증 중 %s), "
            "승격 %d, 호출 %d회, 토큰 %d, 종류별 %s"
            % (name, s["passed"], s["total"], s["certified"],
               s["false_pass"], s["false_pass_rate"], s["escalate"],
               s["calls"], s["tokens"], s["by_family"]))
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
