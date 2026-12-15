#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""빗물 검증 입력 plateau 보강 측정 (2026-12-15, CPU 전용).

배경: synapse_links repeat 대조군(무조건 단조스택 주입)에서 오답 인증
2건이 나왔고, 검증 입력이 같은 높이 plateau·먼 쪽 최대값 경우를 못
잡는 범위 한계로 기록됐다(STATE 12:55). 오답 코드 원문은 repeat
결과 파일에 없어, 그럴듯한 잘못된 알고리즘 변형(뮤턴트)으로 검증기
커버리지를 측정한다. 뮤턴트 측정은 모델 실측이 아니다.

측정: 기존 고정 검증 입력 vs plateau 보강 입력 vs 전수(길이<=7,
높이 0..3) 입력에서 각 뮤턴트가 통과하는지, 첫 반례가 무엇인지.
기준 구현은 정의대로 칸마다 계산하는 독립 구현이다.
결과: plateau_verify_last.json, plateau_verify_summary.md
"""
import itertools
import json
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "plateau_verify_last.json"
SUMMARY = BASE / "plateau_verify_summary.md"


def ref(h):
    total = 0
    for i in range(len(h)):
        total += min(max(h[:i + 1]), max(h[i:])) - h[i]
    return total


# 기존 verify_independence._rain 고정 검증 입력 (무작위 make(9) 제외)
OLD_VERIFY = [[], [3], [3, 0, 3], [0, 1, 0, 2], [5, 4, 3, 2, 1],
              [1, 2, 3, 4, 5]]

# plateau(같은 높이)·먼 쪽 최대값·안쪽 봉우리 경우
PLATEAU_VERIFY = [
    [3, 0, 3, 0, 3],        # 같은 높이 봉우리 반복
    [2, 2, 0, 2, 2],        # 양쪽 plateau
    [5, 0, 1, 0, 5],        # 먼 쪽 최대값, 안쪽 작은 봉우리
    [4, 2, 0, 3, 2, 5],     # 오른쪽 먼 최대값이 수위를 정함
    [6, 0, 6, 0, 1, 0, 6],  # plateau + 안쪽 봉우리
    [3, 1, 2, 1, 3],        # 안쪽 봉우리 양쪽 고임
    [2, 0, 2, 0, 2, 0, 2],  # 짧은 plateau 반복
    [5, 4, 1, 4, 5],        # 양쪽 경사 + 바닥
]


def mutant_nearest_greater(h):
    """가장 가까운 큰 막대만 보는 잘못된 방식 (먼 최대값 무시)."""
    total = 0
    for i in range(len(h)):
        left = h[i]
        for j in range(i - 1, -1, -1):
            if h[j] > h[i]:
                left = h[j]
                break
        right = h[i]
        for j in range(i + 1, len(h)):
            if h[j] > h[i]:
                right = h[j]
                break
        total += max(0, min(left, right) - h[i])
    return total


def mutant_stack_strict(h):
    """단조스택에서 같은 높이를 팝하지 않는 변형 (plateau 과소 계산)."""
    stack, total = [], 0
    for i, cur in enumerate(h):
        while stack and h[stack[-1]] < cur:
            top = stack.pop()
            if not stack:
                break
            width = i - stack[-1] - 1
            total += width * (min(h[stack[-1]], cur) - h[top])
        stack.append(i)
    return total


def mutant_stack_nonstrict(h):
    """단조스택에서 같은 높이까지 팝하는 변형."""
    stack, total = [], 0
    for i, cur in enumerate(h):
        while stack and h[stack[-1]] <= cur:
            top = stack.pop()
            if not stack:
                break
            width = i - stack[-1] - 1
            total += width * (min(h[stack[-1]], cur) - h[top])
        stack.append(i)
    return total


def mutant_left_only(h):
    """왼쪽 최대값만으로 수위를 정하는 변형 (오른쪽 벽 무시)."""
    total, left = 0, 0
    for x in h:
        left = max(left, x)
        total += left - x
    return total


def mutant_adjacent_min(h):
    """양옆 칸 중 작은 쪽으로 수위를 정하는 변형."""
    total = 0
    for i in range(1, len(h) - 1):
        total += max(0, min(h[i - 1], h[i + 1]) - h[i])
    return total


MUTANTS = {
    "nearest_greater_only": mutant_nearest_greater,
    "stack_strict_lt": mutant_stack_strict,
    "stack_nonstrict_le": mutant_stack_nonstrict,
    "left_max_only": mutant_left_only,
    "adjacent_min": mutant_adjacent_min,
    "reference": ref,
}


def exhaustive_cases(max_len=7, max_h=3):
    for n in range(max_len + 1):
        for h in itertools.product(range(max_h + 1), repeat=n):
            yield list(h)


def check(fn, cases):
    fails = [h for h in cases if fn(list(h)) != ref(list(h))]
    return {"total": len(cases), "failed": len(fails),
            "passed_all": not fails,
            "first_counterexample": fails[0] if fails else None}


def main():
    t0 = time.time()
    exhaustive = list(exhaustive_cases())
    rows = {}
    for name, fn in MUTANTS.items():
        rows[name] = {
            "old_verify": check(fn, OLD_VERIFY),
            "old_plus_plateau": check(fn, OLD_VERIFY + PLATEAU_VERIFY),
            "exhaustive_len7_h3": check(fn, exhaustive),
        }
    result = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "뮤턴트(잘못된 알고리즘 변형) 측정. 모델 실측 아님. "
                "오답 코드 원문이 repeat 결과에 없어 변형으로 대체.",
        "old_verify": OLD_VERIFY,
        "plateau_verify": PLATEAU_VERIFY,
        "plateau_expected": [ref(h) for h in PLATEAU_VERIFY],
        "exhaustive_total": len(exhaustive),
        "mutants": rows,
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    lines = ["# 빗물 검증 plateau 보강 측정 (뮤턴트, 모델 실측 아님)", "",
             f"- 기존 고정 검증 {len(OLD_VERIFY)}개, plateau 보강 "
             f"{len(PLATEAU_VERIFY)}개, 전수(길이<=7·높이 0..3) "
             f"{len(exhaustive)}개, {result['elapsed_s']}초", ""]
    for name, r in rows.items():
        lines.append(
            f"- {name}: 기존 {'통과' if r['old_verify']['passed_all'] else '거부'}"
            f" / 보강 {'통과' if r['old_plus_plateau']['passed_all'] else '거부'}"
            f" / 전수 실패 {r['exhaustive_len7_h3']['failed']}"
            f"/{r['exhaustive_len7_h3']['total']}"
            f" 첫 반례 {r['exhaustive_len7_h3']['first_counterexample']}")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
