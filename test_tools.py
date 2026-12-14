#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""결정적 도구(계산기·날짜) 단위 테스트. 모델/캐시 없이 try_tool만 검증한다."""
import datetime

import cache_agent

NOW = datetime.datetime(2026, 12, 14, 17, 35)  # 월요일

CASES = [
    # (질문, 답에 포함돼야 할 문자열 or None=도구가 답하면 안 됨)
    ("17 곱하기 24는 얼마인가요?", "408"),
    ("144 나누기 12 더하기 7은 얼마인가요?", "19"),
    ("200의 15퍼센트는 얼마인가요?", "30"),
    ("파이썬에서 2**10의 값은 무엇인가요?", "1024"),
    ("(3+4)*5는 얼마인가요?", "35"),
    ("123+456 계산해줘", "579"),
    ("10 나누기 4는 얼마인가요?", "2.5"),
    ("오늘 날짜는 며칠인가요?", "2026년 12월 14일 월요일"),
    ("내일은 무슨 요일인가요?", "2026년 12월 15일 화요일"),
    ("3일 후 날짜는 며칠인가요?", "2026년 12월 17일 목요일"),
    ("2026-12-25는 무슨 요일인가요?", "2026년 12월 25일 금요일"),
    ("지금 몇 시예요?", "17시 35분"),
    # 가로채면 안 되는 질문들
    ("x 더하기 7이 19이면 x는 얼마인가요?", None),
    ("29 다음에 오는 소수는 무엇인가요?", None),
    ("수열 2, 6, 12, 20 다음에 올 수는 무엇인가요?", None),
    ("3일 후가 수요일이면 오늘은 무슨 요일인가요?", None),
    ("오늘 날씨 어때요?", None),
    ("대한민국의 수도는 어디인가요?", None),
    ("파이썬에서 len([1, 2, 3])의 값은 무엇인가요?", None),
    ("10 나누기 0은 얼마인가요?", None),
]


def main():
    failed = 0
    for q, expect in CASES:
        got = cache_agent.try_tool(q, now=NOW)
        if expect is None:
            ok = got is None
            detail = got
        else:
            ok = bool(got) and expect in got[0]
            detail = got
        print("%s %s -> %s" % ("OK  " if ok else "FAIL", q, detail))
        failed += 0 if ok else 1
    print("RESULT %d/%d" % (len(CASES) - failed, len(CASES)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
