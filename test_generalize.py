#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""일반화 평가 생성기 테스트: 재현성, 새로움, 정답 패턴, 최종줄 채점."""
import bench

def main():
    a = bench.generate_generalization(12345)
    b = bench.generate_generalization(12345)
    c = bench.generate_generalization(99999)
    assert a == b, "같은 seed는 같은 문제여야 한다"
    assert [q[1] for q in a] != [q[1] for q in c], "다른 seed는 다른 문제여야 한다"
    assert len(a) == 12
    cats = {}
    for cat, q, patterns, expected, procedure in a:
        cats[cat] = cats.get(cat, 0) + 1
        assert procedure, "절차 설명이 있어야 한다"
        assert bench.check_final("과정...\n정답: " + expected, patterns), (q, expected)
    assert cats == {"일반화-산술": 4, "일반화-코딩": 4, "일반화-규칙": 4}, cats
    assert len({q[1] for q in a}) == 12, "문제 중복 없음"
    # 중간 과정에 정답 숫자가 있어도 최종줄이 틀리면 오답
    assert not bench.check_final("408을 계산했지만\n정답: 407", [r"(?<!\d)408(?!\d)"])
    assert bench.check_final("정답: 408", [r"(?<!\d)408(?!\d)"])
    # 문자열 답은 부분일치로 맞히면 안 된다 (GNRLZD != GNRLZ, 2026-12-14 발견)
    join_q = [q for q in a if "join" in q[1]][0]
    assert not bench.check_final("정답: " + join_q[3] + "D", join_q[2])
    assert bench.check_final("정답: " + join_q[3], join_q[2])
    print("test_generalize OK", cats)

if __name__ == "__main__":
    main()
