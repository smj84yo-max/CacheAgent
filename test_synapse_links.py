#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""synapse_links 단위 테스트 (모델 호출 없음)."""
import random

import synapse_links as sl


def test_decide_inhibits_rain_monotonic():
    data = sl.seed_links()
    chosen, inhibited = sl.decide(data, "빗물 가두기")
    assert [l["id"] for l in chosen] == ["rain<-prefix-max"]
    assert [l["id"] for l in inhibited] == ["rain<-monotonic-stack"]


def test_decide_inhibits_two_pointer_with_negatives():
    data = sl.seed_links()
    chosen, inhibited = sl.decide(data, "합이 K인 가장 긴 부분배열")
    assert [l["id"] for l in chosen] == [
        "longest-subarray-sum-k<-prefix+hash"]
    assert [l["id"] for l in inhibited] == [
        "longest-subarray-sum-k<-two-pointer"]


def test_auto_inhibit_after_repeated_failure():
    data = sl.seed_links()
    # 성공 1회 뒤 실패 3회면 점수 -2로 자동 억제된다
    for ok in (True, False, False):
        sl.record_outcome(data, "rain<-prefix-max", ok, 10, 1.0, 3,
                          not ok, "t")
    chosen, _ = sl.decide(data, "빗물 가두기")
    assert [l["id"] for l in chosen] == ["rain<-prefix-max"]  # 점수 -1
    sl.record_outcome(data, "rain<-prefix-max", False, 10, 1.0, 3,
                      True, "t")
    chosen, inhibited = sl.decide(data, "빗물 가두기")
    assert chosen == []
    assert {l["id"] for l in inhibited} == {
        "rain<-prefix-max", "rain<-monotonic-stack"}


def test_record_outcome_strength_and_cost():
    data = sl.seed_links()
    link = sl.record_outcome(data, "rain<-prefix-max", True, 481,
                             9.6, 3, False, "ok")
    assert link["strength"] == {"success": 1, "failure": 0, "score": 1}
    assert link["cost"]["tokens"] == 481
    assert link["cost"]["calls"] == 3
    assert link["cost"]["escalations"] == 0
    assert link["history"][-1]["result"] == "success"
    assert sl.record_outcome(data, "없는-연결", True, 0, 0, 0,
                             False, "x") is None


def test_combo_problem_reference():
    prob = sl.longest_subarray_problem(random.Random(1))
    # 공개 예시와 검증 기대값이 완전탐색 기준과 일치하는지
    assert prob["public"] == [[[1, -1, 5, -2, 3], 3], 4]
    ref_code = ("def solve(a, k):\n"
                "    best = 0\n"
                "    for i in range(len(a)):\n"
                "        s = 0\n"
                "        for j in range(i, len(a)):\n"
                "            s += a[j]\n"
                "            if s == k:\n"
                "                best = max(best, j - i + 1)\n"
                "    return best\n")
    scores = sl.vi.score_candidates([ref_code], prob["verify"],
                                    prob["verify_expected"])
    assert scores == [len(prob["verify"])]


def test_summarize():
    rows = [{"passed_hidden": True, "certified": True,
             "false_certified": False, "escalated": False,
             "tokens": 100, "seconds": 2.0},
            {"passed_hidden": False, "certified": True,
             "false_certified": True, "escalated": False,
             "tokens": 50, "seconds": 1.0},
            {"passed_hidden": False, "certified": False,
             "false_certified": False, "escalated": True,
             "tokens": 70, "seconds": 1.5}]
    s = sl.summarize(rows)
    assert s == {"trials": 3, "passed": 1, "certified": 2,
                 "false_certified": 1, "escalations": 1,
                 "tokens": 220, "seconds": 4.5}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all passed")
