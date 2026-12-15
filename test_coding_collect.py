# -*- coding: utf-8 -*-
"""coding_collect 검증: 가짜 생성기로 조건 집계·통과분만 수집 확인."""
import json
import tempfile
from pathlib import Path

import bench_coding
import coding_collect


def test_notes_cover_all_families():
    problems = bench_coding.generate_problems(12345)
    for p in problems:
        note = coding_collect.note_for(p)
        assert note and "확인 방법" in note, p["family"]


def test_run_and_collect_only_passing():
    # bare만 맞는 코드, 나머지는 틀린 코드를 내는 가짜 생성기.
    # 맞는 코드는 문제 종류마다 참조 구현이 다르므로, 여기서는
    # grade를 직접 통과시키는 대신 첫 문제만 골라 검증한다.
    problems = bench_coding.generate_problems(999)
    target = problems[0]

    def fake(condition, problem):
        if problem["id"] == target["id"] and condition == "note":
            # 문자열 필터 참조 구현과 같은 동작을 하는 코드
            return ("```python\ndef solve(s):\n    return s\n```", 50.0, 10)
        return ("```python\ndef solve(*a):\n    return None\n```", 50.0, 10)

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.json"
        collected = Path(td) / "collected.jsonl"
        result = coding_collect.run(
            [999], generate_fn=fake, out_path=out,
            collected_path=collected, conditions=("bare", "note"))
        assert result["problems"] == 8
        assert result["summary"]["bare"]["total"] == 8
        assert result["summary"]["note"]["total"] == 8
        assert result["big_promotion_rate"] == 0.0
        # 통과가 없으면 수집 0건이어야 한다 (return s는 숨은 테스트 불통과)
        kept = result["collected"]["kept"]
        passed = sum(r["passed"] for r in result["rows"])
        assert kept <= passed
        if collected.exists():
            lines = [ln for ln in collected.read_text(
                encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == kept
            for ln in lines:
                chat = json.loads(ln)
                assert "[관련 노트]" in chat["messages"][1]["content"]
                assert "def solve" in chat["messages"][2]["content"]


def test_collect_preference_and_dedup():
    problems = bench_coding.generate_problems(4242)[:1]
    p = problems[0]
    rows = [
        {"problem_id": p["id"], "condition": "bare", "passed": True,
         "code": "def solve(s):\n    return 'bare'"},
        {"problem_id": p["id"], "condition": "adapter_note",
         "passed": True, "code": "def solve(s):\n    return 'adapter'"},
        {"problem_id": p["id"], "condition": "note", "passed": False,
         "code": "def solve(s):\n    return 'wrong'"},
    ]
    with tempfile.TemporaryDirectory() as td:
        collected = Path(td) / "collected.jsonl"
        kept, total = coding_collect.collect_passing(
            problems, rows, path=collected)
        assert (kept, total) == (1, 1)
        chat = json.loads(collected.read_text(encoding="utf-8").strip())
        assert "adapter" in chat["messages"][2]["content"]
        # 같은 문제를 다시 수집하면 중복이라 0건
        kept2, total2 = coding_collect.collect_passing(
            problems, rows, path=collected)
        assert (kept2, total2) == (0, 1)



def test_concretized_notes_have_code_skeletons():
    # 2026-12-15 첫 실측 공통 실패 3종의 노트에는 코드 골격이 있어야 한다.
    problems = {p["family"]: p
                for p in bench_coding.generate_problems(12345)}
    assert "for x in v" in coding_collect.note_for(
        problems["딕셔너리 중첩 조건 집계"])
    assert "set(freq.values())" in coding_collect.note_for(
        problems["빈도 두 번째 단계"])
    logic = coding_collect.note_for(problems["논리식 평가(괄호·XOR)"])
    for marker in ("parse_or", "parse_xor", "parse_and", "parse_not",
                   "parse_atom"):
        assert marker in logic, marker
    # 2026-12-15 두 번째 실측 후퇴 2종도 코드 골격이 있어야 한다.
    window = coding_collect.note_for(problems["최대 구간 합·위치"])
    assert "sum(xs[i:i + 구간길이])" in window
    assert "total > best_sum" in window
    runs = coding_collect.note_for(problems["제거 후 연속 구간 인코딩"])
    assert "runs = []" in runs
    assert "runs[-1][1] += 1" in runs

if __name__ == "__main__":
    test_notes_cover_all_families()
    test_run_and_collect_only_passing()
    test_collect_preference_and_dedup()
    test_concretized_notes_have_code_skeletons()
    print("test_coding_collect OK")
