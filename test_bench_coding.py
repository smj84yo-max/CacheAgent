# -*- coding: utf-8 -*-
"""bench_coding 단위 테스트: 생성 재현성·새로움, 실행 채점, 비교 집계."""
import bench_coding as bc


def test_generate_reproducible_and_fresh():
    a = bc.generate_problems(12345)
    b = bc.generate_problems(12345)
    c = bc.generate_problems(99999)
    assert a == b, "같은 seed는 같은 세트여야 한다"
    assert [p["statement"] for p in a] != [p["statement"] for p in c], \
        "다른 seed는 다른 문제여야 한다(암기 배제)"
    assert len(a) == 8
    for p in a:
        assert len(p["tests"]) == len(p["expected"]) >= 5


def test_grade_code_execution():
    problem = {"tests": [[1], [2]], "expected": [2, 4]}
    ok = bc.grade_code("def solve(x):\n    return x * 2", problem)
    assert ok["passed"], ok
    bad = bc.grade_code("def solve(x):\n    return x + 1", problem)
    assert not bad["passed"]
    boom = bc.grade_code("def solve(x):\n    raise ValueError('x')",
                         problem)
    assert not boom["passed"] and boom["results"][0]["error"]
    syntax = bc.grade_code("def solve(:", problem)
    assert not syntax["passed"] and syntax["error"]


def test_extract_code():
    text = "설명\n```python\ndef solve(x):\n    return x\n```\n끝"
    assert "def solve" in bc.extract_code(text)
    assert bc.extract_code("def solve(x):\n    return x").startswith("def")


def test_run_compare_aggregation():
    # 가짜 생성기: 주입이 있으면 맞는 코드, 없으면 틀린 코드를 낸다.
    # 실제 문제 정답을 모르므로, 모든 테스트를 통과할 수 없는 코드와
    # 문제별 기대값을 외운 코드 대신 '항상 실패' 대 '항상 실패'로
    # 집계·기록 경로만 검증한다. 통과 경로는 grade 테스트가 맡는다.
    calls = []

    def fake_generate(prompt):
        calls.append(prompt)
        return "```python\ndef solve(*args):\n    return None\n```", 50.0, 10

    def fake_skills(statement):
        return [{"name": "가짜 기술", "procedure": "표로 적는다"}]

    recorded = []
    import tempfile
    from pathlib import Path
    bc.RESULT_PATH = Path(tempfile.mkdtemp()) / "coding_compare_last.json"
    summary = bc.run_compare(
        seed=4242, generate_fn=fake_generate, skills_fn=fake_skills,
        record_skill_fn=lambda name, ok: recorded.append((name, ok)),
        write_bench=False)
    assert summary["problems"] == 8
    assert summary["bare_pass"] == 0 and summary["system_pass"] == 0
    assert summary["diff"] == 0
    assert len(calls) == 16, "문제마다 맨몸·시스템 두 번 풀어야 한다"
    # 시스템 프롬프트에만 주입이 들어간다
    system_prompts = [c for c in calls if "검증된 절차" in c]
    bare_prompts = [c for c in calls if "검증된 절차" not in c]
    assert len(system_prompts) == 8 and len(bare_prompts) == 8
    assert len(recorded) == 8
    # 순서 번갈아 바꾸기
    orders = [d["order"][0] for d in summary["details"]]
    assert orders == ["bare", "system"] * 4


def test_reference_solutions_pass():
    # 생성기의 참조 구현이 숨은 테스트와 어긋나지 않는지, 문제 설명을
    # 보고 쓴 독립 구현이 아니라 기대값 자체로 채점 경로를 확인한다.
    for problem in bc.generate_problems(777):
        # 기대값을 그대로 돌려주는 코드는 통과해야 한다(채점기 sanity)
        code = ("def solve(*args):\n"
                f"    table = {problem['expected']!r}\n"
                f"    tests = {problem['tests']!r}\n"
                "    return table[tests.index(list(args))]")
        grade = bc.grade_code(code, problem)
        assert grade["passed"], (problem["family"], grade)


if __name__ == "__main__":
    test_generate_reproducible_and_fresh()
    test_grade_code_execution()
    test_extract_code()
    test_run_compare_aggregation()
    test_reference_solutions_pass()
    print("test_bench_coding 통과")
