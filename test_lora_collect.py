"""lora_collect 검증: 통과분만 저장, 중복·틀린 답·표 없음 거부."""
import json
import tempfile
from pathlib import Path

import bench
import lora_collect as lc

GOOD = ("| 단계 | 입력값 | 중간값 | 판정 |\n|---|---|---|---|\n"
        "| 1 | a | 3 | 진행 |\n| 2 | b | {ans} | 완료 |\n정답: {ans}")


def main():
    seed = 424242
    problems = bench.generate_generalization(seed)
    answers = {q: GOOD.format(ans=exp) for _, q, _, exp, _ in problems}
    # 첫 문제는 틀린 답, 둘째는 표 없음으로 만든다
    answers[problems[0][1]] = GOOD.format(ans="틀린값999")
    answers[problems[1][1]] = "정답: " + problems[1][3]

    def fake(prompt):
        for q, a in answers.items():
            if q in prompt:
                return a
        raise AssertionError("모르는 문제")

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "collected.jsonl"
        s = lc.collect(seed, limit=12, generate_fn=fake, out_path=out)
        assert s["tried"] == 12 and s["kept"] == 10, s
        assert s["rejected_reasons"] == {"정답 불일치": 1, "표 절차 형식 없음": 1}, s
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 10
        chat = json.loads(lines[0])
        assert "[관련 노트]" in chat["messages"][1]["content"]
        assert "단계 | 입력값" in chat["messages"][2]["content"]
        # 같은 seed 재실행: 저장된 10개는 중복 거부, 틀린 2개만 다시 시도
        s2 = lc.collect(seed, limit=12, generate_fn=fake, out_path=out)
        assert s2["kept"] == 0 and s2["total_collected"] == 10, s2
        assert s2["rejected_reasons"].get("같은 질문 중복") == 10, s2
    # 다중 seed: 합계·seed별 기록, 같은 seed 재실행은 중복만 거부
    seeds = [777001, 777002]
    answers2 = {}
    for sd in seeds:
        for _, q, _, exp, _ in bench.generate_generalization(sd):
            answers2[q] = GOOD.format(ans=exp)

    def fake2(prompt):
        for q, a in answers2.items():
            if q in prompt:
                return a
        raise AssertionError("모르는 문제")

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "collected.jsonl"
        s = lc.collect_many(seeds, limit=12, generate_fn=fake2, out_path=out)
        assert s["seeds"] == seeds and s["tried"] == 24, s
        assert s["kept"] == s["total_collected"], s
        assert [r["seed"] for r in s["runs"]] == seeds, s
        assert sum(r["kept"] for r in s["runs"]) == s["kept"], s
        s2 = lc.collect_many(seeds, limit=12, generate_fn=fake2, out_path=out)
        assert s2["kept"] == 0 and s2["total_collected"] == s["kept"], s2
    # 표 행 반복·7행 거부
    dup = GOOD.format(ans="5") + "\n| 1 | a | 3 | 진행 |"
    assert lc.verify(dup, [r"5"])[1] == "같은 표 행 반복"
    # 코딩·규칙 노트는 빠뜨리기 쉬운 경계를 명시해야 한다
    procs = " ".join(q[4] for q in problems)
    for kw in ("range 끝값은 포함되지 않는다", "동점은 원래 순서",
               "모든 글자를 빠짐없이", "다음 화살표는 5번째",
               "나머지가 0이면"):
        assert kw in procs, kw
    assert "하나도 빠뜨리지 말고" in lc.PROMPT
    print("test_lora_collect OK")


if __name__ == "__main__":
    main()
