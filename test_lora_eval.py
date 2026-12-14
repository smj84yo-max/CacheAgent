"""lora_eval 테스트: 가짜 생성기로 조건 프롬프트·제외·집계를 검증한다."""
import hashlib

from lora_eval import (CONDITIONS, build_problems, close_think, evaluate,
                       messages_for)

PROBLEM = {"seed": 1, "category": "일반화-산술", "question": "1+1은?",
           "patterns": [r"2"], "expected": "2", "procedure": "자리별로 더한다"}
GOOD = ("| 단계 | 입력값 | 중간값 | 판정 |\n"
        "|---|---|---|---|\n"
        "| 1 | 1+1 | 2 | 맞음 |\n"
        "| 2 | 대조 | 2 | 맞음 |\n"
        "정답: 2")


def test_prompts():
    bare = messages_for("bare", PROBLEM)[1]["content"]
    note = messages_for("note", PROBLEM)[1]["content"]
    adapter = messages_for("adapter_note", PROBLEM)[1]["content"]
    assert "[관련 노트]" not in bare and "1+1은?" in bare
    assert "[관련 노트]" in note and "자리별로 더한다" in note
    assert note == adapter  # 학습 후 조건은 프롬프트가 같고 어댑터만 다르다


def test_excludes_train_overlap():
    problems, excluded = build_problems([12345], seen=set())
    assert len(problems) == 12 and excluded == 0
    q = problems[0]["question"]
    seen = {hashlib.sha256(q.encode()).hexdigest()}
    problems2, excluded2 = build_problems([12345], seen=seen)
    assert len(problems2) == 11 and excluded2 == 1


def test_evaluate_summary():
    def fake(condition, messages):
        return GOOD if condition != "bare" else "정답: 3"
    summary, rows = evaluate([PROBLEM, PROBLEM], fake)
    assert [summary[c]["correct"] for c in CONDITIONS] == [0, 2, 2]
    assert [summary[c]["table_ok"] for c in CONDITIONS] == [0, 2, 2]
    assert all(summary[c]["total"] == 2 for c in CONDITIONS)
    assert len(rows) == 6


def test_evaluate_error_isolated():
    def fake(condition, messages):
        if condition == "note":
            raise RuntimeError("boom")
        return GOOD
    summary, rows = evaluate([PROBLEM], fake)
    assert summary["note"]["correct"] == 0
    assert summary["adapter_note"]["correct"] == 1
    assert [r["error"] for r in rows if r["condition"] == "note"] == ["boom"]


def test_progress_saved_per_row():
    seen = []
    evaluate([PROBLEM, PROBLEM], lambda c, m: GOOD,
             progress_fn=lambda rows: seen.append(len(rows)))
    assert seen == [1, 2, 3, 4, 5, 6]

def test_close_think():
    # 학습 형식과 같게 생각 블록을 바로 닫고, 이미 닫혔으면 건드리지 않는다
    assert close_think("...<|im_start|>assistant\n<think>") == \
        "...<|im_start|>assistant\n<think>\n</think>\n\n"
    assert close_think("...assistant\n") == "...assistant\n"
    assert close_think("...<think>\n</think>\n\n") == "...<think>\n</think>\n\n"


if __name__ == "__main__":
    test_prompts()
    test_excludes_train_overlap()
    test_evaluate_summary()
    test_evaluate_error_isolated()
    test_progress_saved_per_row()
    test_close_think()
    print("test_lora_eval OK")


