import lora_data

TABLE = ("| 단계 | 입력값 | 중간값 | 판정 |\n|---|---|---|---|\n"
         "| 1 | a=1 | b=2 | 통과 |\n| 2 | b=2 | c=3 | 정답: 3 |")


def node(label, verdict, answer, **extra):
    n = {"label": label, "desc": "설명", "understanding":
         {"history": [{"question": f"{label} 질문", "answer": answer,
                        "verdict": verdict, "phase": "retest"}]}}
    n.update(extra)
    return n


def main():
    graph = {"nodes": [
        node("통과표", "맞음", TABLE, check_method="반례 확인"),
        node("틀린풀이", "틀림", TABLE),
        node("표없음", "맞음", "그냥 설명만 있는 정답"),
        node("격리", "맞음", TABLE, quarantined="True"),
        node("통과표", "맞음", TABLE),  # 같은 질문 중복
    ]}
    examples, rejected = lora_data.build_examples(graph)
    assert len(examples) == 1, examples
    assert examples[0]["table_rows"] == 2
    assert "확인 방법: 반례 확인" in examples[0]["notes"]
    reasons = [r["reason"] for r in rejected]
    assert reasons == ["검증 미통과 풀이", "표 절차 형식 없음",
                       "격리된 노드", "같은 질문 중복"], reasons
    chat = lora_data.to_chat(examples[0])
    assert [m["role"] for m in chat["messages"]] == ["system", "user", "assistant"]
    assert "[관련 노트]" in chat["messages"][1]["content"]
    assert lora_data.MIN_TRAIN_EXAMPLES > len(examples)
    print("test_lora_data 통과")


if __name__ == "__main__":
    main()
