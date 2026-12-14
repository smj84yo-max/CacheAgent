#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""시냅스 확장기 오프라인 테스트 (가짜 생성기로 검증, 모델 호출 없음)."""
import copy
import json

import synapse


def fake_graph():
    return {
        "seed": "1+1=2",
        "nodes": [
            {"id": "addition", "label": "덧셈", "kind": "연산", "desc": "수를 합치는 연산"},
            {"id": "math", "label": "수학", "kind": "분야", "desc": "수·양·구조를 다루는 학문"},
        ],
        "edges": [{"from": "addition", "to": "math", "rel": "분야", "strength": 1.0}],
    }


def test_expand_adds_and_attaches():
    graph = fake_graph()
    proposal = json.dumps([
        {"label": "뺄셈", "kind": "연산", "rel": "역연산", "desc": "덧셈의 반대 연산"},
        {"label": "수학", "kind": "분야", "rel": "상위 분야", "desc": "이미 있는 노드"},
        {"label": "뺄셈", "kind": "연산", "rel": "역연산", "desc": "배치 내 중복"},
        {"label": "덧셈", "kind": "연산", "rel": "자기", "desc": "자기 자신 참조"},
        {"label": "", "kind": "연산", "rel": "x", "desc": "라벨 없음"},
        {"label": "자리올림", "kind": "절차", "rel": "절차", "desc": "짧"},
        "문자열 항목",
    ], ensure_ascii=False)
    summary = synapse.expand_node(graph, "addition", lambda p: proposal, target=20)
    assert summary["added"] == ["뺄셈"], summary
    assert summary["attached_existing"] == ["수학"], summary
    reasons = [r["reason"] for r in summary["rejected"]]
    assert "배치 내 중복" in reasons and "자기 자신 참조" in reasons, reasons
    assert summary["coaching_candidate"] is True  # 유효 2 < 20*0.5
    assert summary["before"]["nodes"] == 2 and summary["after"]["nodes"] == 3
    assert summary["after"]["edges"] == 3  # 기존 1 + 새 노드 1 + 기존 연결 1
    new_node = [n for n in graph["nodes"] if n["label"] == "뺄셈"][0]
    assert new_node["verified"] is False and new_node["depth"] == 1
    assert new_node["id"] == synapse.node_id_for("뺄셈")
    assert graph["expansion_log"][0]["added"] == 1
    print("expand adds/attaches/rejects ok")


def test_parse_failure_is_coaching_candidate():
    graph = fake_graph()
    summary = synapse.expand_node(graph, "addition",
                                  lambda p: "분해할 수 없습니다", target=20)
    assert summary["added"] == [] and summary["coaching_candidate"] is True
    assert summary["rejected"][0]["reason"] == "JSON 배열 없음"
    assert summary["after"]["nodes"] == 2  # 그래프 오염 없음
    print("parse failure ok")


def test_code_fence_and_full_batch():
    graph = fake_graph()
    items = [{"label": f"개념{i}", "kind": "개념", "rel": "관련 개념",
              "desc": f"개념{i}에 대한 설명"} for i in range(20)]
    text = "```json\n" + json.dumps(items, ensure_ascii=False) + "\n```"
    summary = synapse.expand_node(graph, "addition", lambda p: text, target=20)
    assert len(summary["added"]) == 20 and summary["coaching_candidate"] is False
    # 같은 분해를 다시 돌리면 전부 기존 노드 연결/중복 연결로 거부돼야 한다
    summary2 = synapse.expand_node(graph, "addition", lambda p: text, target=20)
    assert summary2["added"] == [] and len(summary2["rejected"]) == 20
    assert summary2["after"]["nodes"] == 22
    print("code fence + idempotent ok")


def test_prompt_lists_categories_and_existing():
    graph = fake_graph()
    prompt = synapse.build_expand_prompt(graph, graph["nodes"][0], target=20)
    for cat in synapse.CATEGORIES:
        assert cat in prompt
    assert "덧셈" in prompt and "수학" in prompt
    print("prompt ok")


if __name__ == "__main__":
    test_expand_adds_and_attaches()
    test_parse_failure_is_coaching_candidate()
    test_code_fence_and_full_batch()
    test_prompt_lists_categories_and_existing()
    print("test_synapse all passed")
