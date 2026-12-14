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
              "category": synapse.CATEGORIES[i % len(synapse.CATEGORIES)],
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


def fake_embed(texts):
    """키워드 기반 가짜 임베딩: '합치' 계열은 같은 방향, 나머지는 직교."""
    vecs = []
    for t in texts:
        if "합치" in t or "더하" in t:
            vecs.append([1.0, 0.05, 0.0])
        elif "학문" in t:
            vecs.append([0.0, 1.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 1.0])
    return vecs


def test_semantic_dedup_attaches_to_existing():
    graph = fake_graph()  # 덧셈: 수를 합치는 연산 / 수학: ...학문
    proposal = json.dumps([
        {"label": "더하기", "kind": "연산", "rel": "같은 뜻",
         "desc": "수를 더하는 연산"},          # 덧셈과 의미 중복 → 연결만
        {"label": "곱셈", "kind": "연산", "rel": "관련 개념",
         "desc": "같은 수를 반복해 곱하는 연산"},  # 새 노드
    ], ensure_ascii=False)
    summary = synapse.expand_node(graph, "math", lambda p: proposal,
                                  target=20, embed_fn=fake_embed)
    assert summary["semantic_check"] == "ok", summary
    assert summary["added"] == ["곱셈"], summary
    assert summary["attached_existing"] == ["더하기"], summary
    assert summary["semantic_attached"][0]["matched"] == "덧셈", summary
    assert summary["semantic_attached"][0]["score"] >= 0.85, summary
    assert summary["after"]["nodes"] == 3, summary  # 더하기 노드는 안 생김
    print("semantic dedup ok")


def test_semantic_embed_failure_falls_back():
    graph = fake_graph()
    proposal = json.dumps([
        {"label": "더하기", "kind": "연산", "rel": "같은 뜻",
         "desc": "수를 더하는 연산"},
    ], ensure_ascii=False)
    summary = synapse.expand_node(graph, "math", lambda p: proposal,
                                  target=20, embed_fn=lambda texts: None)
    assert summary["semantic_check"] == "failed", summary
    assert summary["added"] == ["더하기"], summary  # 라벨만으로 진행
    print("semantic fallback ok")


def test_dup_scan_orders_pairs():
    graph = fake_graph()
    graph["nodes"].append({"id": "plus", "label": "더하기", "kind": "연산",
                           "desc": "수를 더하는 연산"})
    pairs = synapse.dup_scan(graph, fake_embed, top=3)
    assert pairs[0]["score"] >= 0.85, pairs
    assert {pairs[0]["a"], pairs[0]["b"]} == {"덧셈", "더하기"}, pairs
    assert synapse.dup_scan(graph, lambda texts: None) is None
    print("dup scan ok")


def mid_embed(texts):
    """후보 구간(0.65~0.90) 유사도를 만드는 가짜 임베딩."""
    vecs = []
    for t in texts:
        if "합치" in t:
            vecs.append([1.0, 0.0, 0.0])
        elif "더하" in t:
            vecs.append([0.75, 0.66, 0.0])  # 덧셈과 코사인 약 0.75
        elif "학문" in t:
            vecs.append([0.0, 0.0, 1.0])
        else:
            vecs.append([0.0, 1.0, 0.0])
    return vecs


def test_semantic_judge_decides_candidate():
    proposal = json.dumps([
        {"label": "더하기", "kind": "연산", "rel": "같은 뜻",
         "desc": "수를 더하는 연산"},
    ], ensure_ascii=False)
    # 판정기가 같은 개념이라 하면 연결만
    graph = fake_graph()
    summary = synapse.expand_node(graph, "math", lambda p: proposal, target=20,
                                  embed_fn=mid_embed,
                                  judge_fn=lambda p: "같은 개념")
    assert summary["added"] == [] and summary["attached_existing"] == ["더하기"], summary
    assert summary["semantic_candidates"][0]["verdict"] == "same", summary
    # 다른 개념이라 하면 새 노드 (논리곱/논리합 같은 오병합 방지)
    graph = fake_graph()
    summary = synapse.expand_node(graph, "math", lambda p: proposal, target=20,
                                  embed_fn=mid_embed,
                                  judge_fn=lambda p: "다른 개념")
    assert summary["added"] == ["더하기"], summary
    assert summary["semantic_candidates"][0]["verdict"] == "different", summary
    # 판정기가 없으면 후보 구간은 자동으로 붙이지 않는다
    graph = fake_graph()
    summary = synapse.expand_node(graph, "math", lambda p: proposal, target=20,
                                  embed_fn=mid_embed)
    assert summary["added"] == ["더하기"], summary
    assert summary["semantic_candidates"][0]["verdict"] == "unjudged", summary
    assert synapse.parse_judge("같은 개념입니다") is True
    assert synapse.parse_judge("다른 개념") is False
    assert synapse.parse_judge("모르겠습니다") is None
    print("semantic judge ok")


def test_category_coverage_retry_fills_missing():
    graph = fake_graph()
    first = json.dumps([
        {"label": "뺄셈", "kind": "연산", "rel": "역연산",
         "category": "관련 개념", "desc": "덧셈의 반대 연산"},
        {"label": "자리올림", "kind": "절차", "rel": "절차",
         "desc": "자릿수가 넘어가는 처리"},  # category 없음 -> rel로 분류
    ], ensure_ascii=False)
    fill = json.dumps([
        {"label": f"채움{c}", "kind": "개념", "rel": "관계",
         "category": c, "desc": f"{c} 관점 설명"}
        for c in ["분류", "기원", "쓰임", "반례"]
    ], ensure_ascii=False)
    calls = []
    def gen(prompt):
        calls.append(prompt)
        return first if len(calls) == 1 else fill
    summary = synapse.expand_node(graph, "addition", gen, target=6)
    assert len(calls) == 2, calls  # 재요청 1회만
    for c in ["분류", "기원", "쓰임", "반례"]:
        assert c in calls[1], calls[1]
    assert summary["missing_categories"] == [], summary
    assert all(v >= 1 for v in summary["category_coverage"].values()), summary
    assert summary["retry_proposed"] == 4, summary
    assert summary["coaching_candidate"] is False, summary
    node = [n for n in graph["nodes"] if n["label"] == "채움기원"][0]
    assert node["category"] == "기원", node
    assert graph["expansion_log"][0]["missing_categories"] == []
    print("category coverage retry ok")


def test_category_still_missing_is_coaching():
    graph = fake_graph()
    only = json.dumps([
        {"label": "뺄셈", "kind": "연산", "rel": "역연산",
         "category": "관련 개념", "desc": "덧셈의 반대 연산"},
    ], ensure_ascii=False)
    calls = []
    def gen(prompt):
        calls.append(prompt)
        return only  # 재요청에도 같은 것만 -> 중복 거부, 관점 계속 빔
    summary = synapse.expand_node(graph, "addition", gen, target=6)
    assert len(calls) == 2, calls
    assert set(summary["missing_categories"]) == {
        "분류", "기원", "쓰임", "반례", "절차"}, summary
    assert summary["coaching_candidate"] is True, summary
    print("category still missing ok")


def test_expand_batch_picks_unexpanded_and_totals():
    graph = fake_graph()
    graph["nodes"].append(
        {"id": "sub", "label": "뺄셈", "kind": "연산", "desc": "수를 빼는 연산"})
    graph["expansion_log"] = [{"node": "math", "label": "수학"}]
    # 미확장만, 연결 많은 덧셈(1)이 뺄셈(0)보다 먼저
    assert [n["id"] for n in synapse.unexpanded_nodes(graph)] == \
        ["addition", "sub"]
    calls = []
    def gen(prompt):
        calls.append(prompt)
        items = [{"label": f"새개념{len(calls)}-{i}", "kind": "개념",
                  "rel": "관련 개념",
                  "category": synapse.CATEGORIES[i % 6],
                  "desc": f"새개념{len(calls)}-{i} 설명"} for i in range(6)]
        return json.dumps(items, ensure_ascii=False)
    saved = []
    result = synapse.expand_batch(graph, 2, gen, target=6,
                                  on_node=lambda s: saved.append(s["node"]))
    assert result["expanded"] == ["덧셈", "뺄셈"], result
    assert result["total_added"] == 12 and result["new_node_ratio"] == 1.0
    assert result["before"]["nodes"] == 3 and result["after"]["nodes"] == 15
    # 새로 생긴 12개가 다음 층 미확장으로 남는다 (수학은 확장 완료 기록 있음)
    assert result["remaining_unexpanded"] == 12, result
    assert saved == ["addition", "sub"]  # 노드마다 중간 저장 콜백
    assert result["failures"] == [] and result["coaching_candidates"] == []
    # 프롬프트는 전체 목록이 아니라 연결된 노드만 보여주고 새 개념을 요구한다
    assert "최소 절반" in calls[0] and "수학" in calls[0]
    print("expand batch ok")


def test_expand_batch_continues_after_failure():
    graph = fake_graph()
    def gen(prompt):
        if "개념: 덧셈" in prompt:
            raise RuntimeError("모델 죽음")
        items = [{"label": f"개념{i}", "kind": "개념", "rel": "관련 개념",
                  "category": synapse.CATEGORIES[i % 6],
                  "desc": f"개념{i} 설명"} for i in range(6)]
        return json.dumps(items, ensure_ascii=False)
    result = synapse.expand_batch(graph, 2, gen, target=6)
    assert len(result["failures"]) == 1, result
    assert result["failures"][0]["label"] == "덧셈"
    assert result["expanded"] == ["수학"] and result["total_added"] == 6
    print("expand batch failure isolation ok")


if __name__ == "__main__":
    test_expand_adds_and_attaches()
    test_parse_failure_is_coaching_candidate()
    test_code_fence_and_full_batch()
    test_prompt_lists_categories_and_existing()
    test_semantic_dedup_attaches_to_existing()
    test_semantic_embed_failure_falls_back()
    test_dup_scan_orders_pairs()
    test_semantic_judge_decides_candidate()
    test_category_coverage_retry_fills_missing()
    test_category_still_missing_is_coaching()
    test_expand_batch_picks_unexpanded_and_totals()
    test_expand_batch_continues_after_failure()
    print("test_synapse all passed")
