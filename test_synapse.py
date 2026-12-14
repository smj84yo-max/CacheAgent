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


def test_verify_sample_pass_wrong_uncertain():
    graph = {"nodes": [
        {"id": "seed", "label": "씨앗", "kind": "개념", "desc": "씨앗 설명"},
        {"id": "ok", "label": "맞는개념", "kind": "개념", "desc": "맞는 설명",
         "depth": 1, "verified": False},
        {"id": "bad", "label": "지어낸인물", "kind": "인물", "desc": "없는 사람",
         "depth": 1, "verified": False},
        {"id": "unk", "label": "애매한개념", "kind": "개념", "desc": "애매",
         "depth": 1, "verified": False}],
        "edges": [], "expansion_log": []}
    def judge(prompt):
        if "맞는개념" in prompt:
            return "판정: 맞음\n이유: 사실과 맞다"
        if "지어낸인물" in prompt:
            return "판정: 틀림\n이유: 실존하지 않는다"
        return "판정: 불확실\n이유: 모른다"
    result = synapse.verify_sample(graph, 3, judge,
                                   labels=["지어낸인물"])
    assert result["checked"] == 3 and result["passed"] == 1, result
    assert result["wrong"] == ["지어낸인물"]
    assert result["uncertain"] == ["애매한개념"]
    assert result["coaching_candidates"] == ["지어낸인물", "애매한개념"]
    by_id = {n["id"]: n for n in graph["nodes"]}
    assert by_id["ok"]["verified"] is True
    assert by_id["bad"]["quarantined"] is True
    assert by_id["bad"]["wrong_note"]["reason"] == "실존하지 않는다"
    assert by_id["unk"]["verified"] is False
    assert "quarantined" not in by_id["unk"]
    # 격리된 노드는 다음 표본에서 빠진다
    assert [n["id"] for n in synapse.unverified_nodes(graph)] == ["unk"]
    assert graph["verification_log"][0]["pass_rate"] == round(1 / 3, 3)
    # 기원·인물 노드는 작은 모델 맞음 판정만으로 verified가 되지 않는다
    graph2 = {"nodes": [
        {"id": "p", "label": "지어낸인물", "kind": "개념", "desc": "없는 사람",
         "depth": 1, "verified": False, "category": "기원"}],
        "edges": [], "expansion_log": []}
    r2 = synapse.verify_sample(
        graph2, 1, lambda prompt: "판정: 맞음\n이유: 실존한다")
    assert r2["passed"] == 0 and r2["uncertain"] == ["지어낸인물"], r2
    assert graph2["nodes"][0]["verified"] is False
    # 큰 모델 판정(trusted)이면 통과할 수 있다
    r3 = synapse.verify_sample(
        graph2, 1, lambda prompt: "판정: 맞음\n이유: 확인됨", trusted=True,
        judge_name="big")
    assert r3["passed"] == 1 and graph2["nodes"][0]["verified"] is True
    assert r3["judge"] == "big" and r3["trusted"] is True
    assert graph2["nodes"][0]["verify"]["judge"] == "big"
    assert r3["results"][0]["prev_verdict"] == "불확실"
    assert graph2["verification_log"][-1]["judge"] == "big"
    # 형식 깨진 판정은 불확실로 떨어진다
    assert synapse.parse_verify("아무 말") == ("불확실", "")
    # 이미 verified인 노드를 재감사해 불확실이면 검증 상태가 풀리고
    # 미검증 표본으로 돌아간다 (격리는 걸리지 않는다)
    r4 = synapse.verify_sample(
        graph, 1, lambda prompt: "판정: 불확실\n이유: 확인 못 함",
        labels=["맞는개념"], trusted=True, judge_name="big")
    assert r4["uncertain"] == ["맞는개념"], r4
    assert by_id["ok"]["verified"] is False
    assert "quarantined" not in by_id["ok"]
    assert "ok" in [n["id"] for n in synapse.unverified_nodes(graph)]
    print("verify sample ok")


def test_verify_cascade_escalates_only_uncertain():
    graph = {"nodes": [
        {"id": "risky", "label": "기원노드", "kind": "개념", "desc": "기원",
         "depth": 1, "verified": False, "category": "기원"},
        {"id": "ok", "label": "맞는개념", "kind": "개념", "desc": "맞는 설명",
         "depth": 1, "verified": False},
        {"id": "bad", "label": "틀린개념", "kind": "개념", "desc": "틀린 설명",
         "depth": 1, "verified": False},
        {"id": "unk1", "label": "애매1", "kind": "개념", "desc": "애매",
         "depth": 1, "verified": False},
        {"id": "unk2", "label": "애매2", "kind": "개념", "desc": "애매",
         "depth": 1, "verified": False}],
        "edges": [], "expansion_log": []}
    def small(prompt):
        if "맞는개념" in prompt:
            return "판정: 맞음\n이유: 맞다"
        if "틀린개념" in prompt:
            return "판정: 틀림\n이유: 틀리다"
        return "판정: 불확실\n이유: 모른다"
    big_calls = []
    def big(prompt):
        big_calls.append(prompt)
        if "애매1" in prompt:
            return "판정: 맞음\n이유: 확인됨"
        if "틀린개념" in prompt:
            return "판정: 틀림\n이유: 격리 유지"
        return "판정: 불확실\n이유: 큰 모델도 모른다"
    result = synapse.verify_cascade(graph, 4, small, big, audit_rate=0)
    # 기원 노드는 표본에서 빠지고, 큰 모델은 불확실 2개+격리분 1개를 본다
    assert result["checked"] == 4, result
    assert result["escalated"] == ["애매1", "애매2"], result
    assert len(big_calls) == 3
    assert result["escalation_rate"] == 0.5
    assert result["big_call_rate"] == 0.75
    assert result["agreement"]["compared"] == 3
    assert result["agreement"]["agreed"] == 2  # 애매2·틀린개념 일치
    assert result["audit"]["wrong_audited"] == ["틀린개념"], result
    assert result["audit"]["false_quarantine"] == [], result
    assert result["final"]["passed"] == 2
    assert result["final"]["wrong"] == ["틀린개념"]
    assert result["final"]["uncertain"] == ["애매2"]
    by_id = {n["id"]: n for n in graph["nodes"]}
    assert by_id["risky"].get("verify") is None
    assert by_id["unk1"]["verified"] is True
    assert by_id["unk1"]["verify"]["judge"] == "big"
    assert by_id["bad"]["quarantined"] is True
    print("verify cascade ok")


def test_verify_cascade_audit_catches_false_pass():
    # 통과 10개 중 결정적 표본 30%(3개)+격리분 전부를 큰 모델이 감사해
    # 오통과·오격리를 잡고 audit_log에 누적한다
    nodes = [{"id": f"ok{i}", "label": f"통과{i}", "kind": "개념",
              "desc": "설명", "depth": 1, "verified": False}
             for i in range(10)]
    nodes.append({"id": "bad", "label": "격리후보", "kind": "개념",
                  "desc": "설명", "depth": 1, "verified": False})
    graph = {"nodes": nodes, "edges": [], "expansion_log": []}
    passed_audit, wrong_audit = synapse.audit_sample_labels(
        [f"통과{i}" for i in range(10)], ["격리후보"], 0.3)
    assert len(passed_audit) == 3 and wrong_audit == ["격리후보"]
    # 같은 집합이면 순서가 달라도 같은 표본 (결정적)
    again, _ = synapse.audit_sample_labels(
        [f"통과{i}" for i in reversed(range(10))], [], 0.3)
    assert again == passed_audit
    false_pass_label = passed_audit[0]
    def small(prompt):
        if "격리후보" in prompt:
            return "판정: 틀림\n이유: 틀리다"
        return "판정: 맞음\n이유: 맞다"
    def big(prompt):
        if false_pass_label in prompt:
            return "판정: 틀림\n이유: 오통과였다"
        return "판정: 맞음\n이유: 확인됨"  # 격리후보도 맞음 -> 오격리
    result = synapse.verify_cascade(graph, 11, small, big, audit_rate=0.3)
    assert result["escalated"] == [], result  # 불확실 0이어도 감사는 돈다
    assert result["audit"]["audited"] == 4, result
    assert result["audit"]["false_pass"] == [false_pass_label], result
    assert result["audit"]["false_pass_rate"] == round(1 / 3, 3), result
    assert result["audit"]["false_quarantine"] == ["격리후보"], result
    assert result["audit"]["agreement_rate"] == 0.5, result
    assert result["big_call_rate"] == round(4 / 11, 3), result
    by_label = {n["label"]: n for n in graph["nodes"]}
    assert by_label[false_pass_label]["quarantined"] is True
    assert by_label["격리후보"]["verified"] is True
    assert "quarantined" not in by_label["격리후보"]
    assert len(graph["audit_log"]) == 1
    cum = result["audit"]["cumulative"]
    assert cum["audited"] == 4 and cum["false_pass"] == 1, cum
    assert cum["false_pass_rate"] == round(1 / 3, 3), cum
    # big_fn이 없으면 감사를 못 했다고 남기고 누적하지 않는다
    graph2 = {"nodes": [dict(n, verified=False) for n in nodes],
              "edges": [], "expansion_log": []}
    for n in graph2["nodes"]:
        n.pop("quarantined", None)
        n.pop("verify", None)
    r2 = synapse.verify_cascade(graph2, 11, small, None, audit_rate=0.3)
    assert r2["audit"]["audited"] == 0 and r2["audit"]["skipped"], r2
    assert "audit_log" not in graph2
    print("verify cascade audit ok")


def test_verify_prompt_is_strict():
    # 감사 오통과율 2/3 대응: 동음이의 혼동·일반적 설명·애매하면
    # 불확실 기준이 프롬프트에 들어 있어야 한다
    graph = {"nodes": [{"id": "n1", "label": "귀납법", "kind": "개념",
                        "desc": "개별 사례에서 일반 규칙을 끌어내는 추론"}],
             "edges": []}
    prompt = synapse.build_verify_prompt(graph, graph["nodes"][0])
    for needle in ("같은 이름의 다른 개념", "수학적 귀납법",
                   "너무 일반적", "조금이라도 애매하면",
                   "순서와 대상", "연결된 개념과 모순",
                   "종류(kind) 표기가", "핵심 구별"):
        assert needle in prompt, needle
    print("verify prompt strict ok")


def test_audit_failure_not_in_denominator():
    # 큰 모델 감사가 실패한 통과분은 오통과율 분모에 넣지 않는다.
    # 전부 실패하면 0.0이 아니라 None(측정 못 함)이어야 한다.
    nodes = [{"id": f"n{i}", "label": f"개념{i}", "kind": "개념",
              "desc": "설명", "depth": 1, "verified": False}
             for i in range(3)]
    graph = {"nodes": nodes, "edges": [], "expansion_log": []}
    def small(prompt):
        return "판정: 맞음\n이유: 맞다"
    def big(prompt):
        raise RuntimeError("큰 모델 빈 응답 (finish_reason=length)")
    result = synapse.verify_cascade(graph, 3, small, big, audit_rate=1.0)
    assert result["audit"]["audited"] == 0, result
    assert result["audit"]["false_pass_rate"] is None, result
    assert len(result["failures"]) == 3, result
    assert "audit_log" not in graph
    print("audit failure denominator ok")


def test_big_verify_retries_on_length():
    # finish_reason=length 빈 응답이면 한도를 4096→8192로 올려
    # 1회 재시도하고, 다른 실패는 재시도 없이 그대로 올린다.
    import cache_agent
    orig_provider = cache_agent.big_provider
    orig_generate = cache_agent.big_generate
    calls = []
    try:
        cache_agent.big_provider = lambda: "nvidia"
        def flaky(prompt, wrong_notes=None, max_tokens=1536):
            calls.append(max_tokens)
            if len(calls) == 1:
                raise RuntimeError("큰 모델 빈 응답 (finish_reason=length)")
            return ("판정: 맞음\n이유: 맞다", "nvidia", "big-model")
        cache_agent.big_generate = flaky
        answer = synapse._big_verify_fn("프롬프트")
        assert "맞음" in answer, answer
        assert calls == [4096, 8192], calls

        calls.clear()
        def broken(prompt, wrong_notes=None, max_tokens=1536):
            calls.append(max_tokens)
            raise RuntimeError("API 오류")
        cache_agent.big_generate = broken
        try:
            synapse._big_verify_fn("프롬프트")
            raise AssertionError("예외가 올라와야 함")
        except RuntimeError as exc:
            assert "API 오류" in str(exc), exc
        assert calls == [4096], calls

        # 재시도까지 length면 두 번째 실패가 그대로 올라온다
        calls.clear()
        def always_length(prompt, wrong_notes=None, max_tokens=1536):
            calls.append(max_tokens)
            raise RuntimeError("큰 모델 빈 응답 (finish_reason=length)")
        cache_agent.big_generate = always_length
        try:
            synapse._big_verify_fn("프롬프트")
            raise AssertionError("예외가 올라와야 함")
        except RuntimeError as exc:
            assert "finish_reason=length" in str(exc), exc
        assert calls == [4096, 8192], calls
    finally:
        cache_agent.big_provider = orig_provider
        cache_agent.big_generate = orig_generate
    print("big verify length retry ok")


def test_harvest_problem_mass_adds_and_counts():
    graph = fake_graph()
    graph["nodes"].append({"id": "expr", "label": "1+1=2", "kind": "식",
                           "desc": "덧셈의 가장 단순한 예"})
    graph["edges"].append({"from": "expr", "to": "addition",
                           "rel": "포함", "strength": 1.0})
    calls = {"n": 0}

    def fake_generate(prompt):
        calls["n"] += 1
        n = calls["n"]
        if n == 2:
            raise RuntimeError("모델 호출 실패")
        lines = [f"원리{n}-{i}|개념|관련|문제에 얽힌 원리 설명 {n}-{i}"
                 f"|반례: 조건을 바꾸면 결과가 달라지는지 확인"
                 for i in range(5)]
        lines.append("수학|분야|상위 분야|이미 있는 노드 연결"
                     "|경계: 극단 경우에도 성립하는지 확인")
        lines.append(f"원리{n}-0|개념|관련|호출 내 중복 항목"
                     "|반례: 중복 확인용 반례 사례 제시")
        lines.append("확인없는원리|개념|관련|확인 방법이 없는 원리 설명")
        lines.append("깨진 줄")
        return "\n".join(lines)

    result = synapse.harvest_problem(graph, "1+1=2", fake_generate,
                                     calls=3, per_call=5)
    # 호출 2는 실패해도 나머지는 계속된다
    assert result["success"] is True, result
    assert result["added"] == 10, result
    assert result["attached_existing"] == 1  # 셋째 호출 부모가 수학이라 자기참조로 거부, result
    assert len(result["failures"]) == 1, result
    assert result["problem_before"]["principle_nodes"] == 3
    assert result["problem_after"]["principle_nodes"] == 13
    assert result["problem_after"]["remaining_to_target"] == 987
    assert result["problem_after"]["understood_nodes"] == 0
    new_nodes = [n for n in graph["nodes"] if n.get("problem") == "1+1=2"]
    assert len(new_nodes) == 10
    assert all(n["verified"] is False and n["understood"] is False
               for n in new_nodes)
    # 확인 방법 없는 원리는 저장하지 않는다 (22:03 지시)
    assert all(synapse.valid_check_method(n.get("check_method"))
               for n in new_nodes)
    assert result["added_with_check_method"] == 10, result
    assert result["rejected_reasons"].get("확인 방법 없음", 0) >= 1, result
    assert "확인없는원리" not in {n["label"] for n in graph["nodes"]}
    assert {n["angle"] for n in new_nodes} == {
        synapse.HARVEST_ANGLES[0][0], synapse.HARVEST_ANGLES[2][0]}
    assert graph["harvest_log"][0]["added"] == 10
    assert graph["harvest_log"][0]["remaining_to_target"] == 987
    # 수확한 부모는 다음 프론티어에서 빠진다
    frontier_labels = {n["label"] for n in synapse.harvest_frontier(graph)}
    assert "1+1=2" not in frontier_labels
    print("harvest mass adds/counts ok")


def test_harvest_no_growth_is_failure():
    graph = fake_graph()
    result = synapse.harvest_problem(graph, "1+1=2",
                                     lambda p: "파싱 불가", calls=2,
                                     per_call=5)
    assert result["success"] is False and result["added"] == 0, result
    assert len(result["failures"]) == 2
    assert graph["harvest_log"][0]["success"] is False
    print("harvest no-growth failure ok")


def test_understand_round_coach_retest_and_quarantine():
    graph = fake_graph()
    graph["nodes"] += [
        {"id": "carry", "label": "자리올림", "kind": "절차",
         "desc": "넘친 몫을 다음 자리로 보냄", "problem": "1+1=2",
         "angle": "절차 단계", "verified": False, "understood": False},
        {"id": "fake", "label": "지어낸 인물", "kind": "개념",
         "desc": "실재하지 않음", "problem": "1+1=2",
         "angle": "왜 되는지", "verified": False, "understood": False},
        {"id": "edge", "label": "경계 사례", "kind": "개념",
         "desc": "성립 경계", "problem": "1+1=2",
         "angle": "반례", "verified": False, "understood": False},
    ]
    small_prompts = []
    question_prompts = []

    def fake_big(prompt):
        if "이해 문제 출제" in prompt:
            question_prompts.append(prompt)
            if "원리 이름: 지어낸 인물" in prompt:
                return json.dumps({"valid": False, "reason": "지어낸 이름"},
                                  ensure_ascii=False)
            label = "자리올림" if "자리올림" in prompt else "경계 사례"
            avoid = prompt.split("이미 낸 문제:")[1]
            if f"{label} 둘째 문제" in avoid:
                q = f"{label} 셋째 문제"
            elif f"{label} 첫 문제" in avoid:
                q = f"{label} 둘째 문제"
            else:
                q = f"{label} 첫 문제"
            return json.dumps(
                {"valid": True, "desc_correct": True, "question": q,
                 "rubric": ["핵심"], "answer_key": "요지",
                 "check_method": "경계: 극단 입력에서 깨지는지 확인"},
                ensure_ascii=False)
        if "이해 답 채점" in prompt:
            verdict = "맞음" if "맞는답" in prompt else "틀림"
            return json.dumps({"verdict": verdict, "reason": "이유"},
                              ensure_ascii=False)
        if "원리 코칭" in prompt:
            return "왜 틀렸는지와 정의, 예시와 반례, 단계 유도"
        raise AssertionError(prompt[:50])

    def fake_small(prompt):
        small_prompts.append(prompt)
        if "자리올림" in prompt and "관련 시냅스" not in prompt:
            return "틀린답"
        # 경계 사례는 첫 문제 통과 후 확인 문제에서 틀린다 (XOR 실측 재현)
        if "경계 사례 둘째 문제" in prompt:
            return "틀린답"
        return "맞는답"

    result = synapse.understand_round(graph, "1+1=2", 3,
                                      fake_small, fake_big)
    assert result["attempted"] == 3 and result["valid"] == 2, result
    assert result["invalid_quarantined"] == 1, result
    assert result["first_pass"] == 1 and result["first_pass_rate"] == 0.5
    # 자리올림 첫 실패 코칭 1 + 경계 사례 확인 실패 코칭 1
    assert result["coaching_count"] == 2, result
    assert result["retest_attempted"] == 2 and result["retest_pass"] == 2
    assert result["retest_pass_rate"] == 1.0
    assert result["understood_before"] == 0
    assert result["understood_after"] == 2, result
    by_label = {n["label"]: n for n in graph["nodes"]}
    assert by_label["자리올림"]["understood"] is True
    assert synapse.valid_check_method(
        by_label["자리올림"].get("check_method"))
    assert result["check_methods_stored"] >= 2, result
    assert by_label["자리올림"]["coaching_notes"], by_label["자리올림"]
    assert by_label["경계 사례"]["understood"] is True
    # 확인 문제 실패도 코칭을 저장하고 새 문제 재시험을 거쳐야 한다
    assert by_label["경계 사례"]["coaching_notes"]
    edge_hist = by_label["경계 사례"]["understanding"]["history"]
    assert [h["phase"] for h in edge_hist] == ["first", "confirm", "retest"]
    assert len({h["question"] for h in edge_hist}) == 3
    assert by_label["지어낸 인물"]["quarantined"] is True
    # 첫 풀이에는 노드 설명·코칭이 들어가지 않고, 재시험에만 코칭이 들어간다
    assert "넘친 몫" not in small_prompts[0]
    assert any("관련 시냅스" in p for p in small_prompts)
    # 두 문제 모두 서로 달라야 한다
    hist = by_label["자리올림"]["understanding"]["history"]
    assert hist[0]["question"] != hist[1]["question"]
    # 출제 프롬프트가 공식 대입형과 같은 구조 반복을 금지해야 한다
    assert all("숫자만 대입하면 풀리는 문제는 금지" in p
               and "소재와 형식" in p and "check_method" in p
               for p in question_prompts)
    assert graph["understanding_log"][0]["understood_after"] == 2
    print("understand coach/retest/quarantine ok")


def test_understand_prioritizes_failed_and_second_coaching():
    graph = fake_graph()
    graph["nodes"] += [
        {"id": "fresh", "label": "새 원리", "kind": "개념",
         "desc": "아직 안 푼 원리", "problem": "1+1=2",
         "angle": "절차 단계", "verified": False, "understood": False},
        {"id": "combo", "label": "조합 원리", "kind": "개념",
         "desc": "코칭 후 재시험까지 틀린 원리", "problem": "1+1=2",
         "angle": "절차 단계", "verified": False, "understood": False,
         "coaching_notes": [{"text": "1차 코칭", "question": "옛 문제1"}],
         "understanding": {"history": [
             {"question": "옛 문제1", "answer": "틀린답",
              "verdict": "틀림", "phase": "first",
              "date": "2026-12-14T21:55:00"},
             {"question": "옛 문제2", "answer": "틀린답",
              "verdict": "틀림", "phase": "retest",
              "date": "2026-12-14T21:58:00"}]}},
        {"id": "xorlike", "label": "확인실패 원리", "kind": "개념",
         "desc": "첫 문제 통과 후 확인 문제 실패, 코칭 없음",
         "problem": "1+1=2", "angle": "절차 단계",
         "verified": False, "understood": False,
         "understanding": {"history": [
             {"question": "옛 문제3", "answer": "맞는답",
              "verdict": "맞음", "phase": "first",
              "date": "2026-12-14T21:45:00"},
             {"question": "옛 문제4", "answer": "틀린답",
              "verdict": "틀림", "phase": "confirm",
              "date": "2026-12-14T21:48:00"}]}},
    ]
    # 실패 노드 2개가 새 원리보다 먼저 뽑혀야 한다
    picked = [n["label"] for n in
              synapse.understand_candidates(graph, "1+1=2", 2)]
    assert set(picked) == {"조합 원리", "확인실패 원리"}, picked

    # 코칭 4회 이상 막힌 노드는 새 원리 뒤로 미룬다
    graph["nodes"].append(
        {"id": "stuck", "label": "막힌 원리", "kind": "개념",
         "desc": "코칭을 많이 받고도 계속 틀리는 원리",
         "problem": "1+1=2", "angle": "절차 단계",
         "verified": False, "understood": False,
         "coaching_notes": [{"text": f"코칭{i}"} for i in range(4)],
         "understanding": {"history": [
             {"question": "옛 문제0", "answer": "틀린답",
              "verdict": "틀림", "phase": "retest",
              "date": "2026-12-14T21:00:00"}]}})
    picked = [n["label"] for n in
              synapse.understand_candidates(graph, "1+1=2", 3)]
    assert picked == ["확인실패 원리", "조합 원리", "새 원리"], picked
    picked = [n["label"] for n in
              synapse.understand_candidates(graph, "1+1=2", 4)]
    assert picked[-1] == "막힌 원리", picked

    coaching_prompts, small_prompts = [], []
    length_failures = {"n": 0}

    def fake_big(prompt):
        # 큰 모델 길이 실패 1회는 짧은 출력 재시도로 회복해야 한다
        if "이해 문제 출제" in prompt and length_failures["n"] == 0:
            length_failures["n"] += 1
            raise RuntimeError("큰 모델 빈 응답 (finish_reason=length)")
        if "이해 문제 출제" in prompt:
            label = "조합 원리" if "조합 원리" in prompt else "확인실패 원리"
            avoid = prompt.split("이미 낸 문제:")[1]
            n = avoid.count("새 문제") + 1
            return json.dumps(
                {"valid": True, "desc_correct": True,
                 "question": f"{label} 새 문제{n}",
                 "rubric": ["핵심"], "answer_key": "요지",
                 "check_method": "경계: 극단 입력에서 깨지는지 확인"},
                ensure_ascii=False)
        if "이해 답 채점" in prompt:
            verdict = "맞음" if "맞는답" in prompt else "틀림"
            return json.dumps({"verdict": verdict, "reason": "이유"},
                              ensure_ascii=False)
        if "원리 코칭" in prompt:
            coaching_prompts.append(prompt)
            return "2차 코칭: 왜 틀렸는지와 정의, 예시와 반례"
        raise AssertionError(prompt[:50])

    def fake_small(prompt):
        small_prompts.append(prompt)
        # 조합 원리는 이번 라운드 첫 재시험도 틀리고 2차 코칭 뒤 맞힌다
        if "조합 원리 새 문제1" in prompt:
            return "틀린답"
        return "맞는답"

    result = synapse.understand_round(graph, "1+1=2", 2,
                                      fake_small, fake_big)
    assert result["attempted"] == 2 and result["valid"] == 2, result
    # 재시험만 했으므로 처음 보는 문제 비율은 측정하지 않는다
    assert result["first_attempted"] == 0, result
    assert result["first_pass_rate"] is None, result
    # 조합 2차 코칭 1 + 확인실패 사전 코칭 1
    assert result["coaching_count"] == 2, result
    # 재시험 문제 단위 집계: 조합 2개(틀림·맞음) + 확인실패 1개(맞음)
    assert result["retest_attempted"] == 3, result
    assert result["retest_pass"] == 2, result
    assert result["understood_after"] == 2, result
    by_label = {n["label"]: n for n in graph["nodes"]}
    assert len(by_label["조합 원리"]["coaching_notes"]) == 2
    # 2차 코칭은 표 절차 강제, 그 뒤 재시험 풀이도 표 먼저 강제
    assert any("표 절차로" in p and "단계|입력값|중간값|판정" in p
               for p in coaching_prompts), coaching_prompts
    assert any("반드시 표를 먼저" in p for p in small_prompts)
    # 15라운드 답안 형식 실패(숫자 실수·표 반복 잘림·없는 규칙
    # 단정·요구 항목 누락) 방지 규칙이 모든 풀이 프롬프트에 있다
    assert small_prompts and all(
        "표는 최대 6행" in p and "같은 행을 반복하지" in p
        and "결론 숫자와 대조" in p and "단정하지 마세요" in p
        and "요구한 항목을 세어 빠짐없이" in p
        # 34라운드 실패 후 방법 변경: 탐색 흔적·미검증 전칭 주장 금지
        and "탐색 과정·자기수정 흔적" in p
        and "검증된 문장만 쓰세요" in p
        and "경계값" in p and "직접 대입해 확인한 뒤에만" in p
        for p in small_prompts), small_prompts
    assert result["table_coaching_nodes"] >= 1, result
    # 재시험에는 가장 최근 코칭 1건만 꺼내 준다(31라운드 실패 후
    # 방법 변경: 코칭 전부를 쌓아 주면 노트가 방해가 된다).
    # 조합 원리 2차 코칭 뒤 풀이 프롬프트에는 2차 코칭만 있고
    # 1차 코칭은 없어야 한다.
    combo_after = [p for p in small_prompts if "2차 코칭" in p]
    assert combo_after and all("1차 코칭" not in p
                               for p in combo_after), small_prompts
    assert length_failures["n"] == 1 and not result["failures"], result
    assert by_label["확인실패 원리"]["coaching_notes"]
    assert by_label["새 원리"].get("understanding") is None
    print("understand prioritize failed/second coaching ok")


def test_understand_confirm_invalid_retries_question():
    graph = fake_graph()
    graph["nodes"] += [
        {"id": "flip", "label": "뒤집힘 원리", "kind": "개념",
         "desc": "확인 출제에서 무효로 뒤집히는 원리", "problem": "1+1=2",
         "angle": "절차 단계", "verified": False, "understood": False}]
    calls = {"question": 0}
    prompts = []

    def fake_big(prompt):
        prompts.append(prompt)
        if "이해 문제 출제" in prompt:
            calls["question"] += 1
            if calls["question"] == 2:
                return json.dumps(
                    {"valid": False, "reason": "무효로 뒤집음"},
                    ensure_ascii=False)
            return json.dumps(
                {"valid": True, "desc_correct": True,
                 "question": f"뒤집힘 새 문제{calls['question']}",
                 "rubric": ["핵심"], "answer_key": "요지",
                 "check_method": "반례: 경계 입력에서 깨지는지 확인"},
                ensure_ascii=False)
        if "이해 답 채점" in prompt:
            return json.dumps({"verdict": "맞음", "reason": "이유"},
                              ensure_ascii=False)
        raise AssertionError(prompt[:50])

    result = synapse.understand_round(
        graph, "1+1=2", 1, lambda prompt: "맞는답", fake_big)
    assert not result["failures"], result
    assert result["understood_after"] == 1, result
    detail = result["details"][0]
    assert detail["question_invalid_retries"] == 1, detail
    assert detail["first_verdict"] == "맞음", detail
    # 이미 낸 문제가 있는 출제 프롬프트는 무효 뒤집기를 금지한다
    assert any("valid=false로 뒤집지 말고" in p for p in prompts)
    print("understand confirm invalid retry ok")


def test_understand_json_parse_retries_once():
    graph = fake_graph()
    graph["nodes"] += [
        {"id": "jsonretry", "label": "파싱 재시도 원리", "kind": "개념",
         "desc": "출제·채점 JSON이 한 번 깨지는 원리", "problem": "1+1=2",
         "angle": "절차 단계", "verified": False, "understood": False}]
    calls = {"question": 0, "grade": 0}

    def fake_big(prompt):
        if "이해 문제 출제" in prompt:
            calls["question"] += 1
            if calls["question"] == 1:
                return "JSON이 아닌 응답"
            if calls["question"] == 2:
                # 후행 쉼표+뒤 설명 중괄호는 살리기 파서가 읽는다
                return ('{"valid": true, "desc_correct": true, '
                        '"question": "파싱 재시도 새 문제2", '
                        '"rubric": ["핵심",], "answer_key": "요지", '
                        '"check_method": "반례: 경계 입력에서 깨지는지 확인",}'
                        ' 뒤 설명 {무시}')
            return json.dumps(
                {"valid": True, "desc_correct": True,
                 "question": f"파싱 재시도 새 문제{calls['question']}",
                 "rubric": ["핵심"], "answer_key": "요지",
                 "check_method": "반례: 경계 입력에서 깨지는지 확인"},
                ensure_ascii=False)
        if "이해 답 채점" in prompt:
            calls["grade"] += 1
            if calls["grade"] <= 2:
                # 재시도 2회까지 허용 (17라운드 재시험 무산 대응)
                return "채점도 JSON이 아님"
            return json.dumps({"verdict": "맞음", "reason": "이유"},
                              ensure_ascii=False)
        raise AssertionError(prompt[:50])

    result = synapse.understand_round(
        graph, "1+1=2", 1, lambda prompt: "맞는답", fake_big)
    assert not result["failures"], result
    assert result["understood_after"] == 1, result
    assert calls == {"question": 3, "grade": 4}, calls
    assert synapse._parse_json_obj('앞 {"a": 1,} 뒤 {x}') == {"a": 1}
    assert synapse._parse_json_obj("JSON 없음") is None
    print("understand json parse retry ok")


def test_understand_wrong_desc_corrected_or_blocks_understood():
    graph = fake_graph()
    graph["nodes"] += [
        {"id": "prime", "label": "소수", "kind": "개념",
         "desc": "1보다 큰 가장 작은 소수", "problem": "1+1=2",
         "angle": "절차 단계", "verified": False, "understood": True,
         "understanding": {"history": [
             {"question": "옛 소수 문제", "answer": "맞는답",
              "verdict": "맞음", "phase": "first",
              "date": "2026-12-14T23:43:00"}]}},
        {"id": "nocorr", "label": "정정 없는 원리", "kind": "개념",
         "desc": "틀린 설명", "problem": "1+1=2",
         "angle": "절차 단계", "verified": False, "understood": False},
    ]
    # 과거 로그의 desc_correct=false가 이해됨 소수를 수리 후보로 만든다
    graph["understanding_log"] = [{"details": [
        {"label": "소수", "desc_correct": False, "understood": True}]}]
    picked = [n["label"] for n in
              synapse.understand_candidates(graph, "1+1=2", 2)]
    assert picked[0] == "소수", picked
    counts = {}

    def fake_big(prompt):
        if "이해 문제 출제" in prompt:
            assert "corrected_desc" in prompt
            label = "소수" if "원리 이름: 소수" in prompt else "정정 없는 원리"
            counts[label] = counts.get(label, 0) + 1
            qobj = {"valid": True, "desc_correct": False,
                    "question": f"{label} 새 문제{counts[label]}",
                    "rubric": ["핵심"], "answer_key": "요지",
                    "check_method": "반례: 경계 입력에서 깨지는지 확인"}
            if label == "소수":
                qobj["corrected_desc"] = \
                    "1보다 크고 1과 자기 자신으로만 나누어지는 자연수"
            return json.dumps(qobj, ensure_ascii=False)
        if "이해 답 채점" in prompt:
            return json.dumps({"verdict": "맞음", "reason": "이유"},
                              ensure_ascii=False)
        raise AssertionError(prompt[:50])

    result = synapse.understand_round(
        graph, "1+1=2", 2, lambda prompt: "맞는답", fake_big)
    by_label = {n["label"]: n for n in graph["nodes"]}
    # 정정 설명이 오면 설명 교체+이력 보존 후 이해됨 유지
    assert by_label["소수"]["desc"].startswith("1보다 크고 1과")
    assert by_label["소수"]["desc_history"][0]["old_desc"] == \
        "1보다 큰 가장 작은 소수"
    assert by_label["소수"]["understood"] is True
    assert result["desc_corrections"] == 1, result
    # 정정 설명이 없으면 두 문제 통과해도 이해됨을 붙이지 않는다
    assert by_label["정정 없는 원리"]["understood"] is False
    detail = [d for d in result["details"]
              if d["label"] == "정정 없는 원리"][0]
    assert detail["understood_blocked_desc"] is True, detail
    print("understand wrong desc correction/block ok")


def test_harvest_inverse_prompt_bans_invented_terms():
    graph = fake_graph()
    angle, guide = [a for a in synapse.HARVEST_ANGLES
                    if a[0] == "역문제"][0]
    prompt = synapse.build_harvest_prompt(
        graph, "1+1=2", graph["nodes"][0], angle, guide, 40)
    assert "역산술적 분해" in prompt and "지어낸 역~ 용어 금지" in prompt
    assert "확인 방법" in prompt and "저장하지" in prompt
    print("harvest inverse prompt ban ok")


def test_lock_blocks_concurrent_and_replaces_stale():
    import os
    import tempfile
    import time
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        lock = Path(tmp) / ".synapse.lock"
        ok, holder = synapse.acquire_lock(lock)
        assert ok and holder is None
        ok2, holder2 = synapse.acquire_lock(lock)
        assert not ok2 and "pid=" in holder2
        # 오래된 잠금은 죽은 실행으로 보고 교체한다.
        old = time.time() - synapse.LOCK_STALE_SECONDS - 60
        os.utime(lock, (old, old))
        ok3, _ = synapse.acquire_lock(lock)
        assert ok3
        synapse.release_lock(lock)
        assert not lock.exists()
        synapse.release_lock(lock)  # 없어도 오류 없음
    print("lock ok")


def test_understand_refills_after_invalid_quarantine():
    # 2026-12-15 20라운드 실측: 원리 2개 모두 무효 격리돼 이해가
    # 늘지 않았다. 무효면 같은 라운드에서 대체 후보를 뽑아 유효
    # 원리 count개를 채워야 한다.
    graph = fake_graph()
    graph["nodes"] += [
        {"id": "fake1", "label": "지어낸 원리 하나", "kind": "개념",
         "desc": "일반론", "problem": "1+1=2", "angle": "절차 단계",
         "verified": False, "understood": False},
        {"id": "fake2", "label": "지어낸 원리 둘", "kind": "개념",
         "desc": "일반론", "problem": "1+1=2", "angle": "반례",
         "verified": False, "understood": False},
        {"id": "real1", "label": "실재 원리 하나", "kind": "개념",
         "desc": "실재", "problem": "1+1=2", "angle": "역문제",
         "verified": False, "understood": False},
        {"id": "real2", "label": "실재 원리 둘", "kind": "개념",
         "desc": "실재", "problem": "1+1=2", "angle": "왜 되는지",
         "verified": False, "understood": False},
    ]

    def fake_big(prompt):
        if "이해 문제 출제" in prompt:
            if "원리 이름: 지어낸" in prompt:
                return json.dumps({"valid": False, "reason": "일반론"},
                                  ensure_ascii=False)
            label = "실재 원리 하나" if "실재 원리 하나" in prompt \
                else "실재 원리 둘"
            avoid = prompt.split("이미 낸 문제:")[1]
            q = f"{label} 둘째 문제" if f"{label} 첫 문제" in avoid \
                else f"{label} 첫 문제"
            return json.dumps(
                {"valid": True, "desc_correct": True, "question": q,
                 "rubric": ["핵심"], "answer_key": "요지",
                 "check_method": "반례: 경계 입력에서 깨지는지 확인"},
                ensure_ascii=False)
        if "이해 답 채점" in prompt:
            return json.dumps({"verdict": "맞음", "reason": "이유"},
                              ensure_ascii=False)
        raise AssertionError(prompt[:50])

    result = synapse.understand_round(graph, "1+1=2", 2,
                                      lambda p: "맞는답", fake_big)
    assert result["attempted"] == 4, result
    assert result["refill_attempts"] == 2, result
    assert result["valid"] == 2 and result["invalid_quarantined"] == 2
    assert result["understood_after"] == 2, result
    print("understand refill after invalid ok")


def test_understand_candidates_prefer_verified():
    # 2026-12-15 21라운드 실측: 미검증 수확 노드 6개 전부 무효
    # 격리, 검증 노드는 각도 조건에 걸려 후보에 못 들어갔다.
    graph = fake_graph()
    graph["nodes"] += [
        {"id": "junk", "label": "미검증 수확 노드", "kind": "개념",
         "desc": "일반론", "problem": "1+1=2", "angle": "절차 단계",
         "verified": False, "understood": False},
        {"id": "good", "label": "검증된 노드", "kind": "개념",
         "desc": "검증 통과", "problem": "1+1=2", "angle": "",
         "verified": True, "understood": False},
    ]
    picked = [n["label"] for n in
              synapse.understand_candidates(graph, "1+1=2", 2)]
    assert picked[0] == "검증된 노드", picked
    print("understand candidates prefer verified ok")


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
    test_verify_sample_pass_wrong_uncertain()
    test_verify_cascade_escalates_only_uncertain()
    test_verify_cascade_audit_catches_false_pass()
    test_verify_prompt_is_strict()
    test_audit_failure_not_in_denominator()
    test_big_verify_retries_on_length()
    test_harvest_problem_mass_adds_and_counts()
    test_harvest_no_growth_is_failure()
    test_understand_round_coach_retest_and_quarantine()
    test_understand_prioritizes_failed_and_second_coaching()
    test_understand_confirm_invalid_retries_question()
    test_understand_json_parse_retries_once()
    test_understand_wrong_desc_corrected_or_blocks_understood()
    test_harvest_inverse_prompt_bans_invented_terms()
    test_lock_blocks_concurrent_and_replaces_stale()
    test_understand_refills_after_invalid_quarantine()
    test_understand_candidates_prefer_verified()
    print("test_synapse all passed")
