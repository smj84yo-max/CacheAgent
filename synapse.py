#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
시냅스 자동 대량 확장기 (2026-12-14 송만종님 지시)

지식을 답 하나로 저장하지 않고 개념 노드와 연결(시냅스)로 펼친다.
손으로 몇 개씩 늘리는 방식은 금지 — 노드 하나를 작은 모델이
관련 개념·분류·기원·쓰임·반례·절차 약 20개로 분해해 자동으로 붙인다.
46개 노드면 다음 층 약 920개, 그 다음 약 18,400개 규모가 목표다.

규칙:
- 중복 노드는 만들지 않고 기존 노드에 연결만 붙인다.
- 모델이 제안한 노드·연결은 미검증(strength 0.5, verified=False)으로 시작한다.
  사용·검증 성공으로 강해지고(헤브 학습), 틀린 답으로 이어지면 약해진다.
- 틀린/깨진 분해는 expansion_log에 이유와 함께 기록해 재사용을 막는다.
- 유효한 분해가 목표의 절반 미만이면 큰 모델 코칭 후보로 표시한다.
"""
import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
GRAPH_PATH = BASE / "synapse_sample.json"

CATEGORIES = ["관련 개념", "분류", "기원", "쓰임", "반례", "절차"]
DEFAULT_TARGET = 20
COACHING_RATIO = 0.5  # 유효 분해가 목표의 이 비율 미만이면 코칭 후보


def load_graph(path=GRAPH_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_graph(graph, path=GRAPH_PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(graph, f, ensure_ascii=False, indent=1)
        f.write("\n")


def normalize_label(label):
    return re.sub(r"\s+", " ", str(label).strip()).lower()


def node_id_for(label):
    """라벨에서 결정적 id를 만든다. 같은 라벨은 항상 같은 id라 중복이 합쳐진다."""
    digest = hashlib.sha1(normalize_label(label).encode("utf-8")).hexdigest()
    return "x" + digest[:10]


def graph_stats(graph):
    depths = [n.get("depth", 0) for n in graph["nodes"]]
    return {
        "nodes": len(graph["nodes"]),
        "edges": len(graph["edges"]),
        "max_depth": max(depths) if depths else 0,
        "unverified_nodes": sum(1 for n in graph["nodes"]
                                if not n.get("verified", True)),
    }


def build_expand_prompt(graph, node, target=DEFAULT_TARGET):
    existing = ", ".join(n["label"] for n in graph["nodes"])
    per = max(2, target // len(CATEGORIES))
    return (
        "당신은 지식 그래프를 만드는 도구입니다. 아래 개념 하나를 "
        f"약 {target}개의 하위 노드로 분해하세요.\n\n"
        f"개념: {node['label']} (종류: {node.get('kind', '')}, "
        f"설명: {node.get('desc', '')})\n\n"
        "분해 관점 (각 관점마다 "
        f"{per}개 안팎씩 골고루): {', '.join(CATEGORIES)}\n"
        "- 관련 개념: 이 개념과 직접 이어지는 다른 개념\n"
        "- 분류: 이 개념이 속한 상위 분류나 하위 종류\n"
        "- 기원: 만든 사람, 유래, 역사적 배경\n"
        "- 쓰임: 실제로 쓰이는 곳, 예시\n"
        "- 반례: 성립하지 않는 경우, 한계, 예외\n"
        "- 절차: 이 개념을 적용·계산·판단하는 단계나 규칙\n\n"
        f"이미 있는 노드(중복 생성 금지, 필요하면 이 이름 그대로 써서 연결만): {existing}\n\n"
        "출력은 JSON 배열만. 설명·코드펜스 금지. 각 원소 형식:\n"
        '{"label": "노드 이름(짧게)", "kind": "종류", '
        '"rel": "위 개념과의 관계", "desc": "한 줄 설명"}\n'
        "지어낸 사실은 넣지 말고, 확실한 것만 넣으세요."
    )


def parse_decomposition(text):
    """모델 출력에서 JSON 배열을 뽑는다. 실패하면 (None, 이유)."""
    if not text:
        return None, "빈 출력"
    cleaned = re.sub(r"```(?:json)?", "", text)
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start < 0 or end <= start:
        return None, "JSON 배열 없음"
    try:
        items = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as e:
        return None, f"JSON 파싱 실패: {e.msg}"
    if not isinstance(items, list):
        return None, "배열이 아님"
    return items, ""


def validate_item(item, parent_label):
    """(정리된 항목, 거부 이유). 이유가 있으면 항목은 None."""
    if not isinstance(item, dict):
        return None, "객체가 아님"
    label = re.sub(r"\s+", " ", str(item.get("label", "")).strip())
    kind = str(item.get("kind", "")).strip()
    rel = str(item.get("rel", "")).strip()
    desc = re.sub(r"\s+", " ", str(item.get("desc", "")).strip())
    if not label:
        return None, "label 없음"
    if len(label) > 30:
        return None, f"label 너무 김: {label[:20]}…"
    if normalize_label(label) == normalize_label(parent_label):
        return None, "자기 자신 참조"
    if not kind or len(kind) > 20:
        return None, f"kind 부적합: {label}"
    if not rel or len(rel) > 20:
        return None, f"rel 부적합: {label}"
    if len(desc) < 4:
        return None, f"desc 너무 짧음: {label}"
    return {"label": label, "kind": kind, "rel": rel, "desc": desc}, ""


def expand_node(graph, node_id, generate_fn, target=DEFAULT_TARGET,
                source="small-model"):
    """노드 하나를 분해해 그래프에 붙인다. generate_fn(prompt)->텍스트.

    반환: 요약 dict (추가/기존연결/거부 수와 이유, 코칭 후보 여부, 전후 규모).
    그래프는 제자리에서 수정된다. 저장은 호출자 몫.
    """
    nodes_by_id = {n["id"]: n for n in graph["nodes"]}
    if node_id not in nodes_by_id:
        raise KeyError(f"없는 노드: {node_id}")
    parent = nodes_by_id[node_id]
    before = graph_stats(graph)

    text = generate_fn(build_expand_prompt(graph, parent, target))
    items, parse_error = parse_decomposition(text)

    added, attached, rejected = [], [], []
    if items is None:
        rejected.append({"label": "", "reason": parse_error})
        items = []

    by_label = {normalize_label(n["label"]): n for n in graph["nodes"]}
    edge_keys = {(e["from"], e["to"], e["rel"]) for e in graph["edges"]}
    seen_in_batch = set()
    parent_depth = parent.get("depth", 0)

    for item in items:
        clean, reason = validate_item(item, parent["label"])
        if clean is None:
            rejected.append({"label": str(item.get("label", ""))[:30]
                             if isinstance(item, dict) else "",
                             "reason": reason})
            continue
        key = normalize_label(clean["label"])
        if key in seen_in_batch:
            rejected.append({"label": clean["label"], "reason": "배치 내 중복"})
            continue
        seen_in_batch.add(key)

        existing = by_label.get(key)
        if existing is not None:
            target_node = existing
            is_new = False
        else:
            target_node = {
                "id": node_id_for(clean["label"]),
                "label": clean["label"],
                "kind": clean["kind"],
                "desc": clean["desc"],
                "depth": parent_depth + 1,
                "verified": False,
                "source": source,
            }
            graph["nodes"].append(target_node)
            by_label[key] = target_node
            is_new = True

        edge_key = (parent["id"], target_node["id"], clean["rel"])
        if edge_key in edge_keys:
            rejected.append({"label": clean["label"],
                             "reason": "이미 있는 연결"})
            continue
        edge_keys.add(edge_key)
        graph["edges"].append({
            "from": parent["id"], "to": target_node["id"],
            "rel": clean["rel"], "strength": 0.5,
            "verified": False, "source": source,
        })
        (added if is_new else attached).append(clean["label"])

    valid = len(added) + len(attached)
    summary = {
        "node": parent["id"], "label": parent["label"],
        "target": target, "proposed": len(items),
        "added": added, "attached_existing": attached,
        "rejected": rejected,
        "coaching_candidate": valid < target * COACHING_RATIO,
        "before": before, "after": graph_stats(graph),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": source,
    }
    graph.setdefault("expansion_log", []).append({
        k: summary[k] for k in
        ("date", "node", "label", "target", "proposed", "coaching_candidate",
         "source")
    } | {"added": len(added), "attached_existing": len(attached),
         "rejected": rejected,
         "nodes": summary["after"]["nodes"],
         "edges": summary["after"]["edges"],
         "max_depth": summary["after"]["max_depth"]})
    return summary


def _small_model_generate(prompt):
    import cache_agent
    cache_agent.ensure_ollama()
    text, _tok_s, _tokens = cache_agent._generate_prompt(
        prompt, temperature=0.3, num_predict=1536)
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description="시냅스 자동 대량 확장기")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_expand = sub.add_parser("expand", help="노드 하나를 분해해 붙인다")
    p_expand.add_argument("node_id")
    p_expand.add_argument("--target", type=int, default=DEFAULT_TARGET)
    p_expand.add_argument("--dry-run", action="store_true",
                          help="저장하지 않고 결과만 본다")
    sub.add_parser("stats", help="노드·연결 수와 확장 기록")
    args = parser.parse_args(argv)

    graph = load_graph()
    if args.cmd == "stats":
        print(json.dumps(graph_stats(graph), ensure_ascii=False))
        for entry in graph.get("expansion_log", []):
            print(json.dumps(entry, ensure_ascii=False))
        return 0

    summary = expand_node(graph, args.node_id, _small_model_generate,
                          target=args.target)
    if not args.dry_run:
        save_graph(graph)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
