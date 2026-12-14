#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
시냅스 자동 대량 확장기 (2026-12-14 송만종님 지시)

방향 교정 (2026-12-14 20:55 송만종님, 최우선): 단위는 노드 분해가
아니라 문제 단위 원리 수확이다. 문제 1개를 해결할 때 정답을 맞추든
못 맞추든 그 문제에 얽힌 1000가지 원리를 이해하는 것이 시작점이다.
harvest_problem이 각도 10종(왜 되는지·전제·경계·반례·변형·역문제·
다른 분야 적용·절차 단계·흔한 오해·기원·쓰임)으로 한 번에 수백 개
원리 노드를 생성·연결·저장한다. 검증은 확장을 막지 않는다: 전수
판정 대신 표본 감사·응용 시험으로 품질을 재고, 미검증 노드가 쌓이는
것은 정상이다. 이해됨(understood)은 이해 문제 재시험을 통과한
원리에만 붙이며, 문제당 이해된 원리 수가 핵심 지표다.

규칙:
- 중복 노드는 만들지 않고 기존 노드에 연결만 붙인다.
- 모델이 제안한 노드·연결은 미검증(strength 0.5, verified=False)으로 시작한다.
  사용·검증 성공으로 강해지고(헤브 학습), 틀린 답으로 이어지면 약해진다.
- 틀린/깨진 분해는 expansion_log에 이유와 함께 기록해 재사용을 막는다.
- 유효한 분해가 목표의 절반 미만이면 큰 모델 코칭 후보로 표시한다.
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
GRAPH_PATH = BASE / "synapse_sample.json"
LOCK_PATH = BASE / ".synapse.lock"
LOCK_STALE_SECONDS = 1800  # 이해·수확 라운드 최장 실측 약 15분
MUTATING_COMMANDS = {"expand", "expand-batch", "verify-sample",
                     "harvest", "understand"}


def acquire_lock(path=LOCK_PATH, stale_seconds=LOCK_STALE_SECONDS):
    """그래프를 바꾸는 명령의 동시 실행을 막는다.

    2026-12-14 23:18·23:32 겹친 이해 라운드 둘이 같은 그래프를
    각자 읽고 저장해 앞 라운드의 understanding_log가 덮였다.
    잠금이 있으면 (False, 기존 잠금 내용), 잡으면 (True, None).
    stale_seconds보다 오래된 잠금은 죽은 실행으로 보고 교체한다.
    """
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(path)
                with open(path, encoding="utf-8") as f:
                    holder = f.read().strip()
            except OSError:
                age, holder = 0, ""
            if age <= stale_seconds:
                return False, holder
            try:
                os.unlink(path)
            except OSError:
                return False, holder
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"pid={os.getpid()} "
                    f"started={datetime.datetime.now().isoformat()}\n")
        return True, None
    return False, ""


def release_lock(path=LOCK_PATH):
    try:
        os.unlink(path)
    except OSError:
        pass

CATEGORIES = ["관련 개념", "분류", "기원", "쓰임", "반례", "절차"]
DEFAULT_TARGET = 20
COACHING_RATIO = 0.5  # 유효 분해가 목표의 이 비율 미만이면 코칭 후보
# 라벨이 달라도 뜻이 겹치는 제안(참/거짓 vs 참·거짓 등)을 기존 노드에 붙인다.
# 2026-12-14 실측: 임베딩만으로는 못 가른다. 다른 개념인 명제 논리곱~논리합이
# 0.87로 가장 높고, 진짜 중복인 논리 연산~AND·OR·NOT은 0.69, =~같음은 0.77이다.
# 그래서 임베딩은 후보 찾기(0.65 이상)만 하고, 같은 개념인지는 작은 모델이
# 판정한다. 판정기가 없으면 0.90 이상(거의 같은 표현)만 자동으로 붙인다.
SEMANTIC_CANDIDATE_THRESHOLD = 0.65
SEMANTIC_AUTO_THRESHOLD = 0.90

# 문제 단위 원리 수확 각도 (2026-12-14 20:55 방향 교정).
# 한 호출 = 프론티어 노드 하나 × 각도 하나, TSV 압축 출력으로
# 호출당 수십 개를 받아 라운드당 수백 개 규모를 만든다.
HARVEST_ANGLES = [
    ("왜 되는지", "이 원리가 왜 성립하는지, 근거와 유도"),
    ("전제", "성립하려면 먼저 참이어야 하는 조건·정의·가정"),
    ("경계", "어디까지 성립하고 어디서 깨지는지, 극단·특수 경우"),
    ("반례", "성립하지 않는 구체적 사례와 그 이유"),
    ("변형", "식·조건·숫자를 바꾼 응용 문제와 그 원리"),
    ("역문제", "결과에서 거꾸로 묻는 문제와 그 원리. 역산술적 분해·"
     "역구성·역분해처럼 실제로 쓰이지 않는 지어낸 역~ 용어 금지, "
     "뺄셈·역연산·역함수처럼 실재하는 개념만"),
    ("다른 분야 적용", "다른 분야·실생활·코딩에 옮겨 쓴 사례"),
    ("절차 단계", "적용·계산·판단하는 단계, 규칙, 흔한 실수 지점"),
    ("흔한 오해", "자주 틀리는 생각과 왜 틀렸는지"),
    ("기원·쓰임", "유래, 역사, 실제로 쓰이는 곳 (지어낸 인물 금지)"),
]
PROBLEM_TARGET = 1000  # 문제당 원리 노드 목표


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
        "verified_nodes": sum(1 for n in graph["nodes"]
                              if n.get("verified") is True),
        "quarantined_nodes": sum(1 for n in graph["nodes"]
                                 if n.get("quarantined")),
    }


def neighbor_labels(graph, node):
    """노드와 직접 연결된 기존 노드 라벨만. 전체 목록을 주면 모델이
    기존 노드 나열로 분해를 채워 새 노드가 안 생긴다 (2026-12-14 추론
    확장 실측: 제안 23개 전부 기존 노드, 추가 0). 중복 자체는 라벨 일치와
    의미 중복 검사가 전체 그래프 상대로 따로 거른다."""
    by_id = {n["id"]: n["label"] for n in graph["nodes"]}
    labels = []
    for e in graph["edges"]:
        other = None
        if e["from"] == node["id"]:
            other = by_id.get(e["to"])
        elif e["to"] == node["id"]:
            other = by_id.get(e["from"])
        if other and other not in labels:
            labels.append(other)
    return labels


def build_expand_prompt(graph, node, target=DEFAULT_TARGET):
    existing = ", ".join(neighbor_labels(graph, node)) or "(없음)"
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
        f"이미 연결된 노드(중복 생성 금지, 필요하면 이 이름 그대로 써서 연결만): {existing}\n"
        "제안의 최소 절반은 위 목록에 없는 새 개념이어야 합니다. "
        "이미 아는 노드를 나열하는 것은 분해가 아닙니다.\n\n"
        "출력은 JSON 배열만. 설명·코드펜스 금지. 각 원소 형식:\n"
        '{"label": "노드 이름(짧게)", "kind": "종류", '
        '"rel": "위 개념과의 관계", "category": "위 6개 관점 중 하나", '
        '"desc": "한 줄 설명"}\n'
        "category는 반드시 위 6개 관점 이름 중 하나를 그대로 쓰고, "
        "어느 관점도 비우지 마세요.\n"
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


def classify_category(item, kind="", rel=""):
    """제안의 관점을 정한다. category가 6개 중 하나면 그대로, 아니면
    kind/rel에 관점 이름이 들어 있으면 그 관점으로 본다. 못 정하면 None."""
    cat = str(item.get("category", "")).strip() if isinstance(item, dict) else ""
    if cat in CATEGORIES:
        return cat
    for text in (rel, kind):
        for c in CATEGORIES:
            if c in text:
                return c
    return None


def validate_item(item, parent_label):
    """(정리된 항목, 거부 이유). 이유가 있으면 항목은 None."""
    if not isinstance(item, dict):
        return None, "객체가 아님"
    label = re.sub(r"\s+", " ", str(item.get("label", "")).strip())
    kind = str(item.get("kind", "")).strip()
    rel = str(item.get("rel", "")).strip()
    desc = re.sub(r"\s+", " ", str(item.get("desc", "")).strip())
    check_method = re.sub(r"\s+", " ", str(
        item.get("check_method", item.get("check", ""))).strip())
    if not label:
        return None, "label 없음"
    if len(label) > 45:  # 수확 1차에서 변형 각도 0개: 긴 문제형 라벨이
        # 30자 제한에 전부 걸린 것으로 보인다. 짧게 쓰라고는 하되 수용은 넓힌다.
        return None, f"label 너무 김: {label[:20]}…"
    if normalize_label(label) == normalize_label(parent_label):
        return None, "자기 자신 참조"
    if not kind or len(kind) > 20:
        return None, f"kind 부적합: {label}"
    if not rel or len(rel) > 20:
        return None, f"rel 부적합: {label}"
    if len(desc) < 4:
        return None, f"desc 너무 짧음: {label}"
    return {"label": label, "kind": kind, "rel": rel, "desc": desc,
            "check_method": check_method,
            "category": classify_category(item, kind, rel)}, ""


def valid_check_method(text):
    """노드 확인 방법(2026-12-14 22:03 송만종님): 반례·경계·실행
    테스트 중 하나로 구체적으로 쓸 수 있어야 저장한다. 일반론
    ('확인하면 된다')은 확인 방법이 아니다."""
    text = str(text or "").strip()
    if len(text) < 8:
        return False
    return any(k in text for k in
               ("반례", "경계", "테스트", "실행", "검증", "반증"))


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def node_text(label, desc):
    return f"{label}: {desc}" if desc else label


def dup_scan(graph, embed_fn, top=20):
    """기존 그래프에서 뜻이 겹치는 노드 쌍을 유사도 순으로 찾는다.

    삭제·병합은 하지 않는다. 임계 결정과 중복 현황 파악용이다.
    embed_fn(texts) -> 벡터 목록 또는 None(실패).
    """
    nodes = graph["nodes"]
    vecs = embed_fn([node_text(n["label"], n.get("desc", "")) for n in nodes])
    if not vecs or len(vecs) != len(nodes):
        return None
    pairs = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            pairs.append({"a": nodes[i]["label"], "b": nodes[j]["label"],
                          "score": round(cosine(vecs[i], vecs[j]), 4)})
    pairs.sort(key=lambda p: -p["score"])
    return pairs[:top]


def build_judge_prompt(clean, existing_node):
    return (
        "두 개념이 같은 개념인지 판정하세요. 이름만 다르고 뜻이 같으면 같은 "
        "개념입니다. 관련 있지만 다른 개념(예: 논리곱과 논리합, 참과 거짓, "
        "교환법칙과 결합법칙)이면 다른 개념입니다. 한쪽이 다른 쪽의 예시나 "
        "특수한 경우(예: 0과 항등원, 명제와 명제 논리)여도 다른 개념입니다.\n\n"
        f"개념 A: {clean['label']} — {clean['desc']}\n"
        f"개념 B: {existing_node['label']} — {existing_node.get('desc', '')}\n\n"
        "답은 '같은 개념' 또는 '다른 개념' 중 하나만 쓰세요."
    )


def parse_judge(text):
    """판정 텍스트 -> True(같은 개념)/False(다른 개념)/None(판정 불가)."""
    if not text:
        return None
    if "같은 개념" in text and "다른 개념" not in text:
        return True
    if "다른 개념" in text:
        return False
    return None


def build_retry_prompt(graph, node, missing, per_missing=3):
    """비어 있는 관점만 다시 요청하는 2차 분해 프롬프트 (재요청 1회 제한)."""
    existing = ", ".join(neighbor_labels(graph, node)) or "(없음)"
    guides = {
        "관련 개념": "이 개념과 직접 이어지는 다른 개념",
        "분류": "이 개념이 속한 상위 분류나 하위 종류",
        "기원": "만든 사람, 유래, 역사적 배경",
        "쓰임": "실제로 쓰이는 곳, 예시",
        "반례": "성립하지 않는 경우, 한계, 예외",
        "절차": "이 개념을 적용·계산·판단하는 단계나 규칙",
    }
    lines = "\n".join(f"- {c}: {guides[c]}" for c in missing)
    return (
        "지식 그래프 분해에서 아래 관점이 비었습니다. 그 관점만 채우세요.\n\n"
        f"개념: {node['label']} (종류: {node.get('kind', '')}, "
        f"설명: {node.get('desc', '')})\n\n"
        f"비어 있는 관점 (각 관점마다 {per_missing}개 안팎):\n{lines}\n\n"
        f"이미 연결된 노드(중복 생성 금지, 필요하면 이 이름 그대로 써서 연결만): {existing}\n"
        "제안의 최소 절반은 위 목록에 없는 새 개념이어야 합니다.\n\n"
        "출력은 JSON 배열만. 설명·코드펜스 금지. 각 원소 형식:\n"
        '{"label": "노드 이름(짧게)", "kind": "종류", '
        '"rel": "위 개념과의 관계", "category": "비어 있는 관점 중 하나", '
        '"desc": "한 줄 설명"}\n'
        "지어낸 사실은 넣지 말고, 확실한 것만 넣으세요."
    )


def expand_node(graph, node_id, generate_fn, target=DEFAULT_TARGET,
                source="small-model", embed_fn=None, judge_fn=None,
                semantic_threshold=SEMANTIC_CANDIDATE_THRESHOLD):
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

    added, attached, rejected, semantic_attached = [], [], [], []
    semantic_candidates = []
    if items is None:
        rejected.append({"label": "", "reason": parse_error})
        items = []

    by_label = {normalize_label(n["label"]): n for n in graph["nodes"]}

    # 의미 중복 검사 준비: 기존 노드 벡터를 한 번에 얻는다.
    # embed_fn이 없거나 실패하면 라벨 일치만으로 진행하고 그 사실을 기록한다.
    semantic_check = "skipped"
    known_nodes, known_vecs = [], []
    if embed_fn is not None:
        vecs = embed_fn([node_text(n["label"], n.get("desc", ""))
                         for n in graph["nodes"]])
        if vecs and len(vecs) == len(graph["nodes"]):
            known_nodes = list(graph["nodes"])
            known_vecs = list(vecs)
            semantic_check = "ok"
        else:
            semantic_check = "failed"
    edge_keys = {(e["from"], e["to"], e["rel"]) for e in graph["edges"]}
    seen_in_batch = set()
    parent_depth = parent.get("depth", 0)

    coverage = {c: 0 for c in CATEGORIES}
    def process_items(batch):
        for item in batch:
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
            if clean.get("category") in coverage:
                coverage[clean["category"]] += 1

            existing = by_label.get(key)
            semantic_match = None
            proposal_vec = None
            if existing is None and semantic_check == "ok":
                vecs = embed_fn([node_text(clean["label"], clean["desc"])])
                if vecs:
                    proposal_vec = vecs[0]
                    best_node, best_score = None, 0.0
                    for kn, kv in zip(known_nodes, known_vecs):
                        score = cosine(vecs[0], kv)
                        if score > best_score:
                            best_node, best_score = kn, score
                    if best_node is not None and best_score >= semantic_threshold:
                        # 임베딩은 후보만 찾는다. 같은 개념인지는 판정기가 정하고,
                        # 판정기가 없으면 거의 같은 표현(0.90+)만 자동으로 붙인다.
                        if best_score >= SEMANTIC_AUTO_THRESHOLD:
                            verdict = True
                        elif judge_fn is not None:
                            verdict = parse_judge(
                                judge_fn(build_judge_prompt(clean, best_node)))
                        else:
                            verdict = None
                        semantic_candidates.append({
                            "label": clean["label"],
                            "candidate": best_node["label"],
                            "score": round(best_score, 4),
                            "verdict": ("same" if verdict is True else
                                        "different" if verdict is False
                                        else "unjudged")})
                        if verdict is True and best_node["id"] == parent["id"]:
                            rejected.append({
                                "label": clean["label"],
                                "reason": f"부모와 의미 중복 ({best_score:.3f})"})
                            continue
                        if verdict is True:
                            existing = best_node
                            semantic_match = {"label": clean["label"],
                                              "matched": best_node["label"],
                                              "score": round(best_score, 4)}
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
                    "category": clean.get("category"),
                }
                graph["nodes"].append(target_node)
                by_label[key] = target_node
                if proposal_vec is not None:
                    known_nodes.append(target_node)
                    known_vecs.append(proposal_vec)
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
                "category": clean.get("category"),
                "verified": False, "source": source,
            })
            (added if is_new else attached).append(clean["label"])
            if semantic_match is not None:
                semantic_attached.append(semantic_match)

    process_items(items)
    # 관점 커버리지 강제: 비어 있는 관점만 1회 재요청한다.
    missing_before = [c for c in CATEGORIES if coverage[c] == 0]
    retry_proposed = 0
    if missing_before:
        per_missing = max(2, target // len(CATEGORIES))
        retry_text = generate_fn(build_retry_prompt(
            graph, parent, missing_before, per_missing))
        retry_items, retry_error = parse_decomposition(retry_text)
        if retry_items is None:
            rejected.append({"label": "",
                             "reason": f"관점 재요청 실패: {retry_error}"})
        else:
            retry_proposed = len(retry_items)
            process_items(retry_items)
    missing_categories = [c for c in CATEGORIES if coverage[c] == 0]

    valid = len(added) + len(attached)
    summary = {
        "node": parent["id"], "label": parent["label"],
        "target": target, "proposed": len(items),
        "added": added, "attached_existing": attached,
        "semantic_attached": semantic_attached,
        "semantic_candidates": semantic_candidates,
        "semantic_check": semantic_check,
        "rejected": rejected,
        "category_coverage": coverage,
        "missing_categories": missing_categories,
        "retry_proposed": retry_proposed,
        "coaching_candidate": (valid < target * COACHING_RATIO
                               or bool(missing_categories)),
        "before": before, "after": graph_stats(graph),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": source,
    }
    graph.setdefault("expansion_log", []).append({
        k: summary[k] for k in
        ("date", "node", "label", "target", "proposed", "coaching_candidate",
         "source")
    } | {"added": len(added), "attached_existing": len(attached),
         "semantic_attached": semantic_attached,
         "semantic_candidates": semantic_candidates,
         "semantic_check": semantic_check,
         "category_coverage": coverage,
         "missing_categories": missing_categories,
         "retry_proposed": retry_proposed,
         "rejected": rejected,
         "nodes": summary["after"]["nodes"],
         "edges": summary["after"]["edges"],
         "max_depth": summary["after"]["max_depth"]})
    return summary


def unexpanded_nodes(graph):
    """아직 확장한 적 없는 노드를 얕은 깊이·연결 많은 순으로 정렬한다.
    expansion_log에 기록된 노드는 확장 완료로 본다."""
    expanded = {e.get("node") for e in graph.get("expansion_log", [])}
    degree = {}
    for e in graph["edges"]:
        degree[e["from"]] = degree.get(e["from"], 0) + 1
        degree[e["to"]] = degree.get(e["to"], 0) + 1
    pending = [n for n in graph["nodes"] if n["id"] not in expanded]
    pending.sort(key=lambda n: (n.get("depth", 0), -degree.get(n["id"], 0),
                                n["label"]))
    return pending


def expand_batch(graph, count, generate_fn, target=DEFAULT_TARGET,
                 source="small-model", embed_fn=None, judge_fn=None,
                 on_node=None):
    """미확장 노드 count개를 차례로 확장한다. 한 노드가 실패해도
    나머지는 계속하고, 실패는 결과에 남긴다. on_node(summary)는
    노드마다 호출돼 중간 저장을 맡을 수 있다."""
    before = graph_stats(graph)
    targets = unexpanded_nodes(graph)[:count]
    results, failures = [], []
    for node in targets:
        try:
            summary = expand_node(graph, node["id"], generate_fn,
                                  target=target, source=source,
                                  embed_fn=embed_fn, judge_fn=judge_fn)
        except Exception as exc:  # 한 노드 실패로 묶음 전체를 잃지 않는다
            failures.append({"node": node["id"], "label": node["label"],
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        results.append(summary)
        if on_node is not None:
            on_node(summary)
    added = sum(len(r["added"]) for r in results)
    attached = sum(len(r["attached_existing"]) for r in results)
    valid = added + attached
    return {
        "requested": count,
        "expanded": [r["label"] for r in results],
        "failures": failures,
        "per_node": [{
            "node": r["node"], "label": r["label"],
            "added": len(r["added"]),
            "attached_existing": len(r["attached_existing"]),
            "rejected": len(r["rejected"]),
            "category_coverage": r["category_coverage"],
            "missing_categories": r["missing_categories"],
            "retry_proposed": r["retry_proposed"],
            "coaching_candidate": r["coaching_candidate"],
            "nodes_after": r["after"]["nodes"],
            "edges_after": r["after"]["edges"],
        } for r in results],
        "total_added": added,
        "total_attached_existing": attached,
        "new_node_ratio": round(added / valid, 3) if valid else None,
        "coaching_candidates": [r["label"] for r in results
                                if r["coaching_candidate"]],
        "remaining_unexpanded": len(unexpanded_nodes(graph)),
        "before": before, "after": graph_stats(graph),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def unverified_nodes(graph):
    """모델이 만든 미검증 노드만(verified=False 명시). 씨앗 노드는
    verified 필드가 없어 검증 대상으로 세지 않는다."""
    pending = [n for n in graph["nodes"] if n.get("verified") is False
               and not n.get("quarantined")]
    pending.sort(key=lambda n: (n.get("depth", 0), n["label"]))
    return pending


def build_verify_prompt(graph, node):
    neighbors = ", ".join(neighbor_labels(graph, node)) or "(없음)"
    return (
        "다음은 지식 그래프의 개념 노드 하나다. 라벨과 설명이 사실과 맞는지, "
        "라벨과 설명이 서로 어긋나지 않는지 판정하라.\n"
        f"라벨: {node['label']}\n종류: {node.get('kind', '')}\n"
        f"설명: {node.get('desc', '')}\n연결된 개념: {neighbors}\n\n"
        "판정 기준(엄격하게 적용하라. 2026-12-14 감사에서 작은 판정기 "
        "통과분 오통과율 2/3이 측정돼 기준을 올렸다):\n"
        "- 실존하지 않는 인물·사건·용어를 지어냈으면 틀림이다.\n"
        "- 설명이 라벨과 다른 개념을 말하면 틀림이다.\n"
        "- 같은 이름의 다른 개념과 혼동했으면 틀림이다. 예: 수학적 "
        "귀납법(증명 방법)과 귀납 추론(개별 사례에서 일반화)은 다르다. "
        "설명이 어느 쪽인지 라벨과 어긋나면 틀림이다.\n"
        "- 절차·단계 설명은 순서와 대상이 실제와 어긋나면 틀림이다.\n"
        "- 설명이 연결된 개념과 모순되면 틀림이다.\n"
        "- 설명이 라벨을 되풀이하거나 너무 일반적이어서 다른 개념에도 "
        "그대로 맞으면, 이 개념을 구별해 주지 못하므로 불확실이다. "
        "다만 짧은 정의라도 핵심 구별(언제 참인지, 무엇과 다른지)을 "
        "담으면 일반적이라고 하지 마라.\n"
        "- 종류(kind) 표기가 절차·개념 등으로 어긋나는 것만으로는 "
        "틀림이 아니다. 판정 대상은 라벨과 설명의 사실 일치다. "
        "설명이 정확하다고 스스로 적으면서 종류 때문에 틀림이라 "
        "하지 마라.\n"
        "- 핵심 사실이 틀리면 틀림, 사소한 표현 차이는 맞음이다.\n"
        "- 맞음은 핵심 사실과 라벨-설명 일치가 둘 다 확실할 때만이다. "
        "조금이라도 애매하면 맞음이 아니라 불확실이다. "
        "확실히 모르면 불확실이다. 추측으로 맞음이라 하지 마라.\n"
        "형식(두 줄만):\n판정: 맞음 또는 틀림 또는 불확실\n이유: 한 문장")


def parse_verify(text):
    verdict, reason = "불확실", ""
    for line in str(text).splitlines():
        line = line.strip()
        if line.startswith("판정"):
            for word in ("맞음", "틀림", "불확실"):
                if word in line:
                    verdict = word
                    break
        elif line.startswith("이유"):
            reason = line.split(":", 1)[-1].strip()
    return verdict, reason


RISKY_KINDS = {"인물", "수학자", "철학자", "과학자", "역사"}


def is_risky(node):
    """기원 관점·인물류 노드. 작은 모델 판정만으로 확정하지 않는다."""
    return (node.get("category") == "기원"
            or node.get("kind") in RISKY_KINDS)


def verify_sample(graph, count, judge_fn, labels=None, trusted=False,
                  judge_name="small", skip_risky=False):
    """미검증 노드 표본을 사실 판정한다. 맞음만 verified로 올리고,
    틀림은 격리(quarantined)해 재사용을 막으며 오답 기록을 남긴다.
    불확실은 코칭 후보로 표시한다. labels를 주면 그 노드를 먼저 넣고
    나머지를 미검증 표본으로 채운다. skip_risky면 표본 채우기에서
    기원·인물 노드를 건너뛴다(명시한 labels는 그대로 넣는다)."""
    by_label = {n["label"]: n for n in graph["nodes"]}
    targets = [by_label[lb] for lb in (labels or []) if lb in by_label]
    for node in unverified_nodes(graph):
        if skip_risky and is_risky(node):
            continue
        if len(targets) >= count:
            break
        if node not in targets:
            targets.append(node)
    targets = targets[:count]
    before = graph_stats(graph)
    results, failures = [], []
    today = datetime.date.today().isoformat()
    for node in targets:
        try:
            verdict, reason = parse_verify(
                judge_fn(build_verify_prompt(graph, node)))
        except Exception as exc:
            failures.append({"node": node["id"], "label": node["label"],
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        # 작은 모델 자기 검증은 지어낸 인물을 실존한다고 통과시켰다
        # (2026-12-14 프랑크 플레트·피타고라스 실측). 기원 관점·인물류는
        # 큰 모델 판정(trusted) 없이는 맞음이어도 불확실로 내리고
        # 코칭 후보로 남긴다.
        if verdict == "맞음" and not trusted and is_risky(node):
            verdict = "불확실"
            reason = ("작은 모델 판정으로는 기원·인물 사실을 확정할 수 "
                      f"없음 (원판정 맞음: {reason})")
        prev = node.get("verify", {})
        node["verify"] = {"verdict": verdict, "reason": reason,
                          "date": today, "judge": judge_name,
                          "attempts": prev.get("attempts", 0) + 1}
        if verdict == "맞음":
            node["verified"] = True
            node.pop("quarantined", None)
        elif verdict == "틀림":
            node["verified"] = False
            node["quarantined"] = True
            node["wrong_note"] = {"reason": reason, "date": today}
        else:
            # 불확실은 확인 못 한 것이다. 이미 verified였던 노드를
            # 재감사해 불확실이 나오면 검증 상태를 유지하면 안 된다
            # (2026-12-14 모델 검증 단계: 큰 모델 불확실인데 verified
            # 그대로 남음). 격리는 틀림일 때만 새로 걸고, 기존 격리는
            # 맞음 판정 전까지 유지한다.
            node["verified"] = False
        results.append({"node": node["id"], "label": node["label"],
                        "verdict": verdict, "reason": reason,
                        "prev_verdict": prev.get("verdict")})
    passed = sum(1 for r in results if r["verdict"] == "맞음")
    wrong = [r["label"] for r in results if r["verdict"] == "틀림"]
    uncertain = [r["label"] for r in results if r["verdict"] == "불확실"]
    summary = {
        "judge": judge_name, "trusted": trusted,
        "requested": count, "checked": len(results), "passed": passed,
        "wrong": wrong, "uncertain": uncertain,
        "coaching_candidates": wrong + uncertain,
        "pass_rate": round(passed / len(results), 3) if results else None,
        "failures": failures, "results": results,
        "before": before, "after": graph_stats(graph),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    graph.setdefault("verification_log", []).append(
        {k: summary[k] for k in ("date", "judge", "checked", "passed",
                                 "wrong", "uncertain", "pass_rate")})
    return summary


def audit_sample_labels(passed_labels, wrong_labels, audit_rate):
    """감사 대상 선정: 통과분 중 결정적 표본(audit_rate 비율, 최소 1개)과
    격리분 전부. 라벨 해시 순이라 같은 집합이면 항상 같은 표본이 뽑힌다.
    작은 판정기가 불확실을 거의 안 내므로(2026-12-14 실측 10개 중 0개)
    불확실 승격만으로는 오통과·오격리를 못 잡는다 — 통과분·격리분
    표본 감사가 실질 승격 지표다."""
    passed_sorted = sorted(
        passed_labels,
        key=lambda lb: hashlib.sha1(lb.encode("utf-8")).hexdigest())
    if audit_rate > 0 and passed_sorted:
        k = max(1, math.ceil(len(passed_sorted) * audit_rate))
        passed_audit = passed_sorted[:k]
    else:
        passed_audit = []
    return passed_audit, list(wrong_labels)


def verify_cascade(graph, count, small_fn, big_fn=None, audit_rate=0.3):
    """검증 표본 확대: 비위험 노드 count개를 작은 모델로 먼저 판정하고,
    불확실한 것은 전부, 통과분은 결정적 표본 audit_rate 비율, 격리분은
    전부를 큰 모델로 감사한다. 감사 일치율·오통과율·오격리율을
    graph audit_log에 누적 기록한다. big_fn이 없으면 감사를 못 한
    사실을 그대로 남기고 작은 판정만으로 확정하지 않은 것으로 표시한다."""
    if not 0.0 <= audit_rate <= 1.0:
        raise ValueError(f"audit_rate는 0~1이어야 함: {audit_rate}")
    before = graph_stats(graph)
    small = verify_sample(graph, count, small_fn, skip_risky=True)
    escalated = list(small["uncertain"])
    small_verdict = {r["label"]: r["verdict"] for r in small["results"]}
    passed_labels = [lb for lb, v in small_verdict.items() if v == "맞음"]
    passed_audit, wrong_audit = audit_sample_labels(
        passed_labels, small["wrong"], audit_rate)
    audited = passed_audit + wrong_audit
    big_labels = escalated + [lb for lb in audited if lb not in escalated]
    big = None
    if big_labels and big_fn is not None:
        big = verify_sample(graph, len(big_labels), big_fn,
                            labels=big_labels, trusted=True,
                            judge_name="big")
    final_verdict = dict(small_verdict)
    pairs = []
    if big is not None:
        for r in big["results"]:
            pairs.append({"label": r["label"],
                          "small": small_verdict.get(r["label"]),
                          "big": r["verdict"],
                          "kind": ("uncertain" if r["label"] in escalated
                                   else "audit")})
            final_verdict[r["label"]] = r["verdict"]
    agreed = sum(1 for p in pairs if p["small"] == p["big"])
    audit_pairs = [p for p in pairs if p["kind"] == "audit"]
    audit_agreed = sum(1 for p in audit_pairs if p["small"] == p["big"])
    false_pass = [p["label"] for p in audit_pairs
                  if p["small"] == "맞음" and p["big"] == "틀림"]
    false_quarantine = [p["label"] for p in audit_pairs
                        if p["small"] == "틀림" and p["big"] == "맞음"]
    # 큰 모델 호출이 실패한 감사는 분모에 넣지 않는다. 시도만 하고
    # 실패한 통과분을 세면 오통과율이 0으로 잘못 보인다
    # (2026-12-14 엄격 판정 전수 감사에서 통과 감사 1건이 실패했는데
    # false_pass_rate 0.0으로 기록된 사례).
    passed_done = [p for p in audit_pairs if p["small"] == "맞음"]
    wrong_done = [p for p in audit_pairs if p["small"] == "틀림"]
    audit = {
        "audit_rate": audit_rate,
        "passed_audited": passed_audit if big is not None else [],
        "wrong_audited": wrong_audit if big is not None else [],
        "audited": len(audit_pairs),
        "agreed": audit_agreed,
        "agreement_rate": (round(audit_agreed / len(audit_pairs), 3)
                           if audit_pairs else None),
        "false_pass": false_pass,
        "false_pass_rate": (round(len(false_pass) / len(passed_done), 3)
                            if passed_done else None),
        "false_quarantine": false_quarantine,
        "skipped": (None if big is not None or not big_labels
                    else "big_fn 없음 — 감사 미실행"),
    }
    if audit_pairs:
        graph.setdefault("audit_log", []).append({
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "audit_rate": audit_rate, "audited": len(audit_pairs),
            "passed_audited": len(passed_done),
            "wrong_audited": len(wrong_done),
            "agreed": audit_agreed,
            "false_pass": false_pass,
            "false_quarantine": false_quarantine})
    log = graph.get("audit_log", [])
    cum_audited = sum(e.get("audited", 0) for e in log)
    cum_passed = sum(e.get("passed_audited", 0) for e in log)
    audit["cumulative"] = {
        "rounds": len(log), "audited": cum_audited,
        "agreed": sum(e.get("agreed", 0) for e in log),
        "agreement_rate": (round(sum(e.get("agreed", 0) for e in log)
                                 / cum_audited, 3) if cum_audited else None),
        "false_pass": sum(len(e.get("false_pass", [])) for e in log),
        "false_pass_rate": (round(
            sum(len(e.get("false_pass", [])) for e in log) / cum_passed, 3)
            if cum_passed else None),
        "false_quarantine": sum(len(e.get("false_quarantine", []))
                                for e in log),
    }
    final = {"passed": sum(1 for v in final_verdict.values()
                           if v == "맞음"),
             "wrong": [lb for lb, v in final_verdict.items()
                       if v == "틀림"],
             "uncertain": [lb for lb, v in final_verdict.items()
                           if v == "불확실"]}
    return {
        "mode": "cascade", "requested": count,
        "checked": small["checked"],
        "small": {k: small[k] for k in
                  ("judge", "checked", "passed", "wrong", "uncertain",
                   "pass_rate", "failures", "results")},
        "escalated": escalated,
        "escalation_rate": (round(len(escalated) / small["checked"], 3)
                            if small["checked"] else None),
        "audit": audit,
        "big_call_rate": (round(big["checked"] / small["checked"], 3)
                          if big is not None and small["checked"]
                          else None),
        "big": ({k: big[k] for k in
                 ("judge", "checked", "passed", "wrong", "uncertain",
                  "pass_rate", "failures", "results")}
                if big is not None else None),
        "agreement": {"compared": len(pairs), "agreed": agreed,
                      "rate": (round(agreed / len(pairs), 3)
                               if pairs else None),
                      "pairs": pairs,
                      "note": "불확실 재판정 + 통과분 표본·격리분 전부 "
                              "감사 부분집합에서 측정. 감사 안 된 통과분은 "
                              "작은 판정만으로 검증된 상태임"},
        "final": final,
        "failures": small["failures"] + (big["failures"] if big else []),
        "before": before, "after": graph_stats(graph),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def problem_nodes(graph, problem_label):
    """이 문제에 얽힌 원리 노드. problem 태그가 붙은 노드 + 씨앗
    그래프(seed가 문제와 같음)의 기존 노드 전부. 기존 노드는 태그가
    없어도 그 문제에서 자란 것이므로 문제 누적에 센다."""
    seed_matches = normalize_label(graph.get("seed", "")) == \
        normalize_label(problem_label)
    return [n for n in graph["nodes"]
            if n.get("problem") == problem_label
            or (seed_matches and "problem" not in n)]


def problem_stats(graph, problem_label, target_total=PROBLEM_TARGET):
    nodes = problem_nodes(graph, problem_label)
    understood = sum(1 for n in nodes if n.get("understood"))
    return {
        "problem": problem_label,
        "principle_nodes": len(nodes),
        "target_total": target_total,
        "remaining_to_target": max(0, target_total - len(nodes)),
        "understood_nodes": understood,
        "verified_nodes": sum(1 for n in nodes if n.get("verified") is True),
        "quarantined_nodes": sum(1 for n in nodes if n.get("quarantined")),
        "unverified_nodes": sum(1 for n in nodes
                                if n.get("verified") is False
                                and not n.get("quarantined")),
    }


def build_harvest_prompt(graph, problem_label, parent, angle, guide,
                         per_call):
    neighbors = ", ".join(neighbor_labels(graph, parent)) or "(없음)"
    return (
        f"문제 '{problem_label}'에 얽힌 원리를 대량으로 수확합니다. "
        "정답을 맞혔는지는 중요하지 않습니다. 이 문제와 아래 개념에 "
        f"얽힌 원리를 '{angle}' 각도로 {per_call}개 나열하세요.\n\n"
        f"개념: {parent['label']} (종류: {parent.get('kind', '')}, "
        f"설명: {parent.get('desc', '')})\n"
        f"각도: {angle} — {guide}\n"
        f"이미 연결된 노드(중복 금지): {neighbors}\n\n"
        "각 원리는 서로 달라야 하고, 위 개념이나 문제와 실제로 얽혀야 "
        "합니다. 일반적인 말로 때우지 말고 구체적으로 쓰세요. "
        "지어낸 인물·사건·용어는 금지입니다. 확실한 것만 쓰세요. "
        "각 원리에는 확인 방법을 같이 쓰세요: 반례·경계 조건·실행 "
        "테스트 중 하나로, 틀렸으면 어떻게 드러나는지 구체적으로 "
        "적어야 합니다. 확인 방법을 쓸 수 없는 원리는 저장하지 "
        "않고 버립니다(2026-12-14 22:03 지시).\n"
        f"출력은 한 줄에 하나씩, 정확히 {per_call}줄, 형식만:\n"
        "원리 이름(30자 이내)|종류|개념과의 관계|한 줄 설명|"
        "확인 방법(반례:/경계:/테스트: 중 하나로 시작)\n"
        "설명·번호·코드펜스·빈 줄 금지. 구분자는 | 하나만 씁니다."
    )


def parse_harvest(text):
    """TSV 수확 출력 -> 항목 목록. JSON 배열로 오면 그것도 받는다."""
    if not text:
        return [], "빈 출력"
    items, err = parse_decomposition(text)
    if items is not None:
        return items, ""
    out = []
    for line in str(text).splitlines():
        line = line.strip().strip("`").strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        label, kind, rel = parts[0], parts[1], parts[2]
        desc = parts[3]
        check_method = "|".join(parts[4:]).strip() if len(parts) > 4 else ""
        # 번호·불릿 접두 제거
        label = re.sub(r"^[-*•\d.)\s]+", "", label).strip()
        if label:
            out.append({"label": label, "kind": kind, "rel": rel,
                        "desc": desc, "check_method": check_method})
    if not out:
        return [], f"TSV/JSON 파싱 실패 ({err})"
    return out, ""


def harvest_frontier(graph):
    """수확 부모 후보: 아직 확장·수확한 적 없는 노드를 얕은 깊이·
    연결 많은 순으로. 격리 노드는 부모로 쓰지 않는다(오염 확산 방지)."""
    done = {e.get("node") for e in graph.get("expansion_log", [])}
    for entry in graph.get("harvest_log", []):
        done.update(entry.get("parents", []))
    degree = {}
    for e in graph["edges"]:
        degree[e["from"]] = degree.get(e["from"], 0) + 1
        degree[e["to"]] = degree.get(e["to"], 0) + 1
    pending = [n for n in graph["nodes"]
               if n["id"] not in done and not n.get("quarantined")]
    pending.sort(key=lambda n: (n.get("depth", 0),
                                -degree.get(n["id"], 0), n["label"]))
    return pending


def harvest_problem(graph, problem_label, generate_fn, calls=10,
                    per_call=40, target_total=PROBLEM_TARGET,
                    source="small-model-harvest", on_call=None):
    """문제 단위 원리 대량 수확 한 라운드.

    호출마다 프론티어 노드 하나 × 각도 하나(순환)로 per_call개 원리를
    받아 라벨 중복만 걸러(의미 판정은 확장을 막으므로 하지 않는다)
    미검증 노드로 붙인다. 품질은 표본 감사·응용 시험으로 따로 잰다.
    규모가 안 늘면 success=False로 기록한다. on_call(summary)는
    호출마다 불려 중간 저장을 맡을 수 있다.
    """
    before = graph_stats(graph)
    before_problem = problem_stats(graph, problem_label, target_total)
    by_label = {normalize_label(n["label"]): n for n in graph["nodes"]}
    edge_keys = {(e["from"], e["to"], e["rel"]) for e in graph["edges"]}
    frontier = harvest_frontier(graph)
    added, attached, rejected = [], [], []
    per_angle = {}
    parents, failures = [], []
    proposed_total = 0
    for i in range(calls):
        if not frontier:
            failures.append({"call": i, "error": "프론티어 노드 소진"})
            break
        parent = frontier.pop(0)
        angle, guide = HARVEST_ANGLES[i % len(HARVEST_ANGLES)]
        parents.append(parent["id"])
        try:
            text = generate_fn(build_harvest_prompt(
                graph, problem_label, parent, angle, guide, per_call))
        except Exception as exc:  # 한 호출 실패로 라운드 전체를 잃지 않는다
            failures.append({"call": i, "parent": parent["label"],
                             "angle": angle,
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        items, parse_error = parse_harvest(text)
        if parse_error:
            failures.append({"call": i, "parent": parent["label"],
                             "angle": angle, "error": parse_error})
            continue
        proposed_total += len(items)
        seen_in_call = set()
        call_added = 0
        for item in items:
            clean, reason = validate_item(item, parent["label"])
            if clean is None:
                rejected.append({"label": str(item.get("label", ""))[:30]
                                 if isinstance(item, dict) else "",
                                 "reason": reason, "angle": angle})
                continue
            key = normalize_label(clean["label"])
            if key in seen_in_call:
                rejected.append({"label": clean["label"],
                                 "reason": "호출 내 중복", "angle": angle})
                continue
            seen_in_call.add(key)
            existing = by_label.get(key)
            if existing is None and not valid_check_method(
                    clean.get("check_method")):
                rejected.append({"label": clean["label"],
                                 "reason": "확인 방법 없음",
                                 "angle": angle})
                continue
            if existing is not None:
                target_node, is_new = existing, False
                if not target_node.get("check_method") and \
                        valid_check_method(clean.get("check_method")):
                    target_node["check_method"] = clean["check_method"]
            else:
                target_node = {
                    "id": node_id_for(clean["label"]),
                    "label": clean["label"],
                    "kind": clean["kind"],
                    "desc": clean["desc"],
                    "depth": parent.get("depth", 0) + 1,
                    "verified": False,
                    "understood": False,
                    "problem": problem_label,
                    "angle": angle,
                    "category": angle,
                    "check_method": clean.get("check_method", ""),
                    "source": source,
                }
                graph["nodes"].append(target_node)
                by_label[key] = target_node
                is_new = True
            edge_key = (parent["id"], target_node["id"], clean["rel"])
            if edge_key in edge_keys:
                if is_new:  # 새 노드인데 연결이 이미 있을 수는 없지만 방어
                    pass
                rejected.append({"label": clean["label"],
                                 "reason": "이미 있는 연결", "angle": angle})
                continue
            edge_keys.add(edge_key)
            graph["edges"].append({
                "from": parent["id"], "to": target_node["id"],
                "rel": clean["rel"], "strength": 0.5,
                "category": angle, "verified": False, "source": source,
            })
            (added if is_new else attached).append(clean["label"])
            if is_new:
                call_added += 1
        per_angle[angle] = per_angle.get(angle, 0) + call_added
        if on_call is not None:
            on_call({"call": i, "parent": parent["label"], "angle": angle,
                     "added_so_far": len(added),
                     "nodes": len(graph["nodes"])})
    after = graph_stats(graph)
    after_problem = problem_stats(graph, problem_label, target_total)
    summary = {
        "problem": problem_label,
        "calls": calls, "per_call": per_call,
        "proposed": proposed_total,
        "added": len(added),
        "added_with_check_method": sum(
            1 for n in graph["nodes"]
            if n["label"] in set(added)
            and valid_check_method(n.get("check_method"))),
        "attached_existing": len(attached),
        "rejected": len(rejected),
        "rejected_reasons": dict(collections.Counter(
            r["reason"].split(":")[0] for r in rejected)),
        "rejected_sample": rejected[:20],
        "per_angle_added": per_angle,
        "parents": parents,
        "failures": failures,
        "success": len(added) > 0,
        "before": before, "after": after,
        "problem_before": before_problem,
        "problem_after": after_problem,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": source,
    }
    graph.setdefault("harvest_log", []).append({
        k: summary[k] for k in
        ("date", "problem", "calls", "per_call", "proposed", "added",
         "attached_existing", "rejected", "rejected_reasons",
         "per_angle_added", "parents",
         "failures", "success", "source")
    } | {"nodes": after["nodes"], "edges": after["edges"],
         "principle_nodes": after_problem["principle_nodes"],
         "remaining_to_target": after_problem["remaining_to_target"],
         "understood_nodes": after_problem["understood_nodes"]})
    return summary


# ---------- 이해 루프 (2026-12-14 21:19 송만종님: 수확보다 이해 먼저) ----------
# 수확된 원리에서 매번 새 이해 문제를 출제해 작은 모델이 노드 문장을
# 읽지 않고 풀고, 틀리면 큰 모델 코칭을 시냅스에 저장한 뒤 새 문제로
# 재시험한다. 이해됨은 서로 다른 새 문제 2개를 통과할 때만 붙인다
# (첫 문제 통과 시 확인 문제 1개 추가, 실패 시 코칭 후 재시험).
# 출제·채점·코칭은 큰 모델이 맡지만 푸는 것은 작은 모델이라, 첫 문제
# 통과율이 '처음 보는 문제 승격 없이 해결 비율'이다. 출제 전에 원리
# 자체가 실재하는지 큰 모델이 판정해 지어낸 이름·무의미한 노드는
# 격리한다(수확 품질 감사를 겸한다). 기원·인물류는 출제 대상에서 뺀다.
UNDERSTAND_ANGLES = ["왜 되는지", "전제", "반례·경계", "다른 표현",
                     "노드에 없는 조합", "변형 적용"]
UNDERSTAND_GROUP_ORDER = ["절차 단계", "반례", "역문제", "왜 되는지",
                          "전제", "다른 분야 적용", "변형", "경계",
                          "흔한 오해"]


def _parse_json_obj(text):
    # 큰 모델 응답 살리기 (2026-12-15 이해 17라운드: 재시도 1회에도
    # 출제 JSON이 깨져 재시험 자체가 무산). 첫 균형 잡힌 객체만
    # 떼어내고(뒤 설명의 중괄호 무시), 후행 쉼표·스마트 따옴표를
    # 고쳐 한 번 더 읽는다.
    if not text:
        return None
    text = str(text)
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc, end = 0, False, False, -1
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end <= start:
        return None
    chunk = text[start:end + 1]
    for cand in (chunk,
                 re.sub(r",\s*([}\]])", r"\1",
                        chunk.replace("“", '"').replace("”", '"'))):
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def build_question_prompt(problem_label, node, angle, avoid_questions):
    # 이미 낸 문제가 쌓이면 프롬프트가 길어져 큰 모델 추론 토큰이
    # 한도를 먹는 사례 확인(2026-12-14 이해 6라운드, 논리 게이트
    # 조합 출제가 finish_reason=length로 빈 응답). 최근 3개만
    # 잘라서 보여준다. 같은 문제 판정은 코드가 전체 목록으로 한다.
    avoid = "\n".join(f"- {str(q)[:120]}"
                      for q in avoid_questions[-3:]) or "(없음)"
    return (
        "이해 문제 출제입니다. 먼저 아래 원리 노드가 실재하는 원리인지 "
        "판정하세요. 지어낸 인물·용어, 뜻이 없는 이름 나열, 문제와 "
        "무관한 일반론이면 valid=false로 하고 이유는 한 줄로 쓰세요. "
        "노드 설명이 틀렸어도 이름이 실재하는 원리면 valid=true로 하고 "
        "desc_correct=false로 표시하되, corrected_desc에 올바른 설명을 "
        "한 문장으로 반드시 쓰세요. 설명이 틀린 채로 이해됨 표시가 "
        "붙는 것을 막기 위해 정정 설명이 없으면 이해됨을 붙이지 "
        "않습니다(2026-12-14 이해 11라운드 소수 노드 실측)."
        + (" 이 원리는 이미 유효 판정을 받아 문제를 낸 적이 있으니 "
           "valid=false로 뒤집지 말고 문제 출제에 집중하세요"
           "(2026-12-14 이해 7라운드에서 확인 문제 출제가 유효 "
           "원리를 무효로 뒤집어 라운드가 실패한 사례 확인)."
           if avoid_questions else "")
        + "\n"
        f"문제: {problem_label}\n원리 이름: {node['label']}\n"
        f"노드 설명: {node.get('desc', '')}\n\n"
        "valid=true면 이해 문제를 1개 출제하세요. 조건: "
        f"'{angle}' 각도, 정의를 외워 읊는 문제가 아니라 원리를 새 "
        "숫자·상황·조합에 적용해야 풀리는 문제, 노드 설명 문장을 "
        "그대로 옮기면 답이 되지 않는 문제, 계산 법칙·공식을 문제 "
        "안에 다 주고 숫자만 대입하면 풀리는 문제는 금지(2026-12-14 "
        "첫 이해 라운드에서 공식 대입만으로 통과한 사례 확인), "
        "채점 핵심에는 원리의 왜·전제·경계 중 하나를 설명해야 하는 "
        "항목을 최소 1개 포함할 것, 원리를 확인할 방법"
        "(반례·경계 조건·실행 테스트 중 하나, 틀렸으면 어떻게 "
        "드러나는지 구체적으로)을 check_method에 쓸 것 — 구체적 "
        "확인 방법을 쓸 수 없으면 valid=false로 할 것"
        "(2026-12-14 22:03 지시), 문제 안에 정답을 넣지 "
        "않을 것, 한국어로 자족적으로 쓸 것. 아래 이미 낸 문제와 "
        "겹치면 안 되고, 숫자·이름만 바꾼 같은 구조도 안 됩니다. "
        "이미 낸 문제가 있으면 소재와 형식(주장 반박·계산·사례 "
        "판단·반례 찾기 등)까지 다르게 출제하세요(2026-12-14 "
        "이해 2라운드에서 재시험이 첫 문제와 같은 주장 반박형으로 "
        f"나온 사례 확인).\n이미 낸 문제:\n{avoid}\n\n"
        "출력은 JSON 객체 하나만, 설명 없이 짧게:\n"
        '{"valid": true, "desc_correct": true, '
        '"corrected_desc": "desc_correct=false일 때만 올바른 설명", '
        '"question": "문제", '
        '"rubric": ["채점 핵심 1", "채점 핵심 2"], '
        '"check_method": "반례: 구체적 확인 방법", '
        '"answer_key": "정답 요지"}\n'
        '무효면 {"valid": false, "reason": "이유"}만 출력하세요.'
    )


def build_answer_prompt(question, coaching_text=None,
                        table_required=False):
    parts = []
    if coaching_text:
        parts.append("관련 시냅스(이전 코칭 기록):\n" + coaching_text)
    # 15라운드 실측: 핵심 결론은 맞았으나 숫자 예시 계산 실수,
    # 표 행 반복으로 답이 잘려 요구 항목 누락, 문제에 없는 언어
    # 규칙 단정으로 틀렸다. 이해가 아닌 답안 형식에서 새는 것을 막는다.
    # 34라운드 실측: 모달 논리·물리 힘 합성 둘 다 첫 문제 통과 후
    # 확인·재시험에서 최종 결론은 맞았으나 탐색 과정의 틀린 중간
    # 주장(등가 관계 필요, 임의의 각도에서 초과 등)을 답에 남겨
    # 엄격 채점(틀린 주장 섞이면 틀림)에서 떨어졌다.
    guard = ("답안 규칙: 표는 최대 6행이고 같은 행을 반복하지 "
             "마세요. 숫자 예시는 식을 그대로 써서 계산하고 결론 "
             "숫자와 대조하세요. 문제에 없는 언어·도구별 규칙을 "
             "단정하지 마세요. 문제가 요구한 항목을 세어 빠짐없이 "
             "답하고, 요구 항목이 여럿이면 각각 구분해 쓰세요. "
             "탐색 과정·자기수정 흔적·확신 없는 중간 주장은 답에 "
             "남기지 말고 검증된 문장만 쓰세요. '반드시·항상·임의의' "
             "같은 전칭 주장은 경계값(0도·180도·등호 성립 지점 등)을 "
             "직접 대입해 확인한 뒤에만 쓰세요.")
    if table_required:
        # 코칭을 반복해도 틀리는 노드(논리 게이트 조합 코칭 3회·
        # 재시험 3연속 실패 실측)는 암산을 금지하고 표 절차를 강제한다.
        parts.append(
            "다음 문제를 푸세요. 반드시 표를 먼저 채우세요: 열은 "
            "단계|입력값|중간값|판정, 한 행에는 연산·판단 하나만 "
            "적고, 표 밖에서 암산하지 마세요. 결론은 표의 마지막 "
            "행에서만 내고 마지막 줄에 '정답:'으로 쓰세요. "
            + guard + "\n\n문제: " + question)
    else:
        parts.append(
            "다음 문제를 푸세요. 중간 과정을 표나 단계로 짧게 적고, "
            "마지막 줄에 '정답:'으로 결론을 쓰세요. "
            + guard + "\n\n문제: " + question)
    return "\n\n".join(parts)


def build_grade_prompt(question, rubric, answer_key, answer):
    points = "\n".join(f"- {p}" for p in rubric)
    return (
        "이해 답 채점입니다. 엄격하게 판정하세요. 채점 핵심을 모두 "
        "충족하고 틀린 주장이 없을 때만 맞음입니다. 핵심이 빠졌거나 "
        "틀린 주장이 섞이면 틀림, 답이 모호해 판단할 수 없으면 "
        "불확실입니다.\n\n"
        f"문제: {question}\n채점 핵심:\n{points}\n"
        f"정답 요지: {answer_key}\n\n학생 답:\n{answer}\n\n"
        '출력은 JSON 객체 하나만: {"verdict": "맞음|틀림|불확실", '
        '"reason": "한 줄 이유"}'
    )


def build_coaching_prompt(problem_label, node, question, rubric,
                          answer, grade_reason, coaching_round=1):
    points = "\n".join(f"- {p}" for p in rubric)
    table_rule = ""
    if coaching_round >= 2:
        # 같은 방식 코칭 반복으로 안 되는 노드는 방법 변경:
        # 표 절차를 코칭 자체에 박아 재시험 풀이까지 강제한다.
        table_rule = (
            " 이번이 반복 코칭이므로 설명을 반복하지 말고 표 절차로 "
            "가르치세요: 5) 단계별 유도는 열이 단계|입력값|중간값|판정인 "
            "표로 쓰고 한 행에 연산·판단 하나만 넣으세요. 문제와 다른 "
            "숫자·상황으로 표를 채운 작은 예를 1개 보여주고, 재시험에서는 "
            "표 없이 결론 내지 말라고 명시하세요.")
    return (
        "원리 코칭입니다. 정답만 알려주지 말고 원리를 가르치세요. "
        "아래 순서로 한국어로 간결하게 쓰세요: 1) 왜 틀렸는지 "
        "2) 원리의 정확한 정의 3) 흔한 오해 4) 예시와 반례 "
        "5) 단계별 유도 6) 확인 방법(반례·경계·실행 테스트 중 "
        "하나로, 틀렸으면 어떻게 드러나는지). 노드 설명이 틀렸으면 "
        "올바른 내용으로 바로잡으세요." + table_rule + "\n\n"
        f"문제 맥락: {problem_label}\n원리 이름: {node['label']}\n"
        f"노드 설명: {node.get('desc', '')}\n"
        f"노드 확인 방법: {node.get('check_method', '(없음)')}\n"
        f"이해 문제: {question}\n채점 핵심:\n{points}\n"
        f"학생 답: {answer}\n채점 이유: {grade_reason}"
    )


def _flag_wrong_desc_from_log(graph):
    """과거 understanding_log에서 desc_correct=false였는데 정정 없이
    이해됨이 붙은 노드(2026-12-14 소수)를 수리 후보로 표시한다.
    이미 정정한 노드(desc_corrected)는 다시 표시하지 않는다."""
    by_label = {n["label"]: n for n in graph["nodes"]}
    for entry in graph.get("understanding_log", []):
        for d in entry.get("details", []):
            node = by_label.get(d.get("label"))
            if (node is not None and d.get("desc_correct") is False
                    and not node.get("desc_corrected")):
                node["desc_correct"] = False


def _apply_desc_correction(node, qobj, detail):
    """출제 판정이 설명 오류(desc_correct=false)면 corrected_desc로
    노드 설명을 교체하고 옛 설명을 이력에 남긴다. 정정 설명이 없으면
    False를 돌려 이해됨 표시를 막는다."""
    if qobj.get("desc_correct") is not False:
        if qobj.get("desc_correct") is True:
            node["desc_correct"] = True
        return True
    corrected = str(qobj.get("corrected_desc") or "").strip()
    if corrected and corrected != str(node.get("desc", "")).strip():
        node.setdefault("desc_history", []).append({
            "old_desc": node.get("desc", ""),
            "new_desc": corrected[:300],
            "date": datetime.datetime.now().isoformat(timespec="seconds")})
        node["desc"] = corrected[:300]
        node["desc_correct"] = True
        node["desc_corrected"] = True
        detail["desc_corrected"] = True
        detail["corrected_desc"] = node["desc"]
        return True
    node["desc_correct"] = False
    detail["desc_correction_missing"] = True
    return False


def understand_candidates(graph, problem_label, count):
    """코칭 받고도 실패해 남은 노드를 먼저 재시험하고, 그다음 각도
    그룹을 돌아가며 연결 많은 새 노드를 고른다. 이해됨·격리·기원류 제외.
    실패 노드를 attempts 정렬로 뒤로 미루면 코칭이 방치된다
    (2026-12-14 이해 4라운드 실측: 논리 게이트 조합·XOR 적용)."""
    degree = {}
    for e in graph["edges"]:
        degree[e["from"]] = degree.get(e["from"], 0) + 1
        degree[e["to"]] = degree.get(e["to"], 0) + 1
    _flag_wrong_desc_from_log(graph)
    pending, groups, repair, verified_pool = [], {}, [], []
    for n in problem_nodes(graph, problem_label):
        if n.get("quarantined"):
            continue
        if n.get("understood"):
            # 이해됨이어도 설명이 틀린 채면 수리 후보로 먼저 뽑는다.
            if n.get("desc_correct") is False:
                repair.append(n)
            continue
        hist = n.get("understanding", {}).get("history", [])
        if hist:
            # 이미 문제를 풀어봤지만 이해됨이 아닌 노드 = 재시험 대기.
            # 각도가 없어도(씨앗 노드) 방치하지 않는다.
            last_date = hist[-1].get("date", "")
            pending.append((last_date, -degree.get(n["id"], 0),
                            n["label"], n))
            continue
        # 검증 통과 노드는 각도가 그룹 순서에 없어도 먼저 뽑는다.
        # 2026-12-15 21라운드 실측: 미검증 수확 노드 6개가 전부
        # 무효 격리됐는데 검증 노드 36개는 각도 조건에 걸려
        # 후보에 아예 못 들어갔다.
        if n.get("verified"):
            verified_pool.append((-degree.get(n["id"], 0),
                                  n["label"], n))
            continue
        angle = n.get("angle") or n.get("category") or ""
        if angle not in UNDERSTAND_GROUP_ORDER:
            continue
        groups.setdefault(angle, []).append((-degree.get(n["id"], 0),
                                              n["label"], n))
    pending.sort(key=lambda t: t[:3])
    # 코칭 4회 이상 받고도 못 통과한 노드는 막힌 노드로 보고 새 원리
    # 뒤로 미룬다. 같은 코칭 반복으로는 안 되며(2026-12-14 비모순적
    # 공리 집합 코칭 6회·계속 실패) 후보 앞자리를 차지하면 이해가
    # 늘지 않는다. 새 원리가 없을 때만 다시 뽑는다.
    stuck = [t[3] for t in pending
             if len(t[3].get("coaching_notes", [])) >= 4]
    # 수리 후보는 라운드당 1개만 넣어 새 원리 이해가 멈추지 않게 한다.
    picked = repair[:1]
    picked += [t[3] for t in pending
               if len(t[3].get("coaching_notes", [])) < 4]
    picked = picked[:count]
    verified_pool.sort(key=lambda t: t[:2])
    for _, _, node in verified_pool:
        if len(picked) >= count:
            break
        picked.append(node)
    for angle in groups:
        groups[angle].sort(key=lambda t: t[:2])
    while len(picked) < count:
        progressed = False
        for angle in UNDERSTAND_GROUP_ORDER:
            if groups.get(angle) and len(picked) < count:
                picked.append(groups[angle].pop(0)[2])
                progressed = True
        if not progressed:
            break
    for node in stuck:
        if len(picked) >= count:
            break
        picked.append(node)
    return picked


def understand_round(graph, problem_label, count, small_fn, big_fn,
                     on_node=None):
    """이해 루프 한 라운드. 지표: 첫 문제 통과율(승격 없이 해결),
    코칭 횟수, 재시험 통과율, 이해된 원리 수 변화."""
    before = problem_stats(graph, problem_label)
    details, failures = [], []
    big_calls = 0

    def big(prompt):
        nonlocal big_calls
        big_calls += 1
        try:
            return big_fn(prompt)
        except RuntimeError as exc:
            if "finish_reason=length" not in str(exc):
                raise
            # 한도 재시도(4096→8192)까지 비면 추론을 줄인 짧은
            # 출력으로 한 번 더 시도한다. 그래도 비면 실패로 남긴다.
            big_calls += 1
            return big_fn(prompt + "\n\n주의: 이전 응답이 길이 제한으로 "
                          "비었습니다. 추론을 최소화하고 요구한 형식"
                          "으로만 짧게 출력하세요.")

    def big_json(prompt, what):
        # 큰 모델 응답이 JSON으로 안 읽히면(8라운드 비모순적 공리
        # 집합 출제 실측) 형식만 강조해 재시도한다. 17라운드에서
        # 재시도 1회에도 깨져 재시험이 무산돼 최대 2회로 늘렸다.
        obj = _parse_json_obj(big(prompt))
        for _ in range(2):
            if obj is not None:
                break
            obj = _parse_json_obj(big(
                prompt + "\n\n주의: 이전 응답을 JSON으로 읽지 "
                "못했습니다. 설명 없이 요구한 JSON 객체 하나만 "
                "출력하세요. 문자열 안에 줄바꿈·따옴표를 넣지 "
                "마세요."))
        if obj is None:
            raise RuntimeError(f"{what} JSON 파싱 실패")
        return obj

    def ask_question(node, angle, avoid):
        return big_json(build_question_prompt(
            problem_label, node, angle, avoid), "출제")

    def solve_and_grade(node, qobj, coaching_text=None):
        table_required = bool(coaching_text) and len(
            node.get("coaching_notes", [])) >= 2
        answer = small_fn(build_answer_prompt(
            qobj["question"], coaching_text,
            table_required=table_required))
        grade = big_json(build_grade_prompt(
            qobj["question"], qobj.get("rubric", []),
            qobj.get("answer_key", ""), answer), "채점")
        if grade.get("verdict") not in ("맞음", "틀림", "불확실"):
            raise RuntimeError("채점 JSON 파싱 실패")
        return answer, grade, table_required

    def coach(node, qobj, answer, grade):
        coaching_round = len(node.get("coaching_notes", [])) + 1
        text = big(build_coaching_prompt(
            problem_label, node, qobj["question"],
            qobj.get("rubric", []), answer,
            grade.get("reason", ""),
            coaching_round=coaching_round)).strip()
        if not text:
            raise RuntimeError("코칭 빈 응답")
        node.setdefault("coaching_notes", []).append({
            "text": text[:4000],
            "question": qobj["question"],
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "coaching_round": coaching_round,
            "table_forced": coaching_round >= 2})
        return text, coaching_round

    def all_coaching(node):
        # 가장 최근 코칭 1건만 꺼내 준다. 코칭을 전부 쌓아 주면
        # 노트 자체가 방해가 된다(2026-12-15 이해 31라운드:
        # 디지털 회로 설계 코칭 누적 4건·로마 숫자 I 2건을 전부
        # 넣고도 재시험 0/5, 이해된 원리 33 유지로 실패.
        # 노트만 준 평가가 맨몸보다 낮았던 실측과도 같은 방향).
        # 옛 코칭은 coaching_notes에 그대로 남아 기록은 잃지 않는다.
        texts = [c.get("text", "") for c in node.get("coaching_notes", [])
                 if c.get("text")]
        return texts[-1] if texts else None

    # 무효 격리·실패로 라운드가 통째로 비는 것을 막는다
    # (2026-12-15 20라운드: 원리 2개 모두 무효 격리, 이해 19 유지).
    # 무효 판정은 큰 모델 호출 1회로 끝나 싸므로, 유효 원리가
    # count개 찰 때까지 대체 후보를 뽑되 총 시도는 count*3으로
    # 묶어 라운드 시간 제한(원리 2개)을 지킨다.
    for node in understand_candidates(graph, problem_label, count * 3):
        hist = node.setdefault("understanding", {}).setdefault("history", [])
        avoid = [h["question"] for h in hist if h.get("question")]
        base = len(hist)
        returning = base > 0
        detail = {"label": node["label"], "angle": node.get("angle", ""),
                  "returning": returning,
                  "prior_coaching": len(node.get("coaching_notes", [])),
                  "coaching_events": 0, "retest_verdicts": []}
        try:
            coaching_text = all_coaching(node)
            if returning and not coaching_text:
                # 확인 문제 실패 후 코칭 없이 남은 노드(XOR 실측)는
                # 마지막 실패를 근거로 코칭부터 저장하고 재시험한다.
                last_fail = next((h for h in reversed(hist)
                                  if h.get("verdict") != "맞음"), None)
                if last_fail is not None:
                    _text, _round = coach(
                        node,
                        {"question": last_fail.get("question", ""),
                         "rubric": ["원리의 왜·전제·경계 설명"]},
                        last_fail.get("answer", ""),
                        {"reason": last_fail.get("reason", "")})
                    if _round >= 2:
                        detail["table_coaching"] = True
                    detail["coaching_events"] += 1
                    detail["coached"] = True
                    detail["pre_coached"] = True
                    coaching_text = all_coaching(node)
            phase = "retest" if returning else "first"
            asked = 0
            # 노드당 새 문제 최대 3개: 첫 실패→코칭→재시험 실패→
            # 2차 코칭→또 다른 새 문제까지 한 라운드에서 잇는다.
            while asked < 3:
                qobj = ask_question(
                    node, UNDERSTAND_ANGLES[(base + asked)
                                            % len(UNDERSTAND_ANGLES)],
                    avoid)
                # 이미 유효 판정된 원리를 확인·재시험 출제가 무효로
                # 뒤집으면(7라운드 실측) 소재를 바꿔 최대 2회 재출제
                # 하고, 그래도 무효면 실패가 아니라 다음 라운드
                # 보류로 남긴다. 첫 문제 통과 기록은 history에 남는다.
                invalid_retries = 0
                while (not qobj.get("valid")
                       and not (asked == 0 and not returning)
                       and invalid_retries < 2):
                    invalid_retries += 1
                    detail["question_invalid_retries"] = \
                        detail.get("question_invalid_retries", 0) + 1
                    qobj = ask_question(
                        node,
                        UNDERSTAND_ANGLES[(base + asked + invalid_retries)
                                          % len(UNDERSTAND_ANGLES)],
                        avoid)
                if not qobj.get("valid"):
                    if asked == 0 and not returning:
                        node["quarantined"] = True
                        node["understanding"]["invalid_reason"] = \
                            qobj.get("reason", "")
                        detail.update(
                            {"valid": False,
                             "invalid_reason": qobj.get("reason", "")})
                        break
                    detail["question_invalid_deferred"] = True
                    break
                if not qobj.get("question"):
                    raise RuntimeError("출제 문제 없음")
                if normalize_label(qobj["question"]) in {
                        normalize_label(q) for q in avoid}:
                    raise RuntimeError("새 문제가 이전 문제와 같음")
                detail["valid"] = True
                detail["desc_correct"] = qobj.get("desc_correct")
                desc_ok = _apply_desc_correction(node, qobj, detail)
                if valid_check_method(qobj.get("check_method")):
                    if not node.get("check_method"):
                        detail["check_method_stored"] = True
                    node["check_method"] = str(
                        qobj["check_method"]).strip()[:500]
                    detail["check_method"] = node["check_method"]
                answer, grade, table_used = solve_and_grade(
                    node, qobj,
                    coaching_text if phase == "retest" else None)
                if table_used:
                    detail["table_required"] = True
                hist.append({"question": qobj["question"],
                             "answer": answer[:2000],
                             "verdict": grade["verdict"],
                             "reason": grade.get("reason", ""),
                             "phase": phase,
                             "date": datetime.datetime.now().isoformat(
                                 timespec="seconds")})
                avoid.append(qobj["question"])
                asked += 1
                if phase == "first":
                    detail["first_verdict"] = grade["verdict"]
                elif phase == "confirm":
                    detail["confirm_verdict"] = grade["verdict"]
                else:
                    detail["retest_verdicts"].append(grade["verdict"])
                    detail["retest_verdict"] = grade["verdict"]
                if grade["verdict"] == "맞음":
                    if phase == "first":
                        # 서로 다른 새 문제 2개 통과해야 이해됨이다.
                        phase = "confirm"
                        continue
                    if not desc_ok:
                        # 설명이 틀린 채 정정도 없으면 문제를 풀어도
                        # 이해됨을 붙이지 않는다. 이미 붙어 있던
                        # 수리 후보는 표시를 풀어 다음 라운드에 다시
                        # 정정 기회를 준다.
                        node["understood"] = False
                        detail["understood_blocked_desc"] = True
                        break
                    node["understood"] = True
                    break
                if asked >= 3:
                    break
                # 틀리면 코칭(재시험 실패면 2차 코칭)을 시냅스에
                # 저장하고 또 다른 새 문제로 재시험한다.
                _text, _round = coach(node, qobj, answer, grade)
                if _round >= 2:
                    detail["table_coaching"] = True
                detail["coaching_events"] += 1
                detail["coached"] = True
                coaching_text = all_coaching(node)
                phase = "retest"
            detail["understood"] = bool(node.get("understood"))
        except Exception as exc:  # 한 노드 실패로 라운드를 잃지 않는다
            failures.append({"label": node["label"],
                             "error": f"{type(exc).__name__}: {exc}"})
            detail["error"] = failures[-1]["error"]
        details.append(detail)
        if on_node is not None:
            on_node(detail)
        if sum(1 for d in details if d.get("valid")) >= count:
            break

    after = problem_stats(graph, problem_label)
    valid = [d for d in details if d.get("valid")]
    first_attempted = [d for d in valid if "first_verdict" in d]
    first_pass = sum(1 for d in first_attempted
                     if d["first_verdict"] == "맞음")
    retest_verdicts = [v for d in valid
                       for v in d.get("retest_verdicts", [])]
    retest_pass = sum(1 for v in retest_verdicts if v == "맞음")
    summary = {
        "problem": problem_label, "attempted": len(details),
        "refill_attempts": max(0, len(details) - count),
        "valid": len(valid),
        "invalid_quarantined": sum(1 for d in details
                                   if d.get("valid") is False),
        "first_attempted": len(first_attempted),
        "first_pass": first_pass,
        "first_pass_rate": (round(first_pass / len(first_attempted), 3)
                            if first_attempted else None),
        "coaching_count": sum(d.get("coaching_events", 0) for d in valid),
        "check_methods_stored": sum(
            1 for d in valid if d.get("check_method_stored")),
        "desc_corrections": sum(
            1 for d in valid if d.get("desc_corrected")),
        "table_coaching_nodes": sum(
            1 for d in valid if d.get("table_coaching")
            or d.get("table_required")),
        "retest_attempted": len(retest_verdicts),
        "retest_pass": retest_pass,
        "retest_pass_rate": (round(retest_pass / len(retest_verdicts), 3)
                             if retest_verdicts else None),
        "understood_before": before["understood_nodes"],
        "understood_after": after["understood_nodes"],
        "big_calls": big_calls, "failures": failures, "details": details,
        "problem_after": after,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    graph.setdefault("understanding_log", []).append({
        k: summary[k] for k in
        ("date", "problem", "attempted", "refill_attempts", "valid",
         "invalid_quarantined",
         "first_attempted", "first_pass", "first_pass_rate",
         "coaching_count", "check_methods_stored", "desc_corrections",
         "table_coaching_nodes",
         "retest_attempted", "retest_pass", "retest_pass_rate",
         "understood_before", "understood_after", "big_calls",
         "failures", "details")})
    return summary


def _understand_answer_fn(prompt):
    import cache_agent
    cache_agent.ensure_ollama()
    text, _tok_s, _tokens = cache_agent._generate_prompt(
        prompt, temperature=0.2, num_predict=768)
    return text


def _harvest_generate(prompt):
    import cache_agent
    cache_agent.ensure_ollama()
    text, _tok_s, _tokens = cache_agent._generate_prompt(
        prompt, temperature=0.4, num_predict=3072)
    return text


def _small_model_generate(prompt):
    import cache_agent
    cache_agent.ensure_ollama()
    text, _tok_s, _tokens = cache_agent._generate_prompt(
        prompt, temperature=0.3, num_predict=1536)
    return text


def _embed_fn(texts):
    import cache_agent
    cache_agent.ensure_ollama()
    return cache_agent.embed_texts(texts)


def _verify_fn(prompt):
    import cache_agent
    cache_agent.ensure_ollama()
    text, _tok_s, _tokens = cache_agent._generate_prompt(
        prompt, temperature=0, num_predict=192)
    return text


def _big_verify_fn(prompt):
    """큰 모델(네모트론 등) 판정. 승격 경로가 꺼져 있으면 예외를 내
    작은 모델 판정으로 조용히 대체하지 않는다."""
    import cache_agent
    if cache_agent.big_provider() == "off":
        raise RuntimeError("큰 모델 승격 경로가 꺼져 있음 (provider=off)")
    # 엄격 판정 프롬프트에서 추론 토큰이 2048을 다 먹어 3건이
    # finish_reason=length로 실패했고(2026-12-14), 한도 4096에서도
    # 모델 검증 단계 1건이 같은 이유로 실패했다. length 빈 응답이면
    # 한도를 8192로 올려 1회만 재시도한다. 다른 실패는 그대로 올린다.
    try:
        answer, _provider, _model = cache_agent.big_generate(
            prompt, max_tokens=4096)
    except RuntimeError as exc:
        if "finish_reason=length" not in str(exc):
            raise
        answer, _provider, _model = cache_agent.big_generate(
            prompt, max_tokens=8192)
    return answer


def _judge_fn(prompt):
    import cache_agent
    cache_agent.ensure_ollama()
    text, _tok_s, _tokens = cache_agent._generate_prompt(
        prompt, temperature=0, num_predict=16)
    return text


def main(argv=None):
    tokens = list(sys.argv[1:] if argv is None else argv)
    mutating = (any(t in MUTATING_COMMANDS for t in tokens)
                and "--dry-run" not in tokens)
    if mutating:
        ok, holder = acquire_lock()
        if not ok:
            print(json.dumps(
                {"error": "다른 synapse 실행이 그래프를 쓰는 중이라 "
                          "시작하지 않음 (동시 실행 시 로그가 덮인다)",
                 "lock_holder": holder}, ensure_ascii=False))
            return 2
    try:
        return _main_inner(argv)
    finally:
        if mutating:
            release_lock()


def _main_inner(argv=None):
    parser = argparse.ArgumentParser(description="시냅스 자동 대량 확장기")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_expand = sub.add_parser("expand", help="노드 하나를 분해해 붙인다")
    p_expand.add_argument("node_id")
    p_expand.add_argument("--target", type=int, default=DEFAULT_TARGET)
    p_expand.add_argument("--dry-run", action="store_true",
                          help="저장하지 않고 결과만 본다")
    p_expand.add_argument("--no-semantic", action="store_true",
                          help="임베딩 의미 중복 검사를 끈다")
    p_batch = sub.add_parser("expand-batch",
                             help="미확장 노드 N개를 차례로 확장한다")
    p_batch.add_argument("--count", type=int, default=5)
    p_batch.add_argument("--target", type=int, default=DEFAULT_TARGET)
    p_batch.add_argument("--dry-run", action="store_true",
                         help="저장하지 않고 결과만 본다")
    p_batch.add_argument("--no-semantic", action="store_true",
                         help="임베딩 의미 중복 검사를 끈다")
    p_verify = sub.add_parser(
        "verify-sample", help="미검증 노드 표본을 사실 판정한다")
    p_verify.add_argument("--count", type=int, default=5)
    p_verify.add_argument("--labels", default="",
                          help="쉼표로 구분한 우선 검증 라벨")
    p_verify.add_argument("--dry-run", action="store_true",
                          help="저장하지 않고 결과만 본다")
    p_verify.add_argument("--big", action="store_true",
                          help="큰 모델로 판정한다 (기원·인물 노드 확정 가능)")
    p_verify.add_argument("--skip-risky", action="store_true",
                          help="표본에서 기원·인물 노드를 건너뛴다")
    p_verify.add_argument("--cascade", action="store_true",
                          help="비위험 노드를 작은 모델로 판정하고 "
                               "불확실 전부+통과분 표본+격리분 전부를 "
                               "큰 모델로 감사한다")
    p_verify.add_argument("--audit-rate", type=float, default=0.3,
                          help="통과분 중 큰 모델 감사 표본 비율 (기본 0.3)")
    p_harvest = sub.add_parser(
        "harvest", help="문제 단위 원리 대량 수확 (각도 10종 순환)")
    p_harvest.add_argument("--problem", default="1+1=2")
    p_harvest.add_argument("--calls", type=int, default=10)
    p_harvest.add_argument("--per-call", type=int, default=40)
    p_harvest.add_argument("--target-total", type=int,
                           default=PROBLEM_TARGET)
    p_harvest.add_argument("--dry-run", action="store_true",
                           help="저장하지 않고 결과만 본다")
    p_understand = sub.add_parser(
        "understand", help="수확 원리 이해 루프 (출제→풀이→코칭→재시험)")
    p_understand.add_argument("--problem", default="1+1=2")
    p_understand.add_argument("--count", type=int, default=6)
    p_understand.add_argument("--dry-run", action="store_true",
                              help="저장하지 않고 결과만 본다")
    sub.add_parser("stats", help="노드·연결 수와 확장 기록")
    p_dup = sub.add_parser("dup-scan", help="뜻이 겹치는 기존 노드 쌍을 찾는다")
    p_dup.add_argument("--top", type=int, default=20)
    args = parser.parse_args(argv)

    graph = load_graph()
    if args.cmd == "dup-scan":
        pairs = dup_scan(graph, _embed_fn, top=args.top)
        if pairs is None:
            print(json.dumps({"error": "임베딩 실패"}, ensure_ascii=False))
            return 1
        for pair in pairs:
            print(json.dumps(pair, ensure_ascii=False))
        return 0
    if args.cmd == "stats":
        print(json.dumps(graph_stats(graph), ensure_ascii=False))
        print(json.dumps(problem_stats(graph, graph.get("seed", "1+1=2")),
                         ensure_ascii=False))
        for entry in graph.get("harvest_log", []):
            print(json.dumps(entry, ensure_ascii=False))
        for entry in graph.get("expansion_log", []):
            print(json.dumps(entry, ensure_ascii=False))
        return 0

    if args.cmd == "harvest":
        # 호출마다 저장해 중간에 끊겨도 수확한 만큼은 남긴다.
        save = (lambda _s: None) if args.dry_run else \
            (lambda _s: save_graph(graph))
        result = harvest_problem(
            graph, args.problem, _harvest_generate, calls=args.calls,
            per_call=args.per_call, target_total=args.target_total,
            on_call=save)
        if not args.dry_run:
            save_graph(graph)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0 if result["success"] else 1

    if args.cmd == "understand":
        import cache_agent
        if cache_agent.big_provider() == "off":
            print(json.dumps(
                {"error": "큰 모델 승격 경로가 꺼져 있음 (provider=off)"},
                ensure_ascii=False))
            return 1
        save = (lambda _s: None) if args.dry_run else \
            (lambda _s: save_graph(graph))
        result = understand_round(graph, args.problem, args.count,
                                  _understand_answer_fn, _big_verify_fn,
                                  on_node=save)
        if not args.dry_run:
            save_graph(graph)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0 if not result["failures"] else 1

    if args.cmd == "verify-sample":
        labels = [s.strip() for s in args.labels.split(",") if s.strip()]
        if args.big or args.cascade:
            import cache_agent
            if cache_agent.big_provider() == "off":
                print(json.dumps(
                    {"error": "큰 모델 승격 경로가 꺼져 있음 (provider=off)"},
                    ensure_ascii=False))
                return 1
        if args.cascade:
            result = verify_cascade(graph, args.count, _verify_fn,
                                    _big_verify_fn,
                                    audit_rate=args.audit_rate)
        else:
            result = verify_sample(
                graph, args.count,
                _big_verify_fn if args.big else _verify_fn,
                labels=labels, trusted=args.big,
                judge_name="big" if args.big else "small",
                skip_risky=args.skip_risky)
        if not args.dry_run:
            save_graph(graph)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0 if not result["failures"] else 1

    if args.cmd == "expand-batch":
        # 노드마다 저장해 중간에 끊겨도 확장한 만큼은 남긴다.
        save = (lambda _s: None) if args.dry_run else \
            (lambda _s: save_graph(graph))
        result = expand_batch(
            graph, args.count, _small_model_generate, target=args.target,
            embed_fn=None if args.no_semantic else _embed_fn,
            judge_fn=None if args.no_semantic else _judge_fn,
            on_node=save)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0 if not result["failures"] else 1

    summary = expand_node(graph, args.node_id, _small_model_generate,
                          target=args.target,
                          embed_fn=None if args.no_semantic else _embed_fn,
                          judge_fn=None if args.no_semantic else _judge_fn)
    if not args.dry_run:
        save_graph(graph)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
