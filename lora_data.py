"""노트 적용 학습(LoRA) 자료 빌더.

방향 전환(2026-12-15): 지식을 외우게 하지 않고, 관련 노트를 펼쳐
표 절차(단계|입력값|중간값|판정)로 적용하는 법을 학습시킨다.
학습 자료는 검증 통과한 풀이만 쓴다. 틀린 풀이와 격리된 노드는
넣지 않으며, 표 형식이 없는 통과 풀이도 형식 학습 자료로는 세지
않고 거부 사유로 기록한다(지어낸 표로 채우지 않는다).
"""
import argparse
import ast
import json
import re
from pathlib import Path

TABLE_HEADER = re.compile(r"단계\s*\|\s*입력값\s*\|\s*중간값\s*\|\s*판정")
MIN_TRAIN_EXAMPLES = 200  # 이보다 적으면 학습하지 않고 자료를 먼저 모은다


def _maybe_parse(value):
    if isinstance(value, str) and value.strip().startswith(("{", "[")):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def _truthy(value):
    return value is True or value == "True" or value == "true"


def note_text(node):
    parts = [f"[{node.get('label', '')}] {node.get('desc', '')}".strip()]
    check = node.get("check_method")
    if check:
        parts.append(f"확인 방법: {check}")
    coaching = _maybe_parse(node.get("coaching_notes") or [])
    if isinstance(coaching, list):
        for item in coaching:
            text = item.get("text") if isinstance(item, dict) else str(item)
            if text:
                parts.append(f"코칭 노트: {text}")
    return "\n".join(p for p in parts if p)


def table_rows(answer):
    rows = []
    for line in answer.splitlines():
        line = line.strip()
        if line.startswith("|") and "---" not in line and not TABLE_HEADER.search(line):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 4 and any(cells):
                rows.append(cells)
    return rows


def build_examples(graph):
    examples, rejected = [], []
    seen_questions = set()
    for node in graph.get("nodes", []):
        understanding = _maybe_parse(node.get("understanding") or {})
        if not isinstance(understanding, dict):
            continue
        for item in understanding.get("history", []):
            label = node.get("label", "")
            if item.get("verdict") != "맞음":
                rejected.append({"label": label, "reason": "검증 미통과 풀이"})
                continue
            if _truthy(node.get("quarantined")):
                rejected.append({"label": label, "reason": "격리된 노드"})
                continue
            question = (item.get("question") or "").strip()
            answer = (item.get("answer") or "").strip()
            if not question or not answer:
                rejected.append({"label": label, "reason": "질문 또는 풀이 없음"})
                continue
            if question in seen_questions:
                rejected.append({"label": label, "reason": "같은 질문 중복"})
                continue
            if not TABLE_HEADER.search(answer):
                rejected.append({"label": label, "reason": "표 절차 형식 없음"})
                continue
            rows = table_rows(answer)
            if len(rows) < 2:
                rejected.append({"label": label, "reason": "표 행 2개 미만"})
                continue
            seen_questions.add(question)
            examples.append({
                "label": label,
                "phase": item.get("phase", ""),
                "question": question,
                "notes": note_text(node),
                "solution": answer,
                "table_rows": len(rows),
                "verified_by": "understanding_log verdict=맞음",
            })
    return examples, rejected


def to_chat(example):
    return {"messages": [
        {"role": "system", "content":
         "관련 노트를 펼쳐 표 절차(단계|입력값|중간값|판정)로 적용해 풀고, "
         "마지막에 정답을 쓴다. 표는 최대 6행, 행마다 연산 하나만 한다."},
        {"role": "user", "content":
         f"[관련 노트]\n{example['notes']}\n\n[질문]\n{example['question']}"},
        {"role": "assistant", "content": example["solution"]},
    ]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default="synapse_sample.json")
    parser.add_argument("--out", default="lora_train.jsonl")
    parser.add_argument("--manifest", default="lora_data_manifest.json")
    parser.add_argument("--collected", default="lora_collected.jsonl",
                        help="lora_collect.py가 검증 통과분만 모은 파일")
    args = parser.parse_args()

    graph = json.loads(Path(args.graph).read_text(encoding="utf-8"))
    examples, rejected = build_examples(graph)
    collected = []
    if Path(args.collected).exists():
        collected = [json.loads(ln) for ln in
                     Path(args.collected).read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
    reasons = {}
    for item in rejected:
        reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
    total = len(examples) + len(collected)
    manifest = {
        "examples": total,
        "from_understanding": len(examples),
        "from_collected": len(collected),
        "rejected": len(rejected),
        "rejected_reasons": reasons,
        "labels": sorted({e["label"] for e in examples}),
        "min_train_examples": MIN_TRAIN_EXAMPLES,
        "ready_to_train": total >= MIN_TRAIN_EXAMPLES,
        "note": "검증 통과+표 형식 풀이만 학습 자료로 셈. 부족하면 학습하지 않는다.",
    }
    Path(args.out).write_text(
        "".join(json.dumps(to_chat(e), ensure_ascii=False) + "\n" for e in examples)
        + "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in collected),
        encoding="utf-8")
    Path(args.manifest).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
