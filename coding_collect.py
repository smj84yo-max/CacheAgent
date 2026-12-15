#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""실행 검증 코딩 루프 (2026-12-15 방법 전환 우선순위 2).

처음 보는 코딩 문제(seed로 새로 생성, bench_coding hard-v2 8종)를
조건별로 나눠 풀게 하고 숨은 테스트를 실제로 실행해 채점한다.
  bare         맨몸 Ollama, 노트 없음
  note         맨몸 Ollama + 관련 절차 노트 1개
  adapter      adapter-v2(llama-server), 노트 없음
  adapter_note adapter-v2 + 관련 절차 노트 1개
코딩은 어댑터+노트가 맨몸보다 약했던 분야라 노트 주입 여부를
조건별로 나눠 측정한다. 큰 모델 승격은 쓰지 않는다(승격 비율 0).

숨은 테스트를 전부 통과한 풀이만 학습 자료 후보로 모은다
(coding_collected.jsonl, 학습 채팅 형식). 틀린 풀이·미검증 자료는
넣지 않는다. 같은 문제는 조건 중 하나만(어댑터+노트 우선) 저장하고,
이미 모은 문제는 다시 저장하지 않는다.

실행 (PC):
  python coding_collect.py --seeds 3
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import bench_coding
import cache_agent
from lora_data import to_chat

BASE = Path(__file__).resolve().parent
OUT = BASE / "coding_collect_last.json"
COLLECTED = BASE / "coding_collected.jsonl"
CONDITIONS = ("bare", "note", "adapter", "adapter_note")
# 학습 자료로 고를 때의 우선순위: 노트를 보고 푼 풀이가 노트 적용
# 학습 형식과 맞는다.
COLLECT_PREFERENCE = ("adapter_note", "note", "bare", "adapter")

# 문제 종류별 절차 노트. 문제의 구체 값(제거 글자·기준값 등)은 넣지
# 않고 절차와 경계·확인 방법만 적는다. 확인 방법 없는 노드는 쓰지
# 않는다는 규칙대로 실행 테스트 확인을 붙인다.
NOTES = {
    "문자열 필터+연속중복":
        "글자를 하나씩 순서대로 본다. 제거 대상이면 대소문자 구분 없이 "
        "건너뛴다. 남긴 마지막 글자와 대소문자 구분 없이 같으면 버리고, "
        "다르면 남긴다. 대소문자 변환은 다 모은 뒤 마지막에 한 번만 한다.\n"
        "확인 방법: 빈 문자열, 전부 제거되는 문자열, 제거 뒤 같은 글자가 "
        "붙는 경우를 실행해 본다.",
    "딕셔너리 중첩 조건 집계":
        "d의 값 v는 숫자가 아니라 정수 리스트다. v를 기준값과 직접 "
        "비교하지 말고 반드시 펼쳐서 원소 x를 하나씩 검사한다. "
        "골격의 접두사와 기준값만 문제 값으로 바꾼다:\n"
        "vals = []\n"
        "for k, v in d.items():\n"
        "    if k.startswith(접두사):\n"
        "        for x in v:\n"
        "            if x >= 기준값:\n"
        "                vals.append(x)\n"
        "if not vals: return [0, 0, -1]\n"
        "return [sum(vals), len(vals), max(vals)]\n"
        "확인 방법: 빈 딕셔너리, 조건 맞는 원소가 없는 경우, 기준값과 "
        "같은 원소(경계 포함 여부)를 실행해 본다.",
    "삼중 조건 세기":
        "인덱스 i<j<k 순서를 지키는 삼중만 센다. 값 증가 조건과 나머지 "
        "조건을 둘 다 검사하고, 원소가 3개보다 적으면 0이다. 같은 원소를 "
        "두 번 쓰지 않는다.\n"
        "확인 방법: 원소 2개 이하, 증가하지만 나머지가 다른 경우, "
        "합 나머지가 경계와 같은 경우를 실행해 본다.",
    "정렬 3중 키":
        "정렬 키를 튜플로 만들어 우선순위 순서대로 넣는다. 내림차순인 "
        "기준만 음수를 붙이고, 마지막 사전순은 그대로 둔다. 원본을 "
        "바꾸지 않으려면 sorted를 쓴다.\n"
        "확인 방법: 첫 기준이 같아 둘째 기준으로 갈리는 쌍, 둘째까지 "
        "같아 사전순으로 갈리는 쌍을 실행해 본다.",
    "제거 후 연속 구간 인코딩":
        "첫 글자를 따로 초기화하지 않는다(첫 글자가 제거 대상이면 "
        "초기값 버그가 난다). 빈 리스트에서 시작해 골격의 제거 글자만 "
        "문제 값으로 바꾼다:\n"
        "runs = []\n"
        "for ch in s:\n"
        "    if ch == 제거글자: continue\n"
        "    if runs and runs[-1][0] == ch:\n"
        "        runs[-1][1] += 1\n"
        "    else:\n"
        "        runs.append([ch, 1])\n"
        "return runs\n"
        "확인 방법: 첫 글자가 제거 대상인 문자열, 전부 제거되는 문자열, "
        "제거 글자로 갈라진 같은 글자, 빈 문자열을 실행해 본다.",
    "최대 구간 합·위치":
        "슬라이딩 합을 이어서 갱신하지 않는다(이전 구간 합 대신 최고 "
        "합에서 갱신하는 버그가 난다). 구간마다 합을 새로 구하는 "
        "골격의 구간 길이만 문제 값으로 바꾼다:\n"
        "if len(xs) < 구간길이: return [0, -1]\n"
        "best_sum, best_i = None, -1\n"
        "for i in range(len(xs) - 구간길이 + 1):\n"
        "    total = sum(xs[i:i + 구간길이])\n"
        "    if best_sum is None or total > best_sum:\n"
        "        best_sum, best_i = total, i\n"
        "return [best_sum, best_i]\n"
        ">일 때만 교체하므로 동률이면 가장 이른 시작 위치가 남는다.\n"
        "확인 방법: 음수만 있는 리스트, 동률 구간이 둘인 경우, 원소가 "
        "모자란 경우를 실행해 본다.",
    "빈도 두 번째 단계":
        "빈도를 센 뒤 단계 목록은 반드시 set으로 중복을 제거해서 만든다. "
        "set을 빼면 동률인 최고 빈도가 두 번째 단계로 잘못 잡힌다. 골격:\n"
        "freq = {}\n"
        "for x in xs: freq[x] = freq.get(x, 0) + 1\n"
        "levels = sorted(set(freq.values()), reverse=True)\n"
        "if len(levels) < 2: return -1\n"
        "return min(k for k, c in freq.items() if c == levels[1])\n"
        "확인 방법: 전부 같은 빈도인 경우, 가장 높은 빈도가 동률인 경우, "
        "두 번째 단계가 동률인 경우를 실행해 본다.",
    "논리식 평가(괄호·XOR)":
        "스택 방식 금지. 아래 재귀 하강 골격을 그대로 쓴다. 층 순서가 "
        "우선순위다(OR가 XOR을, XOR이 AND를, AND가 NOT을 부른다):\n"
        "tokens = expr.split(); pos = [0]\n"
        "def peek(): return tokens[pos[0]] if pos[0] < len(tokens) else None\n"
        "def parse_or():\n"
        "    v = parse_xor()\n"
        "    while peek() == 'OR': pos[0] += 1; v = bool(v or parse_xor())\n"
        "    return v\n"
        "def parse_xor():\n"
        "    v = parse_and()\n"
        "    while peek() == 'XOR': pos[0] += 1; v = bool(v != parse_and())\n"
        "    return v\n"
        "def parse_and():\n"
        "    v = parse_not()\n"
        "    while peek() == 'AND': pos[0] += 1; v = bool(v and parse_not())\n"
        "    return v\n"
        "def parse_not():\n"
        "    if peek() == 'NOT': pos[0] += 1; return not parse_not()\n"
        "    return parse_atom()\n"
        "def parse_atom():\n"
        "    t = peek(); pos[0] += 1\n"
        "    if t == '(':\n"
        "        v = parse_or(); pos[0] += 1  # ')' 건너뜀\n"
        "        return v\n"
        "    return t == '1'\n"
        "return 1 if parse_or() else 0\n"
        "확인 방법: 괄호가 우선순위를 바꾸는 식, NOT이 괄호 앞에 붙은 "
        "식, XOR 양쪽이 같은 식을 실행해 본다.",
}

QUESTION_SUFFIX = (
    "\n\n설명 없이 solve 함수만 담은 ```python 코드 블록 하나만 내세요.")


def note_for(problem):
    note = NOTES.get(problem["family"])
    if not note:
        # 골격 자동 학습(skeleton_auto.py)이 큰 모델에게 물어 실행
        # 검증까지 통과해 등록한 골격도 같은 형식으로 꺼내 쓴다.
        try:
            registry = json.loads(
                (BASE / "skeletons.json").read_text(encoding="utf-8"))
            entry = registry.get(problem["family"]) or {}
            if entry.get("verified"):
                note = entry.get("note")
        except (OSError, ValueError):
            note = None
    if not note:
        return None
    return "[%s 절차] %s" % (problem["family"], note)


def question_for(problem):
    return problem["statement"] + QUESTION_SUFFIX


def _ollama(prompt):
    text, tok_s, tokens = cache_agent._generate_prompt(
        prompt, temperature=0.0, num_predict=768)
    return text, tok_s, tokens


def default_generate(condition, problem):
    """조건별 실제 생성. (text, tok_s, tokens) 반환."""
    question = question_for(problem)
    note = note_for(problem)
    if condition == "bare":
        return _ollama(question)
    if condition == "note":
        return _ollama("[관련 노트]\n%s\n\n[질문]\n%s" % (note, question))
    if condition == "adapter":
        return cache_agent.adapter_generate(question, note=None,
                                            max_new_tokens=768)
    if condition == "adapter_note":
        return cache_agent.adapter_generate(question, note=note,
                                            max_new_tokens=768)
    raise ValueError("unknown condition: %s" % condition)


def load_collected_keys(path=COLLECTED):
    keys = set()
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            chat = json.loads(line)
            user = chat["messages"][1]["content"]
            question = user.split("[질문]\n", 1)[-1].strip()
            keys.add(hashlib.sha256(question.encode()).hexdigest())
    return keys


def collect_passing(problems, rows, path=COLLECTED):
    """통과 풀이만 학습 채팅 형식으로 저장. 새로 저장한 건수 반환."""
    seen = load_collected_keys(path)
    by_id = {}
    for row in rows:
        if row["passed"]:
            by_id.setdefault(row["problem_id"], {})[row["condition"]] = row
    kept = []
    for problem in problems:
        question = question_for(problem)
        key = hashlib.sha256(question.encode()).hexdigest()
        if key in seen:
            continue
        passed = by_id.get(problem["id"], {})
        for condition in COLLECT_PREFERENCE:
            if condition in passed:
                code = passed[condition]["code"]
                kept.append(to_chat({
                    "notes": note_for(problem),
                    "question": question,
                    "solution": "```python\n%s\n```" % code,
                }))
                seen.add(key)
                break
    if kept:
        with open(path, "a", encoding="utf-8") as f:
            for chat in kept:
                f.write(json.dumps(chat, ensure_ascii=False) + "\n")
    return len(kept), len(seen)


def summarize(rows, conditions=None):
    if conditions is None:
        conditions = tuple(c for c in CONDITIONS
                           if any(r["condition"] == c for r in rows))
    summary = {}
    for condition in conditions:
        mine = [r for r in rows if r["condition"] == condition]
        by_family = {}
        for r in mine:
            by_family.setdefault(r["family"], [0, 0])
            by_family[r["family"]][1] += 1
            by_family[r["family"]][0] += 1 if r["passed"] else 0
        summary[condition] = {
            "passed": sum(r["passed"] for r in mine),
            "total": len(mine),
            "by_family": {k: "%d/%d" % tuple(v)
                          for k, v in by_family.items()},
            "errors": sum(1 for r in mine if r["error"]),
            "elapsed_s": round(sum(r["elapsed_s"] for r in mine), 1),
            "tokens": sum(r["tokens"] for r in mine),
        }
    return summary


def run(seeds, generate_fn=None, out_path=OUT, collected_path=COLLECTED,
        conditions=CONDITIONS):
    generate_fn = generate_fn or default_generate
    problems = []
    for seed in seeds:
        problems += bench_coding.generate_problems(seed)
    rows = []
    started = time.perf_counter()
    # Ollama 조건을 먼저 끝내고 어댑터 조건으로 넘어간다. 어댑터
    # 로딩 때 Ollama 모델을 내리므로(VRAM 동시 상주 금지) 조건을
    # 문제마다 번갈아 돌리지 않는다.
    for condition in conditions:
        for i, problem in enumerate(problems, 1):
            t0 = time.perf_counter()
            try:
                text, _tok_s, tokens = generate_fn(condition, problem)
                error = ""
            except Exception as e:
                text, tokens, error = "", 0, str(e)[:300]
            code = bench_coding.extract_code(text)
            grade = (bench_coding.grade_code(code, problem) if code
                     else {"passed": False,
                           "error": error or "코드 없음", "results": []})
            rows.append({
                "problem_id": problem["id"], "family": problem["family"],
                "statement": problem["statement"], "condition": condition,
                "passed": grade["passed"], "code": code,
                "grade_error": grade["error"], "error": error,
                "tokens": tokens or 0,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "answer": text})
            print("[%s %d/%d] %s %s" % (
                condition, i, len(problems),
                "PASS" if grade["passed"] else "FAIL", problem["family"]),
                flush=True)
        # 조건이 끝날 때마다 중간 결과를 남겨 중단돼도 집계가 맞는다.
        _write_result(out_path, seeds, problems, rows, started,
                      collected=None)
    kept, total_collected = collect_passing(problems, rows,
                                            path=collected_path)
    result = _write_result(out_path, seeds, problems, rows, started,
                           collected={"kept": kept,
                                      "total": total_collected})
    return result


def _write_result(out_path, seeds, problems, rows, started, collected):
    summary = summarize(rows)
    bare = summary.get("bare", {})
    result = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "seeds": list(seeds), "problems": len(problems),
        "conditions": list(summary.keys()),
        "summary": summary,
        "bare_diff": {c: summary[c]["passed"] - bare.get("passed", 0)
                      for c in summary},
        "big_promotion_rate": 0.0,
        "collected": collected,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "rows": rows,
    }
    Path(out_path).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--conditions", default=",".join(CONDITIONS),
                        help="쉼표 구분 조건 부분집합")
    args = parser.parse_args()
    conditions = tuple(c.strip() for c in args.conditions.split(",")
                       if c.strip())
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad or not conditions:
        parser.error("unknown conditions: %s" % (bad,))
    base_seed = args.seed if args.seed is not None else int(time.time())
    seeds = [base_seed + i for i in range(args.seeds)]
    cache_agent.ensure_ollama()
    print("seeds=%s" % (seeds,), flush=True)
    result = run(seeds, conditions=conditions)
    print(json.dumps({"summary": result["summary"],
                      "bare_diff": result["bare_diff"],
                      "collected": result["collected"],
                      "elapsed_s": result["elapsed_s"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
