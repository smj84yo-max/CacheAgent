#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""골격 자동 학습 (2026-12-15 송만종님 지시 '해봐').

모르는 코딩 종류를 만나면 스스로 큰 모델에게 물어 절차 골격을
파일로 만들어 저장한다. 학습(가중치 변경)은 아니고 시스템이 배우는
것이다. 흐름:

  1. 감지: 기존 노트(coding_collect.NOTES)와 골격 저장소
     (skeletons.json)에 해당 종류가 없거나, 골격 없이 푼 답이
     실행 테스트에서 떨어지면 '모르는 종류'로 본다.
  2. 승격: 큰 모델(cache_agent.big_generate, 네모트론)에게 그
     종류의 절차 골격(코드 골격 + 확인 방법)을 JSON으로 요청한다.
     문제의 구체 값은 자리표시자로 일반화하게 지시한다.
  3. 검증: 받은 골격을 작은 모델에 주고 원래 문제와 같은 종류의
     다른 문제(변형)를 풀게 해 실행 테스트로 채점한다. 둘 다
     통과할 때만 유효한 골격으로 등록한다. 실패하면 기록만 하고
     등록하지 않는다.
  4. 저장: skeletons.json(기계용 등록부)과 skeletons/<종류>.md
     (사람이 읽는 골격 파일)에 저장한다. coding_collect.note_for가
     이 저장소를 읽으므로 다음부터는 승격 없이 골격을 꺼내 쓴다.

실행 (PC):
  python skeleton_auto.py            # 새 종류 1개로 전체 흐름 검증
  python skeleton_auto.py --seed N
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import bench_coding
import cache_agent
import coding_collect

BASE = Path(__file__).resolve().parent
REGISTRY = BASE / "skeletons.json"
SKELETON_DIR = BASE / "skeletons"
RESULT = BASE / "skeleton_auto_last.json"


# ---------- 골격 저장소 ----------
def load_registry(path=REGISTRY):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def note_from_registry(family, path=REGISTRY):
    entry = load_registry(path).get(family)
    if entry and entry.get("verified") and entry.get("note"):
        return "[%s 절차] %s" % (family, entry["note"])
    return None


def known_note(problem, registry_path=REGISTRY):
    """기존 노트 또는 저장된 골격. 없으면 None = 모르는 종류.

    coding_collect.note_for는 실제 등록부(BASE/skeletons.json)를
    고정으로 읽으므로, registry_path를 바꾼 테스트에서는 그 경로의
    등록부만 봐야 한다.
    """
    note = coding_collect.NOTES.get(problem["family"])
    if note:
        return "[%s 절차] %s" % (problem["family"], note)
    return note_from_registry(problem["family"], registry_path)


def _slug(family):
    return re.sub(r"[^0-9A-Za-z가-힣]+", "_", family).strip("_") or "skeleton"


def register_skeleton(family, note, evidence, registry_path=REGISTRY,
                      skeleton_dir=SKELETON_DIR):
    """검증 통과한 골격만 등록한다. 골격 파일(.md)도 함께 쓴다."""
    registry = load_registry(registry_path)
    entry = {
        "family": family,
        "note": note,
        "verified": True,
        "source": "big-model skeleton, execution-verified",
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "evidence": evidence,
    }
    registry[family] = entry
    Path(registry_path).write_text(
        json.dumps(registry, ensure_ascii=False, indent=2),
        encoding="utf-8")
    skeleton_dir = Path(skeleton_dir)
    skeleton_dir.mkdir(exist_ok=True)
    md_path = skeleton_dir / (_slug(family) + ".md")
    md_path.write_text(
        "# %s 골격\n\n- 출처: 큰 모델에게 물어 생성, 실행 테스트 검증 통과\n"
        "- 등록: %s\n- 검증: %s\n\n%s\n" % (
            family, entry["created"],
            json.dumps(evidence, ensure_ascii=False), note),
        encoding="utf-8")
    return entry, str(md_path)


# ---------- 큰 모델에게 골격 요청 ----------
SKELETON_PROMPT = """다음은 작은 로컬 모델이 처음 만난 코딩 문제 종류입니다.
이 종류를 앞으로 혼자 풀 수 있도록, 재사용 가능한 절차 골격을 만들어 주세요.

[문제 종류] {family}
[예시 문제]
{statement}

요구 사항:
- 답 자체가 아니라 이 종류 전반에 쓰는 절차 골격이어야 합니다.
- 코드 골격은 파이썬 solve 함수 틀 수준으로 구체적으로 쓰되,
  예시 문제에만 있는 구체 값(숫자·글자 등)은 자리표시자로 바꾸세요.
- 흔한 함정(경계 조건, 초기화 버그 등)을 골격 안에 명시하세요.
- 마지막에 '확인 방법:'으로 시작하는 실행 테스트 확인 항목을 붙이세요.
- 아래 JSON 형식으로만 답하세요. 다른 설명은 쓰지 마세요.

{{"family": "{family}", "note": "절차와 코드 골격과 확인 방법 전체"}}"""


def parse_skeleton(text, family):
    """큰 모델 응답에서 골격 note를 꺼낸다. 형식 깨지면 None."""
    if not text:
        return None
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for cand in candidates:
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        note = (data.get("note") or "").strip()
        if note and "확인 방법" in note and len(note) >= 80:
            return note
    return None


def request_skeleton(problem, big_fn=None):
    big_fn = big_fn or (lambda prompt: cache_agent.big_generate(
        prompt, max_tokens=4096)[0])
    prompt = SKELETON_PROMPT.format(family=problem["family"],
                                     statement=problem["statement"])
    text = big_fn(prompt)
    return parse_skeleton(text, problem["family"]), text


# ---------- 작은 모델 풀이 + 실행 채점 ----------
def solve_and_grade(problem, note=None, generate_fn=None):
    question = coding_collect.question_for(problem)
    prompt = ("[관련 노트]\n%s\n\n[질문]\n%s" % (note, question)
              if note else question)
    generate_fn = generate_fn or (
        lambda p: cache_agent._generate_prompt(
            p, temperature=0.0, num_predict=768))
    started = time.perf_counter()
    try:
        text, _tok_s, tokens = generate_fn(prompt)
        error = ""
    except Exception as e:
        text, tokens, error = "", 0, str(e)[:300]
    code = bench_coding.extract_code(text)
    grade = (bench_coding.grade_code(code, problem) if code
             else {"passed": False, "error": error or "코드 없음",
                   "results": []})
    return {"passed": grade["passed"], "code": code,
            "grade_error": grade["error"], "error": error,
            "tokens": tokens or 0,
            "elapsed_s": round(time.perf_counter() - started, 1)}


def learn_family(problem, variant, big_fn=None, generate_fn=None,
                 registry_path=REGISTRY, skeleton_dir=SKELETON_DIR):
    """모르는 종류 1개를 배우는 전체 흐름. 결과 dict 반환.

    이미 아는 종류면 승격 없이 골격으로 풀어본 결과만 돌려준다.
    모르는 종류면 골격 없이 먼저 풀어보고(실패 기록), 큰 모델에게
    골격을 물어, 원래 문제+변형 둘 다 실행 통과할 때만 등록한다.
    """
    result = {"family": problem["family"],
              "statement": problem["statement"],
              "variant_statement": variant["statement"],
              "known_before": bool(known_note(problem, registry_path)),
              "big_calls": 0, "registered": False}
    if result["known_before"]:
        note = known_note(problem, registry_path)
        result["with_skeleton"] = solve_and_grade(
            variant, note=note, generate_fn=generate_fn)
        result["promoted"] = False
        return result

    result["promoted"] = True
    result["without_skeleton"] = solve_and_grade(
        problem, note=None, generate_fn=generate_fn)
    result["big_calls"] = 1
    try:
        note, raw = request_skeleton(problem, big_fn=big_fn)
    except Exception as e:
        result["skeleton_error"] = str(e)[:300]
        return result
    result["skeleton_raw"] = raw
    if not note:
        result["skeleton_error"] = "골격 형식 파싱 실패 또는 확인 방법 없음"
        return result
    result["skeleton_note"] = note
    wrapped = "[%s 절차] %s" % (problem["family"], note)
    result["with_skeleton_original"] = solve_and_grade(
        problem, note=wrapped, generate_fn=generate_fn)
    result["with_skeleton_variant"] = solve_and_grade(
        variant, note=wrapped, generate_fn=generate_fn)
    if (result["with_skeleton_original"]["passed"]
            and result["with_skeleton_variant"]["passed"]):
        evidence = {
            "original_passed": True, "variant_passed": True,
            "without_skeleton_passed":
                result["without_skeleton"]["passed"],
        }
        entry, md_path = register_skeleton(
            problem["family"], note, evidence,
            registry_path=registry_path, skeleton_dir=skeleton_dir)
        result["registered"] = True
        result["skeleton_file"] = md_path
        result["registry_entry"] = entry
    else:
        result["skeleton_error"] = "골격 적용 실행 테스트 실패, 등록 안 함"
    return result


# ---------- 검증용 새 종류: 중첩 반복 문자열 해제 ----------
def _gen_nested_repeat(rng):
    """기존 8종에 없는 종류. 골격이 없으므로 승격이 발동해야 한다."""
    def ref(s):
        pos = [0]

        def parse(stop):
            out = []
            while pos[0] < len(s) and s[pos[0]] != stop:
                if s[pos[0]].isdigit():
                    num = 0
                    while pos[0] < len(s) and s[pos[0]].isdigit():
                        num = num * 10 + int(s[pos[0]])
                        pos[0] += 1
                    pos[0] += 1  # '['
                    inner = parse("]")
                    pos[0] += 1  # ']'
                    out.append(inner * num)
                else:
                    out.append(s[pos[0]])
                    pos[0] += 1
            return "".join(out)
        return parse(None)

    def make(depth=0):
        parts = []
        for _ in range(rng.randint(1, 3)):
            if depth < 2 and rng.random() < 0.55:
                parts.append("%d[%s]" % (rng.randint(2, 12),
                                         make(depth + 1)))
            else:
                parts.append("".join(rng.choice("abcxyz")
                                     for _ in range(rng.randint(1, 3))))
        return "".join(parts)

    tests = [make() for _ in range(5)] + ["3[a2[b]]", "abc", "10[x]y"]
    return {
        "family": "중첩 반복 문자열 해제",
        "statement": (
            "함수 solve(s)를 작성하세요. s는 소문자와 숫자, 대괄호로 "
            "이루어진 압축 문자열입니다. 숫자 뒤에 대괄호가 오면 대괄호 "
            "안 내용을 숫자만큼 반복합니다. 숫자는 두 자리 이상일 수 "
            "있고, 대괄호 안에 또 숫자+대괄호가 중첩될 수 있습니다. "
            "예: '3[a2[b]]' -> 'abbabbabb', '10[x]y' -> 'xxxxxxxxxxy'. "
            "압축을 모두 풀어 반환합니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else int(time.time())
    problem = _gen_nested_repeat(random.Random(seed))
    problem["id"] = "%d-nested" % seed
    variant = _gen_nested_repeat(random.Random(seed + 777))
    variant["id"] = "%d-nested-variant" % seed
    cache_agent.ensure_ollama()
    print("seed=%d family=%s known=%s" % (
        seed, problem["family"], bool(known_note(problem))), flush=True)
    result = learn_family(problem, variant)
    result["seed"] = seed
    result["date"] = time.strftime("%Y-%m-%d %H:%M")
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    summary = {k: result.get(k) for k in (
        "family", "known_before", "promoted", "big_calls", "registered",
        "skeleton_file", "skeleton_error")}
    for key in ("without_skeleton", "with_skeleton_original",
                "with_skeleton_variant", "with_skeleton"):
        if key in result:
            summary[key] = result[key]["passed"]
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if result["registered"] or result["known_before"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
