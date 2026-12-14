# -*- coding: utf-8 -*-
"""코딩 점수 비교 (2026-12-14 22:12 송만종님 지시).

파인튜닝 없이 원리 이해·절차 축적으로 코딩 능력이 오르는지 실측한다.
같은 처음 보는 코딩 문제를 맨몸 9B(주입 없음)와 CacheAgent 시스템
(검증된 기술 절차 + 이해된 원리 시냅스 주입)이 각각 풀게 하고,
숨은 테스트를 실제로 실행해 채점한다. 문제 세트는 seed로 매번 새로
생성해 암기를 배제하고, seed와 문제·답·채점 결과를 JSON에 남긴다.
유의미한 차이가 없으면 그 사실을 그대로 BENCH.md에 기록한다.
"""
import json
import random
import re
import string
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULT_PATH = BASE / "coding_compare_last.json"
BENCH_PATH = BASE / "BENCH.md"
GRAPH_PATH = BASE / "synapse_sample.json"


# ---------- 문제 생성 (매번 새 파라미터, 참조 구현으로 숨은 테스트) ----------
def _rand_word(rng, lo=6, hi=11):
    return "".join(rng.choice(string.ascii_lowercase)
                   for _ in range(rng.randint(lo, hi)))


def _gen_str_filter(rng):
    remove = "".join(sorted(rng.sample("aeioubcdfg", rng.randint(3, 5))))
    upper = rng.random() < 0.5
    transform = "대문자로 바꿔" if upper else "소문자로 바꿔"

    def ref(s):
        kept = [c for c in s if c.lower() not in remove]
        out = "".join(kept)
        return out.upper() if upper else out.lower()

    tests = [_rand_word(rng) for _ in range(4)] + ["aAbBeEiIoOuU"]
    return {
        "family": "문자열 필터",
        "statement": (
            f"함수 solve(s)를 작성하세요. 문자열 s에서 글자 '{remove}' 중 "
            f"하나인 글자를 대소문자 구분 없이 모두 제거하고, 남은 글자를 "
            f"순서 그대로 이어 붙인 뒤 {transform} 반환합니다. "
            "중복 글자도 위치마다 따로 판정합니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


def _gen_dict_threshold(rng):
    threshold = rng.randint(15, 60)
    prefix = rng.choice(["a", "b", "k", "m"])

    def ref(d):
        return sum(v for k, v in d.items()
                   if k.startswith(prefix) and v >= threshold)

    def make_dict():
        keys = [prefix + str(i) for i in range(4)] + \
               ["z" + str(i) for i in range(3)]
        rng.shuffle(keys)
        return {k: rng.randint(0, 90) for k in keys}

    tests = [make_dict() for _ in range(5)]
    return {
        "family": "딕셔너리 조건 합",
        "statement": (
            f"함수 solve(d)를 작성하세요. 딕셔너리 d에서 키가 '{prefix}'로 "
            f"시작하고 값이 {threshold} 이상인 항목들의 값 합을 반환합니다. "
            "해당 항목이 없으면 0을 반환합니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


def _gen_pair_count(rng):
    mod = rng.choice([3, 4, 5, 7])
    rem = rng.randrange(mod)

    def ref(xs):
        return sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs))
                   if (xs[i] + xs[j]) % mod == rem)

    tests = [[rng.randint(0, 30) for _ in range(rng.randint(5, 9))]
             for _ in range(5)]
    return {
        "family": "쌍 조건 세기",
        "statement": (
            f"함수 solve(xs)를 작성하세요. 리스트 xs에서 i<j인 쌍 "
            f"(xs[i], xs[j]) 중 두 수의 합을 {mod}로 나눈 나머지가 "
            f"{rem}인 쌍의 개수를 반환합니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


def _gen_sort_key(rng):
    by_len_desc = rng.random() < 0.5

    def ref(words):
        if by_len_desc:
            return sorted(words, key=lambda w: (-len(w), w))
        return sorted(words, key=lambda w: (len(w), w))

    tests = [[_rand_word(rng, 2, 8) for _ in range(6)] for _ in range(5)]
    order = "길이가 긴 것부터, 길이가 같으면 사전순" if by_len_desc \
        else "길이가 짧은 것부터, 길이가 같으면 사전순"
    return {
        "family": "정렬 키",
        "statement": (
            f"함수 solve(words)를 작성하세요. 단어 리스트 words를 "
            f"{order}으로 정렬한 새 리스트를 반환합니다. "
            "원본 리스트는 바꾸지 않습니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


def _gen_run_length(rng):
    def ref(s):
        out = []
        for c in s:
            if out and out[-1][0] == c:
                out[-1][1] += 1
            else:
                out.append([c, 1])
        return out

    def make():
        return "".join(rng.choice("abc") * rng.randint(1, 4)
                       for _ in range(rng.randint(2, 5)))

    tests = [make() for _ in range(5)]
    return {
        "family": "연속 구간 인코딩",
        "statement": (
            "함수 solve(s)를 작성하세요. 문자열 s를 같은 글자가 연속되는 "
            "구간마다 [글자, 개수] 리스트로 만들어 순서대로 반환합니다. "
            "예: 'aaab' -> [['a', 3], ['b', 1]]. 빈 문자열이면 빈 리스트입니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


def _gen_window(rng):
    k = rng.randint(2, 4)
    limit = rng.randint(20, 60)

    def ref(xs):
        return sum(1 for i in range(len(xs) - k + 1)
                   if sum(xs[i:i + k]) > limit)

    tests = [[rng.randint(0, 30) for _ in range(rng.randint(k, k + 6))]
             for _ in range(5)]
    return {
        "family": "연속 구간 합",
        "statement": (
            f"함수 solve(xs)를 작성하세요. 리스트 xs에서 연속한 {k}개 "
            f"원소의 합이 {limit}보다 큰 구간의 개수를 반환합니다. "
            f"원소가 {k}개보다 적으면 0입니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


def _gen_frequency(rng):
    def ref(xs):
        counts = {}
        for x in xs:
            counts[x] = counts.get(x, 0) + 1
        best = max(counts.values())
        return min(x for x, c in counts.items() if c == best)

    tests = [[rng.randint(1, 6) for _ in range(rng.randint(5, 12))]
             for _ in range(5)]
    return {
        "family": "빈도·동률 규칙",
        "statement": (
            "함수 solve(xs)를 작성하세요. 비어 있지 않은 정수 리스트 xs에서 "
            "가장 자주 나오는 값을 반환합니다. 동률이면 더 작은 값을 "
            "반환합니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


def _gen_logic_eval(rng):
    # AND가 OR보다 먼저, NOT은 바로 뒤 값에만 적용되는 식 평가.
    # 이해된 논리 게이트 원리가 실제로 쓰이는 유형이다.
    def ref(expr):
        tokens = expr.split()
        # NOT 접기
        folded = []
        i = 0
        while i < len(tokens):
            if tokens[i] == "NOT":
                folded.append("0" if tokens[i + 1] == "1" else "1")
                i += 2
            else:
                folded.append(tokens[i])
                i += 1
        # AND 먼저
        or_parts = [[]]
        i = 0
        while i < len(folded):
            if folded[i] == "OR":
                or_parts.append([])
                i += 1
            elif folded[i] == "AND":
                i += 1
            else:
                or_parts[-1].append(folded[i] == "1")
                i += 1
        return 1 if any(all(part) for part in or_parts if part) else 0

    def make():
        n = rng.randint(3, 5)
        parts = []
        for i in range(n):
            if rng.random() < 0.3:
                parts.append("NOT")
            parts.append(rng.choice("01"))
            if i < n - 1:
                parts.append(rng.choice(["AND", "OR"]))
        return " ".join(parts)

    tests = [make() for _ in range(6)]
    return {
        "family": "논리식 평가",
        "statement": (
            "함수 solve(expr)를 작성하세요. expr는 '1', '0', 'AND', 'OR', "
            "'NOT'이 공백으로 구분된 논리식입니다. NOT은 바로 뒤 값 하나에만 "
            "적용되고, AND가 OR보다 먼저 계산됩니다. 결과로 정수 1 또는 "
            "0을 반환합니다."),
        "tests": [[t] for t in tests],
        "expected": [ref(t) for t in tests],
    }


GENERATORS = [_gen_str_filter, _gen_dict_threshold, _gen_pair_count,
              _gen_sort_key, _gen_run_length, _gen_window,
              _gen_frequency, _gen_logic_eval]


def generate_problems(seed):
    """seed로 매번 새 문제 세트. 같은 seed면 같은 세트(재현 가능)."""
    rng = random.Random(seed)
    problems = []
    for gen in GENERATORS:
        p = gen(rng)
        p["id"] = f"{seed}-{len(problems)}"
        problems.append(p)
    return problems


# ---------- 채점: 코드를 실제로 실행한다 ----------
def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "",
                        re.DOTALL)
    if blocks:
        for block in blocks:
            if "def solve" in block:
                return block.strip()
        return blocks[0].strip()
    return (text or "").strip()


def grade_code(code, problem, timeout=5):
    """숨은 테스트를 서브프로세스에서 실행. 전부 통과해야 정답."""
    runner = (
        "import json, sys\n"
        "tests = json.loads(sys.argv[1])\n"
        "expected = json.loads(sys.argv[2])\n"
        + code + "\n"
        "results = []\n"
        "for args, exp in zip(tests, expected):\n"
        "    try:\n"
        "        got = solve(*args)\n"
        "        results.append({'got': got, 'ok': got == exp})\n"
        "    except Exception as e:\n"
        "        results.append({'got': None, 'ok': False,\n"
        "                        'error': type(e).__name__ + ': ' + str(e)})\n"
        "print(json.dumps(results, ensure_ascii=False, default=str))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner,
             json.dumps(problem["tests"], ensure_ascii=False),
             json.dumps(problem["expected"], ensure_ascii=False)],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timeout", "results": []}
    if proc.returncode != 0:
        return {"passed": False,
                "error": (proc.stderr or "").strip()[-500:],
                "results": []}
    try:
        results = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"passed": False, "error": "채점 출력 파싱 실패",
                "results": []}
    return {"passed": all(r.get("ok") for r in results),
            "error": "", "results": results}


# ---------- 시스템 주입: 검증된 절차 + 이해된 원리 ----------
def system_injection(problem, skills_fn=None, graph_path=GRAPH_PATH):
    """CacheAgent가 실제로 가진 것만 주입한다: 키워드로 찾은 검증된
    기술 절차와, 이해 재시험을 통과한 원리 노드(이름·설명)."""
    parts, skill_names, principles = [], [], []
    if skills_fn is not None:
        skills = skills_fn(problem["statement"])
        skill_names = [s["name"] for s in skills]
        if skills:
            lines = ["검증된 절차(해당하면 이 절차대로 중간 과정을 적으세요):"]
            for s in skills:
                lines.append(f"- [{s['name']}] {s['procedure']}")
            parts.append("\n".join(lines))
    try:
        graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        graph = {"nodes": []}
    for n in graph.get("nodes", []):
        if n.get("understood") and not n.get("quarantined"):
            principles.append(n["label"])
    if principles:
        lines = ["이해가 검증된 원리 시냅스(관련 있으면 적용하세요):"]
        by_label = {n["label"]: n for n in graph.get("nodes", [])}
        for label in principles:
            desc = (by_label[label].get("desc") or "")[:160]
            lines.append(f"- {label}: {desc}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts), skill_names, principles


def build_prompt(problem, injection=""):
    parts = []
    if injection:
        parts.append(injection)
    parts.append(
        "다음 코딩 문제를 파이썬으로 푸세요. 중간 과정을 짧게 적어도 "
        "되지만, 마지막에는 solve 함수만 담은 ```python 코드 블록을 "
        "하나 내세요. 입력 예시는 주어지지 않으니 설명의 규칙을 "
        "일반적으로 구현하세요.\n\n" + problem["statement"])
    return "\n\n".join(parts)


def run_compare(seed=None, generate_fn=None, skills_fn=None,
                record_skill_fn=None, write_bench=True):
    """맨몸 vs 시스템 비교 한 라운드. generate_fn(prompt)->(text, tok_s,
    tokens). 순서 편향을 줄이려 문제마다 먼저 푸는 쪽을 번갈아 바꾼다."""
    if seed is None:
        seed = int(time.time())
    problems = generate_problems(seed)
    details = []
    totals = {"bare": {"pass": 0, "seconds": 0.0, "tokens": 0},
              "system": {"pass": 0, "seconds": 0.0, "tokens": 0}}
    for idx, problem in enumerate(problems):
        injection, skill_names, principles = system_injection(
            problem, skills_fn=skills_fn)
        prompts = {"bare": build_prompt(problem),
                   "system": build_prompt(problem, injection)}
        order = ["bare", "system"] if idx % 2 == 0 else ["system", "bare"]
        entry = {"family": problem["family"],
                 "statement": problem["statement"],
                 "skills_injected": skill_names,
                 "principles_injected": len(principles),
                 "order": order}
        for side in order:
            start = time.time()
            try:
                text, _tok_s, tokens = generate_fn(prompts[side])
                error = ""
            except Exception as exc:  # 한쪽 실패로 비교를 잃지 않는다
                text, tokens, error = "", 0, f"{type(exc).__name__}: {exc}"
            elapsed = time.time() - start
            code = extract_code(text)
            grade = grade_code(code, problem) if code else {
                "passed": False, "error": error or "코드 없음",
                "results": []}
            entry[side] = {"passed": grade["passed"],
                           "seconds": round(elapsed, 1),
                           "tokens": tokens, "code": code,
                           "grade_error": grade["error"],
                           "results": grade["results"]}
            totals[side]["pass"] += 1 if grade["passed"] else 0
            totals[side]["seconds"] += elapsed
            totals[side]["tokens"] += tokens or 0
            if side == "system" and record_skill_fn is not None:
                for name in skill_names:
                    record_skill_fn(name, grade["passed"])
        details.append(entry)
        print(f"[{problem['family']}] bare="
              f"{'통과' if entry['bare']['passed'] else '실패'} system="
              f"{'통과' if entry['system']['passed'] else '실패'} "
              f"(기술 {len(skill_names)}·원리 {len(principles)})",
              flush=True)
    n = len(problems)
    summary = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "seed": seed, "problems": n,
        "bare_pass": totals["bare"]["pass"],
        "system_pass": totals["system"]["pass"],
        "bare_rate": round(totals["bare"]["pass"] / n, 3) if n else None,
        "system_rate": round(totals["system"]["pass"] / n, 3) if n else None,
        "diff": totals["system"]["pass"] - totals["bare"]["pass"],
        "bare_seconds": round(totals["bare"]["seconds"], 1),
        "system_seconds": round(totals["system"]["seconds"], 1),
        "bare_tokens": totals["bare"]["tokens"],
        "system_tokens": totals["system"]["tokens"],
        "details": details,
    }
    RESULT_PATH.write_text(json.dumps(summary, ensure_ascii=False,
                                      indent=2), encoding="utf-8")
    if write_bench:
        append_bench(summary)
    return summary


def append_bench(summary):
    n = summary["problems"]
    row = (
        f"| {summary['date']} | coding-compare | 맨몸 "
        f"{summary['bare_pass']}/{n} vs 시스템 {summary['system_pass']}/{n} "
        f"(차이 {summary['diff']:+d}) | 처음 보는 코딩 {n}개(실행 채점) | "
        f"맨몸 주입 없음 · 시스템 기술 절차+이해 원리 주입 | "
        f"맨몸 {summary['bare_seconds']}s · 시스템 "
        f"{summary['system_seconds']}s | - | seed {summary['seed']} · "
        f"토큰 맨몸 {summary['bare_tokens']} · 시스템 "
        f"{summary['system_tokens']} |\n")
    with BENCH_PATH.open("a", encoding="utf-8") as f:
        f.write(row)


def main():
    import cache_agent
    cache_agent.ensure_ollama()

    def generate(prompt):
        return cache_agent._generate_prompt(
            prompt, temperature=0.2, num_predict=768)

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
    summary = run_compare(
        seed=seed, generate_fn=generate,
        skills_fn=cache_agent.search_skills,
        record_skill_fn=cache_agent.record_skill_result)
    print(json.dumps({k: summary[k] for k in
                      ("date", "seed", "problems", "bare_pass",
                       "system_pass", "diff", "bare_seconds",
                       "system_seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
