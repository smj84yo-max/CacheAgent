"""노트 적용 학습 자료 수집기.

seed로 매번 새 문제(bench.generate_generalization, 정답을 코드로 계산)를
생성하고, 절차 노트를 펼쳐 준 뒤 표 절차로 풀게 한다. 검증은 실행 가능한
정답 대조(마지막 정답 줄) + 표 형식(헤더, 2~6행, 같은 행 반복 없음)을
모두 통과한 풀이만 학습 자료로 저장한다. 틀린 풀이는 세기만 하고 버린다.
같은 질문은 다시 저장하지 않는다.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import bench
import cache_agent
from lora_data import TABLE_HEADER, table_rows, to_chat

BASE = Path(__file__).resolve().parent
COLLECTED = BASE / "lora_collected.jsonl"
LOG = BASE / "lora_collect_log.json"

PROMPT = """[관련 노트]
{note}

[질문]
{question}

노트의 절차를 이 문제의 값에 적용해 푸세요. 먼저 아래 표를 채우세요.
| 단계 | 입력값 | 중간값 | 판정 |
표는 최대 6행, 행마다 연산 하나만 하고 같은 행을 반복하지 마세요.
원소가 많으면 한 행에 같은 종류의 원소를 묶어 나열하되 하나도 빠뜨리지 말고,
중간값에는 누적합·모은 문자열 같은 누적 결과를 적으세요.
표 뒤 마지막 줄에 '정답: <값>' 형식으로 정답만 쓰세요. 정답은 표 마지막 중간값과 대조하고, 다른 설명은 쓰지 마세요."""


def verify(answer, patterns):
    """(통과 여부, 거부 사유). 정답 대조와 표 형식을 모두 본다."""
    if not TABLE_HEADER.search(answer or ""):
        return False, "표 절차 형식 없음"
    rows = table_rows(answer)
    if len(rows) < 2:
        return False, "표 행 2개 미만"
    if len(rows) > 6:
        return False, "표 행 6개 초과"
    if len({tuple(r) for r in rows}) != len(rows):
        return False, "같은 표 행 반복"
    lines = [ln for ln in answer.splitlines() if "정답" in ln]
    if not lines:
        return False, "정답 줄 없음"
    if not bench.check_final(answer, patterns):
        return False, "정답 불일치"
    return True, ""


def _question_of(chat):
    user = chat["messages"][1]["content"]
    return user.split("[질문]\n", 1)[-1].strip()


def load_seen(path=COLLECTED):
    seen = set()
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(hashlib.sha256(
                    _question_of(json.loads(line)).encode()).hexdigest())
    return seen


def collect(seed, limit=12, generate_fn=None, out_path=COLLECTED,
            write_log=True):
    if generate_fn is None:
        def generate_fn(prompt):
            text, tok_s, tokens = cache_agent._generate_prompt(
                prompt, temperature=0.0, num_predict=512)
            return text
    seen = load_seen(out_path)
    rows, kept = [], []
    started = time.perf_counter()
    for cat, question, patterns, expected, procedure in \
            bench.generate_generalization(seed)[:limit]:
        key = hashlib.sha256(question.encode()).hexdigest()
        if key in seen:
            rows.append({"category": cat, "question": question,
                         "kept": False, "reason": "같은 질문 중복"})
            continue
        note = f"[{cat}] {procedure}\n확인 방법: 중간값을 표에 적고 마지막 정답과 대조한다"
        try:
            answer = generate_fn(PROMPT.format(note=note, question=question))
        except Exception as e:
            rows.append({"category": cat, "question": question,
                         "kept": False, "reason": f"생성 실패: {e}"})
            continue
        ok, reason = verify(answer, patterns)
        rows.append({"category": cat, "question": question,
                     "expected": expected, "kept": ok, "reason": reason})
        if ok:
            seen.add(key)
            kept.append(to_chat({"notes": note, "question": question,
                                 "solution": answer.strip()}))
    if kept:
        with open(out_path, "a", encoding="utf-8") as f:
            for chat in kept:
                f.write(json.dumps(chat, ensure_ascii=False) + "\n")
    reasons = {}
    for r in rows:
        if not r["kept"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    total_collected = len(load_seen(out_path))
    summary = {"date": time.strftime("%Y-%m-%d %H:%M"), "seed": seed,
               "tried": len(rows), "kept": len(kept),
               "rejected_reasons": reasons,
               "total_collected": total_collected,
               "elapsed_s": round(time.perf_counter() - started, 1),
               "rows": rows}
    if write_log:
        (Path(out_path).parent / LOG.name).write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    return summary


def collect_many(seeds, limit=12, generate_fn=None, out_path=COLLECTED):
    """seed 여러 개를 차례로 수집하고 합계 로그를 남긴다.

    seed마다 저장하므로 중간에 끊겨도 통과분은 남고, 같은 질문은
    collect의 중복 검사가 걸러 재실행해도 겹치지 않는다.
    """
    started = time.perf_counter()
    runs = [collect(seed, limit=limit, generate_fn=generate_fn,
                    out_path=out_path, write_log=False) for seed in seeds]
    reasons = {}
    for r in runs:
        for k, v in r["rejected_reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    summary = {"date": time.strftime("%Y-%m-%d %H:%M"),
               "seeds": list(seeds),
               "tried": sum(r["tried"] for r in runs),
               "kept": sum(r["kept"] for r in runs),
               "rejected_reasons": reasons,
               "total_collected": runs[-1]["total_collected"] if runs else 0,
               "elapsed_s": round(time.perf_counter() - started, 1),
               "runs": [{k: r[k] for k in ("seed", "tried", "kept",
                                            "rejected_reasons",
                                            "total_collected", "elapsed_s")}
                        for r in runs],
               "rows": [row for r in runs for row in r["rows"]]}
    (Path(out_path).parent / LOG.name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", type=int, default=1,
                   help="기준 seed부터 연속으로 돌릴 seed 개수")
    p.add_argument("--limit", type=int, default=12)
    a = p.parse_args()
    base = a.seed if a.seed is not None else int(time.time())
    if a.seeds > 1:
        s = collect_many([base + i for i in range(a.seeds)], limit=a.limit)
        print(json.dumps({k: s[k] for k in
                          ("seeds", "tried", "kept", "rejected_reasons",
                           "total_collected", "elapsed_s")},
                         ensure_ascii=False))
    else:
        s = collect(base, limit=a.limit)
        print(json.dumps({k: s[k] for k in
                          ("seed", "tried", "kept", "rejected_reasons",
                           "total_collected", "elapsed_s")},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
