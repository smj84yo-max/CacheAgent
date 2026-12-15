# -*- coding: utf-8 -*-
"""시냅스 연결 종류 3종을 종류 판정에 붙인 뒤 보정·평가 측정.

보정: 기존 보정 문제문(seed 1797306000~2) + 시냅스 3종 템플릿
문제문 + 거부 질문. 평가: 기존 평가 문제문(seed 1797307000~2) +
바꿔 말한 질문 24개 + 거부 질문. 보정에서 고른 임계·여유를
평가에서 다시 고르지 않고, 기존 기본값(0.5/0.10) 점수도 함께 낸다.
실행은 PC(Ollama 임베딩)에서만 한다.
"""
import json
import time
from pathlib import Path

import family_detect as fd

BASE = Path(__file__).resolve().parent
OUT = BASE / "family_detect_synapse_last.json"

SYNAPSE_STATEMENTS = {
    "빗물 가두기":
        "함수 solve(h)를 작성하세요. h는 막대 높이 리스트입니다. "
        "비가 온 뒤 막대 사이에 고이는 물의 총량을 반환하세요.",
    "회문 분할 최소 개수":
        "함수 solve(s)를 작성하세요. 문자열 s를 회문인 조각들로 "
        "나눌 때 필요한 조각 개수의 최소값을 반환하세요. "
        "빈 문자열이면 0입니다.",
    "합이 K인 가장 긴 부분배열":
        "함수 solve(a, k)를 작성하세요. 정수 리스트 a에서 합이 "
        "정확히 k인 연속 부분배열의 최대 길이를 반환하세요. "
        "없으면 0입니다. 음수가 포함될 수 있습니다.",
}


def main():
    t0 = time.time()
    cal_items = [(p["statement"], p["family"])
                 for s in range(1797306000, 1797306003)
                 for p in fd._positive_problems(s)]
    cal_items += [(t, fam) for fam, t in SYNAPSE_STATEMENTS.items()]
    cal_items += [(t, None) for t in fd.NEGATIVES]
    cal_ranked = fd._ranked_set(cal_items)
    threshold, margin, cal_score = fd.calibrate(cal_ranked)

    eval_items = [(p["statement"], p["family"])
                  for s in range(1797307000, 1797307003)
                  for p in fd._positive_problems(s)]
    para_items = [(t, fam) for fam, texts in fd.PARAPHRASES.items()
                  for t in texts]
    neg_items = [(t, None) for t in fd.NEGATIVES]
    syn_items = [(t, fam) for fam, t in SYNAPSE_STATEMENTS.items()]
    sets = {}
    for name, items in [("eval_statement", eval_items),
                        ("eval_paraphrase", para_items),
                        ("eval_negative", neg_items),
                        ("synapse_statement", syn_items)]:
        ranked = fd._ranked_set(items)
        sets[name] = {
            "at_old_defaults": fd._score(ranked, 0.5, 0.10),
            "at_calibrated": fd._score(ranked, threshold, margin),
            "details": [
                {"label": label,
                 "detected_old": fd.decide(r, 0.5, 0.10, text=text)[0],
                 "detected_cal": fd.decide(
                     r, threshold, margin, text=text)[0],
                 "top": [(f, round(s, 4)) for f, s in r[:2]]}
                for label, r, text in ranked],
        }
    result = {"date": time.strftime("%Y-%m-%d %H:%M"),
              "candidates": fd.candidates(),
              "calibration": {"threshold": threshold, "margin": margin,
                              "score": cal_score,
                              "at_old_defaults": fd._score(
                                  cal_ranked, 0.5, 0.10)},
              "sets": sets,
              "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "sets"},
                     ensure_ascii=False))
    for name, s in sets.items():
        print(name, "old", s["at_old_defaults"],
              "cal", s["at_calibrated"])
        for d in s["details"]:
            if d["detected_old"] != d["label"]:
                print("  miss(old)", d["label"], "->",
                      d["detected_old"], d["top"])


if __name__ == "__main__":
    main()
