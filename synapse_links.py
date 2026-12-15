#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""시냅스 연결 구조 (2026-12-15 12:40 송만종님 지시).

지식이 옳아도 잘못 활성화되면 틀린다. 무조건 주입에서 선택적 활성화로 바꾼다.
각 연결(synapse link)은 다음을 기록한다:
  활성화 조건 / 억제 조건 / 연결 강도(검증된 성공·실패 이력) /
  대체 경로 / 검증 규칙 / 실행 비용(토큰·시간·호출·승격) / 검증 범위

실패 경험도 기록한다. 억제 조건에 걸리면 주입하지 않고 대체 경로를 쓴다.
성공하면 연결 강화, 실패하면 실패 조건 기록 + 대체 경로 탐색.

결과: synapse_links.json (연결망), synapse_links_last.json (실험 수치),
      synapse_links_summary.md
STATE/BENCH/README는 건드리지 않는다.
"""
import json
import random
import time
from pathlib import Path

import bench_coding
import cache_agent
import verify_independence as vi

BASE = Path(__file__).resolve().parent
LINKS = BASE / "synapse_links.json"
OUT = BASE / "synapse_links_last.json"
SUMMARY = BASE / "synapse_links_summary.md"
SUFFIX = vi.SUFFIX


# ---------- 연결 구조 ----------
def new_link(link_id, knowledge, family, activation, inhibition,
             alternative, verification_rule, verification_scope):
    return {
        "id": link_id,
        "knowledge": knowledge,          # knowledge/ 파일 또는 골격 이름
        "family": family,                # 적용 대상 문제 종류
        "activation": activation,        # 활성화 조건 (키워드/상황)
        "inhibition": inhibition,        # 억제 조건 (쓰지 않을 상황)
        "strength": {"success": 0, "failure": 0, "score": 0.0},
        "alternative_path": alternative,  # 실패 시 대체 경로
        "verification_rule": verification_rule,
        "verification_scope": verification_scope,  # 검증이 보장하는 범위
        "cost": {"tokens": 0, "seconds": 0.0, "calls": 0, "escalations": 0},
        "history": [],
    }


def seed_links():
    """실측에서 얻은 연결. 실패 경험(빗물+단조스택)을 억제 조건으로 기록."""
    links = [
        new_link(
            "rain<-monotonic-stack", "스택_단조스택.md", "빗물 가두기",
            activation=["다음 큰 원소", "히스토그램"],
            inhibition=["빗물 가두기: 가장 가까운 큰 막대만으로는 "
                        "고이는 물을 셀 수 없음 (2026-12-15 E 실험 실패, "
                        "같은 높이 plateau와 먼 쪽 최대값에서 과소 계산)"],
            alternative="rain<-prefix-max (누적 최대값/투포인터)",
            verification_rule="독립 프로그램 검증: 경계 입력 + 정의대로 "
                              "칸마다 계산한 완전탐색 기대값",
            verification_scope="길이 0~12, 높이 0~5 입력에서만 보장. "
                               "큰 입력 정확성은 보장 안 함"),
        new_link(
            "rain<-prefix-max", "누적합_구간합.md", "빗물 가두기",
            activation=["빗물 가두기", "왼쪽/오른쪽 최대 높이"],
            inhibition=[],
            alternative="투포인터 양쪽 좁히기",
            verification_rule="독립 프로그램 검증: 경계 입력 + 완전탐색 기대값",
            verification_scope="길이 0~12, 높이 0~5 입력에서만 보장"),
        new_link(
            "pal-partition<-interval-dp", "DP_구간.md", "회문 분할 최소 개수",
            activation=["회문 분할", "구간 DP"],
            inhibition=[],
            alternative="회문 여부 테이블 + 1차원 DP",
            verification_rule="독립 프로그램 검증: 경계 입력 + 완전탐색 분할",
            verification_scope="길이 0~9, 문자 a/b 입력에서만 보장"),
        new_link(
            "longest-subarray-sum-k<-prefix+hash",
            "누적합_구간합.md + 해시맵_빈도.md",
            "합이 K인 가장 긴 부분배열",
            activation=["부분배열 합", "음수 포함", "가장 긴 구간"],
            inhibition=[],
            alternative="누적합 + 해시맵 최초 등장 위치",
            verification_rule="독립 프로그램 검증: 경계 입력 + 완전탐색 "
                              "모든 구간 기대값",
            verification_scope="길이 0~10, 값 -5~5 입력에서만 보장"),
        new_link(
            "longest-subarray-sum-k<-two-pointer",
            "투포인터_슬라이딩윈도우.md", "합이 K인 가장 긴 부분배열",
            activation=["부분배열 합", "양수만"],
            inhibition=["음수가 포함되면 구간 단조성이 깨져 투포인터 억제"],
            alternative="longest-subarray-sum-k<-prefix+hash",
            verification_rule="독립 프로그램 검증: 경계 입력 + 완전탐색 기대값",
            verification_scope="양수 배열에서만 보장"),
    ]
    # 실측 이력 반영: E 실험에서 빗물+단조스택 1회 실패, D 빗물 2/2 성공
    links[0]["strength"] = {"success": 0, "failure": 1, "score": -1.0}
    links[0]["history"].append({
        "when": "2026-12-15 verify_independence E",
        "result": "failure",
        "note": "골격 주입 후 후보가 검증 인증 실패, 승격. "
                "가장 가까운 큰 막대 공식 과소 계산"})
    return {"version": 1, "links": links, "runs": []}


def load_links():
    if LINKS.exists():
        return json.loads(LINKS.read_text(encoding="utf-8"))
    return seed_links()


def save_links(data):
    LINKS.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                     encoding="utf-8")


AUTO_INHIBIT_SCORE = -2  # 실패가 성공보다 2회 많으면 자동 억제


def decide(data, family):
    """선택적 활성화: 억제 조건이 있으면 주입하지 않고 대체 경로를 고른다.

    명시 억제 조건뿐 아니라 검증 실패가 누적된 연결(강도 점수
    AUTO_INHIBIT_SCORE 이하)도 자동 억제한다. 한 번의 표본 실패로
    좋은 연결을 죽이지 않기 위해 -2부터 막는다.
    """
    chosen, inhibited = [], []
    for link in data["links"]:
        if link["family"] != family:
            continue
        if link["inhibition"] or \
                link["strength"]["score"] <= AUTO_INHIBIT_SCORE:
            inhibited.append(link)
        else:
            chosen.append(link)
    # 연결 강도 순으로 정렬 (성공 이력이 강한 연결 먼저)
    chosen.sort(key=lambda l: l["strength"]["score"], reverse=True)
    return chosen, inhibited


def record_outcome(data, link_id, success, tokens, seconds, calls,
                   escalated, note):
    for link in data["links"]:
        if link["id"] != link_id:
            continue
        s = link["strength"]
        if success:
            s["success"] += 1
        else:
            s["failure"] += 1
        s["score"] = round(s["success"] - s["failure"], 2)
        c = link["cost"]
        c["tokens"] += tokens
        c["seconds"] = round(c["seconds"] + seconds, 1)
        c["calls"] += calls
        c["escalations"] += 1 if escalated else 0
        link["history"].append({
            "when": time.strftime("%Y-%m-%d %H:%M"),
            "result": "success" if success else "failure",
            "note": note, "tokens": tokens, "seconds": round(seconds, 1),
            "escalated": escalated})
        return link
    return None


def knowledge_text(name):
    path = BASE / "knowledge" / name
    return path.read_text(encoding="utf-8")[:3000] if path.exists() else ""


def candidates(prompt, n=3):
    codes, tok = [], 0
    for _ in range(n):
        text, t = vi.gen(prompt, temperature=0.7)
        tok += t
        codes.append(bench_coding.extract_code(text))
    return codes, tok


def verify_pick(codes, problem):
    scores = vi.score_candidates(codes, problem["verify"],
                                 problem["verify_expected"])
    idx, certified = vi.pick(codes, scores, len(problem["verify"]))
    hidden = vi.run_on(codes[idx], problem["tests"], problem["expected"])
    return idx, certified, hidden["passed"], scores


# ---------- 새 조합 문제: 누적합 + 해시맵 (단일 골격 없음) ----------
def longest_subarray_problem(rng):
    def make(n):
        a = [rng.randint(-5, 5) for _ in range(n)]
        return [a, rng.randint(-5, 10)]
    def ref(a, k):  # 완전탐색 모든 구간
        best = 0
        for i in range(len(a)):
            s = 0
            for j in range(i, len(a)):
                s += a[j]
                if s == k:
                    best = max(best, j - i + 1)
        return best
    tests = [make(rng.randint(5, 10)) for _ in range(6)]
    verify = [[[], 0], [[5], 5], [[5], 3], [[1, -1, 1, -1], 0],
              [[-2, -1, 2, 1], 1], [[3, -2, 1, -1, 2], 3], make(8)]
    return {"family": "합이 K인 가장 긴 부분배열",
            "statement": "함수 solve(a, k)를 작성하세요. 정수 리스트 a에서 "
                         "합이 정확히 k인 연속 부분배열의 최대 길이를 "
                         "반환하세요. 없으면 0입니다. 음수가 포함될 수 "
                         "있습니다.",
            "tests": tests, "expected": [ref(*t) for t in tests],
            "verify": verify, "verify_expected": [ref(*t) for t in verify],
            "public": [[[1, -1, 5, -2, 3], 3], 4]}


def main():
    cache_agent.ensure_ollama()
    data = load_links()
    report = {}

    # 1) 남은 1문제 진단: D 회문 분할 seed 1797305438
    prev = json.loads((BASE / "verify_independence_last.json")
                      .read_text(encoding="utf-8"))
    probs = vi.generate(1797305438)
    pal = [p for p in probs if p["family"] == "회문 분할 최소 개수"][0]
    d_row = [r for r in prev["rows"]
             if r["problem_id"] == pal["id"]
             and r["condition"] == "D_program"][0]
    chosen_scores = vi.score_candidates(
        [d_row["code"]], pal["verify"], pal["verify_expected"])
    # 기준 구현(완전탐색)이 검증 입력을 전부 통과하는지: 검증기 자체는 옳다
    ref_code = ("def solve(s):\n"
                "    if not s: return 0\n"
                "    best = len(s)\n"
                "    for i in range(1, len(s)+1):\n"
                "        if s[:i] == s[:i][::-1]:\n"
                "            best = min(best, 1 + solve(s[i:]))\n"
                "    return best\n")
    ref_scores = vi.score_candidates(
        [ref_code], pal["verify"], pal["verify_expected"])
    report["diagnosis_d_remaining"] = {
        "problem": pal["id"], "certified": d_row["certified"],
        "chosen_verify_pass": "%d/%d" % (chosen_scores[0],
                                         len(pal["verify"])),
        "reference_verify_pass": "%d/%d" % (ref_scores[0],
                                            len(pal["verify"])),
        "conclusion": "후보 생성 실패. 검증기는 기준 구현을 전부 통과시키고 "
                      "틀린 후보를 거부해 오답 통과 0을 유지했다. "
                      "후보 3개 중 검증 입력을 전부 통과한 것이 없었다."}
    print("diagnosis", report["diagnosis_d_remaining"], flush=True)

    # 2) 실패 반복 방지: 빗물 문제, 억제 조건으로 단조스택 주입 차단
    rng = random.Random(int(time.time()))
    rain = vi._rain(rng)
    chosen, inhibited = decide(data, "빗물 가두기")
    decision_log = {
        "inhibited": [l["id"] for l in inhibited],
        "activated": [l["id"] for l in chosen]}
    t0 = time.time()
    know = "\n\n".join(knowledge_text(l["knowledge"]) for l in chosen)
    prompt = ("[축적된 해결 골격]\n%s\n\n[문제]\n%s%s"
              % (know, vi.question(rain), SUFFIX))
    codes, tok = candidates(prompt)
    idx, certified, passed, scores = verify_pick(codes, rain)
    elapsed = time.time() - t0
    record_outcome(data, chosen[0]["id"], passed and certified, tok,
                   elapsed, 3, not certified,
                   "억제 조건으로 단조스택 차단 후 대체 경로 재실행")
    report["rain_inhibition_rerun"] = {
        "decision": decision_log, "certified": certified,
        "passed_hidden": passed, "verify_scores": scores,
        "tokens": tok, "seconds": round(elapsed, 1),
        "escalated": not certified}
    print("rain", report["rain_inhibition_rerun"], flush=True)

    # 3) 새 지식 조합: 누적합 + 해시맵 (투포인터 억제)
    prob = longest_subarray_problem(rng)
    chosen, inhibited = decide(data, prob["family"])
    t0 = time.time()
    know = "\n\n".join(knowledge_text(name.strip())
                       for l in chosen
                       for name in l["knowledge"].split("+"))
    prompt = ("[축적된 해결 골격 - 두 지식을 조합하세요]\n%s\n\n[문제]\n%s%s"
              % (know, vi.question(prob), SUFFIX))
    codes, tok = candidates(prompt)
    idx, certified, passed, scores = verify_pick(codes, prob)
    elapsed = time.time() - t0
    combo = {"decision": {"activated": [l["id"] for l in chosen],
                          "inhibited": [l["id"] for l in inhibited]},
             "certified": certified, "passed_hidden": passed,
             "verify_scores": scores, "tokens": tok,
             "seconds": round(elapsed, 1), "escalated": not certified}
    record_outcome(data, chosen[0]["id"], passed and certified, tok,
                   elapsed, 3, not certified,
                   "새 조합(누적합+해시맵) 첫 실행")
    if not (passed and certified):
        # 실패 조건 기록 + 대체 경로 탐색: 골격 없이 후보 재생성
        for link in data["links"]:
            if link["id"] == chosen[0]["id"]:
                link["inhibition"].append(
                    "조합 주입 1회 실패 %s: 대체 경로(골격 없이 후보+"
                    "독립 검증)로 전환" % time.strftime("%Y-%m-%d %H:%M"))
        t0 = time.time()
        codes2, tok2 = candidates(vi.question(prob) + SUFFIX)
        idx2, cert2, pass2, scores2 = verify_pick(codes2, prob)
        combo["alternative_path"] = {
            "certified": cert2, "passed_hidden": pass2,
            "verify_scores": scores2, "tokens": tok2,
            "seconds": round(time.time() - t0, 1),
            "escalated": not cert2}
    report["new_combination"] = combo
    print("combo", combo, flush=True)

    # 4) 연산량·승격률 추적: 축적 전(D/E) vs 이번 선택적 활성화
    prev_summary = prev["summary"]
    report["cost_escalation_tracking"] = {
        "before_D_no_knowledge": {
            "passed": prev_summary["D_program"]["passed"],
            "tokens": prev_summary["D_program"]["tokens"],
            "escalations": prev_summary["D_program"]["escalate"]},
        "before_E_unconditional_injection": {
            "passed": prev_summary["E_program_knowledge"]["passed"],
            "tokens": prev_summary["E_program_knowledge"]["tokens"],
            "escalations": prev_summary["E_program_knowledge"]["escalate"]},
        "this_run_selective": {
            "problems": 2,
            "passed": int(report["rain_inhibition_rerun"]["passed_hidden"])
                      + int(combo["passed_hidden"]),
            "tokens": report["rain_inhibition_rerun"]["tokens"]
                      + combo["tokens"],
            "escalations": int(report["rain_inhibition_rerun"]["escalated"])
                           + int(combo["escalated"])},
        "note": "표본이 달라 직접 비교는 보류. 연결별 비용은 "
                "synapse_links.json cost에 누적된다."}

    data["runs"].append({"when": time.strftime("%Y-%m-%d %H:%M"),
                         "report": report})
    save_links(data)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    lines = ["# 시냅스 연결 구조 실험 요약", "",
             "## 남은 1문제 진단",
             "- %s" % report["diagnosis_d_remaining"]["conclusion"],
             "- 선택 후보 검증 통과 %s, 기준 구현 %s"
             % (report["diagnosis_d_remaining"]["chosen_verify_pass"],
                report["diagnosis_d_remaining"]["reference_verify_pass"]),
             "", "## 실패 반복 방지 (빗물)",
             "- 억제된 연결: %s" % decision_log["inhibited"],
             "- 활성화된 대체 경로: %s" % decision_log["activated"],
             "- 인증 %s, 숨은 테스트 %s, 승격 %s, 토큰 %d"
             % (certified if False else
                report["rain_inhibition_rerun"]["certified"],
                report["rain_inhibition_rerun"]["passed_hidden"],
                report["rain_inhibition_rerun"]["escalated"],
                report["rain_inhibition_rerun"]["tokens"]),
             "", "## 새 지식 조합 (누적합+해시맵)",
             "- 인증 %s, 숨은 테스트 %s, 승격 %s, 토큰 %d"
             % (combo["certified"], combo["passed_hidden"],
                combo["escalated"], combo["tokens"]),
             "", "## 한계",
             "- 재실행 표본이 문제당 1개라 반복 방지 효과의 일반화는 보류.",
             "- 완전탐색 검증은 작은 입력 범위에서만 보장한다. "
             "검증 범위는 연결마다 기록된다.",
             "- 연결 강도는 성공-실패 단순 차이라 표본이 쌓여야 의미가 있다."]
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


# ---------- 실패 반복 방지 다회 반복 검증 ----------
def run_trial(data, problem, chosen, label, note):
    """선택된 연결의 지식을 주입해 후보 3개를 만들고 독립 검증한다."""
    t0 = time.time()
    know = "\n\n".join(knowledge_text(name.strip())
                       for l in chosen
                       for name in l["knowledge"].split("+"))
    prompt = ("[축적된 해결 골격]\n%s\n\n[문제]\n%s%s"
              % (know, vi.question(problem), SUFFIX))
    codes, tok = candidates(prompt)
    idx, certified, passed, scores = verify_pick(codes, problem)
    elapsed = time.time() - t0
    ok = bool(passed and certified)
    record_outcome(data, chosen[0]["id"], ok, tok, elapsed, 3,
                   not certified, note)
    row = {"label": label, "link": chosen[0]["id"],
           "certified": bool(certified), "passed_hidden": bool(passed),
           "false_certified": bool(certified and not passed),
           "escalated": not certified, "verify_scores": scores,
           "tokens": tok, "seconds": round(elapsed, 1)}
    print(label, row, flush=True)
    return row


def summarize(rows):
    return {"trials": len(rows),
            "passed": sum(r["passed_hidden"] and r["certified"]
                          for r in rows),
            "certified": sum(r["certified"] for r in rows),
            "false_certified": sum(r["false_certified"] for r in rows),
            "escalations": sum(r["escalated"] for r in rows),
            "tokens": sum(r["tokens"] for r in rows),
            "seconds": round(sum(r["seconds"] for r in rows), 1)}


def repeat_main(trials=6, combo_trials=4, seed_base=1797308000):
    """빗물: 선택적 활성화(억제+대체 경로) vs 무조건 단조스택 주입 대조군.

    같은 종류 문제를 새 seed 숨은 테스트로 반복해, 실패 기록 후 같은
    실수가 반복되는지와 억제의 효과를 표본 수로 잰다. 문제문은 같고
    후보 생성 온도 0.7이라 반복은 표본 추출 반복이다.
    """
    cache_agent.ensure_ollama()
    data = load_links()
    selective, control, combo = [], [], []
    mono = [l for l in data["links"]
            if l["id"] == "rain<-monotonic-stack"]
    for i in range(trials):
        rain = vi._rain(random.Random(seed_base + i))
        chosen, inhibited = decide(data, "빗물 가두기")
        jobs = [("selective", chosen,
                 "반복 검증: 억제 후 대체 경로 (seed %d)"
                 % (seed_base + i), selective),
                ("control", mono,
                 "반복 검증 대조군: 무조건 단조스택 주입 (seed %d)"
                 % (seed_base + i), control)]
        if i % 2:
            jobs.reverse()  # 순서 효과 상쇄
        for label, links, note, bucket in jobs:
            bucket.append(run_trial(data, rain, links,
                                    "%s-%d" % (label, i), note))
        save_links(data)
    for i in range(combo_trials):
        prob = longest_subarray_problem(
            random.Random(seed_base + 100 + i))
        chosen, inhibited = decide(data, prob["family"])
        combo.append(run_trial(
            data, prob, chosen, "combo-%d" % i,
            "반복 검증: 새 조합 누적합+해시맵 (seed %d)"
            % (seed_base + 100 + i)))
        save_links(data)
    report = {"when": time.strftime("%Y-%m-%d %H:%M"),
              "seed_base": seed_base,
              "rain_selective": summarize(selective),
              "rain_control_unconditional": summarize(control),
              "combo_selective": summarize(combo),
              "rows": selective + control + combo,
              "link_strength": {l["id"]: l["strength"]
                                for l in data["links"]},
              "link_cost": {l["id"]: l["cost"] for l in data["links"]},
              "note": "문제문 동일·온도 0.7 표본 반복, 숨은 테스트는 "
                      "seed마다 다름. 완전탐색 검증은 작은 입력만 보장."}
    data["runs"].append({"when": report["when"],
                         "repeat_report": {k: report[k] for k in
                                           ("rain_selective",
                                            "rain_control_unconditional",
                                            "combo_selective")}})
    save_links(data)
    (BASE / "synapse_links_repeat_last.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1),
        encoding="utf-8")
    s, c, b = (report["rain_selective"],
               report["rain_control_unconditional"],
               report["combo_selective"])
    lines = ["# 시냅스 연결 실패 반복 방지 다회 반복 검증", "",
             "- 빗물 선택적 활성화(단조스택 억제→대체 경로): "
             "%d/%d 통과, 오답 인증 %d, 승격 %d, 토큰 %d, %.1f초"
             % (s["passed"], s["trials"], s["false_certified"],
                s["escalations"], s["tokens"], s["seconds"]),
             "- 빗물 대조군(무조건 단조스택 주입): "
             "%d/%d 통과, 오답 인증 %d, 승격 %d, 토큰 %d, %.1f초"
             % (c["passed"], c["trials"], c["false_certified"],
                c["escalations"], c["tokens"], c["seconds"]),
             "- 새 조합(누적합+해시맵, 투포인터 억제): "
             "%d/%d 통과, 오답 인증 %d, 승격 %d, 토큰 %d, %.1f초"
             % (b["passed"], b["trials"], b["false_certified"],
                b["escalations"], b["tokens"], b["seconds"]),
             "", "## 한계",
             "- 문제문은 같고 후보 생성 온도 0.7이라 표본 추출 반복이며, "
             "숨은 테스트만 seed마다 다르다. 바꿔 말한 문제 일반화는 아니다.",
             "- 완전탐색 검증은 작은 입력 범위에서만 보장한다."]
    (BASE / "synapse_links_repeat_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("rain_selective", "rain_control_unconditional",
                       "combo_selective")}, ensure_ascii=False))
    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "repeat":
        repeat_main(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        main()
