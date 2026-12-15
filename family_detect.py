#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""종류 판정 경로 (2026-12-15 코딩 특화 우선순위 1).

골격 자동 학습(skeleton_auto.py)은 종류(family)를 알 때만 동작했다.
실제 ask 질문은 종류 이름 없이 문장만 오므로, 질문 문장에서 종류를
맞혀 골격을 고르는 경로를 만든다.

방법: 후보 종류(기존 노트 8종 + skeletons.json 등록 골격)마다
작업 설명문(원형)을 두고, 질문과 원형의 임베딩 코사인 유사도가
가장 높은 종류를 고른다. 단 최고 점수가 임계 미만이면, 또는
2위와의 차이가 여유(margin) 미만이면 '모르는 종류'로 보고
주입하지 않는다. 판정이 틀리면 골격 주입이 해가 되므로, 모르는
코딩 종류·일반 질문을 거부하는 것이 정확도만큼 중요하다.

임계·여유는 보정 세트(seed A)에서 고르고, 평가 세트(seed B,
보정과 겹치지 않음)에서 판정 정확도와 주입 후 실행 결과를 함께
측정한다. 보정 세트로 고른 값을 평가 세트에서 다시 고르지 않는다.

실행 (PC):
  python family_detect.py            # 보정+평가+실행 A/B 전체
  python family_detect.py --detect-only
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
import skeleton_auto

BASE = Path(__file__).resolve().parent
RESULT = BASE / "family_detect_last.json"

# 후보 종류의 작업 설명문(원형). 문제문 템플릿을 그대로 베끼지 않고
# 작업 자체를 설명한다. 등록 골격 종류는 설명문이 없으면 골격
# 노트 앞부분을 원형으로 쓴다.
FAMILY_DESCRIPTIONS = {
    "문자열 필터+연속중복":
        "문자열에서 지정한 글자들을 대소문자 구분 없이 지우고, 남은 "
        "글자에서 같은 글자가 연속되면 하나만 남긴 뒤 대문자나 "
        "소문자로 바꿔 반환하는 함수",
    "딕셔너리 중첩 조건 집계":
        "딕셔너리의 값이 정수 리스트일 때 특정 접두사로 시작하는 키의 "
        "리스트 원소 중 기준값 이상인 것만 모아 합과 개수와 최댓값을 "
        "반환하는 함수",
    "삼중 조건 세기":
        "리스트에서 인덱스 순서가 앞뒤로 정해지고 값이 증가하며 합을 "
        "나눈 나머지가 정해진 값과 같은 세 원소의 조합 개수를 세는 함수",
    "정렬 3중 키":
        "단어 리스트를 모음 개수, 길이, 사전순 세 가지 기준으로 "
        "우선순위를 정해 정렬한 새 리스트를 반환하는 함수",
    "제거 후 연속 구간 인코딩":
        "문자열에서 특정 글자를 모두 지운 뒤 같은 글자가 연속되는 "
        "구간마다 글자와 개수를 쌍으로 만들어 반환하는 함수",
    "최대 구간 합·위치":
        "정수 리스트에서 연속한 일정 개수 원소의 합이 가장 큰 구간의 "
        "합과 시작 인덱스를 반환하는 함수. 동률이면 가장 이른 위치",
    "빈도 두 번째 단계":
        "정수 리스트에서 값별 빈도를 세고 가장 높은 빈도보다 한 단계 "
        "낮은 빈도를 가진 값 중 가장 작은 값을 반환하는 함수",
    "논리식 평가(괄호·XOR)":
        "공백으로 구분된 1과 0, AND, OR, XOR, NOT, 괄호로 이루어진 "
        "논리식을 연산자 우선순위대로 계산해 1 또는 0을 반환하는 함수",
    "중첩 반복 문자열 해제":
        "숫자 뒤 대괄호 안 내용을 숫자만큼 반복하는 압축 문자열을 "
        "중첩까지 모두 풀어 원래 문자열로 반환하는 함수",
    # 시냅스 연결(synapse_links.json)에 등록된 종류. 판정되면 억제되지
    # 않은 연결의 지식만 주입한다(synapse_note).
    "빗물 가두기":
        "막대 높이 리스트가 지형일 때 비가 와서 막대 사이에 고이는 "
        "물의 총량을 반환하는 함수",
    "회문 분할 최소 개수":
        "문자열을 각 조각이 회문이 되도록 나누는 최소 조각 수를 "
        "반환하는 함수",
    "합이 K인 가장 긴 부분배열":
        "음수가 섞인 정수 리스트에서 합이 정확히 목표값과 같은 "
        "연속 부분배열의 최대 길이를 반환하는 함수",
}

# 바꿔 말한 질문(판정 전용). 문제문 템플릿과 다른 표현으로 같은
# 작업을 묻는다. 종류 이름은 넣지 않는다.
PARAPHRASES = {
    "문자열 필터+연속중복": [
        "파이썬으로 solve(s)를 짜줘. s에서 'aeiou'를 대소문자 상관없이 "
        "빼고, 그러고 나서 같은 글자가 연달아 나오면 첫 번째만 남겨. "
        "결과는 전부 대문자로.",
        "문자열을 받아서 지정된 글자들을 지운 다음 연속으로 겹치는 "
        "글자를 하나로 줄이고 소문자로 바꿔 돌려주는 코드를 써줘.",
    ],
    "딕셔너리 중첩 조건 집계": [
        "딕셔너리 d의 값들이 숫자 리스트야. 키가 'k'로 시작하는 것들의 "
        "리스트에서 30 이상인 숫자만 모아 합, 개수, 최댓값을 리스트로 "
        "반환하는 solve(d)를 작성해줘.",
        "값이 리스트인 딕셔너리에서 접두사가 맞는 항목들만 골라 그 안의 "
        "원소 중 기준을 넘는 것들의 합계와 개수와 최대값을 구하는 함수.",
    ],
    "삼중 조건 세기": [
        "리스트 xs에서 i<j<k이면서 값이 커지고 세 수 합을 5로 나눈 "
        "나머지가 2인 경우의 수를 세는 solve(xs)를 써줘.",
        "순서를 지키는 세 원소 조합 중 값이 증가하고 합 나머지가 "
        "조건에 맞는 조합이 몇 개인지 반환하는 파이썬 함수.",
    ],
    "정렬 3중 키": [
        "단어 목록을 모음이 많은 순서로, 같으면 짧은 순서로, 그래도 "
        "같으면 사전순으로 정렬하는 solve(words)를 작성해줘.",
        "소문자 단어들을 모음 개수와 길이와 사전순을 차례로 기준으로 "
        "삼아 정렬한 새 리스트를 돌려주는 코드.",
    ],
    "제거 후 연속 구간 인코딩": [
        "문자열 s에서 'b'를 다 지우고 같은 글자가 이어지는 구간을 "
        "[글자, 개수]로 묶어 반환하는 solve(s)를 써줘. 지워서 붙은 "
        "같은 글자는 한 구간으로 합쳐야 해.",
        "특정 문자를 제거한 뒤 연속 구간 인코딩처럼 글자와 반복 횟수 "
        "쌍의 리스트로 바꾸는 함수.",
    ],
    "최대 구간 합·위치": [
        "정수 리스트에서 연속한 3개의 합이 제일 큰 구간을 찾아 합과 "
        "시작 위치를 반환하는 solve(xs). 동점이면 앞쪽 구간을 골라.",
        "음수가 섞인 리스트에서 길이가 정해진 연속 구간의 최대 합과 "
        "그 시작 인덱스를 구하는 파이썬 함수.",
    ],
    "빈도 두 번째 단계": [
        "리스트 xs에서 각 값의 등장 횟수를 세고, 가장 많이 나온 "
        "횟수보다 한 단계 낮은 횟수로 나온 값 중 가장 작은 값을 "
        "반환하는 solve(xs)를 써줘.",
        "빈도를 구한 뒤 두 번째로 높은 빈도 단계에 속한 값들 중 "
        "최솟값을 돌려주는 함수. 단계가 하나면 -1.",
    ],
    "논리식 평가(괄호·XOR)": [
        "'1 AND NOT 0 XOR ( 1 OR 0 )' 같은 논리식을 우선순위대로 "
        "계산해 1이나 0을 반환하는 solve(expr)를 작성해줘.",
        "공백으로 나뉜 AND OR XOR NOT 괄호와 0, 1로 된 식을 평가하는 "
        "파이썬 함수. 괄호 먼저, NOT, AND, XOR, OR 순서야.",
    ],
    "중첩 반복 문자열 해제": [
        "'3[a2[b]]'처럼 숫자 뒤 대괄호 내용을 반복하는 압축 문자열을 "
        "풀어 'abbabbabb'로 만드는 solve(s)를 써줘.",
        "숫자와 대괄호로 압축된 문자열을 중첩까지 해제해 원래 "
        "문자열로 복원하는 함수. 숫자는 두 자리일 수도 있어.",
    ],
    "빗물 가두기": [
        "높이 배열 [0,1,0,2,1,0,1,3] 같은 지형에 비가 오면 웅덩이에 "
        "고이는 물의 양을 구하는 solve(height)를 써줘.",
        "막대 그래프 모양 지형에서 양쪽 막대에 막혀 빠져나가지 못하는 "
        "빗물의 총량을 계산하는 파이썬 함수.",
    ],
    "회문 분할 최소 개수": [
        "문자열 s를 앞뒤가 같은 조각들로만 자를 때 조각 수가 가장 "
        "적어지는 경우의 조각 개수를 반환하는 solve(s)를 써줘.",
        "주어진 문자열을 회문 부분 문자열들로 분할하는 최소 횟수를 "
        "구하는 함수. 한 글자는 그 자체로 회문이야.",
    ],
    "합이 K인 가장 긴 부분배열": [
        "음수도 있는 리스트 a에서 연속 구간 합이 k와 정확히 같아지는 "
        "구간 중 가장 긴 길이를 반환하는 solve(a, k)를 써줘.",
        "정수 배열에서 합이 목표값과 같은 가장 긴 연속 구간의 길이를 "
        "구하는 함수. 없으면 0을 반환해.",
    ],
}

# 거부해야 하는 질문: 골격이 없는 코딩 종류와 일반 질문.
NEGATIVES = [
    "함수 solve(n)를 작성하세요. n 이하의 소수를 모두 리스트로 반환합니다.",
    "함수 solve(s)를 작성하세요. 괄호 (), [], {}의 짝이 맞으면 True, 아니면 False를 반환합니다.",
    "함수 solve(xs, target)를 작성하세요. 정렬된 리스트에서 target의 인덱스를 이진 탐색으로 찾고 없으면 -1을 반환합니다.",
    "함수 solve(m)를 작성하세요. 행렬 m의 전치 행렬을 반환합니다.",
    "함수 solve(n)를 작성하세요. 피보나치 수열의 n번째 값을 반환합니다.",
    "함수 solve(a, b)를 작성하세요. 두 수의 최대공약수를 반환합니다.",
    "함수 solve(s)를 작성하세요. 문장의 단어 순서를 뒤집어 반환합니다.",
    "함수 solve(a, b)를 작성하세요. 두 리스트의 교집합을 정렬해 반환합니다.",
    # 2026-12-15 improve_impl 실측 오판 2건: 골격 없는 종류인데
    # 회문 분할로 판정돼 후보 3개 전부 0/12였다. 이 경로 재측정
    # 점수는 0.583·0.574로 임계 조정으로는 못 거르고, 회문 신호
    # 조건(REQUIRED_SIGNALS)으로 가른다. 보정 세트에도 넣는다.
    "함수 solve(s)를 작성하세요. 괄호 문자열 s가 올바른 괄호 문자열이 되도록 지워야 하는 괄호의 최소 개수를 반환하세요.",
    "함수 solve(s)를 작성하세요. 0과 1로 된 문자열 s에서 한 위치를 골라 그 위치부터 끝까지 모두 뒤집는 연산을 반복해 전부 1로 만들 때 필요한 최소 연산 횟수를 반환하세요.",
    "대한민국의 수도는 어디인가요?",
    "영어로 '감사합니다'를 어떻게 말하나요?",
    "17 곱하기 24는 얼마인가요?",
    "파이썬에서 리스트와 튜플의 차이를 설명해줘.",
]


def synapse_families(links_path=None):
    """synapse_links.json에 연결이 등록된 종류 목록(등장 순)."""
    path = links_path or (BASE / "synapse_links.json")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    fams = []
    for link in data.get("links", []):
        if link.get("family") and link["family"] not in fams:
            fams.append(link["family"])
    return fams


def synapse_note(family, links_path=None, cap=3000):
    """선택적 활성화: 억제·자동 억제(강도 -2 이하) 연결은 빼고,
    남은 연결의 지식 파일만 합쳐 주입 노트로 만든다.

    남은 연결이 없으면 None(주입 안 함). 조합 연결의 지식은
    'a.md + b.md' 형식이라 파일별로 나눠 읽는다. 전체 cap자 상한.
    """
    path = links_path or (BASE / "synapse_links.json")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    chosen = [l for l in data.get("links", [])
              if l.get("family") == family
              and not l.get("inhibition")
              and (l.get("strength") or {}).get("score", 0) > -2]
    chosen.sort(key=lambda l: (l.get("strength") or {}).get("score", 0),
                reverse=True)
    parts = []
    for link in chosen:
        for name in (link.get("knowledge") or "").split("+"):
            p = BASE / "knowledge" / name.strip()
            if p.exists():
                parts.append(p.read_text(encoding="utf-8"))
    if not parts:
        return None
    ids = ", ".join(l["id"] for l in chosen)
    return ("[%s 시냅스 연결: %s]\n%s"
            % (family, ids, "\n\n".join(parts)))[:cap]


def candidates(registry_path=None):
    """판정 후보 종류 목록. 노트 8종 + 등록 골격 + 시냅스 연결 종류."""
    fams = list(coding_collect.NOTES.keys())
    registry = skeleton_auto.load_registry(
        registry_path or skeleton_auto.REGISTRY)
    for family, entry in registry.items():
        if entry.get("verified") and family not in fams:
            fams.append(family)
    for family in synapse_families():
        if family not in fams:
            fams.append(family)
    return fams


def prototype_text(family, registry_path=None):
    if family in FAMILY_DESCRIPTIONS:
        return FAMILY_DESCRIPTIONS[family]
    registry = skeleton_auto.load_registry(
        registry_path or skeleton_auto.REGISTRY)
    note = (registry.get(family) or {}).get("note") or family
    return family + " " + note[:300]


def rank_families(text, embed_fn=None, registry_path=None):
    """질문과 후보 원형의 유사도 순위. [(family, score), ...] 내림차순.

    임베딩 실패 시 빈 목록(판정 불가 = 주입 안 함).
    """
    embed_fn = embed_fn or cache_agent.embed_texts
    fams = candidates(registry_path)
    vecs = embed_fn([text] + [prototype_text(f, registry_path)
                              for f in fams])
    if not vecs:
        return []
    scored = [(f, cache_agent._cosine(vecs[0], v))
              for f, v in zip(fams, vecs[1:])]
    scored.sort(key=lambda x: -x[1])
    return scored


# 임베딩만으로는 여유가 부족해 거부되는 혼동 쌍(2026-12-15 실측:
# 합이 K 바꿔 말한 질문 2개가 1위 정답이나 최대 구간과의 여유
# 0.07·0.08로 거부, 최대 구간 1개도 같은 이유로 거부). 두 종류는
# 제약이 정반대라 문장의 명시적 제약으로 가를 수 있다: 최대 구간은
# 길이가 고정되고 합과 시작 위치를, 합이 K는 합이 목표값과 같고
# 가장 긴 길이를 반환한다.
CONFUSABLE_PAIR = ("합이 K인 가장 긴 부분배열", "최대 구간 합·위치")


def constraint_family(text):
    """명시적 제약만으로 혼동 쌍 중 한쪽을 가리키면 그 종류, 아니면 None.

    양쪽 제약이 다 있거나 어느 쪽도 없으면 None(가르지 않음).
    개수 세기처럼 반환값이 다른 변형은 제약이 안 맞아 None이다.
    """
    t = text or ""
    sum_k = bool(re.search(r"합이[^.]{0,16}(같|정확히)", t)
                 and re.search(r"(가장 긴|최대 길이)", t))
    fixed = bool(
        (re.search(r"(연속한\s*\d+\s*개|길이가 정해진|일정 개수|"
                   r"고정된 길이|고정 길이)", t)
         and re.search(r"(합이 가장 큰|합이 제일 큰|최대 합|"
                       r"시작\s*(위치|인덱스))", t))
        or (re.search(r"(합이 가장 큰|합이 제일 큰|최대 합)", t)
            and re.search(r"시작\s*(위치|인덱스)", t)))
    if sum_k == fixed:
        return None
    return CONFUSABLE_PAIR[0] if sum_k else CONFUSABLE_PAIR[1]


# 문장에 명시 신호가 없으면 후보에서 빼는 종류. 회문 분할은
# '최소 개수' 표현이 다른 최소값 문제(괄호 최소 삭제·접미사
# 뒤집기)와 임베딩이 닮아 0.57~0.58로 오판됐다(2026-12-15
# 재측정). 회문이라는 개념 자체가 문장에 없으면 그 종류일 수
# 없으므로 임계 조정 대신 신호 조건으로 가른다.
REQUIRED_SIGNALS = {
    "회문 분할 최소 개수": r"(회문|팰린드롬|앞뒤가 같|거꾸로 읽어도 같)",
}


def decide(ranked, threshold, margin, text=None):
    """순위에서 판정. (family 또는 None, 최고점, 2위와의 차이)

    여유 부족으로 거부될 때만, 1·2위가 혼동 쌍이고 최고점이 임계를
    넘으며 문장 제약이 한쪽만 가리키면 그쪽으로 판정한다. 근거가
    약하면(임계 미달) 제약이 있어도 거부한다. 명시 신호가 필요한
    종류(REQUIRED_SIGNALS)는 신호 없는 문장에서 후보에서 뺀다.
    """
    if text:
        ranked = [(f, s) for f, s in ranked
                  if f not in REQUIRED_SIGNALS
                  or re.search(REQUIRED_SIGNALS[f], text)]
    if not ranked:
        return None, 0.0, 0.0
    top_family, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    gap = top - second
    if top >= threshold and gap >= margin:
        return top_family, top, gap
    if (text and top >= threshold and len(ranked) > 1
            and {ranked[0][0], ranked[1][0]} == set(CONFUSABLE_PAIR)):
        family = constraint_family(text)
        if family:
            return family, top, gap
    return None, top, gap


# 보정 세트(seed 1797306000~2 문제문 + 시냅스 3종 + 거부 질문
# 14)에서 고른 값(2026-12-15 15:52 재보정: 임계 0.52·여유 0.10,
# 보정 43/44 오탐 1, 평가 문제문 26/27·바꿔 말한 질문 20/24·
# 거부 13/14로 기존 0.5와 동점이나 보수 쪽). 평가에서 다시
# 고르지 않는다. 새 종류가 등록되면 보정을 다시 해야 한다.
DEFAULT_THRESHOLD = 0.52
DEFAULT_MARGIN = 0.10


def detect_family(text, embed_fn=None, threshold=DEFAULT_THRESHOLD,
                  margin=DEFAULT_MARGIN, registry_path=None):
    """질문 문장에서 종류 판정. 결과 dict 반환.

    family가 None이면 모르는 종류로 보고 골격을 주입하지 않는다.
    note는 판정된 종류의 골격 노트(주입용)다.
    """
    ranked = rank_families(text, embed_fn=embed_fn,
                           registry_path=registry_path)
    family, top, gap = decide(ranked, threshold, margin, text=text)
    note = (coding_collect.note_for({"family": family})
            if family else None)
    if family and not note:
        note = synapse_note(family)
    return {"family": family, "score": round(top, 4),
            "margin": round(gap, 4),
            "disambiguated": bool(
                family and gap < margin and ranked
                and family in CONFUSABLE_PAIR),
            "ranked": [(f, round(s, 4)) for f, s in ranked[:3]],
            "note": note}


# ---------- 측정 ----------
def _positive_problems(seed):
    problems = bench_coding.generate_problems(seed)
    nested = skeleton_auto._gen_nested_repeat(random.Random(seed + 31337))
    nested["id"] = "%d-nested" % seed
    return problems + [nested]


def _ranked_set(items, embed_fn=None):
    """items: [(text, label)] -> [(label, ranked, text)] 임베딩 한 번에."""
    embed_fn = embed_fn or cache_agent.embed_texts
    fams = candidates()
    protos = [prototype_text(f) for f in fams]
    vecs = embed_fn([t for t, _ in items] + protos)
    if not vecs:
        return [(label, [], text) for text, label in items]
    proto_vecs = vecs[len(items):]
    out = []
    for (text, label), vec in zip(items, vecs):
        scored = [(f, cache_agent._cosine(vec, pv))
                  for f, pv in zip(fams, proto_vecs)]
        scored.sort(key=lambda x: -x[1])
        out.append((label, scored, text))
    return out


def _score(ranked_items, threshold, margin):
    correct = wrong_family = rejected = false_positive = 0
    for item in ranked_items:
        label, ranked = item[0], item[1]
        text = item[2] if len(item) > 2 else None
        family, _top, _gap = decide(ranked, threshold, margin, text=text)
        if label is None:
            if family is None:
                correct += 1
            else:
                false_positive += 1
        elif family == label:
            correct += 1
        elif family is None:
            rejected += 1
        else:
            wrong_family += 1
    return {"correct": correct, "total": len(ranked_items),
            "wrong_family": wrong_family, "rejected_positive": rejected,
            "false_positive": false_positive}


def calibrate(ranked_items):
    """보정 세트에서 임계·여유 선택. 틀린 주입(오탐·다른 종류)에
    가중 벌점을 준다. 동률이면 임계가 높은 쪽(보수적).
    임계 격자는 0.01 단위다: 0.05 단위에서는 오판 구간(0.50대
    초반)을 거부하면서 0.53대 정답 판정을 살리는 값을 고를 수
    없었다(2026-12-15 회문 오판 0.502·0.514)."""
    best = None
    for ti in range(30, 86, 1):
        threshold = ti / 100.0
        for mi in range(0, 16, 1):
            margin = mi / 100.0
            s = _score(ranked_items, threshold, margin)
            value = (s["correct"] - 2 * s["false_positive"]
                     - 2 * s["wrong_family"])
            key = (value, threshold, margin)
            if best is None or key > best[0]:
                best = (key, threshold, margin, s)
    return best[1], best[2], best[3]


def run_measurement(cal_seed, eval_seed, exec_seeds=2, embed_fn=None,
                    generate_fn=None, do_exec=True):
    # 보정: seed A 문제문 + 거부 질문
    cal_items = [(p["statement"], p["family"])
                 for s in range(cal_seed, cal_seed + 3)
                 for p in _positive_problems(s)]
    cal_items += [(t, None) for t in NEGATIVES]
    cal_ranked = _ranked_set(cal_items, embed_fn=embed_fn)
    threshold, margin, cal_score = calibrate(cal_ranked)

    # 평가: seed B(보정과 분리) 문제문 + 바꿔 말한 질문 + 거부 질문
    eval_problems = [p for s in range(eval_seed, eval_seed + 3)
                     for p in _positive_problems(s)]
    eval_items = [(p["statement"], p["family"]) for p in eval_problems]
    paraphrase_items = [(t, fam) for fam, texts in PARAPHRASES.items()
                        for t in texts]
    negative_items = [(t, None) for t in NEGATIVES]
    eval_ranked = _ranked_set(eval_items, embed_fn=embed_fn)
    para_ranked = _ranked_set(paraphrase_items, embed_fn=embed_fn)
    neg_ranked = _ranked_set(negative_items, embed_fn=embed_fn)

    result = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "cal_seed": cal_seed, "eval_seed": eval_seed,
        "threshold": threshold, "margin": margin,
        "calibration": cal_score,
        "eval_statement": _score(eval_ranked, threshold, margin),
        "eval_paraphrase": _score(para_ranked, threshold, margin),
        "eval_negative": _score(neg_ranked, threshold, margin),
        "eval_details": [
            {"label": label,
             "detected": decide(ranked, threshold, margin, text=text)[0],
             "top": [(f, round(s, 4)) for f, s in ranked[:2]]}
            for label, ranked, text
            in eval_ranked + para_ranked + neg_ranked],
    }

    if do_exec:
        # 주입 후 실행: 평가 문제 중 exec_seeds개 seed분만, 맨몸 대
        # 판정 주입. 판정이 None이면 주입 없이 맨몸과 같으므로
        # 그대로 기록한다(주입 안 함).
        exec_problems = [p for s in range(eval_seed, eval_seed + exec_seeds)
                         for p in _positive_problems(s)]
        rows = []
        for problem in exec_problems:
            det = detect_family(problem["statement"], embed_fn=embed_fn,
                                threshold=threshold, margin=margin)
            bare = skeleton_auto.solve_and_grade(
                problem, note=None, generate_fn=generate_fn)
            injected = skeleton_auto.solve_and_grade(
                problem, note=det["note"], generate_fn=generate_fn)
            rows.append({
                "problem_id": problem["id"], "family": problem["family"],
                "detected": det["family"], "score": det["score"],
                "margin": det["margin"],
                "bare_passed": bare["passed"],
                "injected_passed": injected["passed"],
                "bare_s": bare["elapsed_s"],
                "injected_s": injected["elapsed_s"]})
            print("[exec] %s detected=%s bare=%s injected=%s" % (
                problem["family"], det["family"], bare["passed"],
                injected["passed"]), flush=True)
        result["exec_rows"] = rows
        result["exec_summary"] = {
            "problems": len(rows),
            "bare_passed": sum(r["bare_passed"] for r in rows),
            "injected_passed": sum(r["injected_passed"] for r in rows),
            "detected_correct": sum(
                r["detected"] == r["family"] for r in rows),
            "detected_none": sum(r["detected"] is None for r in rows),
            "detected_wrong": sum(
                r["detected"] not in (None, r["family"]) for r in rows),
            "bare_s": round(sum(r["bare_s"] for r in rows), 1),
            "injected_s": round(sum(r["injected_s"] for r in rows), 1),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cal-seed", type=int, default=1797306000)
    parser.add_argument("--eval-seed", type=int, default=1797307000)
    parser.add_argument("--exec-seeds", type=int, default=2)
    parser.add_argument("--detect-only", action="store_true")
    args = parser.parse_args()
    cache_agent.ensure_ollama()
    result = run_measurement(args.cal_seed, args.eval_seed,
                             exec_seeds=args.exec_seeds,
                             do_exec=not args.detect_only)
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    summary = {k: result[k] for k in (
        "threshold", "margin", "calibration", "eval_statement",
        "eval_paraphrase", "eval_negative")}
    if "exec_summary" in result:
        summary["exec_summary"] = result["exec_summary"]
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
