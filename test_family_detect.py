# -*- coding: utf-8 -*-
"""family_detect 판정 로직 테스트. 가짜 임베딩으로 임계·여유·거부를 본다."""
import family_detect as fd


def fake_embed_factory(mapping):
    """텍스트 앞부분 키워드로 벡터를 정하는 가짜 임베딩."""
    def embed(texts):
        out = []
        for t in texts:
            vec = [0.0] * 4
            for i, key in enumerate(mapping):
                if key in t:
                    vec[i % 4] = 1.0
            if not any(vec):
                vec = [0.1, 0.1, 0.1, 0.1]
            out.append(vec)
        return out
    return embed


def main():
    # 후보: 노트 8종 + 등록 골격(중첩 반복) + 시냅스 연결 3종
    fams = fd.candidates()
    assert "문자열 필터+연속중복" in fams, fams
    assert "중첩 반복 문자열 해제" in fams, fams
    assert "빗물 가두기" in fams, fams
    assert "회문 분할 최소 개수" in fams, fams
    assert "합이 K인 가장 긴 부분배열" in fams, fams
    assert len(fams) == 12, fams

    # 시냅스 노트: 억제된 단조스택은 빼고 대체 경로 지식만 넣는다
    rain = fd.synapse_note("빗물 가두기")
    assert rain and "rain<-prefix-max" in rain, rain
    assert "단조 스택" not in rain, rain
    combo = fd.synapse_note("합이 K인 가장 긴 부분배열")
    assert combo and "누적합" in combo and "해시맵" in combo, combo
    assert "투포인터_슬라이딩윈도우" not in combo, combo
    assert fd.synapse_note("없는 종류") is None

    # decide: 임계·여유 미달이면 거부
    ranked = [("A", 0.9), ("B", 0.5)]
    assert fd.decide(ranked, 0.55, 0.03)[0] == "A"
    assert fd.decide(ranked, 0.95, 0.03)[0] is None
    assert fd.decide([("A", 0.9), ("B", 0.89)], 0.55, 0.03)[0] is None
    assert fd.decide([], 0.55, 0.03)[0] is None

    # 혼동 쌍 제약 판정: 바꿔 말한 질문 4개와 템플릿이 갈린다
    for fam in fd.CONFUSABLE_PAIR:
        for text in fd.PARAPHRASES[fam]:
            assert fd.constraint_family(text) == fam, (fam, text)
    assert fd.constraint_family(
        "함수 solve(xs)를 작성하세요. 정수 리스트 xs(음수 포함)에서 "
        "연속한 3개 원소의 합이 가장 큰 구간을 찾아 [합, 시작 "
        "인덱스]를 반환합니다. 합이 같은 구간이 여럿이면 시작 인덱스가 "
        "가장 작은 것을 고릅니다.") == "최대 구간 합·위치"
    assert fd.constraint_family(
        "함수 solve(a, k)를 작성하세요. 정수 리스트 a에서 합이 "
        "정확히 k인 연속 부분배열의 최대 길이를 반환하세요."
    ) == "합이 K인 가장 긴 부분배열"
    # 반환값이 다른 변형·양쪽 제약·무관한 질문은 가르지 않는다
    assert fd.constraint_family(
        "합이 k와 같은 연속 부분배열의 개수를 반환하는 함수") is None
    assert fd.constraint_family(
        "연속한 3개 구간의 합이 k와 같고 가장 긴 길이를 반환하며 "
        "최대 합과 시작 인덱스도 반환하는 함수") is None
    assert fd.constraint_family("오늘 날씨 어때") is None

    # decide: 여유 부족 거부 구간에서만 제약으로 가른다
    pair_ranked = [("합이 K인 가장 긴 부분배열", 0.71),
                   ("최대 구간 합·위치", 0.63),
                   ("빈도 두 번째 단계", 0.40)]
    sum_k_text = fd.PARAPHRASES["합이 K인 가장 긴 부분배열"][0]
    fixed_text = fd.PARAPHRASES["최대 구간 합·위치"][0]
    assert fd.decide(pair_ranked, 0.5, 0.10)[0] is None
    assert fd.decide(pair_ranked, 0.5, 0.10,
                     text=sum_k_text)[0] == "합이 K인 가장 긴 부분배열"
    # 임베딩 1위가 반대여도 제약이 한쪽만 가리키면 그쪽
    assert fd.decide(pair_ranked, 0.5, 0.10,
                     text=fixed_text)[0] == "최대 구간 합·위치"
    # 근거 약하면(임계 미달) 제약이 있어도 거부
    weak = [("합이 K인 가장 긴 부분배열", 0.45),
            ("최대 구간 합·위치", 0.40)]
    assert fd.decide(weak, 0.5, 0.10, text=sum_k_text)[0] is None
    # 혼동 쌍이 아닌 1·2위에는 적용하지 않는다
    other = [("빈도 두 번째 단계", 0.71), ("정렬 3중 키", 0.63)]
    assert fd.decide(other, 0.5, 0.10, text=sum_k_text)[0] is None
    # 여유가 충분하면 기존 판정 그대로(제약으로 뒤집지 않음)
    clear = [("최대 구간 합·위치", 0.80),
             ("합이 K인 가장 긴 부분배열", 0.60)]
    assert fd.decide(clear, 0.5, 0.10,
                     text=sum_k_text)[0] == "최대 구간 합·위치"

    # detect_family: 원형과 같은 방향 질문은 판정, 무관하면 거부
    # 원형 설명문에 들어 있는 단어로 방향을 만든다
    embed = fake_embed_factory(["빈도", "논리식", "압축", "정렬"])
    det = fd.detect_family("빈도를 세는 함수", embed_fn=embed,
                           threshold=0.5, margin=0.01)
    assert det["family"] == "빈도 두 번째 단계", det
    assert det["note"] and "빈도 두 번째 단계" in det["note"], det
    det2 = fd.detect_family("오늘 날씨 어때", embed_fn=embed,
                            threshold=0.9, margin=0.01)
    assert det2["family"] is None and det2["note"] is None, det2

    # 임베딩 실패 시 주입 안 함
    det3 = fd.detect_family("빈도", embed_fn=lambda texts: None)
    assert det3["family"] is None, det3

    # calibrate: 오탐에 벌점을 줘 거부 쪽 임계를 고른다
    items = [("빈도 두 번째 단계", [("빈도 두 번째 단계", 0.8),
                                     ("정렬 3중 키", 0.4)]),
             (None, [("빈도 두 번째 단계", 0.6), ("정렬 3중 키", 0.3)])]
    threshold, margin, score = fd.calibrate(items)
    assert score["false_positive"] == 0, (threshold, margin, score)
    assert score["correct"] == 2, score

    # 바꿔 말한 질문·거부 질문 세트 모양
    assert sum(len(v) for v in fd.PARAPHRASES.values()) == 24
    assert len(fd.NEGATIVES) == 14
    # 촘촘한 임계 격자: 오판 최고점 0.514는 거부하고 0.53 정답은
    # 살리는 임계(0.52~0.53)를 고를 수 있어야 한다
    items = [("회문 분할 최소 개수",
              [("회문 분할 최소 개수", 0.53), ("빗물 가두기", 0.40)]),
             (None, [("회문 분할 최소 개수", 0.514),
                     ("빗물 가두기", 0.40)])]
    threshold, margin, score = fd.calibrate(items)
    assert score["correct"] == 2 and score["false_positive"] == 0, (
        threshold, margin, score)
    assert 0.514 < threshold <= 0.53, threshold
    # 회문 신호 조건: 신호 없는 최소값 문제는 회문으로 판정하지
    # 않고, 신호 있는 문장은 그대로 판정한다
    ranked = [("회문 분할 최소 개수", 0.58), ("빗물 가두기", 0.44)]
    assert fd.decide(ranked, 0.5, 0.10,
                     text="괄호의 최소 개수를 반환하세요")[0] is None
    assert fd.decide(ranked, 0.5, 0.10,
                     text="앞뒤가 같은 조각들로 자르세요")[0] == \
        "회문 분할 최소 개수"
    assert fd.decide(ranked, 0.5, 0.10,
                     text="회문 부분 문자열들로 분할")[0] == \
        "회문 분할 최소 개수"
    # cache_agent 연결: 코딩으로 안 보이는 질문은 판정 자체를 건너뛴다
    import cache_agent
    assert cache_agent.detect_skeleton("대한민국의 수도는?") == (None, None, None)
    orig = fd.detect_family
    fd.detect_family = lambda q: {"family": "빈도 두 번째 단계",
                                  "score": 0.8, "note": "[빈도 절차] x"}
    try:
        fam, score, note = cache_agent.detect_skeleton(
            "함수 solve(xs)를 작성하세요. 빈도를 세세요.")
        assert fam == "빈도 두 번째 단계" and score == 0.8 and note, (fam, score, note)
        fd.detect_family = lambda q: {"family": None, "score": 0.4,
                                      "note": None}
        assert cache_agent.detect_skeleton("함수 solve(xs)") == (None, 0.4, None)
    finally:
        fd.detect_family = orig
    print("test_family_detect OK")


if __name__ == "__main__":
    main()
