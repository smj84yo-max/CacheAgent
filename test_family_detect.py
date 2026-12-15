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
    assert len(fd.NEGATIVES) == 12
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
