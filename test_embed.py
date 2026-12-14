#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""임베딩 유사도 캐시 테스트 (가짜 벡터 주입, Ollama 불필요)."""
import tempfile
from pathlib import Path

import cache_agent as ca

# 질문별 가짜 벡터: 수도 질문끼리 가깝고, 나머지는 멀다
VECS = {
    "대한민국의 수도는 어디인가요?": [1.0, 0.0, 0.0],
    "한국의 수도가 어디인지 알려줘": [0.95, 0.31, 0.0],   # cos 약 0.95
    "대한민국 수도는 어디인가요?": [0.99, 0.14, 0.0],
    "파이썬에서 리스트를 정렬하는 방법은?": [0.0, 1.0, 0.0],
    "파이썬에서 딕셔너리를 정렬하는 방법은?": [0.0, 0.74, 0.67],  # cos 0.74
    "15 더하기 27은 얼마인가요?": [0.0, 0.0, 1.0],
    "16 더하기 27은 얼마인가요?": [0.0, 0.0, 1.0],  # 벡터 동일해도 숫자 다르면 제외
}


def fake_embed(texts):
    return [VECS.get(t, [0.0, 0.0, 0.0]) for t in texts]


def main():
    ca.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"
    ca.embed_texts = fake_embed
    conn = ca.db()
    for q, a in [("대한민국의 수도는 어디인가요?", "서울입니다."),
                 ("파이썬에서 리스트를 정렬하는 방법은?", "sorted()를 씁니다."),
                 ("15 더하기 27은 얼마인가요?", "42입니다.")]:
        conn.execute(
            "INSERT INTO qa(norm, question, answer, model, created_at)"
            " VALUES(?,?,?,?,?)",
            (ca.normalize(q), q, a, "test", "2026-12-14 00:00:00"))
    conn.commit()

    # 1. 바꿔 말한 질문 -> 임베딩 적중 + 백필 저장
    hit = ca.find_cached(conn, "한국의 수도가 어디인지 알려줘")
    assert hit and hit["answer"] == "서울입니다.", hit
    assert hit["match_kind"] == "embedding" and hit["similarity"] >= 0.80, hit
    n = conn.execute(
        "SELECT COUNT(*) FROM qa WHERE embedding IS NOT NULL").fetchone()[0]
    assert n == 2, n  # 숫자 있는 행은 숫자 가드로 후보에서 빠져 백필도 안 됨

    # 2. 대상이 다른 질문: 어휘 0.848로 적중할 뻔하지만 임베딩 0.74가 거부
    assert ca.find_cached(conn, "파이썬에서 딕셔너리를 정렬하는 방법은?") is None

    # 2.5 어휘도 임베딩도 가까운 진짜 비슷한 질문은 그대로 적중
    hit = ca.find_cached(conn, "대한민국 수도는 어디인가요?")
    assert hit and hit["match_kind"] == "lexical", hit

    # 3. 숫자 다르면 벡터가 같아도 제외
    assert ca.find_cached(conn, "16 더하기 27은 얼마인가요?") is None

    # 4. 임베딩 실패 시 어휘 폴백으로 조용히 None
    ca.embed_texts = lambda texts: None
    assert ca.find_cached(conn, "한국의 수도가 어디인지 알려줘") is None

    # 5. 정확한 질문은 임베딩 없이도 적중
    hit = ca.find_cached(conn, "대한민국의 수도는 어디인가요?")
    assert hit and hit["match_kind"] == "exact", hit

    conn.close()
    print("test_embed OK")


if __name__ == "__main__":
    main()
