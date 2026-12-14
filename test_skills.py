#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""기술 라이브러리 테스트: 미검증 거부, 검색 적중/미적중, 사용 결과 기록,
글자 단위 추적 절차의 실행 검증."""
import tempfile
from pathlib import Path

import cache_agent as ca

ca.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"

# 미검증 절차는 거부
r = ca.add_skill("미검증", "아무 절차", verified=False)
assert not r["added"], r
assert ca.skill_count() == 1  # 씨앗 기술 1개만

# 씨앗 기술 검색: 문자열 필터 질문에는 붙고, 무관한 질문에는 안 붙는다
q = "파이썬에서 ''.join(c for c in 'cacheagent' if c not in 'aeiou').upper()의 값은 무엇인가요?"
hits = ca.search_skills(q)
assert hits and hits[0]["name"] == "문자열 글자 단위 추적", hits
assert hits[0]["score"] >= 3, hits
assert ca.search_skills("대한민국의 수도는 어디인가요?") == []
assert "글자를 하나씩" in ca._skill_prompt(hits)

# 절차 자체 실행 검증: 위치마다 판정하면 중복 글자도 빠지지 않는다
for word in ["cacheagent", "synapse", "generalize", "procedure", "escalation"]:
    kept = []
    for pos, ch in enumerate(word):
        if ch not in "aeiou":
            kept.append(ch)
    assert "".join(kept).upper() == "".join(
        c for c in word if c not in "aeiou").upper(), word
assert "".join(c for c in "cacheagent" if c not in "aeiou").upper() == "CCHGNT"

# 사용 결과 기록과 stats 반영
ca.record_skill_result("문자열 글자 단위 추적", True)
ca.record_skill_result("문자열 글자 단위 추적", False)
s = ca.stats()
assert s["skills"] == 1, s
assert s["skill_list"][0]["uses"] == 2
assert s["skill_list"][0]["successes"] == 1
assert s["skill_list"][0]["failures"] == 1

# 검증된 새 기술 추가·갱신
r = ca.add_skill("자리올림 덧셈", "일의 자리부터 올림을 기록한다",
                 keywords="더하기,덧셈", source="test", verified=True)
assert r["added"] and ca.skill_count() == 2
assert ca.search_skills("123 더하기 456은 얼마인가요?")[0]["name"] == "자리올림 덧셈"

print("test_skills OK")
