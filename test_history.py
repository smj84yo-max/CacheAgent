#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""대화 기억 테스트: 맥락 의존 판정, 이력 정리, 캐시 재사용·저장 가드."""
import tempfile
from pathlib import Path

import cache_agent as ca

ca.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"

# 맥락 의존 판정
assert ca.is_context_dependent("그거 왜 그런가요?")
assert ca.is_context_dependent("아까 말한 수도는 어디인가요?")
assert ca.is_context_dependent("더 자세히 설명해 주세요")
assert not ca.is_context_dependent("대한민국의 수도는 어디인가요?")
assert not ca.is_context_dependent("3 더하기 4는 얼마인가요?")

# 이력 정리: 잘못된 항목 제거, 최근 4턴만, 길이 제한
raw = [{"question": "q%d" % i, "answer": "a%d" % i} for i in range(6)]
raw += [{"question": "", "answer": "x"}, "junk", {"role": "user"}]
turns = ca.clean_history(raw)
assert [t["question"] for t in turns] == ["q2", "q3", "q4", "q5"], turns
assert ca.clean_history(None) == [] and ca.clean_history("x") == []
long_turn = ca.clean_history([{"question": "가" * 900, "answer": "나" * 900}])
assert len(long_turn[0]["question"]) == ca.HISTORY_CHAR_LIMIT

# 모델 호출을 가짜로 바꿔 ask 경로 검증 (Ollama 없이)
calls = []


def fake_generate(question, context=None, wrong_notes=None, history=None, skills=None, skeleton_note=None):
    calls.append({"question": question, "history": history})
    return "가짜 답: " + question, 50.0, 10


ca.generate = fake_generate
ca.ensure_ollama = lambda: True

history = [{"question": "대한민국의 수도는 어디인가요?", "answer": "서울입니다."}]

# 1) 맥락 의존 질문: 이력이 프롬프트에 들어가고 캐시에 저장되지 않는다
r = ca.ask("그거 인구는 얼마인가요?", history=history)
assert r["source"] == "model" and r["context_dependent"], r
assert r["history_turns_used"] == 1
assert calls[-1]["history"] == history
conn = ca.db()
assert conn.execute("SELECT COUNT(*) FROM qa").fetchone()[0] == 0
conn.close()

# 2) 같은 맥락 질문을 다시 물어도 캐시 재사용 없이 모델이 다시 답한다
r2 = ca.ask("그거 인구는 얼마인가요?", history=history)
assert r2["source"] == "model" and len(calls) == 2, r2

# 3) 이력 없는 맥락 표현은 독립 질문으로 취급해 캐시에 저장된다
r3 = ca.ask("그거 인구는 얼마인가요?")
assert r3["source"] == "model" and not r3["context_dependent"], r3
r4 = ca.ask("그거 인구는 얼마인가요?")
assert r4["source"] == "cache", r4

# 4) 독립 질문은 이력이 있어도 이력을 넣지 않고 캐시를 쓴다
r5 = ca.ask("그거 인구는 얼마인가요?", history=history)
assert r5["source"] == "model" and r5["context_dependent"]  # 맥락 표현이라 가드 적용
r6 = ca.ask("대한민국의 수도는 어디인가요?", history=history)
assert r6["source"] == "model" and not r6["context_dependent"], r6
assert calls[-1]["history"] is None
r7 = ca.ask("대한민국의 수도는 어디인가요?", history=history)
assert r7["source"] in ("cache", "similar"), r7

print("test_history OK")
