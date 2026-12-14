#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""오답 노트 테스트: 저장·캐시 제거·재사용 차단·회피 프롬프트·승격 후보."""
import tempfile
from pathlib import Path

import cache_agent as ca

ca.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"

Q = "'가는 말이 고와야' 다음에 오는 말은 무엇인가요?"
WRONG = "가는 말이 고와야 오는 말이 곱지 않다입니다."

# 틀린 답이 캐시에 있는 상태 재현
conn = ca.db()
conn.execute(
    "INSERT INTO qa(norm, question, answer, model, created_at) VALUES(?,?,?,?,?)",
    (ca.normalize(Q), Q, WRONG, "test", "2026-12-14 00:00:00"))
conn.commit()
assert ca.find_cached(conn, Q)["answer"] == WRONG
conn.close()

# 오답 기록 → 캐시에서 제거되고 재사용 안 됨
r = ca.record_wrong(Q, WRONG, reason="속담 뒷부분 틀림",
                    correct_answer="오는 말이 곱다", source="test")
assert r["recorded"] and r["evicted_from_cache"] == 1, r
conn = ca.db()
assert ca.find_cached(conn, Q) is None
notes = ca.find_wrong_notes(conn, Q)
assert len(notes) == 1 and notes[0]["correct_answer"] == "오는 말이 곱다"
# 접미 지시문이 붙은 같은 질문도 찾는다
assert ca.find_wrong_notes(conn, Q + "\n답을 짧게 한 문장으로만 말하세요.")
# 숫자가 다른 질문에는 적용 안 함
assert ca.find_wrong_notes(conn, "3 더하기 4는 얼마인가요?") == []
conn.close()

# 회피 프롬프트에 틀린 답·이유·올바른 답 포함
prompt = ca._wrong_prompt(notes)
assert WRONG in prompt and "속담 뒷부분 틀림" in prompt and "오는 말이 곱다" in prompt

# 중복 기록은 한 번만, 다른 오답이 쌓이면 승격 후보
r2 = ca.record_wrong(Q, WRONG, source="test")
assert not r2["recorded"]
r3 = ca.record_wrong(Q, "또 다른 틀린 답입니다.", source="test")
assert r3["wrong_count_for_question"] == 2 and r3["escalation_candidate"]
s = ca.stats()
assert s["wrong_notes"] == 2 and len(s["escalation_candidates"]) == 1, s

print("test_wrong OK")
