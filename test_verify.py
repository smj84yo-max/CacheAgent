#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""확신도 검증 테스트: 판정 파싱·점검 대상·점검 결과에 따른 캐시 저장/차단."""
import tempfile
from pathlib import Path

import cache_agent as ca

ca.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"
ca.BIG_PROVIDER = "off"  # 이 테스트는 자기점검만 본다 (실제 큰 모델 호출 방지)

# 판정 파싱: 정상 형식, 깨진 형식은 불확실
assert ca.parse_self_check("판정: 맞음\n이유: 다시 풀어도 같다.") == {
    "verdict": "ok", "reason": "다시 풀어도 같다."}
assert ca.parse_self_check("판정: 틀림\n이유: 뒷부분이 다르다.")["verdict"] == "wrong"
assert ca.parse_self_check("판정: 불확실\n이유: 확신이 없다.")["verdict"] == "unsure"
assert ca.parse_self_check("그냥 답만 있다")["verdict"] == "unsure"
assert ca.parse_self_check("")["verdict"] == "unsure"

# 점검 대상은 오답 이력이 있는 질문만
assert not ca.needs_self_check([])
assert ca.needs_self_check([{"wrong_answer": "x"}])

Q = "'가는 말이 고와야' 다음에 오는 말은 무엇인가요?"
ca.record_wrong(Q, "오는 말이 곱지 않다입니다.", correct_answer="오는 말이 곱다",
                source="test")

# 모델·점검·문서를 가짜로 바꿔 ask 경로만 검증
ca.ensure_ollama = lambda: True
ca.search_docs = lambda q: []
answers = iter(["오는 말이 곱다입니다.", "오는 말이 곱다입니다.",
                "오는 말이 곱다입니다."])
ca.generate = lambda *a, **k: (next(answers), 50.0)

# 점검 불확실 → 답은 주되 캐시에 저장하지 않는다
ca.self_check = lambda q, a, notes=None: {"verdict": "unsure", "reason": "확신 없음"}
r = ca.ask(Q)
assert r["self_check"]["verdict"] == "unsure" and not r["cached"], r
conn = ca.db()
assert conn.execute("SELECT COUNT(*) FROM qa").fetchone()[0] == 0
conn.close()

# 점검 틀림 → 역시 저장하지 않는다
ca.self_check = lambda q, a, notes=None: {"verdict": "wrong", "reason": "다름"}
r = ca.ask(Q)
assert r["self_check"]["verdict"] == "wrong" and not r["cached"], r

# 점검 맞음 → 캐시에 저장한다
ca.self_check = lambda q, a, notes=None: {"verdict": "ok", "reason": "같음"}
r = ca.ask(Q)
assert r["self_check"]["verdict"] == "ok" and r["cached"], r
conn = ca.db()
assert conn.execute("SELECT COUNT(*) FROM qa").fetchone()[0] == 1
meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
conn.close()
assert meta.get("self_check_rejected") == 2 and meta.get("self_check_passed") == 1, meta

# 오답 이력 없는 질문은 점검 없이 바로 저장한다
ca.generate = lambda *a, **k: ("새 답입니다.", 50.0)
ca.self_check = lambda *a, **k: (_ for _ in ()).throw(AssertionError("점검하면 안 됨"))
r = ca.ask("전혀 새로운 질문인가요?")
assert r["self_check"] is None and r["cached"], r

print("test_verify OK")
