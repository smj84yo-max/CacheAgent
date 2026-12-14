#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""큰 모델 승격 테스트: 승격 조건·증류 저장·실패 시 폴백·끄기."""
import tempfile
from pathlib import Path

import cache_agent as ca

ca.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"

# 승격 조건: 자기점검 맞음이면 승격 안 함, 틀림·불확실·반복 오답이면 승격
assert ca.escalation_reason([{"wrong_answer": "x"}], {"verdict": "ok"}, False) is None
assert ca.escalation_reason([], {"verdict": "wrong"}, False) == "self_check_wrong"
assert ca.escalation_reason([], {"verdict": "unsure"}, False) == "self_check_unsure"
assert ca.escalation_reason([], None, True) == "repeated_wrong"
assert ca.escalation_reason([{}, {}], None, False) == "wrong_notes>=2"
assert ca.escalation_reason([], None, False) is None

# provider 해석: auto는 키 파일 유무, 알 수 없는 값은 off
ca.BIG_PROVIDER = "off"
assert ca.big_provider() == "off"
ca.BIG_PROVIDER = "bogus"
assert ca.big_provider() == "off"
ca.BIG_PROVIDER = "auto"
ca.NVIDIA_KEY_FILE = Path(tempfile.mkdtemp()) / "no_key.txt"
assert ca.big_provider() == "off"
ca.NVIDIA_KEY_FILE.write_text("dummy", encoding="utf-8")
assert ca.big_provider() == "nvidia"

Q = "'가는 말이 고와야' 다음에 오는 말은 무엇인가요?"
ca.record_wrong(Q, "오는 것이 즐거워요.", source="test")
ca.ensure_ollama = lambda: True
ca.search_docs = lambda q: []
ca.generate = lambda *a, **k: ("오는 것이 즐거워요.", 50.0)  # 반복 오답
ca.self_check = lambda q, a, notes=None: {"verdict": "wrong", "reason": "다름"}

# 승격 성공 → source=big, 캐시에 증류 저장, 다음 질문은 캐시 적중
ca.BIG_PROVIDER = "nvidia"
ca.big_generate = lambda q, notes=None: ("오는 말이 곱다입니다.", "nvidia", "big-model")
r = ca.ask(Q)
assert r["source"] == "big" and r["cached"], r
assert r["escalation"]["reason"] == "repeated_wrong", r
assert r["answer"] == "오는 말이 곱다입니다.", r
conn = ca.db()
row = conn.execute("SELECT answer, model FROM qa").fetchone()
meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
conn.close()
assert row == ("오는 말이 곱다입니다.", "big:nvidia:big-model"), row
assert meta.get("big_calls") == 1, meta
ca.big_generate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("승격하면 안 됨"))
r = ca.ask(Q)
assert r["source"] == "cache" and r["answer"] == "오는 말이 곱다입니다.", r

# 승격 실패 → 작은 모델 답으로 돌아가고 캐시에 저장하지 않는다
Q2 = "어려운 질문인가요?"
ca.record_wrong(Q2, "틀린 답입니다.", source="test")
ca.generate = lambda *a, **k: ("또 다른 답입니다.", 50.0)
ca.self_check = lambda q, a, notes=None: {"verdict": "unsure", "reason": "확신 없음"}
ca.big_generate = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("API 오류"))
r = ca.ask(Q2)
assert r["source"] == "model" and not r["cached"], r
assert r["escalation"]["error"] == "API 오류", r
conn = ca.db()
meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
conn.close()
assert meta.get("big_failures") == 1, meta

# 승격 꺼짐 → 큰 모델을 부르지 않는다
ca.BIG_PROVIDER = "off"
ca.big_generate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("승격하면 안 됨"))
r = ca.ask(Q2)
assert r["source"] == "model" and r["escalation"] is None, r

# use_escalation=False (평가 model 모드) → 승격하지 않는다
ca.BIG_PROVIDER = "nvidia"
r = ca.ask(Q2, use_escalation=False)
assert r["source"] == "model" and r["escalation"] is None, r

print("test_escalate OK")
