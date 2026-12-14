#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""연산 절감 측정 테스트: 기준선 없음 → 모델 실측 → 캐시 적중 절감 추정."""
import tempfile
from pathlib import Path

import cache_agent

tmp = Path(tempfile.mkdtemp()) / "test.db"
cache_agent.DB_PATH = tmp

# 1) 기준선 표본이 없으면 절감을 주장하지 않는다 (None)
r = cache_agent.log_query("질문1", {"source": "cache", "elapsed_ms": 5, "gen_tokens": 0})
assert r["saved_ms_est"] is None and r["model_called"] is False, r

# 2) 모델 단독 실측이 기준선이 된다 (절감 0으로 보수적)
r = cache_agent.log_query("질문2", {"source": "model", "elapsed_ms": 1000, "gen_tokens": 50})
assert r["saved_ms_est"] == 0 and r["model_called"] is True, r
r = cache_agent.log_query("질문3", {"source": "model", "elapsed_ms": 2000, "gen_tokens": 70})
assert r["baseline_samples"] == 1, r  # 자기 자신은 기준선에 안 들어감

# 3) 캐시 적중은 기준선 평균(1500ms, 60토큰) 대비 절감이 추정된다
r = cache_agent.log_query("질문2", {"source": "cache", "elapsed_ms": 5, "gen_tokens": 0})
assert r["baseline_ms_est"] == 1500 and r["saved_ms_est"] == 1495, r
assert r["saved_tokens_est"] == 60.0 and r["savings_is_estimate"] is True, r

# 4) 도구 답도 모델 호출 회피로 센다
r = cache_agent.ask("17 곱하기 24는 얼마인가요?")
assert r["source"] == "tool" and r["model_called"] is False and r["saved_ms_est"] > 0, r

# 5) stats 누적: 회피 횟수·절감률·출처별
s = cache_agent.stats()["savings"]
assert s["queries_logged"] == 5, s
assert s["model_calls_avoided"] == 3, s
assert s["by_source"] == {"cache": 2, "model": 2, "tool": 1}, s
assert s["saved_ms_est"] > 0 and s["savings_pct_est"] is not None, s
assert s["baseline_samples"] == 2, s
print("test_savings OK", s)
