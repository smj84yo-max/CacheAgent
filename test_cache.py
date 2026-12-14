# -*- coding: utf-8 -*-
import json
import cache_agent

for q in [
    "한국의 수도는 어디인가요?",
    "한국의 수도 어디인가요?",
    "광합성을 한 문장으로 설명해 주세요.",
]:
    r = cache_agent.ask(q)
    print(json.dumps({"q": q, **r}, ensure_ascii=False))
print(json.dumps(cache_agent.stats(), ensure_ascii=False))
