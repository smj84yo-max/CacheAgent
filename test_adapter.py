#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""어댑터 연결 단위 테스트 (모델 로딩 없음).

노트 선택 규칙(좁히기·코딩에서 버리기)과 학습 형식 프롬프트를 검증한다.
실제 어댑터 생성은 adapter_compare.py와 API 실측으로 따로 확인한다.
"""
import adapter_server
import cache_agent


def main():
    # 프롬프트 형식: 노트 있으면 [관련 노트]+[질문], 없으면 [질문]만
    msgs = adapter_server.build_messages("1+1은?", note="자리올림 기록")
    assert "[관련 노트]\n자리올림 기록" in msgs[1]["content"]
    assert "[질문]\n1+1은?" in msgs[1]["content"]
    msgs = adapter_server.build_messages("1+1은?")
    assert "[관련 노트]" not in msgs[1]["content"]
    assert adapter_server.close_think("x<think>").endswith("</think>\n\n")
    assert adapter_server.close_think("x") == "x"

    # 명시 노트 1개만 사용
    note, dropped = cache_agent.select_note("123+456은?", explicit_note="절차")
    assert note == "절차" and dropped is None

    # 코딩 질문은 노트를 버린다 (실측: 어댑터+노트 코딩이 맨몸보다 낮음)
    note, dropped = cache_agent.select_note(
        "파이썬에서 sum(x for x in range(5))의 값은?", explicit_note="절차")
    assert note is None and dropped == "coding_note_dropped"

    # 기술 절차는 키워드 2개 이상 맞을 때만, 1개만 좁혀 준다
    weak = [{"name": "a", "procedure": "p", "score": 1}]
    assert cache_agent.select_note("일반 질문", skills=weak) == (None, None)
    strong = [{"name": "a", "procedure": "p", "score": 2},
              {"name": "b", "procedure": "q", "score": 3}]
    note, _ = cache_agent.select_note("일반 질문", skills=strong)
    assert note == "[a] p"

    # 노트 없으면 어댑터 단독 경로
    assert cache_agent.select_note("일반 질문") == (None, None)

    # llama-server 백엔드: 메시지 형식이 학습·평가와 같고 시스템 지시가 일치
    msgs = cache_agent.build_adapter_messages("1+1은?", note="자리올림 기록")
    assert msgs[0]["content"] == adapter_server.SYSTEM
    assert "[관련 노트]\n자리올림 기록" in msgs[1]["content"]
    assert "[질문]\n1+1은?" in msgs[1]["content"]
    msgs = cache_agent.build_adapter_messages("1+1은?")
    assert "[관련 노트]" not in msgs[1]["content"]
    assert cache_agent.ADAPTER_URL.endswith(":18768"), cache_agent.ADAPTER_URL
    print("test_adapter OK")


if __name__ == "__main__":
    main()
