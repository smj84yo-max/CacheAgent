CacheAgent 프로토타입
======================

생각: 큰 모델을 빠르게 만드는 대신, 큰 모델을 부르는 횟수를 줄인다.

동작 순서
1. 같은 질문이 캐시(cache.db)에 있으면 즉시 답한다.
2. 비슷한 질문이 있으면 그 답을 재사용한다. 숫자가 다르면 재사용하지 않는다.
3. 없으면 작은 로컬 모델(Qwen3.5-9B Q4_K_M, VRAM에 전부 올라감)이 답하고 캐시에 저장한다.

실행
- run.bat 더블클릭 -> 브라우저에서 http://127.0.0.1:18766/ 열림
- Ollama 서버가 꺼져 있으면 자동으로 켠다 (D:\Ollama-Qwen38 사용, 포트 11435).

명령줄
- python cache_agent.py ask "질문"
- python cache_agent.py precompute questions.txt   (미리 계산해서 캐시에 쌓기)
- python cache_agent.py stats

다음 단계 후보
- 확신이 낮을 때만 큰 모델/API로 검증
- 문서 검색(RAG)을 캐시 앞단에 붙이기
- 유휴 시간에 질문 목록 자동 미리 계산
