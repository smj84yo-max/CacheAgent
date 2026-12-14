# -*- coding: utf-8 -*-
"""문서 검색(TF-IDF) 단위 테스트. 모델 없이 검색만 검증한다."""
import tempfile
from pathlib import Path
import cache_agent

def main():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "a.txt").write_text("CacheAgent 웹 UI 포트는 18766번이고 Ollama 포트는 11435번이다.\n\n캐시 적중은 4에서 12밀리초 걸린다.", encoding="utf-8")
        (d / "b.txt").write_text("오늘 저녁 메뉴는 김치찌개와 계란말이이다. 장보기는 토요일 아침에 간다.", encoding="utf-8")
        hits = cache_agent.search_docs("CacheAgent 웹 UI 포트는 몇 번인가요?", docs_dir=d)
        assert hits and hits[0]["file"] == "a.txt" and "18766" in hits[0]["text"], hits
        hits2 = cache_agent.search_docs("저녁 메뉴 김치찌개는 언제 먹나요?", docs_dir=d)
        assert hits2 and hits2[0]["file"] == "b.txt", hits2
        none = cache_agent.search_docs("양자역학의 불확정성 원리를 설명하세요", docs_dir=d)
        assert none == [], none
        empty = cache_agent.search_docs("아무 질문", docs_dir=d / "없는폴더")
        assert empty == [], empty
    # 실제 docs 폴더에서도 찾아지는지
    real = cache_agent.search_docs("CacheAgent 웹 UI 포트는 몇 번인가요?")
    assert real and "18766" in real[0]["text"], real
    print("test_docs OK", real[0]["file"], real[0]["score"])

if __name__ == "__main__":
    main()
