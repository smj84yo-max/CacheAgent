#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CacheAgent prototype
- 0순위: 결정적 도구(계산기·날짜/시간)로 답을 확정 (모델·캐시 없이 즉시, 캐시에 저장 안 함)
- 1순위: SQLite 캐시에서 같은 질문 찾기 (즉시 답변)
- 2순위: 비슷한 질문의 답 재사용 (숫자가 다르면 재사용 안 함)
- 3순위: 작은 로컬 모델(Qwen3.5-9B Q4_K_M)로 생성 후 캐시에 저장
- precompute: 자주 나올 질문을 미리 계산해 캐시에 쌓기
- 대화 기억: 최근 몇 턴을 프롬프트에 넣되 맥락 의존 질문은 캐시 재사용·저장 안 함
"""
import argparse
import array
import ast
import math
import datetime
import difflib
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "cache.db"
OLLAMA_URL = os.environ.get("CACHE_AGENT_OLLAMA", "http://127.0.0.1:11435")
MODEL = os.environ.get("CACHE_AGENT_MODEL", "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M")
OLLAMA_EXE = Path(os.environ.get("CACHE_AGENT_OLLAMA_EXE", r"D:\Ollama-Qwen38\app\ollama.exe"))
OLLAMA_MODELS = os.environ.get("CACHE_AGENT_OLLAMA_MODELS", r"D:\Ollama-Qwen38\models")
SIMILAR_THRESHOLD = 0.82
EMBED_MODEL = os.environ.get("CACHE_AGENT_EMBED_MODEL", "embeddinggemma")
# 실측(2026-12-14): 바꿔 말한 질문 0.82~0.95, 대상이 다른 질문(리스트/딕셔너리 정렬) 0.74
EMBED_THRESHOLD = 0.80
DOCS_DIR = BASE / "docs"
DOCS_THRESHOLD = 0.18
# 큰 모델 승격: 평소 질문은 작은 모델, 자기점검에서 막힌 질문만 큰 모델로 넘긴다.
# provider: auto(네모트론 키 파일이 있으면 nvidia, 없으면 off) / nvidia / ollama / off
BIG_PROVIDER = os.environ.get("CACHE_AGENT_BIG_PROVIDER", "auto")
BIG_MODEL_NVIDIA = os.environ.get(
    "CACHE_AGENT_BIG_MODEL_NVIDIA", "nvidia/nemotron-3.5-super-vl-120b-a12b")
# 키는 PC 기존 저장 위치에서만 읽는다. 코드·로그·GitHub에 넣지 않는다.
NVIDIA_KEY_FILE = Path(os.environ.get(
    "CACHE_AGENT_NVIDIA_KEY_FILE", r"F:\NemotronAgent\api_key.txt"))
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
BIG_MODEL_LOCAL = os.environ.get(
    "CACHE_AGENT_BIG_MODEL_LOCAL", "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL")
# 노트 사용 학습 어댑터(adapter-v2) 경로: llama-server(GGUF 어댑터)가
# 18768에서 돈다. transformers 서버(18767)는 문제당 수 분이라 폐기했다
# (2026-12-15 실측: llama-server 어댑터+노트 11/11·41.8 tok/s).
# backend: ollama(기본, 맨몸) / adapter(어댑터+좁힌 노트). 서버가 없으면
# 자동 기동을 시도하고, 실패하면 Ollama 경로로 폴백하며 adapter_error를 남긴다.
ADAPTER_URL = os.environ.get("CACHE_AGENT_ADAPTER_URL", "http://127.0.0.1:18768")
LLAMA_SERVER_EXE = Path(os.environ.get(
    "CACHE_AGENT_LLAMA_SERVER",
    r"F:\CacheAgentTrain\llama-b13304\llama-server.exe"))
ADAPTER_GGUF = Path(os.environ.get(
    "CACHE_AGENT_ADAPTER_GGUF", r"F:\CacheAgentTrain\adapter-v2.gguf"))
# 베이스 GGUF는 Ollama가 받아 둔 Q4_K_M blob을 그대로 쓴다 (복사본 없음).
BASE_GGUF = Path(os.environ.get(
    "CACHE_AGENT_BASE_GGUF",
    r"D:\Ollama-Qwen38\models\blobs"
    r"\sha256-03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"))
# 학습·평가와 같은 시스템 지시 (adapter_server.SYSTEM과 동일 문장)
ADAPTER_SYSTEM = ("관련 노트를 펼쳐 표 절차(단계|입력값|중간값|판정)로 적용해 풀고, "
                  "마지막에 정답을 쓴다. 표는 최대 6행, 행마다 연산 하나만 한다.")
BACKEND = os.environ.get("CACHE_AGENT_BACKEND", "ollama")

SYSTEM_PROMPT = (
    "당신은 한국어로 답하는 로컬 도우미입니다. "
    "질문에 간결하고 정확하게 답하세요. 모르면 모른다고 하세요."
)


# ---------- 결정적 도구 (계산기 · 날짜/시간) ----------
WEEKDAYS_KO = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]

_FILLER = [
    "답을 짧게 한 문장으로만 말하세요", "답을 짧게 한 문장으로 말하세요",
    "파이썬에서", "계산해 주세요", "계산해주세요", "계산해줘", "계산해 줘",
    "알려 주세요", "알려주세요", "알려줘", "답해 주세요", "답해주세요",
    "얼마인가요", "얼마입니까", "얼마예요", "얼마에요", "얼마",
    "무엇인가요", "무엇입니까", "무엇이에요", "무엇",
    "값은", "값이", "값", "계산", "주세요", "해줘",
]


def _fmt_num(v):
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e15:
            return str(int(v))
        return ("%f" % round(v, 10)).rstrip("0").rstrip(".")
    return str(v)


def _eval_ast(node):
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_ast(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                      ast.Mod, ast.Pow)):
        a, b = _eval_ast(node.left), _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e6):
            raise ValueError("pow too big")
        if isinstance(node.op, ast.Add):
            r = a + b
        elif isinstance(node.op, ast.Sub):
            r = a - b
        elif isinstance(node.op, ast.Mult):
            r = a * b
        elif isinstance(node.op, ast.Div):
            r = a / b
        elif isinstance(node.op, ast.FloorDiv):
            r = a // b
        elif isinstance(node.op, ast.Mod):
            r = a % b
        else:
            r = a ** b
        if isinstance(r, (int, float)) and abs(r) > 1e18:
            raise ValueError("result too big")
        return r
    raise ValueError("unsupported expression")


def _try_calculator(question):
    q = question.strip()
    m = re.search(r"(\d+(?:\.\d+)?)\s*의\s*(\d+(?:\.\d+)?)\s*(?:퍼센트|%)", q)
    if m:
        base, pct = float(m.group(1)), float(m.group(2))
        return ("%s의 %s%%는 %s입니다."
                % (_fmt_num(base), _fmt_num(pct), _fmt_num(base * pct / 100)))
    text = q
    for word, sym in [("곱하기", "*"), ("나누기", "/"), ("더하기", "+"),
                      ("빼기", "-"), ("×", "*"), ("÷", "/"), ("^", "**")]:
        text = text.replace(word, " %s " % sym)
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " * ", text)
    for filler in _FILLER:
        text = text.replace(filler, " ")
    # 조사·구두점 제거 후 순수 수식만 남아야 도구로 답한다 (다른 질문 가로채기 방지)
    text = re.sub(r"[은는이가을를의에?？!！.。,~`'\"“”‘’]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or not re.fullmatch(r"[\d\s\.\+\-\*/%()]+", text):
        return None
    if not re.search(r"\d\s*(\*\*|[-+*/%])\s*\(?\s*-?\d", text):
        return None
    try:
        result = _eval_ast(ast.parse(text, mode="eval"))
    except Exception:
        return None
    pretty = re.sub(r"\s+", " ", text).replace("**", "^")
    return "%s = %s입니다." % (pretty, _fmt_num(result))


def _fmt_date(d):
    return "%d년 %d월 %d일 %s" % (d.year, d.month, d.day, WEEKDAYS_KO[d.weekday()])


def _try_datetime(question, now=None):
    q = question.strip()
    # 가정법("3일 후가 수요일이면 오늘은?")은 실제 날짜 문제가 아니므로 건드리지 않는다
    if re.search(r"(이면|라면|이라면)", q):
        return None
    now = now or datetime.datetime.now()
    today = now.date()
    m = re.search(r"(\d{4})[-/년]\s*(\d{1,2})[-/월]\s*(\d{1,2})일?\s*(?:은|는|이|가)?\s*무슨\s*요일", q)
    if m:
        try:
            d = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
        return "%s입니다." % _fmt_date(d)
    m = re.search(r"(\d+)\s*일\s*(후|뒤|전)", q)
    if m and re.search(r"(날짜|며칠|요일|무슨\s*날)", q):
        delta = int(m.group(1)) * (1 if m.group(2) in ("후", "뒤") else -1)
        return "%s입니다." % _fmt_date(today + datetime.timedelta(days=delta))
    if re.search(r"(지금|현재)\s*(몇\s*시|시간|시각)", q) or "몇 시예요" in q or "몇 시에요" in q:
        return "지금은 %s %d시 %d분입니다." % (
            _fmt_date(today), now.hour, now.minute)
    for word, delta in [("오늘", 0), ("내일", 1), ("모레", 2), ("어제", -1)]:
        if word in q and re.search(r"(날짜|며칠|요일|무슨\s*날)", q):
            return "%s은 %s입니다." % (word, _fmt_date(today + datetime.timedelta(days=delta)))
    return None


def try_tool(question, now=None):
    """답을 확정할 수 있으면 (답, 도구이름), 아니면 None."""
    answer = _try_calculator(question)
    if answer:
        return answer, "calculator"
    answer = _try_datetime(question, now=now)
    if answer:
        return answer, "datetime"
    return None



# ---------- 문서 검색 (TF-IDF) ----------
_docs_cache = {"sig": None, "chunks": [], "idf": {}}

def _tokens(text):
    words = re.findall(r"[a-z0-9]+|[가-힣]+", text.lower())
    toks = []
    for w in words:
        toks.append(w)
        if len(w) >= 3 and re.fullmatch(r"[가-힣]+", w):
            toks.extend(w[i:i+2] for i in range(len(w)-1))
    return toks

def _load_docs(docs_dir=None):
    docs_dir = Path(docs_dir) if docs_dir else DOCS_DIR
    files = sorted([f for f in docs_dir.glob("*") if f.suffix.lower() in (".txt", ".md")] ) if docs_dir.exists() else []
    sig = tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    if docs_dir == DOCS_DIR and _docs_cache["sig"] == sig:
        return _docs_cache["chunks"], _docs_cache["idf"]
    chunks = []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except Exception:
            continue
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if len(para) < 10:
                continue
            for i in range(0, len(para), 600):
                piece = para[i:i+600].strip()
                if piece:
                    chunks.append({"file": f.name, "text": piece, "tf": {}})
    df = {}
    for c in chunks:
        for t in _tokens(c["text"]):
            c["tf"][t] = c["tf"].get(t, 0) + 1
        for t in c["tf"]:
            df[t] = df.get(t, 0) + 1
    n = max(len(chunks), 1)
    idf = {t: math.log((n + 1) / (d + 0.5)) + 1.0 for t, d in df.items()}
    for c in chunks:
        c["vec"] = {t: (1 + math.log(cnt)) * idf[t] for t, cnt in c["tf"].items()}
        c["norm"] = math.sqrt(sum(v*v for v in c["vec"].values())) or 1.0
    if docs_dir == DOCS_DIR:
        _docs_cache.update(sig=sig, chunks=chunks, idf=idf)
    return chunks, idf

def search_docs(question, top_k=3, docs_dir=None, threshold=DOCS_THRESHOLD):
    """TF-IDF 코사인 유사도로 관련 문서 조각을 찾는다. 관련 없으면 빈 목록."""
    chunks, idf = _load_docs(docs_dir)
    if not chunks:
        return []
    qtf = {}
    for t in _tokens(question):
        if t in idf:
            qtf[t] = qtf.get(t, 0) + 1
    if not qtf:
        return []
    qvec = {t: (1 + math.log(c)) * idf[t] for t, c in qtf.items()}
    qnorm = math.sqrt(sum(v*v for v in qvec.values())) or 1.0
    scored = []
    for c in chunks:
        dot = sum(qvec[t] * c["vec"].get(t, 0.0) for t in qvec)
        score = dot / (qnorm * c["norm"])
        if score >= threshold:
            scored.append({"file": c["file"], "text": c["text"], "score": round(score, 3)})
    scored.sort(key=lambda x: -x["score"])
    return scored[:top_k]


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS qa (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            norm TEXT UNIQUE NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at TEXT NOT NULL,
            hits INTEGER NOT NULL DEFAULT 0
        )"""
    )
    cols = [r[1] for r in conn.execute("PRAGMA table_info(qa)")]
    if "embedding" not in cols:
        conn.execute("ALTER TABLE qa ADD COLUMN embedding BLOB")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value INTEGER NOT NULL DEFAULT 0
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS query_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            source TEXT NOT NULL,
            elapsed_ms INTEGER NOT NULL,
            model_called INTEGER NOT NULL DEFAULT 0,
            gen_tokens INTEGER NOT NULL DEFAULT 0,
            baseline_ms_est REAL,
            baseline_tokens_est REAL,
            saved_ms_est REAL,
            saved_tokens_est REAL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS skills (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            procedure TEXT NOT NULL,
            keywords TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT '',
            uses INTEGER NOT NULL DEFAULT 0,
            successes INTEGER NOT NULL DEFAULT 0,
            failures INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS wrong_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            norm TEXT NOT NULL,
            question TEXT NOT NULL,
            wrong_answer TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            correct_answer TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT 'manual',
            created_at TEXT NOT NULL
        )"""
    )
    return conn


def bump(conn, key):
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, 1) "
        "ON CONFLICT(key) DO UPDATE SET value = value + 1",
        (key,),
    )


def normalize(text):
    text = text.strip().lower()
    text = re.sub(r"[\s\?\!\.\,\~\`\’\‘\"\'\(\)\[\]\{\}\<\>\:\;\-\_\/\\\|]+", "", text)
    return text


def bigrams(text):
    if len(text) < 2:
        return {text} if text else set()
    return {text[i:i + 2] for i in range(len(text) - 1)}


def similarity(a, b):
    ga, gb = bigrams(a), bigrams(b)
    if not ga or not gb:
        return 0.0
    jaccard = len(ga & gb) / len(ga | gb)
    sequence = difflib.SequenceMatcher(None, a, b).ratio()
    return max(jaccard, sequence)


def digits(text):
    return re.findall(r"\d+(?:\.\d+)?", text)


# ---------- 오답 노트 ----------
def _same_question(norm_a, norm_b):
    """같은 질문인지: 정규화 동일, 한쪽이 다른 쪽 접두(접미 지시문 차이), 또는 유사도."""
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    short, long_ = sorted((norm_a, norm_b), key=len)
    if len(short) >= 8 and long_.startswith(short):
        return True
    return similarity(norm_a, norm_b) >= SIMILAR_THRESHOLD


def record_wrong(question, wrong_answer, reason="", correct_answer="",
                 source="manual"):
    """틀린 답을 정답 캐시와 따로 저장하고, 같은 답이 캐시에 있으면 제거한다."""
    conn = db()
    try:
        norm = normalize(question)
        dup = conn.execute(
            "SELECT id FROM wrong_notes WHERE norm = ? AND wrong_answer = ?",
            (norm, wrong_answer)).fetchone()
        if not dup:
            conn.execute(
                "INSERT INTO wrong_notes(norm, question, wrong_answer, reason,"
                " correct_answer, source, created_at) VALUES(?,?,?,?,?,?,?)",
                (norm, question, wrong_answer, reason or "",
                 correct_answer or "", source,
                 time.strftime("%Y-%m-%d %H:%M:%S")))
        evicted = 0
        for rid, qn in conn.execute(
                "SELECT id, norm FROM qa WHERE answer = ?",
                (wrong_answer,)).fetchall():
            if _same_question(norm, qn):
                conn.execute("DELETE FROM qa WHERE id = ?", (rid,))
                evicted += 1
        bump(conn, "wrong_notes")
        conn.commit()
        total = conn.execute(
            "SELECT COUNT(*) FROM wrong_notes WHERE norm = ?", (norm,)
        ).fetchone()[0]
        return {"recorded": not dup, "evicted_from_cache": evicted,
                "wrong_count_for_question": total,
                "escalation_candidate": total >= 2}
    finally:
        conn.close()


def find_wrong_notes(conn, question):
    """같은·비슷한 질문의 오답 노트 목록 (숫자가 다르면 제외)."""
    norm = normalize(question)
    notes = []
    for q, wa, reason, correct, n in conn.execute(
            "SELECT question, wrong_answer, reason, correct_answer, norm"
            " FROM wrong_notes"):
        if digits(q) != digits(question):
            continue
        if _same_question(norm, n):
            notes.append({"question": q, "wrong_answer": wa,
                          "reason": reason, "correct_answer": correct})
    return notes


def _wrong_prompt(notes):
    lines = ["이전에 아래 답은 틀렸다고 확인됐습니다. 같은 답을 반복하지 마세요."]
    for note in notes[:5]:
        lines.append("- 틀린 답: %s" % note["wrong_answer"])
        if note["reason"]:
            lines.append("  이유: %s" % note["reason"])
        if note["correct_answer"]:
            lines.append("  올바른 답: %s" % note["correct_answer"])
    return "\n".join(lines)


# ---------- 기술 라이브러리 (검증 통과한 절차만 저장·재사용) ----------
# 답이 아니라 절차를 저장한다. 검증(실행·테스트·평가 정답)을 통과한 것만 넣고,
# 비슷한 작업에서 키워드로 찾아 프롬프트에 절차를 주입한다. 사용 결과(성공/실패)를
# 세어 절차가 실제로 도움이 되는지 근거로 남긴다.
SEED_SKILLS = [
    {
        "name": "문자열 글자 단위 추적",
        "description": "문자열에서 조건에 맞는 글자만 골라 이어 붙이는 문제",
        "procedure": (
            "글자를 하나씩 왼쪽부터 표로 적는다: 위치, 글자, 조건 통과 여부, "
            "지금까지 모은 문자열. 한 글자도 건너뛰지 말고 중복 글자도 위치마다 "
            "따로 판정한다. 마지막에 모은 문자열의 길이가 통과한 글자 수와 같은지 "
            "세어 확인한 뒤, 대문자 변환 같은 후처리를 적용한다."),
        "keywords": "join,not in,upper,lower,모음,문자열,글자,필터",
        "source": "일반화 hard-v2 실패 진단(글자 누락) 후 실행 검증",
    },
]


def add_skill(name, procedure, description="", keywords="", source="",
              verified=False):
    """검증 통과한 절차만 라이브러리에 넣는다. 미검증이면 거부한다."""
    if not verified:
        return {"added": False, "reason": "미검증 절차는 넣지 않는다"}
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    conn = db()
    try:
        conn.execute(
            "INSERT INTO skills(name, description, procedure, keywords, source,"
            " created_at, updated_at) VALUES(?,?,?,?,?,?,?)"
            " ON CONFLICT(name) DO UPDATE SET description=excluded.description,"
            " procedure=excluded.procedure, keywords=excluded.keywords,"
            " source=excluded.source, updated_at=excluded.updated_at",
            (name, description, procedure, keywords, source, now, now))
        conn.commit()
        return {"added": True, "name": name}
    finally:
        conn.close()


def ensure_seed_skills():
    for s in SEED_SKILLS:
        add_skill(verified=True, **s)


def search_skills(question, top_k=2):
    """키워드가 질문에 들어 있는 기술만 점수순으로 돌려준다."""
    ensure_seed_skills()
    q = (question or "").lower()
    conn = db()
    try:
        rows = conn.execute(
            "SELECT name, description, procedure, keywords, uses, successes,"
            " failures FROM skills").fetchall()
    finally:
        conn.close()
    scored = []
    for name, desc, proc, kws, uses, succ, fail in rows:
        hits = [k.strip() for k in kws.split(",")
                if k.strip() and k.strip().lower() in q]
        if hits:
            scored.append({"name": name, "description": desc,
                           "procedure": proc, "matched": hits,
                           "score": len(hits), "uses": uses,
                           "successes": succ, "failures": fail})
    scored.sort(key=lambda s: -s["score"])
    return scored[:top_k]


def record_skill_result(name, success):
    conn = db()
    try:
        conn.execute(
            "UPDATE skills SET uses=uses+1, successes=successes+?,"
            " failures=failures+?, updated_at=? WHERE name=?",
            (1 if success else 0, 0 if success else 1,
             time.strftime("%Y-%m-%d %H:%M:%S"), name))
        conn.commit()
    finally:
        conn.close()


def skill_count():
    ensure_seed_skills()
    conn = db()
    try:
        return conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0]
    finally:
        conn.close()


def _skill_prompt(skills):
    lines = ["아래는 검증된 절차입니다. 이 절차대로 중간 과정을 적어 푸세요."]
    for s in skills:
        lines.append("- [%s] %s" % (s["name"], s["procedure"]))
    return "\n".join(lines)


# ---------- 임베딩 유사도 (바꿔 말한 질문 찾기) ----------
def embed_texts(texts):
    """Ollama 임베딩 모델로 벡터 목록을 얻는다. 실패하면 None (어휘 유사도로 폴백)."""
    if not texts:
        return []
    body = json.dumps({"model": EMBED_MODEL, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL + "/api/embed", data=body,
        headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    embs = data.get("embeddings") or []
    return embs if len(embs) == len(texts) else None


def _cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _pack_vec(vec):
    return array.array("f", vec).tobytes()


def _unpack_vec(blob):
    if not blob:
        return None
    arr = array.array("f")
    arr.frombytes(blob)
    return list(arr)


def _find_by_embedding(conn, question, rows, wrong):
    """어휘 유사도가 놓친 바꿔 말한 질문을 임베딩 코사인으로 찾는다.
    임베딩이 없는 캐시 행은 이 기회에 한 번에 계산해 저장한다(지연 백필)."""
    cands = [r for r in rows
             if (r[3], r[2]) not in wrong and digits(r[1]) == digits(question)]
    if not cands:
        return None
    missing = [r for r in cands if not r[4]][:500]
    vecs = embed_texts([question] + [r[1] for r in missing])
    if not vecs:
        return None
    query_vec = vecs[0]
    fresh = {}
    for row, vec in zip(missing, vecs[1:]):
        fresh[row[0]] = vec
        conn.execute("UPDATE qa SET embedding = ? WHERE id = ?",
                     (_pack_vec(vec), row[0]))
    if fresh:
        conn.commit()
    best = None
    for rid, q, a, n, blob in cands:
        vec = fresh.get(rid) or _unpack_vec(blob)
        score = _cosine(query_vec, vec)
        if best is None or score > best["similarity"]:
            best = {"id": rid, "question": q, "answer": a,
                    "source": "similar", "match_kind": "embedding",
                    "similarity": score}
    if best and best["similarity"] >= EMBED_THRESHOLD:
        return best
    return None


def find_cached(conn, question):
    norm = normalize(question)
    wrong = {(n, wa) for n, wa in conn.execute(
        "SELECT norm, wrong_answer FROM wrong_notes")}
    row = conn.execute(
        "SELECT id, question, answer FROM qa WHERE norm = ?", (norm,)
    ).fetchone()
    if row and (norm, row[2]) not in wrong:
        return {"id": row[0], "question": row[1], "answer": row[2],
                "source": "cache", "match_kind": "exact", "similarity": 1.0}
    rows = conn.execute(
        "SELECT id, question, answer, norm, embedding FROM qa").fetchall()
    best = None
    for rid, q, a, n, _blob in rows:
        if (n, a) in wrong:
            continue
        if digits(q) != digits(question):
            continue
        score = similarity(norm, n)
        if best is None or score > best["similarity"]:
            best = {"id": rid, "question": q, "answer": a,
                    "source": "similar", "match_kind": "lexical",
                    "similarity": score}
    if best and best["similarity"] >= SIMILAR_THRESHOLD:
        # 어휘만으로는 핵심 명사만 다른 질문(리스트/딕셔너리 정렬 0.848)을
        # 잘못 재사용한다. 임베딩이 가능하면 코사인으로 한 번 더 검증한다.
        row = next(r for r in rows if r[0] == best["id"])
        vecs = embed_texts([question] + ([] if row[4] else [row[1]]))
        if vecs:
            cand_vec = _unpack_vec(row[4]) if row[4] else vecs[1]
            if not row[4]:
                conn.execute("UPDATE qa SET embedding = ? WHERE id = ?",
                             (_pack_vec(cand_vec), row[0]))
                conn.commit()
            if _cosine(vecs[0], cand_vec) < EMBED_THRESHOLD:
                return _find_by_embedding(conn, question, rows, wrong)
        return best
    return _find_by_embedding(conn, question, rows, wrong)


def ollama_alive():
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/version", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def ensure_ollama():
    if ollama_alive():
        return True
    if not OLLAMA_EXE.exists():
        return False
    env = dict(os.environ)
    env.update({
        "OLLAMA_MODELS": OLLAMA_MODELS,
        "OLLAMA_HOST": "127.0.0.1:11435",
        "OLLAMA_CONTEXT_LENGTH": "8192",
        "OLLAMA_NO_CLOUD": "1",
    })
    flags = 0
    if sys.platform.startswith("win"):
        flags = subprocess.CREATE_NO_WINDOW
    subprocess.Popen(
        [str(OLLAMA_EXE), "serve"],
        cwd=str(OLLAMA_EXE.parent.parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    for _ in range(60):
        if ollama_alive():
            return True
        time.sleep(0.5)
    return False


# ---------- 대화 기억 ----------
# 맥락 의존 표현: 앞 대화를 봐야만 뜻이 정해지는 질문. 이런 질문은 같은 문장이라도
# 대화마다 답이 달라 캐시에 저장하거나 재사용하면 오염되므로 도구·캐시·문서를 건너뛰고
# 최근 대화를 넣어 모델이 답한다. 독립 질문은 이력이 있어도 단독으로 답해 캐시 가능하게 둔다.
_CONTEXT_MARKERS = [
    "그거", "그것", "그건", "그게", "그걸", "이거", "이것", "이건", "저거", "저것",
    "아까", "방금", "위에서", "위의", "앞에서 말", "그 사람", "그곳", "거기",
    "그 답", "그 질문", "그 코드", "그 함수", "이어서", "계속해", "더 자세히",
    "왜 그런", "왜 그래", "그럼 왜", "그러면 왜", "그 다음은", "그다음은",
]
HISTORY_TURNS = 4
HISTORY_CHAR_LIMIT = 500


def is_context_dependent(question):
    q = question or ""
    return any(m in q for m in _CONTEXT_MARKERS)


def clean_history(history):
    """[{question, answer}, ...] 또는 [{role, content}, ...]를 최근 턴만 남겨 정리."""
    turns = []
    if not isinstance(history, list):
        return turns
    for item in history:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question") or "").strip()
        a = str(item.get("answer") or "").strip()
        if q and a:
            turns.append({"question": q[:HISTORY_CHAR_LIMIT],
                          "answer": a[:HISTORY_CHAR_LIMIT]})
    return turns[-HISTORY_TURNS:]


def _history_prompt(turns):
    lines = ["다음은 바로 앞 대화입니다. 마지막 질문은 이 맥락을 이어서 답하세요."]
    for t in turns:
        lines.append("사용자: " + t["question"])
        lines.append("도우미: " + t["answer"])
    return "\n".join(lines)



def _generate_prompt(prompt, temperature=0.3, num_predict=512, model=None):
    body = json.dumps({
        "model": model or MODEL,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {"num_predict": num_predict, "temperature": temperature},
    }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL + "/api/generate",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode("utf-8"))
    tok_s = None
    if data.get("eval_count") and data.get("eval_duration"):
        tok_s = round(data["eval_count"] / (data["eval_duration"] / 1e9), 1)
    return data.get("response", "").strip(), tok_s, int(data.get("eval_count") or 0)


def generate(question, context=None, wrong_notes=None, history=None,
             skills=None, skeleton_note=None):
    parts = []
    if history:
        parts.append(_history_prompt(history))
    if skeleton_note:
        parts.append("[관련 골격]\n" + skeleton_note)
    if skills:
        parts.append(_skill_prompt(skills))
    if wrong_notes:
        parts.append(_wrong_prompt(wrong_notes))
    if context:
        parts.append("다음 문서 조각을 근거로 질문에 답하세요. 문서에 없는 내용은 지어내지 말고 모른다고 하세요.\n\n" + context)
    parts.append("질문: " + question if parts else question)
    return _generate_prompt("\n\n".join(parts))


_CODING_MARKERS = ("파이썬", "코드", "def ", "sum(", "sorted(", "join(",
                   "range(", ".values()", "lambda")


def is_coding_question(question):
    """코딩 질문 판정. 실측(2026-12-15 재현 평가)에서 어댑터+노트 코딩은
    6/11로 맨몸 8/11보다 낮았다. 코딩에는 노트를 주입하지 않는다."""
    q = question or ""
    return any(m in q for m in _CODING_MARKERS)


def detect_skeleton(question):
    """질문 문장에서 코딩 종류를 판정해 골격 노트를 고른다.

    family_detect(임베딩 유사도+임계·여유)가 모르는 종류로 보면
    주입하지 않는다. 코딩으로 보이지 않는 질문은 판정 자체를
    건너뛴다. 실패해도 답을 막지 않고 주입 없이 진행한다.
    (family, score, note) 반환, 판정 안 되면 (None, None, None).
    """
    q = question or ""
    if not (is_coding_question(q) or "solve" in q or "함수" in q):
        return None, None, None
    try:
        import family_detect
        det = family_detect.detect_family(q)
    except Exception:
        return None, None, None
    if det["family"] and det["note"]:
        return det["family"], det["score"], det["note"]
    return None, det["score"], None


def select_note(question, skills=None, explicit_note=None):
    """어댑터에 줄 노트를 하나로 좁힌다. (note, dropped_reason) 반환.

    노트만 준 평가는 맨몸보다 낮았으므로(합산 34/65 대 48/65) 관련 없는
    노트는 주지 않는다: 명시 노트가 있으면 그것 하나, 없으면 키워드
    2개 이상 맞은 기술 절차 1개만. 코딩 질문은 노트를 버린다.
    """
    if is_coding_question(question):
        if explicit_note or skills:
            return None, "coding_note_dropped"
        return None, None
    if explicit_note:
        return explicit_note, None
    for sk in (skills or []):
        if sk.get("score", 0) >= 2:
            return "[%s] %s" % (sk["name"], sk["procedure"]), None
    return None, None


def unload_ollama_model():
    """어댑터 로딩 전에 Ollama 9B를 VRAM에서 내린다 (동시 상주 금지)."""
    body = json.dumps({"model": MODEL, "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL + "/api/generate", data=body,
        headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read()
        return True
    except Exception:
        return False


def build_adapter_messages(question, note=None):
    """학습·평가(lora_eval.messages_for)와 같은 메시지 형식."""
    if note:
        user = "[관련 노트]\n%s\n\n[질문]\n%s" % (note, question)
    else:
        user = "[질문]\n%s" % question
    return [{"role": "system", "content": ADAPTER_SYSTEM},
            {"role": "user", "content": user}]


def _adapter_health(timeout=3):
    try:
        req = urllib.request.Request(ADAPTER_URL + "/health")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8")).get("status") == "ok"
    except Exception:
        return False


def ensure_llama_adapter(timeout=300):
    """llama-server(베이스 GGUF+adapter-v2.gguf)가 없으면 띄우고 health를 기다린다.

    Ollama 9B와 동시 상주를 피하려고 호출 쪽이 먼저 Ollama 모델을 내린다.
    기동한 서버는 다음 어댑터 질문을 위해 그대로 둔다(포트 18768).
    """
    if _adapter_health():
        return True
    for path in (LLAMA_SERVER_EXE, BASE_GGUF, ADAPTER_GGUF):
        if not path.exists():
            raise RuntimeError("어댑터 파일 없음: %s" % path)
    port = ADAPTER_URL.rsplit(":", 1)[-1].strip("/")
    cmd = [str(LLAMA_SERVER_EXE), "-m", str(BASE_GGUF),
           "--lora", str(ADAPTER_GGUF), "--host", "127.0.0.1",
           "--port", port, "-ngl", "99", "-c", "4096",
           "--jinja", "--no-warmup"]
    kwargs = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                                   | 0x00000008)  # DETACHED_PROCESS
    subprocess.Popen(cmd, **kwargs)
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if _adapter_health():
            return True
        time.sleep(1)
    raise RuntimeError("llama-server health 시간 초과 (%ds)" % timeout)


def adapter_generate(question, note=None, max_new_tokens=512):
    """llama-server(OpenAI 호환) 호출. (answer, tok_s, gen_tokens) 반환.

    생각 블록은 chat_template_kwargs enable_thinking=false로 끈다
    (학습이 생각 블록을 닫은 뒤 표 풀이를 배우게 했기 때문).
    """
    unload_ollama_model()
    ensure_llama_adapter()
    body = json.dumps({
        "messages": build_adapter_messages(question, note),
        "temperature": 0, "max_tokens": max_new_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        ADAPTER_URL + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json; charset=utf-8"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode("utf-8"))
    elapsed = time.perf_counter() - started
    answer = (data["choices"][0]["message"].get("content") or "").strip()
    if not answer:
        raise RuntimeError("llama-server 빈 응답")
    gen_tokens = int((data.get("usage") or {}).get("completion_tokens") or 0)
    timings = data.get("timings") or {}
    tok_s = (round(timings["predicted_per_second"], 1)
             if timings.get("predicted_per_second")
             else (round(gen_tokens / elapsed, 1) if elapsed else None))
    return answer, tok_s, gen_tokens


# ---------- 확신도 검증 (자기점검) ----------
# 평소 질문에 점검 비용을 붙이지 않는다. 이미 틀린 적 있는 질문(오답 노트 있음)만
# 답을 한 번 더 점검하고, 맞음이 확인될 때만 캐시에 저장한다. 틀림·불확실이면
# 답은 그대로 돌려주되 캐시에 넣지 않아 오염을 막고, 큰 모델 승격 후보로 남긴다.
def needs_self_check(wrong_notes):
    return bool(wrong_notes)


def parse_self_check(text):
    """점검 출력에서 판정을 뽑는다. 형식이 깨지면 불확실로 본다(캐시 저장 안 함)."""
    t = text or ""
    m = re.search(r"판정\s*[:：]\s*(맞음|틀림|불확실)", t)
    reason = ""
    rm = re.search(r"이유\s*[:：]\s*(.+)", t)
    if rm:
        reason = rm.group(1).strip()[:200]
    if not m:
        return {"verdict": "unsure", "reason": reason or "점검 형식을 읽지 못함"}
    verdict = {"맞음": "ok", "틀림": "wrong", "불확실": "unsure"}[m.group(1)]
    return {"verdict": verdict, "reason": reason}


def self_check(question, answer, wrong_notes=None):
    parts = [
        "다음 질문과 답이 맞는지 독립적으로 점검하세요. 답을 만든 쪽의 주장을 믿지 말고 "
        "스스로 다시 풀어 대조하세요. 조금이라도 확신이 없으면 불확실로 판정하세요.",
    ]
    if wrong_notes:
        parts.append(_wrong_prompt(wrong_notes))
    parts.append("질문: " + question)
    parts.append("점검할 답: " + answer)
    parts.append(
        "반드시 아래 두 줄 형식으로만 답하세요.\n"
        "판정: 맞음 또는 틀림 또는 불확실 중 하나\n"
        "이유: 한 문장")
    try:
        text, _tok_s, _tok_n = _generate_prompt("\n\n".join(parts),
                                        temperature=0.0, num_predict=128)
    except Exception as e:  # 점검 자체가 실패하면 위험한 답을 캐시에 넣지 않는다
        return {"verdict": "unsure", "reason": "점검 실패: %s" % e}
    return parse_self_check(text)


# ---------- 큰 모델 승격 ----------
# 확신도가 낮거나(자기점검 틀림·불확실) 오답이 반복된 질문만 큰 모델로 넘기고,
# 답을 source=big로 캐시에 증류 저장해 다음부터 작은 모델이 재사용하게 한다.
# 경로는 교체 가능: nvidia(네모트론 API) / ollama(로컬 27B, 느리지만 오프라인) / off.
def big_provider():
    p = (BIG_PROVIDER or "auto").strip().lower()
    if p == "auto":
        return "nvidia" if NVIDIA_KEY_FILE.exists() else "off"
    return p if p in ("nvidia", "ollama", "off") else "off"


def escalation_reason(wrong_notes, check, repeated_wrong):
    """승격이 필요한 이유. 자기점검 맞음이면 승격하지 않는다(비용 절약)."""
    if check is not None and check["verdict"] == "ok":
        return None
    if repeated_wrong:
        return "repeated_wrong"
    if check is not None and check["verdict"] in ("wrong", "unsure"):
        return "self_check_" + check["verdict"]
    if len(wrong_notes or []) >= 2:
        return "wrong_notes>=2"
    return None


def _big_prompt(question, wrong_notes=None):
    parts = []
    if wrong_notes:
        parts.append(_wrong_prompt(wrong_notes))
    parts.append("질문: " + question if parts else question)
    return "\n\n".join(parts)


def big_generate(question, wrong_notes=None, max_tokens=1536):
    """큰 모델 답을 (답, provider, 모델명)으로 돌려준다. 실패하면 예외."""
    provider = big_provider()
    prompt = _big_prompt(question, wrong_notes)
    if provider == "nvidia":
        key = NVIDIA_KEY_FILE.read_text(encoding="utf-8").strip()
        if not key:
            raise RuntimeError("네모트론 키 파일이 비어 있음")
        body = json.dumps({
            "model": BIG_MODEL_NVIDIA,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            # 네모트론은 추론 토큰이 한도를 같이 먹어 512에서는
            # content가 None으로 돌아오는 경우가 실측됐다(2026-12-14).
            "max_tokens": max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            NVIDIA_API_URL, data=body,
            headers={"Content-Type": "application/json; charset=utf-8",
                     "Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read().decode("utf-8"))
        choice = data["choices"][0]
        content = choice["message"].get("content")
        if not content or not content.strip():
            raise RuntimeError(
                "큰 모델 빈 응답 (finish_reason=%s)"
                % choice.get("finish_reason"))
        answer = content.strip()
        return answer, provider, BIG_MODEL_NVIDIA
    if provider == "ollama":
        answer, _tok_s, _tok_n = _generate_prompt(
            prompt, temperature=0.2, num_predict=512, model=BIG_MODEL_LOCAL)
        return answer, provider, BIG_MODEL_LOCAL
    raise RuntimeError("승격 경로가 꺼져 있음 (provider=off)")


def _ask_inner(question, use_cache=True, use_tools=True, use_docs=True, history=None,
        use_escalation=True, save_cache=True, use_skills=True,
        backend=None, note=None, use_skeleton=None):
    # 골격 주입은 기술 주입과 같은 스위치를 따른다: bench mode=model·
    # generalize(use_skills=False)는 작은 모델 실력만 재므로 끈다.
    if use_skeleton is None:
        use_skeleton = use_skills
    backend = backend or BACKEND
    if backend not in ("ollama", "adapter"):
        backend = "ollama"
    started = time.perf_counter()
    turns = clean_history(history)
    dependent = bool(turns) and is_context_dependent(question)
    conn = db()
    try:
        if use_tools and not dependent:
            tool = try_tool(question)
            if tool:
                answer, tool_name = tool
                bump(conn, "tool_calls")
                conn.commit()
                return {
                    "answer": answer,
                    "source": "tool",
                    "tool": tool_name,
                    "skills_used": [],
                    "matched_question": None,
                    "similarity": None,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000),
                    "tok_s": None,
                }
        if use_cache and not dependent:
            hit = find_cached(conn, question)
            if hit:
                conn.execute("UPDATE qa SET hits = hits + 1 WHERE id = ?", (hit["id"],))
                bump(conn, "cache_hits")
                conn.commit()
                return {
                    "answer": hit["answer"],
                    "source": hit["source"],
                    "skills_used": [],
                    "match_kind": hit.get("match_kind"),
                    "matched_question": hit["question"],
                    "similarity": round(hit["similarity"], 3),
                    "elapsed_ms": round((time.perf_counter() - started) * 1000),
                    "tok_s": None,
                }
        if backend != "adapter" and not ensure_ollama():
            raise RuntimeError("Ollama 서버를 시작하지 못했습니다: " + str(OLLAMA_EXE))
        doc_hits = search_docs(question) if (use_docs and not dependent) else []
        wrong_notes = find_wrong_notes(conn, question)
        # 종류 판정 골격 주입: 질문 문장에서 종류를 맞힌 경우에만.
        # 어댑터 경로는 코딩 노트 버림 규칙을 유지하고, 맨몸 Ollama
        # 경로(폴백 포함)에만 주입한다. 종류가 판정된 코딩 질문은
        # 문서 근거보다 골격이 우선한다: 샘플 문서와 단어만 겹친
        # 코딩 질문이 문서 경로로 새어 답을 거부한 실측(2026-12-15
        # 빗물 질문)이 있어, 판정되면 문서 적중을 비운다.
        skeleton_family = skeleton_score = skeleton_note = None
        if use_skeleton and not dependent:
            skeleton_family, skeleton_score, skeleton_note = \
                detect_skeleton(question)
            if skeleton_note:
                doc_hits = []
        context = "\n\n".join("[문서: %s]\n%s" % (h["file"], h["text"]) for h in doc_hits) or None
        # 기술 주입: search_skills가 적중한 실패 잦은 유형에만. 문서 근거·
        # 맥락 의존 경로는 건드리지 않는다. 표 형식 절차는 압축하지 않는다.
        skills = (search_skills(question)
                  if (use_skills and not dependent and not doc_hits) else [])
        adapter_error = None
        note_used = None
        note_dropped = None
        source_override = None
        if backend == "adapter" and not dependent and not doc_hits:
            note_used, note_dropped = select_note(
                question, skills=skills, explicit_note=note)
            if wrong_notes:
                warn = _wrong_prompt(wrong_notes)
                note_used = (note_used + "\n" + warn) if note_used else warn
            try:
                answer, tok_s, gen_tokens = adapter_generate(
                    question, note=note_used)
                source_override = "adapter_note" if note_used else "adapter"
            except Exception as e:
                # 어댑터 서버가 없으면 기존 Ollama 경로로 폴백한다.
                adapter_error = str(e)[:200]
                if not ensure_ollama():
                    raise
                answer, tok_s, gen_tokens = generate(
                    question, wrong_notes=wrong_notes or None,
                    skills=skills or None, skeleton_note=skeleton_note)
        else:
            if backend == "adapter":
                adapter_error = "문서 근거·맥락 의존 질문은 Ollama 경로 사용"
                if not ensure_ollama():
                    raise RuntimeError(
                        "Ollama 서버를 시작하지 못했습니다: " + str(OLLAMA_EXE))
            answer, tok_s, gen_tokens = generate(question, context=context,
                                     wrong_notes=wrong_notes or None,
                                     history=turns if dependent else None,
                                     skills=skills or None,
                                     skeleton_note=skeleton_note)
        if skills:
            # 일반 ask는 채점하지 않으므로 uses만 올린다 (성공/실패는 평가에서만)
            for sk in skills:
                conn.execute(
                    "UPDATE skills SET uses=uses+1, updated_at=? WHERE name=?",
                    (time.strftime("%Y-%m-%d %H:%M:%S"), sk["name"]))
            conn.commit()
        skills_used = [sk["name"] for sk in skills]
        repeated_wrong = any(answer == n["wrong_answer"] for n in wrong_notes)
        check = None
        if (needs_self_check(wrong_notes) and not dependent
                and not doc_hits and not repeated_wrong
                and not source_override):
            check = self_check(question, answer, wrong_notes)
        if doc_hits:
            # 문서가 바뀌면 답이 낡으므로 문서 근거 답은 캐시에 저장하지 않는다
            bump(conn, "docs_calls")
            conn.commit()
            return {
                "answer": answer,
                "source": "docs",
                "skills_used": skills_used,
                "docs": [{"file": h["file"], "score": h["score"]} for h in doc_hits],
                "wrong_notes_avoided": len(wrong_notes),
                "repeated_wrong": repeated_wrong,
                "matched_question": None,
                "similarity": None,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "tok_s": tok_s, "gen_tokens": gen_tokens,
            }
        # 큰 모델 승격: 자기점검에서 막혔거나 오답이 반복된 질문만 넘긴다.
        # 승격 답이 오답 노트에 있는 답과 같으면 증류하지 않는다.
        reason = escalation_reason(wrong_notes, check, repeated_wrong)
        escalation = None
        if reason and use_escalation and not dependent:
            provider = big_provider()
            if provider != "off":
                try:
                    big_answer, provider, big_model = big_generate(
                        question, wrong_notes or None)
                    if not big_answer or any(
                            big_answer == n["wrong_answer"] for n in wrong_notes):
                        raise RuntimeError("큰 모델 답이 오답 노트와 같거나 비어 있음")
                    conn.execute(
                        "INSERT INTO qa(norm, question, answer, model, created_at)"
                        " VALUES(?,?,?,?,?) ON CONFLICT(norm) DO UPDATE SET"
                        " answer=excluded.answer, model=excluded.model",
                        (normalize(question), question, big_answer,
                         "big:%s:%s" % (provider, big_model),
                         time.strftime("%Y-%m-%d %H:%M:%S")))
                    bump(conn, "big_calls")
                    bump(conn, "model_calls")
                    conn.commit()
                    return {
                        "answer": big_answer,
                        "source": "big",
                        "skills_used": skills_used,
                        "escalation": {"reason": reason, "provider": provider,
                                       "model": big_model},
                        "small_answer": answer,
                        "wrong_notes_avoided": len(wrong_notes),
                        "repeated_wrong": repeated_wrong,
                        "escalation_candidate": len(wrong_notes) >= 2,
                        "self_check": check,
                        "cached": True,
                        "context_dependent": False,
                        "history_turns_used": 0,
                        "matched_question": None,
                        "similarity": None,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000),
                        "tok_s": tok_s, "gen_tokens": gen_tokens,
                    }
                except Exception as e:  # 승격 실패 시 작은 모델 답으로 돌아간다
                    bump(conn, "big_failures")
                    escalation = {"reason": reason, "provider": provider,
                                  "error": str(e)[:200]}
        cached = False
        if not save_cache:
            # 일반화 평가 등: 답을 캐시에 남기지 않아 다음 측정을 오염시키지 않는다
            pass
        elif dependent:
            # 맥락 의존 답은 대화마다 달라 캐시에 저장하지 않는다
            bump(conn, "history_calls")
        elif repeated_wrong:
            # 오답 노트에 있는 답을 또 냈으면 캐시에 저장하지 않는다
            bump(conn, "wrong_repeats")
        elif check is not None and check["verdict"] != "ok":
            # 이미 틀린 적 있는 질문인데 점검에서 맞음이 확인 안 되면 저장하지 않는다
            bump(conn, "self_check_rejected")
        else:
            if check is not None:
                bump(conn, "self_check_passed")
            cached = True
            conn.execute(
                "INSERT INTO qa(norm, question, answer, model, created_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(norm) DO UPDATE SET answer=excluded.answer, model=excluded.model",
                (normalize(question), question, answer,
                 "adapter-v2" if source_override else MODEL,
                 time.strftime("%Y-%m-%d %H:%M:%S")),
            )
        bump(conn, "model_calls")
        conn.commit()
        return {
            "answer": answer,
            "source": source_override or "model",
            "backend": backend,
            "note_used": bool(note_used),
            "note_dropped": note_dropped,
            "skeleton_family": skeleton_family if backend != "adapter" else None,
            "skeleton_score": skeleton_score,
            "adapter_error": adapter_error,
            "skills_used": skills_used,
            "wrong_notes_avoided": len(wrong_notes),
            "repeated_wrong": repeated_wrong,
            "escalation_candidate": len(wrong_notes) >= 2,
            "escalation": escalation,
            "self_check": check,
            "cached": cached,
            "context_dependent": dependent,
            "history_turns_used": len(turns) if dependent else 0,
            "matched_question": None,
            "similarity": None,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "tok_s": tok_s, "gen_tokens": gen_tokens,
        }
    finally:
        conn.close()


# ---------- 연산 절감 측정 ----------
# 질문마다 출처·실제 시간·모델 호출 여부·생성 토큰을 query_log에 남긴다.
# 기준선(추정): 캐시·도구 없이 작은 모델로만 답한 과거 실측(source=model)의
# 평균 시간·토큰. 모델을 부른 질문은 절감 0으로 보수적으로 잡고, 승격(big)은
# 기준선과의 차이(보통 음수)를 그대로 기록한다. 기준선 표본이 없으면 절감은
# 모른다고(None) 남긴다 — 주장하지 않고 측정한다.
MODEL_SOURCES = ("model", "docs", "big", "adapter", "adapter_note")


def _baseline(conn):
    row = conn.execute(
        "SELECT COUNT(*), AVG(elapsed_ms), AVG(gen_tokens) FROM query_log"
        " WHERE source = 'model' AND gen_tokens > 0").fetchone()
    if not row or not row[0]:
        return {"samples": 0, "ms": None, "tokens": None}
    return {"samples": row[0], "ms": row[1], "tokens": row[2]}


def log_query(question, result):
    """ask 결과를 query_log에 기록하고 절감 추정치를 result에 붙여 돌려준다."""
    source = result.get("source", "model")
    elapsed = int(result.get("elapsed_ms") or 0)
    gen_tokens = int(result.get("gen_tokens") or 0)
    model_called = source in MODEL_SOURCES
    conn = db()
    try:
        base = _baseline(conn)
        if model_called and source != "big":
            baseline_ms, baseline_tok = float(elapsed), float(gen_tokens)
        elif base["ms"] is not None:
            baseline_ms, baseline_tok = base["ms"], base["tokens"]
        else:
            baseline_ms = baseline_tok = None
        saved_ms = (baseline_ms - elapsed) if baseline_ms is not None else None
        saved_tok = (baseline_tok - gen_tokens) if baseline_tok is not None else None
        conn.execute(
            "INSERT INTO query_log(created_at, question, source, elapsed_ms,"
            " model_called, gen_tokens, baseline_ms_est, baseline_tokens_est,"
            " saved_ms_est, saved_tokens_est) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), question, source, elapsed,
             1 if model_called else 0, gen_tokens,
             baseline_ms, baseline_tok, saved_ms, saved_tok))
        conn.commit()
    finally:
        conn.close()
    result.update({
        "model_called": model_called,
        "gen_tokens": gen_tokens,
        "baseline_ms_est": round(baseline_ms) if baseline_ms is not None else None,
        "baseline_tokens_est": round(baseline_tok, 1) if baseline_tok is not None else None,
        "saved_ms_est": round(saved_ms) if saved_ms is not None else None,
        "saved_tokens_est": round(saved_tok, 1) if saved_tok is not None else None,
        "savings_is_estimate": True,
        "baseline_samples": base["samples"],
    })
    return result


def ask(question, use_cache=True, use_tools=True, use_docs=True, history=None,
        use_escalation=True, save_cache=True, use_skills=True,
        backend=None, note=None, use_skeleton=None):
    result = _ask_inner(question, use_cache=use_cache, use_tools=use_tools,
                         use_docs=use_docs, history=history,
                         use_escalation=use_escalation, save_cache=save_cache,
                         use_skills=use_skills, backend=backend, note=note,
                         use_skeleton=use_skeleton)
    try:
        return log_query(question, result)
    except Exception:
        return result  # 측정 실패가 답을 막으면 안 된다


# ---------- 두 답 동시 표시 (2026-12-15 송만종님 지시) ----------
# 순수 9B(주입·골격·검증 없음)와 연구 적용 9B(종류 판정 골격 주입 +
# 시냅스 연결 선택적 활성화 + 기술 절차 주입)를 나란히 보여준다.
# 기존 단일 ask 경로는 건드리지 않는다.
def _synapse_decide(question):
    """synapse_links.json에서 질문에 맞는 연결을 골라 억제 조건을 적용한다.

    활성화 키워드나 종류 이름이 질문에 들어 있는 연결만 후보로 삼고,
    억제 조건이 있거나 강도 점수 -2 이하인 연결은 주입하지 않는다.
    (chosen, inhibited) 각 연결 dict 목록 반환. 실패하면 ([], []).
    """
    try:
        path = Path(__file__).resolve().parent / "synapse_links.json"
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return [], []
    q = question or ""
    chosen, inhibited = [], []
    for link in data.get("links", []):
        keys = list(link.get("activation") or []) + [link.get("family") or ""]
        if not any(k and k in q for k in keys):
            continue
        score = (link.get("strength") or {}).get("score", 0)
        if link.get("inhibition") or score <= -2:
            inhibited.append(link)
        else:
            chosen.append(link)
    chosen.sort(key=lambda l: -(l.get("strength") or {}).get("score", 0))
    return chosen, inhibited


def _knowledge_text(name, limit=2500):
    path = Path(__file__).resolve().parent / "knowledge" / name.strip()
    try:
        return path.read_text(encoding="utf-8")[:limit] if path.exists() else ""
    except Exception:
        return ""


def ask_pure(question):
    """순수 9B: 캐시·도구·문서·골격·기술 주입 없이 모델만으로 답한다."""
    if not ensure_ollama():
        raise RuntimeError("Ollama 서버를 시작하지 못했습니다: " + str(OLLAMA_EXE))
    started = time.perf_counter()
    answer, tok_s, gen_tokens = generate(question)
    return {"answer": answer, "source": "pure_9b", "label": "순수 9B",
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "tok_s": tok_s, "gen_tokens": gen_tokens}


def ask_research(question):
    """연구 적용 9B: 종류 판정 골격 + 시냅스 선택적 활성화 + 기술 절차."""
    if not ensure_ollama():
        raise RuntimeError("Ollama 서버를 시작하지 못했습니다: " + str(OLLAMA_EXE))
    started = time.perf_counter()
    family, score, skeleton_note = detect_skeleton(question)
    chosen, inhibited = _synapse_decide(question)
    notes = []
    if skeleton_note:
        notes.append(skeleton_note)
    for link in chosen:
        for name in str(link.get("knowledge") or "").split("+"):
            text = _knowledge_text(name)
            if text:
                notes.append("[시냅스 연결 %s]\n%s" % (link["id"], text))
    skills = search_skills(question)
    answer, tok_s, gen_tokens = generate(
        question, skills=skills or None,
        skeleton_note="\n\n".join(notes) or None)
    return {"answer": answer, "source": "research_9b",
            "label": "연구 적용 9B",
            "skeleton_family": family, "skeleton_score": score,
            "synapse_chosen": [l["id"] for l in chosen],
            "synapse_inhibited": [l["id"] for l in inhibited],
            "skills_used": [sk["name"] for sk in skills],
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "tok_s": tok_s, "gen_tokens": gen_tokens}


def ask_dual(question):
    """순수 9B와 연구 적용 9B 답을 함께 돌려준다 (순차 실행, 같은 모델)."""
    started = time.perf_counter()
    pure = ask_pure(question)
    research = ask_research(question)
    return {"question": question, "pure": pure, "research": research,
            "elapsed_ms": round((time.perf_counter() - started) * 1000)}


def savings_summary(conn):
    base = _baseline(conn)
    row = conn.execute(
        "SELECT COUNT(*), SUM(model_called = 0), SUM(saved_ms_est),"
        " SUM(saved_tokens_est), SUM(baseline_ms_est), AVG(elapsed_ms)"
        " FROM query_log").fetchone()
    by_source = {s: n for s, n in conn.execute(
        "SELECT source, COUNT(*) FROM query_log GROUP BY source")}
    saved_ms = row[2] or 0.0
    baseline_ms = row[4] or 0.0
    return {
        "queries_logged": row[0] or 0,
        "model_calls_avoided": row[1] or 0,
        "saved_ms_est": round(saved_ms),
        "saved_tokens_est": round(row[3] or 0.0, 1),
        "savings_pct_est": round(saved_ms / baseline_ms * 100, 1) if baseline_ms else None,
        "avg_elapsed_ms": round(row[5]) if row[5] is not None else None,
        "by_source": by_source,
        "baseline_samples": base["samples"],
        "baseline_ms_est": round(base["ms"]) if base["ms"] is not None else None,
        "baseline_tokens_est": round(base["tokens"], 1) if base["tokens"] is not None else None,
        "note": "절감량은 모델 단독 실측 평균을 기준선으로 한 추정치, 실제 시간·토큰은 실측",
    }


def stats():
    ensure_seed_skills()
    conn = db()
    try:
        total = conn.execute("SELECT COUNT(*) FROM qa").fetchone()[0]
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        top = conn.execute(
            "SELECT question, hits FROM qa ORDER BY hits DESC LIMIT 5"
        ).fetchall()
        wrong_total = conn.execute(
            "SELECT COUNT(*) FROM wrong_notes").fetchone()[0]
        escalation = conn.execute(
            "SELECT question, COUNT(*) c FROM wrong_notes"
            " GROUP BY norm HAVING c >= 2 ORDER BY c DESC LIMIT 5").fetchall()
        embedded = conn.execute(
            "SELECT COUNT(*) FROM qa WHERE embedding IS NOT NULL"
        ).fetchone()[0]
        skill_rows = conn.execute(
            "SELECT name, uses, successes, failures FROM skills"
            " ORDER BY name").fetchall()
        return {"cached_questions": total, "embedded_questions": embedded,
                "skills": len(skill_rows),
                "skill_list": [{"name": n, "uses": u, "successes": s,
                                "failures": f} for n, u, s, f in skill_rows],
                "embed_model": EMBED_MODEL, "big_provider": big_provider(),
                "backend_default": BACKEND, "adapter_url": ADAPTER_URL,
                "savings": savings_summary(conn),
                "meta": meta,
                "top": [{"question": q, "hits": h} for q, h in top],
                "wrong_notes": wrong_total,
                "escalation_candidates": [
                    {"question": q, "wrong_count": c} for q, c in escalation]}
    finally:
        conn.close()


PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CacheAgent</title>
<style>
body{font-family:'Malgun Gothic',sans-serif;background:#14161c;color:#e8eaf0;margin:0;
display:flex;justify-content:center}
main{width:min(1100px,94vw);padding:32px 0 60px}
.dual{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:760px){.dual{grid-template-columns:1fr}}
.pure{background:#1e2a4a;color:#93c5fd}
.research{background:#173d2a;color:#5eead4}
h1{font-size:22px;margin:0 0 4px}
.sub{color:#9aa3b2;font-size:13px;margin-bottom:20px}
.row{display:flex;gap:8px}
input{flex:1;padding:12px 14px;border-radius:10px;border:1px solid #333a47;
background:#1d212b;color:#e8eaf0;font-size:15px}
button{padding:12px 20px;border:0;border-radius:10px;background:#4f7cff;color:#fff;
font-size:15px;cursor:pointer}
button:disabled{opacity:.5}
.card{margin-top:18px;background:#1d212b;border:1px solid #2b3140;border-radius:12px;
padding:16px 18px;white-space:pre-wrap;line-height:1.65}
.adapter,.adapter_note{background:#3d2a17;color:#fdba74}
.badge{display:inline-block;font-size:12px;padding:2px 9px;border-radius:99px;margin-bottom:10px}
.cache{background:#173d2a;color:#5eead4}.similar{background:#3d3417;color:#fde68a}
.model{background:#1e2a4a;color:#93c5fd}
.tool{background:#3a2a4a;color:#d8b4fe}
.docs{background:#173d3a;color:#5eead4}
.meta{color:#9aa3b2;font-size:12px;margin-top:10px}
.wrongbtn{margin-top:12px;padding:7px 14px;background:#3a2430;color:#fda4af;font-size:13px}
</style></head><body><main>
<h1>CacheAgent</h1>
<div class="sub">순수 9B와 연구 적용 9B(골격 주입·시냅스 선택적 활성화)의 답을 나란히 보여줍니다.</div>
<div class="row">
<input id="q" placeholder="질문을 입력하세요" autofocus>
<select id="backend" style="padding:12px;border-radius:10px;border:1px solid #333a47;background:#1d212b;color:#e8eaf0">
<option value="ollama">맨몸</option><option value="adapter">어댑터</option></select>
<button id="b">묻기</button>
<button id="reset" style="background:#2b3140">대화 초기화</button>
</div>
<div id="out"></div>
<div id="stats" class="meta"></div>
<script>
const q=document.getElementById('q'),b=document.getElementById('b'),out=document.getElementById('out');
let turns=[];
document.getElementById('reset').onclick=()=>{turns=[];out.innerHTML='';q.focus();};
async function loadStats(){try{const s=await (await fetch('/api/stats')).json();const v=s.savings;
document.getElementById('stats').textContent='연산 절감(추정): 누적 '+(v.saved_ms_est/1000).toFixed(1)+'초 · 모델 호출 회피 '+v.model_calls_avoided+'회 · 회피 토큰 약 '+v.saved_tokens_est+' · 절감률 '+(v.savings_pct_est===null?'기준선 표본 없음':v.savings_pct_est+'%')+' (기준선: 모델 단독 실측 '+v.baseline_samples+'건 평균)';}catch(e){}}
loadStats();
const labels={cache:'캐시 적중 · 즉시 답변',similar:'비슷한 질문 재사용',model:'작은 모델 생성 후 저장',tool:'결정적 도구 · 즉시 확정',docs:'문서 근거 + 작은 모델',big:'큰 모델 승격 · 캐시에 증류 저장',adapter:'어댑터 생성 (노트 없음)',adapter_note:'어댑터 + 좁힌 노트'};
function card(title,cls,d,meta){
  const div=document.createElement('div'); div.className='card';
  const badge=document.createElement('span'); badge.className='badge '+cls;
  badge.textContent=title; div.appendChild(badge);
  const body=document.createElement('div'); body.textContent=d.answer; div.appendChild(body);
  const m=document.createElement('div'); m.className='meta'; m.textContent=meta; div.appendChild(m);
  return div;
}
async function go(){
  const text=q.value.trim(); if(!text) return;
  b.disabled=true; out.innerHTML='<div class="card">두 모델이 답하는 중...</div>';
  try{
    const r=await fetch('/api/ask_dual',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:text})});
    const d=await r.json();
    if(d.error) throw new Error(d.error);
    turns.push({question:text,answer:d.research.answer}); loadStats();
    const pm=[d.pure.elapsed_ms+'ms', d.pure.tok_s?('초당 '+d.pure.tok_s+'토큰'):'',
      '주입 없음'].filter(Boolean).join(' · ');
    const rm=[d.research.elapsed_ms+'ms', d.research.tok_s?('초당 '+d.research.tok_s+'토큰'):'',
      d.research.skeleton_family?('골격 주입: '+d.research.skeleton_family+' ('+d.research.skeleton_score+')'):'',
      (d.research.synapse_chosen&&d.research.synapse_chosen.length)?('시냅스 활성화: '+d.research.synapse_chosen.join(', ')):'',
      (d.research.synapse_inhibited&&d.research.synapse_inhibited.length)?('시냅스 억제: '+d.research.synapse_inhibited.join(', ')):'',
      (d.research.skills_used&&d.research.skills_used.length)?('기술 절차: '+d.research.skills_used.join(', ')):''
      ].filter(Boolean).join(' · ');
    out.innerHTML=''; const grid=document.createElement('div'); grid.className='dual';
    grid.appendChild(card('순수 9B','pure',d.pure,pm));
    grid.appendChild(card('연구 적용 9B','research',d.research,rm));
    out.appendChild(grid);
  }catch(e){ out.innerHTML='<div class="card">오류: '+e.message+'</div>'; }
  b.disabled=false; q.select();
}
b.onclick=go; q.addEventListener('keydown',e=>{if(e.key==='Enter')go();});
</script></main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/stats":
            self.send_json(stats())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path not in ("/api/ask", "/api/ask_dual", "/api/wrong"):
            self.send_response(404)
            self.end_headers()
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/wrong":
                self.send_json(record_wrong(
                    str(data.get("question", "")).strip(),
                    str(data.get("answer", "")).strip(),
                    reason=str(data.get("reason", "")),
                    correct_answer=str(data.get("correct_answer", "")),
                    source="ui"))
            elif self.path == "/api/ask_dual":
                self.send_json(ask_dual(str(data.get("question", "")).strip()))
            else:
                self.send_json(ask(str(data.get("question", "")).strip(),
                               history=data.get("history"),
                               backend=data.get("backend"),
                               note=data.get("note")))
        except Exception as e:
            self.send_json({"error": str(e)}, status=500)

    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="CacheAgent prototype")
    sub = parser.add_subparsers(dest="cmd")
    p_ask = sub.add_parser("ask")
    p_ask.add_argument("question")
    p_ask.add_argument("--no-cache", action="store_true")
    p_ask.add_argument("--no-tools", action="store_true")
    p_ask.add_argument("--no-docs", action="store_true")
    p_ask.add_argument("--backend", choices=["ollama", "adapter"], default=None)
    p_ask.add_argument("--note", default=None, help="어댑터에 줄 관련 노트 1개")
    p_dual = sub.add_parser("ask-dual")
    p_dual.add_argument("question")
    p_search = sub.add_parser("search")
    p_search.add_argument("question")
    p_wrong = sub.add_parser("wrong")
    p_wrong.add_argument("question")
    p_wrong.add_argument("wrong_answer")
    p_wrong.add_argument("--reason", default="")
    p_wrong.add_argument("--correct", default="")
    sub.add_parser("wrong-list")
    p_pre = sub.add_parser("precompute")
    p_pre.add_argument("file", help="한 줄에 질문 하나씩 적은 텍스트 파일")
    sub.add_parser("stats")
    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--port", type=int, default=18766)
    p_serve.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.cmd == "ask":
        print(json.dumps(ask(args.question, use_cache=not args.no_cache,
                             use_tools=not args.no_tools, use_docs=not args.no_docs,
                             backend=args.backend, note=args.note),
                         ensure_ascii=False, indent=2))
    elif args.cmd == "ask-dual":
        print(json.dumps(ask_dual(args.question),
                         ensure_ascii=False, indent=2))
    elif args.cmd == "search":
        print(json.dumps(search_docs(args.question), ensure_ascii=False, indent=2))
    elif args.cmd == "wrong":
        print(json.dumps(record_wrong(args.question, args.wrong_answer,
                                      reason=args.reason,
                                      correct_answer=args.correct),
                         ensure_ascii=False, indent=2))
    elif args.cmd == "wrong-list":
        conn = db()
        try:
            rows = conn.execute(
                "SELECT question, wrong_answer, reason, correct_answer,"
                " source, created_at FROM wrong_notes ORDER BY id").fetchall()
            print(json.dumps([{"question": r[0], "wrong_answer": r[1],
                               "reason": r[2], "correct_answer": r[3],
                               "source": r[4], "created_at": r[5]}
                              for r in rows], ensure_ascii=False, indent=2))
        finally:
            conn.close()
    elif args.cmd == "precompute":
        lines = [l.strip() for l in Path(args.file).read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.strip().startswith("#")]
        for i, q in enumerate(lines, 1):
            r = ask(q)
            print("[%d/%d] %s %sms %s" % (i, len(lines), r["source"], r["elapsed_ms"], q))
    elif args.cmd == "stats":
        print(json.dumps(stats(), ensure_ascii=False, indent=2))
    else:
        port = getattr(args, "port", 18766)
        url = "http://127.0.0.1:%d/" % port
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            print("CacheAgent already running:", url)
            if not getattr(args, "no_browser", False):
                webbrowser.open(url)
            return
        print("CacheAgent:", url)
        if not getattr(args, "no_browser", False):
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
