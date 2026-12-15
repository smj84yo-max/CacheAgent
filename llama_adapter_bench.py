#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""어댑터 GGUF(llama.cpp) 속도·정답 비교 (2026-12-15 방법 전환 1순위).

transformers 어댑터 서버는 문제당 수 분으로 느렸다. adapter-v2를
GGUF 어댑터로 변환해 llama-server --lora로 올리고, 같은 처음 보는
문제를 세 조건으로 풀어 정답·표 형식·생성 속도를 잰다.
  bare         베이스 GGUF만, 노트 없음
  note         베이스 GGUF만, 관련 노트 있음
  adapter_note 베이스 GGUF + adapter-v2.gguf, 관련 노트 있음
프롬프트는 학습·평가(lora_eval.messages_for)와 같은 형식이다.
생각 블록은 chat_template_kwargs enable_thinking=false로 끈다
(학습이 생각 블록을 닫은 뒤 표 풀이를 배우게 했기 때문).

실행 (PC):
  python llama_adapter_bench.py --seeds 1
전제: Ollama 모델 상주 없음, 학습 프로세스 없음 (VRAM 겹침 금지).
"""
import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import bench
from lora_collect import verify
from lora_eval import build_problems, messages_for

BASE = Path(__file__).resolve().parent
OUT = BASE / "llama_adapter_bench_last.json"
LLAMA_SERVER = r"F:\CacheAgentTrain\llama-b13304\llama-server.exe"
BASE_GGUF = (r"D:\Ollama-Qwen38\models\blobs"
             r"\sha256-03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8")
ADAPTER_GGUF = r"F:\CacheAgentTrain\adapter-v2.gguf"
PORT = 18768
CONDITIONS = ("bare", "note", "adapter_note")


def http_json(path, payload=None, timeout=600):
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def start_server(with_adapter):
    cmd = [LLAMA_SERVER, "-m", BASE_GGUF, "--host", "127.0.0.1",
           "--port", str(PORT), "-ngl", "99", "-c", "4096",
           "--jinja", "--no-warmup"]
    if with_adapter:
        cmd += ["--lora", ADAPTER_GGUF]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    started = time.perf_counter()
    while time.perf_counter() - started < 300:
        if proc.poll() is not None:
            tail = proc.stdout.read()[-3000:] if proc.stdout else ""
            raise RuntimeError(f"llama-server 종료 rc={proc.returncode}\n{tail}")
        try:
            if http_json("/health", timeout=5).get("status") == "ok":
                return proc, round(time.perf_counter() - started, 1)
        except Exception:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("llama-server health 시간 초과")


def generate(condition, problem):
    payload = {
        "messages": messages_for(
            "bare" if condition == "bare" else "note", problem),
        "temperature": 0, "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.perf_counter()
    r = http_json("/v1/chat/completions", payload)
    elapsed = time.perf_counter() - started
    answer = r["choices"][0]["message"].get("content") or ""
    usage = r.get("usage") or {}
    timings = r.get("timings") or {}
    return answer, {
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "gen_tokens": usage.get("completion_tokens"),
        "tok_s": (round(timings["predicted_per_second"], 1)
                  if timings.get("predicted_per_second") else None),
    }


def run_condition(condition, problems):
    rows = []
    for i, problem in enumerate(problems, 1):
        try:
            answer, meta = generate(condition, problem)
            error = ""
        except Exception as e:
            answer, meta, error = "", {"elapsed_s": None}, str(e)[:300]
        ok, reason = verify(answer, problem["patterns"])
        rows.append({
            "seed": problem["seed"], "category": problem["category"],
            "question": problem["question"], "expected": problem["expected"],
            "condition": condition,
            "correct": bench.check_final(answer, problem["patterns"]),
            "table_ok": ok, "reject_reason": reason, "error": error,
            **meta, "answer": answer})
        print("[%s %d/%d] %s expected=%s elapsed=%ss tok_s=%s" % (
            condition, i, len(problems),
            "OK " if rows[-1]["correct"] else "MISS",
            problem["expected"], meta.get("elapsed_s"), meta.get("tok_s")),
            flush=True)
    return rows


def summarize(rows):
    summary = {}
    for condition in CONDITIONS:
        mine = [r for r in rows if r["condition"] == condition]
        if not mine:
            continue
        elapsed = [r["elapsed_s"] for r in mine if r["elapsed_s"]]
        tok_s = [r["tok_s"] for r in mine if r.get("tok_s")]
        summary[condition] = {
            "correct": sum(r["correct"] for r in mine),
            "table_ok": sum(r["table_ok"] for r in mine),
            "total": len(mine),
            "elapsed_s": round(sum(elapsed), 1) if elapsed else None,
            "mean_tok_s": round(sum(tok_s) / len(tok_s), 1) if tok_s else None,
            "errors": sum(1 for r in mine if r["error"]),
        }
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    base_seed = a.seed if a.seed is not None else int(time.time())
    seeds = [base_seed + i for i in range(a.seeds)]
    problems, excluded = build_problems(seeds)
    print(f"seeds={seeds} problems={len(problems)} "
          f"excluded_train_overlap={excluded}", flush=True)
    rows, loads = [], {}
    for with_adapter, conditions in ((False, ("bare", "note")),
                                     (True, ("adapter_note",))):
        proc, load_s = start_server(with_adapter)
        loads["adapter" if with_adapter else "bare"] = load_s
        print(f"server adapter={with_adapter} load_s={load_s}", flush=True)
        try:
            for condition in conditions:
                rows += run_condition(condition, problems)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    result = {"date": time.strftime("%Y-%m-%d %H:%M"), "seeds": seeds,
              "excluded_train_overlap": excluded, "server_load_s": loads,
              "base_gguf": BASE_GGUF, "adapter_gguf": ADAPTER_GGUF,
              "summary": summarize(rows), "rows": rows}
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
