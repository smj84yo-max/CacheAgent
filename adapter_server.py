#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""노트 사용 학습 어댑터(adapter-v2) 로컬 추론 서버.

CacheAgent 본체(cache_agent.py, 표준 라이브러리)와 분리해 학습 환경
(F:\\python3.10, torch/transformers/peft)에서만 돈다. 모델은 첫 요청 때
한 번만 올린다(lazy load). Ollama 9B와 동시에 VRAM에 올리면 12GB를
넘으므로, 호출 쪽(cache_agent)이 어댑터 요청 전에 Ollama 모델을 내린다.

프롬프트 형식은 학습 자료(lora_data.to_chat)·평가(lora_eval.messages_for)와
같게 맞춘다: 시스템 지시 + [관련 노트] + [질문]. 노트가 없으면 노트 절을
빼고 [질문]만 보낸다. 생성 프롬프트가 <think>를 열면 바로 닫는다
(학습이 생각 블록을 닫은 뒤 표 풀이를 배우게 했기 때문).

실행 (PC):
  F:\\python3.10\\python.exe adapter_server.py --port 18767
API:
  GET  /health   -> {"ok": true, "loaded": bool, "adapter": 경로}
  POST /generate {"question": str, "note": str|null, "max_new_tokens": int}
                 -> {"answer": str, "gen_tokens": int, "elapsed_s": float,
                     "note_used": bool}
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SYSTEM = ("관련 노트를 펼쳐 표 절차(단계|입력값|중간값|판정)로 적용해 풀고, "
          "마지막에 정답을 쓴다. 표는 최대 6행, 행마다 연산 하나만 한다.")
DEFAULT_BASE = r"F:\CacheAgentTrain\base-Qwen3.5-9B"
DEFAULT_ADAPTER = r"F:\CacheAgentTrain\adapter-v2"


def build_messages(question, note=None):
    """학습·평가와 같은 메시지 형식. 노트가 없으면 노트 절을 뺀다."""
    if note:
        user = "[관련 노트]\n%s\n\n[질문]\n%s" % (note, question)
    else:
        user = "[질문]\n%s" % question
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


def close_think(prompt):
    if prompt.rstrip().endswith("<think>"):
        return prompt + "\n</think>\n\n"
    return prompt


class AdapterModel:
    """베이스 4bit + 어댑터를 lazy load해 탐욕 디코딩으로 생성한다."""

    def __init__(self, base, adapter):
        self.base = base
        self.adapter = adapter
        self.tokenizer = None
        self.model = None
        self.lock = threading.Lock()

    @property
    def loaded(self):
        return self.model is not None

    def _load(self):
        import torch
        from peft import PeftModel
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  BitsAndBytesConfig)
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.base)
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            self.base, quantization_config=bnb, dtype=torch.bfloat16,
            device_map="auto")
        model = PeftModel.from_pretrained(model, self.adapter)
        model.eval()
        self.model = model
        print("adapter loaded in %.1fs vram_mib=%d" % (
            time.perf_counter() - started,
            round(torch.cuda.memory_allocated() / 2 ** 20)), flush=True)

    def generate(self, question, note=None, max_new_tokens=512):
        import torch
        with self.lock:
            if self.model is None:
                self._load()
            started = time.perf_counter()
            prompt = close_think(self.tokenizer.apply_chat_template(
                build_messages(question, note), tokenize=False,
                add_generation_prompt=True))
            inputs = self.tokenizer(prompt, return_tensors="pt").to(
                self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id)
            new_ids = out[0][inputs["input_ids"].shape[1]:]
            answer = self.tokenizer.decode(
                new_ids, skip_special_tokens=True).strip()
            return {"answer": answer, "gen_tokens": int(len(new_ids)),
                    "elapsed_s": round(time.perf_counter() - started, 2),
                    "note_used": bool(note)}


def make_handler(adapter_model):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.send_json({"ok": True, "loaded": adapter_model.loaded,
                                "base": adapter_model.base,
                                "adapter": adapter_model.adapter})
            else:
                self.send_json({"error": "not found"}, status=404)

        def do_POST(self):
            if self.path != "/generate":
                self.send_json({"error": "not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                question = str(data.get("question", "")).strip()
                if not question:
                    self.send_json({"error": "question이 비어 있음"}, status=400)
                    return
                note = data.get("note") or None
                result = adapter_model.generate(
                    question, note=note,
                    max_new_tokens=int(data.get("max_new_tokens") or 512))
                self.send_json(result)
            except Exception as e:
                self.send_json({"error": str(e)[:500]}, status=500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="adapter-v2 추론 서버")
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    args = parser.parse_args()
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        make_handler(AdapterModel(args.base, args.adapter)))
    print("adapter server: http://127.0.0.1:%d/ (모델은 첫 요청 때 로딩)"
          % args.port, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
