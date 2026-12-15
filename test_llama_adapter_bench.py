#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""llama_adapter_bench 집계 단위 테스트 (서버 없이)."""
import llama_adapter_bench as lab


def row(condition, correct, table_ok, elapsed, tok_s, error=""):
    return {"condition": condition, "correct": correct,
            "table_ok": table_ok, "elapsed_s": elapsed,
            "tok_s": tok_s, "error": error}


def main():
    rows = [row("bare", True, True, 2.0, 50.0),
            row("bare", False, True, 4.0, 40.0),
            row("note", True, False, 3.0, None),
            row("adapter_note", True, True, 2.5, 48.0),
            row("adapter_note", False, False, None, None, "boom")]
    s = lab.summarize(rows)
    assert s["bare"] == {"correct": 1, "table_ok": 2, "total": 2,
                         "elapsed_s": 6.0, "mean_tok_s": 45.0, "errors": 0}, s
    assert s["note"]["mean_tok_s"] is None, s
    assert s["adapter_note"]["errors"] == 1, s
    assert s["adapter_note"]["elapsed_s"] == 2.5, s
    print("test_llama_adapter_bench ok")


if __name__ == "__main__":
    main()
