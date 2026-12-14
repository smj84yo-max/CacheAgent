"""베이스 모델 다운로드 (2026-12-15 방향 전환).

Qwen/Qwen3.5-9B를 F:\\CacheAgentTrain\\base-Qwen3.5-9B 로 받는다.
snapshot_download는 중단돼도 이어받으므로, 라운드가 끝나도 다음 라운드에서
같은 명령을 다시 돌리면 이어서 받는다. 이미 다 받았으면 즉시 끝난다.
학습은 하지 않는다. Ollama 추론과 겹쳐도 되는 네트워크 작업만 한다.

실행 예 (PC, F:\\python3.10\\python.exe):
  python lora_download.py
  python lora_download.py --check
"""
import argparse
import json
import time
from pathlib import Path

REPO = "Qwen/Qwen3.5-9B"
DEFAULT_DIR = r"F:\CacheAgentTrain\base-Qwen3.5-9B"


def dir_stats(path):
    p = Path(path)
    if not p.exists():
        return {"exists": False, "files": 0, "bytes": 0}
    files = [f for f in p.rglob("*") if f.is_file()]
    return {"exists": True, "files": len(files),
            "bytes": sum(f.stat().st_size for f in files)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--check", action="store_true",
                    help="받지 않고 현재 폴더 상태만 출력")
    args = ap.parse_args()

    before = dir_stats(args.dir)
    print(f"before {json.dumps(before)}", flush=True)
    if args.check:
        return 0

    from huggingface_hub import snapshot_download
    started = time.time()
    out = snapshot_download(repo_id=args.repo, local_dir=args.dir)
    after = dir_stats(args.dir)
    print(f"downloaded_to={out}", flush=True)
    print(f"after {json.dumps(after)} seconds={time.time() - started:.1f}",
          flush=True)
    # 가중치 조각이 실제로 있는지 확인한다 (완료 주장 근거)
    shards = sorted(str(p.name) for p in Path(args.dir).glob("*.safetensors"))
    print(f"safetensors={shards}", flush=True)
    return 0 if shards else 2


if __name__ == "__main__":
    raise SystemExit(main())
