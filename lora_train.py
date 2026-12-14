"""노트 적용법 QLoRA 학습 (2026-12-15 방향 전환).

검증 통과한 풀이(lora_train.jsonl, messages 형식)만으로 작은 어댑터를
학습한다. 원래 모델 가중치는 바꾸지 않고 LoRA 어댑터만 저장한다.
프롬프트(시스템+노트+질문)는 손실 계산에서 가리고, 표 절차 풀이와
정답 부분만 학습한다. 학습과 Ollama 추론을 동시에 돌리지 않는다:
시작 전에 Ollama 모델이 상주해 있으면 중단하고 먼저 내리라고 알린다.

실행 예 (PC, F:\\python3.10\\python.exe):
  python lora_train.py --dry-run
  python lora_train.py --limit 16 --epochs 1 --out F:\\CacheAgentTrain\\adapter-smoke
  python lora_train.py --epochs 2 --out F:\\CacheAgentTrain\\adapter-v1
"""
import argparse
import json
import math
import time
from pathlib import Path

DEFAULT_BASE = "Qwen/Qwen3.5-9B"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def load_examples(path, limit=0):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row.get("messages") or []
            if len(msgs) >= 2 and msgs[-1].get("role") == "assistant":
                rows.append(msgs)
    if limit:
        rows = rows[:limit]
    return rows


def encode_example(tokenizer, messages, seq_len):
    """프롬프트를 가린 (input_ids, labels). seq_len 초과면 None(건너뜀)."""
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        # 템플릿이 프롬프트를 그대로 잇지 않으면 수동으로 잇는다
        eos = getattr(tokenizer, "eos_token", "") or ""
        full = prompt + messages[-1]["content"] + eos
    if prompt.rstrip().endswith("<think>") and \
            not full[len(prompt):].lstrip().startswith("</think>"):
        # Qwen3.5 템플릿은 생성 프롬프트 끝에 <think>를 열어 둔다.
        # 전체 렌더링이 이미 </think>로 닫아 주면 그대로 쓰고(실측),
        # 닫아 주지 않는 템플릿이면 학습 부분 맨 앞에서 닫아
        # 표 풀이가 생각 블록 안에 갇히지 않게 한다.
        full = prompt + "\n</think>\n\n" + full[len(prompt):]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if len(full_ids) > seq_len or len(full_ids) <= len(prompt_ids):
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return full_ids, labels


def collate(batch, pad_id):
    import torch
    width = max(len(ids) for ids, _ in batch)
    input_ids, labels, attn = [], [], []
    for ids, lab in batch:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def label_positions(labels):
    """다음 토큰이 학습 대상인 위치 목록 (hidden[p] -> labels[p+1])."""
    return [p for p in range(len(labels) - 1) if labels[p + 1] != -100]


def find_text_parts(model):
    """(언어 모델 본체, lm_head)를 찾는다. 못 찾으면 (None, None).

    전체 로짓(seq x 어휘 248k)을 만들면 VRAM이 가득 차 학습이
    사실상 멈추는 것을 실측했다(2026-12-15 표본 학습). 라벨이 있는
    위치만 lm_head에 넣어 로짓 메모리를 줄이기 위한 구조 탐색이다.
    """
    inner = model
    for attr in ("base_model", "model"):  # peft 래퍼 벗기기
        nxt = getattr(inner, attr, None)
        if nxt is not None and hasattr(nxt, "parameters"):
            inner = nxt
    lm_head = getattr(inner, "lm_head", None)
    body = getattr(inner, "model", None)
    if body is not None:
        body = getattr(body, "language_model", body)
    if lm_head is None or body is None or body is inner:
        return None, None
    return body, lm_head


OFFLOAD_LEAVES = ("visual", "vision_tower", "vision_model", "embed_tokens")


def offload_unused_to_cpu(model):
    """텍스트 학습에 안 쓰는 비전 타워와 임베딩을 CPU로 내린다.

    Qwen3.5-9B는 tie_word_embeddings=False라 임베딩(248320x4096
    bf16 약 2GB)이 lm_head와 따로 VRAM에 상주한다. 전체 학습
    실측(2026-12-15)에서 로딩 후 할당 11,286MiB, 최대 13,115MiB로
    물리 12GB를 넘어 페이징이 섞였고, 배치 길이가 균일한데도
    스텝 시간이 54초에서 373초 이상으로 늘어났다. 임베딩 조회는
    CPU에서 하고 결과만 GPU로 보내며, 비전 타워는 텍스트 학습에서
    아예 쓰지 않는다. 옮긴 모듈 이름 목록을 돌려준다.
    """
    moved = []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in OFFLOAD_LEAVES:
            continue
        if any(name.startswith(m + ".") for m in moved):
            continue  # 이미 옮긴 부모 아래 자식은 건너뛴다
        module.to("cpu")
        moved.append(name)
    return moved


def find_embed_tokens(model):
    """임베딩 모듈을 찾는다. 없으면 None."""
    found = None
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] == "embed_tokens":
            found = module
    return found


def checkpoint_steps(steps_per_epoch, total_steps):
    """epoch 경계 체크포인트 스텝 목록 (마지막 스텝은 최종 저장과 겹쳐 제외).

    전체 학습이 수십 분 걸리므로 중간에 죽어도 1 epoch 어댑터를
    남기기 위한 것이다 (2026-12-15).
    """
    if steps_per_epoch <= 0:
        return []
    return [s for s in range(steps_per_epoch, total_steps, steps_per_epoch)]


def ollama_resident(host="http://127.0.0.1:11435"):
    """Ollama에 모델이 상주해 있으면 이름 목록, 아니면 빈 목록."""
    import urllib.request
    try:
        with urllib.request.urlopen(host + "/api/ps", timeout=5) as r:
            data = json.load(r)
        return [m.get("name", "?") for m in data.get("models", [])]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).with_name("lora_train.jsonl")))
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--out", default=r"F:\CacheAgentTrain\adapter-v1")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N건만 (작은 표본 검증)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offload-embed-vision", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="임베딩·비전 타워를 CPU로 내려 VRAM 페이징을 막는다")
    ap.add_argument("--dry-run", action="store_true", help="자료 통계만, 모델 로딩 없음")
    args = ap.parse_args()

    examples = load_examples(args.data, args.limit)
    print(f"examples={len(examples)} data={args.data}")
    if args.dry_run:
        chars = [len(json.dumps(m, ensure_ascii=False)) for m in examples]
        chars.sort()
        print(f"chars min={chars[0]} median={chars[len(chars)//2]} max={chars[-1]}")
        print(f"base={args.base} seq_len={args.seq_len} r={args.r} lr={args.lr} "
              f"epochs={args.epochs} grad_accum={args.grad_accum}")
        return 0
    if not examples:
        print("학습 자료가 없어 중단한다")
        return 2

    resident = ollama_resident()
    if resident:
        print(f"Ollama 모델 상주 중 {resident}: 학습과 추론을 동시에 돌리지 않는다. "
              "먼저 모델을 내리고 다시 실행할 것")
        return 3

    import os
    import random
    # 단편화로 인한 페이징을 줄인다 (CUDA 할당 전에 정해야 한다)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    encoded, skipped = [], 0
    for msgs in examples:
        enc = encode_example(tokenizer, msgs, args.seq_len)
        if enc is None:
            skipped += 1
        else:
            encoded.append(enc)
    print(f"encoded={len(encoded)} skipped_over_seq_len={skipped}")
    if not encoded:
        return 2

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, dtype=torch.bfloat16,
        device_map="auto")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=args.r * 2, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGET_MODULES))
    model.print_trainable_parameters()
    model.train()
    body, lm_head = find_text_parts(model)
    embed = None
    if args.offload_embed_vision and body is not None:
        moved = offload_unused_to_cpu(model)
        embed = find_embed_tokens(model)
        torch.cuda.empty_cache()
        print(f"offloaded_to_cpu={moved}", flush=True)
    print(f"chunked_loss={'on' if body is not None else 'off'} "
          f"vram_after_load_mib={round(torch.cuda.memory_allocated() / 2**20)}",
          flush=True)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None \
        else tokenizer.eos_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(encoded) / args.grad_accum)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    print(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps}")

    log = {"base": args.base, "examples": len(encoded), "skipped": skipped,
           "epochs": args.epochs, "lr": args.lr, "r": args.r,
           "seq_len": args.seq_len, "grad_accum": args.grad_accum,
           "losses": []}
    started = time.time()
    step = 0
    done = False
    epoch = 0
    while not done:
        epoch += 1
        order = list(range(len(encoded)))
        random.shuffle(order)
        for i in range(0, len(order), args.grad_accum):
            if step >= total_steps:
                done = True
                break
            # 선형 감쇠 (warmup 2스텝)
            scale = min(1.0, (step + 1) / 2) * (1.0 - step / max(1, total_steps))
            for g in opt.param_groups:
                g["lr"] = args.lr * max(scale, 0.05)
            batch = [encoded[j] for j in order[i:i + args.grad_accum]]
            loss_sum = 0.0
            for ids, lab in batch:  # batch=1씩, grad_accum으로 모은다 (VRAM 12GB)
                collated = collate([(ids, lab)], pad_id)
                inputs = {k: v.cuda() for k, v in collated.items()}
                if body is not None:
                    if embed is not None:
                        # 임베딩 조회는 CPU에서, 결과만 GPU로. 체크포인트
                        # 구간에 기울기가 흐르도록 requires_grad를 켠다
                        # (enable_input_require_grads 훅을 우회하므로).
                        with torch.no_grad():
                            embeds = embed(collated["input_ids"])
                        embeds = embeds.cuda().detach().requires_grad_(True)
                        hidden = body(inputs_embeds=embeds,
                                      attention_mask=inputs["attention_mask"]
                                      ).last_hidden_state[0]
                    else:
                        hidden = body(input_ids=inputs["input_ids"],
                                      attention_mask=inputs["attention_mask"]
                                      ).last_hidden_state[0]
                    pos = label_positions(lab)
                    logits = lm_head(hidden[pos])
                    targets = torch.tensor([lab[p + 1] for p in pos],
                                           device=logits.device)
                    loss = torch.nn.functional.cross_entropy(
                        logits.float(), targets)
                else:
                    loss = model(**inputs).loss
                (loss / len(batch)).backward()
                loss_sum += loss.item() / len(batch)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            step += 1
            log["losses"].append(round(loss_sum, 4))
            print(f"step {step}/{total_steps} epoch {epoch} loss {loss_sum:.4f} "
                  f"elapsed {time.time()-started:.0f}s", flush=True)
            if step in checkpoint_steps(steps_per_epoch, total_steps):
                ckpt = Path(f"{args.out}-step{step}")
                ckpt.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt))
                tokenizer.save_pretrained(str(ckpt))
                (ckpt / "train_log.json").write_text(
                    json.dumps({**log, "checkpoint_step": step},
                               ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"checkpoint saved to {ckpt}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    log["seconds"] = round(time.time() - started, 1)
    log["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (out_dir / "train_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved adapter to {out_dir} seconds={log['seconds']} "
          f"peak_vram_mib={log['peak_vram_mib']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
