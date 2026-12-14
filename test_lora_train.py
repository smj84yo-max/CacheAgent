"""lora_train.py 자료·마스킹 검사 (모델 다운로드 없이 돈다)."""
import json
import tempfile
from pathlib import Path

import lora_train


class StubTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 1000 + 2 for c in text]}


def main():
    msgs = [
        {"role": "system", "content": "표로 풀어라"},
        {"role": "user", "content": "[관련 노트]\n노트\n질문"},
        {"role": "assistant", "content": "단계|입력값|중간값|판정\n정답: 3"},
    ]
    tok = StubTokenizer()
    enc = lora_train.encode_example(tok, msgs, seq_len=1024)
    assert enc is not None
    ids, labels = enc
    prompt_len = sum(1 for x in labels if x == -100)
    assert prompt_len > 0 and labels[prompt_len:] == ids[prompt_len:]
    # 학습되는 부분은 풀이뿐이다
    learned = "".join(chr(x - 2) for x in ids[prompt_len:] if x - 2 < 128)
    assert "assistant" not in learned
    # seq_len 초과는 자르지 않고 건너뛴다
    assert lora_train.encode_example(tok, msgs, seq_len=10) is None

    # 생성 프롬프트가 <think>를 열어 두면 학습 부분이 먼저 닫아야 한다
    class ThinkTokenizer(StubTokenizer):
        def apply_chat_template(self, messages, tokenize=False,
                                add_generation_prompt=False):
            text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
            if add_generation_prompt:
                text += "<assistant>\n<think>\n"
            return text

    enc = lora_train.encode_example(ThinkTokenizer(), msgs, seq_len=1024)
    assert enc is not None
    ids, labels = enc
    prompt_len = sum(1 for x in labels if x == -100)
    learned = "".join(chr(x - 2) for x in ids[prompt_len:])
    assert learned.startswith("\n</think>\n\n"), repr(learned[:30])

    # 라벨 위치: hidden[p]가 labels[p+1]을 맞히는 자리만 고른다
    assert lora_train.label_positions([-100, -100, 5, 6, -100]) == [1, 2]
    assert lora_train.label_positions([-100, -100]) == []
    assert lora_train.find_text_parts(object()) == (None, None)
    # epoch 경계 체크포인트: 마지막 스텝은 최종 저장과 겹쳐 제외
    assert lora_train.checkpoint_steps(26, 52) == [26]
    assert lora_train.checkpoint_steps(26, 26) == []
    assert lora_train.checkpoint_steps(10, 35) == [10, 20, 30]
    assert lora_train.checkpoint_steps(0, 10) == []

    # 임베딩·비전 오프로드: 최상위 모듈만 한 번씩 CPU로 옮긴다
    class FakeModule:
        def __init__(self, children=None):
            self.children = children or {}
            self.moved_to = []

        def to(self, device):
            self.moved_to.append(device)
            return self

        def named_modules(self, prefix=""):
            yield prefix, self
            for name, child in self.children.items():
                full = f"{prefix}.{name}" if prefix else name
                yield from child.named_modules(full)

    embed = FakeModule()
    visual = FakeModule({"blocks": FakeModule()})
    fake = FakeModule({"model": FakeModule({
        "visual": visual,
        "language_model": FakeModule({"embed_tokens": embed,
                                      "layers": FakeModule()}),
    })})
    moved = lora_train.offload_unused_to_cpu(fake)
    assert moved == ["model.visual", "model.language_model.embed_tokens"], moved
    assert visual.moved_to == ["cpu"] and embed.moved_to == ["cpu"]
    assert lora_train.find_embed_tokens(fake) is embed
    assert lora_train.find_embed_tokens(FakeModule()) is None

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "data.jsonl"
        p.write_text("\n".join([
            json.dumps({"messages": msgs}, ensure_ascii=False),
            json.dumps({"messages": msgs[:2]}, ensure_ascii=False),  # assistant 없음
            "",
        ]), encoding="utf-8")
        rows = lora_train.load_examples(str(p))
        assert len(rows) == 1, rows
        assert len(lora_train.load_examples(str(p), limit=1)) == 1

    here = Path(__file__).with_name("lora_train.jsonl")
    if here.exists():
        rows = lora_train.load_examples(str(here))
        assert len(rows) >= 200, len(rows)
        print(f"real data examples={len(rows)}")

    print("test_lora_train OK")


if __name__ == "__main__":
    main()
