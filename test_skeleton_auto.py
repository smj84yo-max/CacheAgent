# -*- coding: utf-8 -*-
"""skeleton_auto 단위 테스트. 큰/작은 모델은 가짜로 대체한다."""
import json
import random
import tempfile
from pathlib import Path

import skeleton_auto as sa

GOOD_NOTE = (
    "인덱스 pos를 공유하는 재귀 하강 골격:\n"
    "pos = [0]\n"
    "def parse(stop):\n"
    "    out = []\n"
    "    while pos[0] < len(s) and s[pos[0]] != stop:\n"
    "        if s[pos[0]].isdigit():\n"
    "            num = 0\n"
    "            while pos[0] < len(s) and s[pos[0]].isdigit():\n"
    "                num = num * 10 + int(s[pos[0]]); pos[0] += 1\n"
    "            pos[0] += 1\n"
    "            inner = parse(']'); pos[0] += 1\n"
    "            out.append(inner * num)\n"
    "        else:\n"
    "            out.append(s[pos[0]]); pos[0] += 1\n"
    "    return ''.join(out)\n"
    "return parse(None)\n"
    "확인 방법: 중첩, 두 자리 숫자, 대괄호 없는 문자열을 실행해 본다.")

GOOD_CODE = "```python\ndef solve(s):\n" + "\n".join(
    "    " + line for line in GOOD_NOTE.splitlines()[1:]
    if not line.startswith("확인 방법")) + "\n```"
BAD_CODE = "```python\ndef solve(s):\n    return s\n```"


def main():
    problem = sa._gen_nested_repeat(random.Random(1))
    variant = sa._gen_nested_repeat(random.Random(2))
    assert problem["family"] not in __import__("coding_collect").NOTES

    with tempfile.TemporaryDirectory() as tmp:
        reg = Path(tmp) / "skeletons.json"
        sdir = Path(tmp) / "skeletons"
        # 모르는 종류: 골격 없이 실패 -> 큰 모델 골격 -> 등록
        calls = {"big": 0}

        def big(prompt):
            calls["big"] += 1
            assert "확인 방법" in prompt
            return json.dumps({"family": problem["family"],
                               "note": GOOD_NOTE}, ensure_ascii=False)

        def gen(prompt):
            return (GOOD_CODE if "[관련 노트]" in prompt else BAD_CODE,
                    50.0, 10)

        result = sa.learn_family(problem, variant, big_fn=big,
                                 generate_fn=gen, registry_path=reg,
                                 skeleton_dir=sdir)
        assert result["known_before"] is False
        assert result["without_skeleton"]["passed"] is False
        assert result["with_skeleton_original"]["passed"] is True
        assert result["with_skeleton_variant"]["passed"] is True
        assert result["registered"] is True and calls["big"] == 1
        assert Path(result["skeleton_file"]).exists()
        assert sa.note_from_registry(problem["family"], reg)

        # 아는 종류: 승격 없이 골격으로 푼다
        result2 = sa.learn_family(
            problem, variant,
            big_fn=lambda p: (_ for _ in ()).throw(AssertionError()),
            generate_fn=gen, registry_path=reg, skeleton_dir=sdir)
        assert result2["known_before"] is True
        assert result2["promoted"] is False
        assert result2["with_skeleton"]["passed"] is True

    with tempfile.TemporaryDirectory() as tmp:
        reg = Path(tmp) / "skeletons.json"
        # 골격이 실행 테스트를 통과 못 하면 등록하지 않는다
        result = sa.learn_family(
            problem, variant,
            big_fn=lambda p: json.dumps(
                {"note": GOOD_NOTE}, ensure_ascii=False),
            generate_fn=lambda p: (BAD_CODE, 50.0, 10),
            registry_path=reg, skeleton_dir=Path(tmp) / "s")
        assert result["registered"] is False
        assert not reg.exists()

        # 형식 깨진 골격도 등록하지 않는다
        result = sa.learn_family(
            problem, variant, big_fn=lambda p: "골격 없음",
            generate_fn=lambda p: (BAD_CODE, 50.0, 10),
            registry_path=reg, skeleton_dir=Path(tmp) / "s")
        assert result["registered"] is False
        assert "파싱 실패" in result["skeleton_error"]

    print("test_skeleton_auto OK")


if __name__ == "__main__":
    main()
