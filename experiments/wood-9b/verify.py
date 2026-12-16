"""Re-score 9B outputs for one wood-cutting task. Standard library, Python 3.10+."""
from pathlib import Path
import ast
import csv
from hashlib import sha256
import inspect
from itertools import product
import json
import sys
import programs as p

ROOT = Path(__file__).resolve().parent
ROWS = [
    (p.draft_a, (24, 25, 2049)),
    (p.draft_b, (77, 76, 4606)),
    (p.combined, (91, 85, 5274)),
    (p.reverse, (22, 22, 1891)),
    (p.previous, (72, 62, 3853)),
    (p.one_change, (91, 85, 5274)),
]
FROZEN = "d933f14941241e9bf66f709d157bc6b3bfe97a4f8fa3be18beacd2d544000cf2"


def expected(lengths, count, gap):
    # Small inputs only. Try every piece length and consume wood piece by piece.
    for size in range(max(lengths), 0, -1):
        made = 0
        for remaining in lengths:
            while remaining >= size:
                made += 1
                remaining -= size + gap
        if made >= count:
            return size
    return 0


def read(name):
    rows = json.loads((ROOT / name).read_bytes())
    result = []
    for lengths, count, gap, target in rows:
        assert expected(lengths, count, gap) == target
        result.append(((lengths, count, gap), target))
    return result


def check_swap(outer, inner, result):
    # Verify the chosen program is the outer draft with just its nested function replaced.
    src = ast.parse(inspect.getsource(outer)).body[0]
    donor = ast.parse(inspect.getsource(inner)).body[0]
    got = ast.parse(inspect.getsource(result)).body[0]
    (old,) = [f for f in src.body if isinstance(f, ast.FunctionDef)]
    (new,) = [f for f in donor.body if isinstance(f, ast.FunctionDef)]
    new.name = old.name
    src.body[src.body.index(old)] = new
    src.name = got.name
    assert ast.dump(src) == ast.dump(got)


def run(export=False):
    if not __debug__:
        raise RuntimeError("Run without -O or -OO")
    check_swap(p.draft_a, p.draft_b, p.combined)
    check_swap(p.draft_b, p.draft_a, p.reverse)
    check_swap(p.previous, p.draft_b, p.one_change)
    select, pilot = read("selection.json"), read("pilot.json")
    known = {repr(args) for args, _ in select + pilot}
    assert len(known) == 176 and len(select) == 91 and len(pilot) == 85
    fresh = []
    for n in (1, 2):
        for wood in product(range(1, 11), repeat=n):
            for count, gap in product(range(1, 9), range(6)):
                args = (list(wood), count, gap)
                if repr(args) not in known:
                    fresh.append((args, expected(*args)))
    assert len(fresh) == 5274
    assert sha256((repr(fresh) + "\n").encode()).hexdigest() == FROZEN
    print("program          select/91   pilot/85  held-out/5274")
    values = {}
    for fn, correct in ROWS:
        scores = []
        for data in (select, pilot, fresh):
            result = [fn(*args) for args, _ in data]
            scores.append(sum(type(x) is int and x == y for x, (_, y) in zip(result, data)))
        assert tuple(scores) == correct, (fn.__name__, scores)
        values[fn] = result
        print(f"{fn.__name__:16s}{scores[0]:9}{scores[1]:11}{scores[2]:15}")
    both = same = gained = lost = 0
    merged = set()
    def key(args):
        return tuple(sorted(args[0])), args[1], args[2]
    observed = {key(args) for args, _ in select + pilot}
    different = {key(args) for args, _ in fresh} - observed
    output = []
    for i, (args, y) in enumerate(fresh):
        a, b, final = [values[f][i] for f in (p.draft_a, p.draft_b, p.combined)]
        assert final == y
        if a != y and b != y:
            both += 1
            same += int(a == b)
            merged.add(key(args))
        gained += int(b != y and final == y)
        lost += int(b == y and final != y)
        output.append([i+1, *args, y, *[values[fn][i] for fn, _ in ROWS]])
    assert (both, same, gained, lost) == (492, 93, 668, 0)
    assert (len(different), len(merged - observed)) == (3114, 246)
    print("Both wrong:", both, " Identical wrong answer:", same)
    print("Compared with draft B, gained:", gained, " Lost:", lost)
    print("After deduplicating wood order:", len(different), " Both wrong:", len(merged - observed))
    assert [f([2, 7], 2, 1) for f in (p.draft_a, p.draft_b, p.combined)] == [2, 2, 3]
    for n, k, g, answer in [(1, 10**9, 0, 1), (100000, 10**9, 0, 100000), (100000, 200000, 2, 499999999)]:
        assert p.combined([10**9]*n, k, g) == answer
    print("Selected program, large inputs: 3/3")
    if export:
        with (ROOT / "results.csv").open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["row", "lengths", "count", "gap", "correct", *[fn.__name__ for fn, _ in ROWS]])
            w.writerows(output)
    if (ROOT / "results.csv").exists():
        with (ROOT / "results.csv").open(encoding="utf8", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            assert list(reader) == [list(map(str, row)) for row in output]
    print("All checks passed.")


if __name__ == "__main__":
    run("--export" in sys.argv)
