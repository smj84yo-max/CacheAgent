"""Re-score stored responses, without calling a model."""
from pathlib import Path
import json
from hashlib import sha256


def normalized(text):
    return text.strip().strip('. \n*').replace(' ', '')


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or -OO")
    logs = json.loads(Path(__file__).with_name('records.json').read_bytes())
    assert len(logs) == 3
    assert logs[0]['plan'] == logs[1]['plan']
    assert logs[1]['plan']['model'] == logs[2]['plan']['model']
    assert not set(row[1] for row in logs[2]['plan']['tasks']).intersection(
        row[1] for row in logs[1]['plan']['tasks'])
    for i, run in enumerate(logs):
        plan = run['plan']
        assert sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() == run['sha256']
        assert len(plan['tasks']) == len(run['results']) == 9
        assert len(plan['notes']) == 3
        hits = dict(alone=0, memory=0)
        for j, ((rule, question, answer), result) in enumerate(zip(plan['tasks'], run['results']), 1):
            assert 0 <= rule < 3 and result['test'] == j and result['retrieval'] == 1
            for method in hits:
                got = normalized(result[method]['answer']) == answer
                assert got == result[method]['correct']
                hits[method] += got
            if i:
                assert result['alone']['answer'] == '확인 필요'
        assert hits == dict(alone=0, memory=(2, 5, 9)[i])
        print(('pilot', 'group A', 'group B')[i], hits)
    print("Final prompt only, with notes: 14/18. Without notes: 18 abstentions.")


if __name__ == '__main__':
    main()
