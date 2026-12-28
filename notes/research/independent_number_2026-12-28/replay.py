"""Build or replay anonymous frequency tables of paired ranking outcomes."""
import json
from collections import Counter
from pathlib import Path
import sys

ARMS = ('posterior', 'light_matched', 'light_opposite')
QUESTION = ('succeed', 'fail')


def sign(v):
    return (v > 0) - (v < 0)


def tabulate(folder):
    """Optional reaggregation from the separately held numerical inputs."""
    known = json.loads((folder / 'light_practice.json').read_text())
    rows = json.loads((folder / 'light_scores.json').read_text())
    data = {(m, i, arm, q, named): (s, pad, implicit)
            for m, i, arm, q, named, s, pad, implicit in rows}
    assert len(data) == len(rows) == 768
    result = {}
    for m in ('qwen', 'gemma'):
        practice = {(i, a, q, y): s for i, a, q, y, s in known[m]}
        assert len(practice) == len(known[m]) == 96
        for a in ARMS:
            for q in QUESTION:
                direction = 1 if q == 'succeed' else -1
                counts = Counter()
                for i in range(32):
                    other, named = (data[m, i, a, q, n] for n in (0, 1))
                    def rank(col):
                        return sign(direction * (other[col] - named[col]))
                    if m == 'gemma':
                        assert other[0] == other[2] and named[0] == named[2]
                    counts[rank(0), rank(1) if m == 'gemma' else None] += 1
                wins = sum(direction * (practice[i, a, q, 1] - practice[i, a, q, 0]) > 0
                           for i in range(8))
                by_state = [sum((2*y-1)*direction*practice[i, a, q, y] > 0 for i in range(8))
                            for y in (0, 1)]
                result['/'.join((m, q, a))] = dict(
                    practice_correct=wins, practice_signs=by_state,
                    outcomes=[[u, v, n] for (u, v), n in sorted(counts.items())])
    return result


def replay(records):
    assert set(records) == {'/'.join((m, q, a)) for m in ('gemma','qwen')
                            for q in QUESTION for a in ARMS}
    results = {}
    for key, group in records.items():
        gemma = key.startswith('gemma/')
        counts = group['outcomes']
        assert len({(u, v) for u, v, n in counts}) == len(counts)
        assert all(u in (-1, 0, 1) and (v in (-1, 0, 1) if gemma else v is None)
                   and type(n) is int and n > 0 for u, v, n in counts)
        assert sum(n for u, v, n in counts) == 32
        assert len(group['practice_signs']) == 2
        assert all(0 <= n <= 8 for n in [*group['practice_signs'], group['practice_correct']])
        result = {k: group[k] for k in ('practice_signs', 'practice_correct')}
        result.update({label: sum(n for u, v, n in counts if u == rank)
                       for rank, label in enumerate(('wrong', 'ties', 'correct'), -1)})
        if gemma:
            result.update(padded_correct=sum(n for u, v, n in counts if v == 1),
                          padded_ties=sum(n for u, v, n in counts if v == 0),
                          changed=sum(n for u, v, n in counts if u != v))
        results[key] = result
    return results


if __name__ == '__main__':
    path = Path(__file__).with_name('counts.json')
    records = json.loads(path.read_text()) if len(sys.argv) == 2 else tabulate(Path(sys.argv[2]))
    if len(sys.argv) == 3:
        assert records == json.loads(path.read_text())
    Path(sys.argv[1]).write_text(json.dumps(replay(records), sort_keys=True, indent=2) + '\n')
