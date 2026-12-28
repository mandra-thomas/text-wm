"""Compare three score representations from the two archived card acquisitions.

Run python analysis.py CROSS_DIR EARLIER_CARD_DIR. Requires the private score
archives and NumPy. Outputs only aggregate sign and ranking counts.
"""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import numpy as np


def read_scores(cross, earlier, model):
    meta = json.loads((cross/'snapshot/paired.json').read_bytes())
    with gzip.open(cross/'snapshot/card.jsonl.gz') as stream:
        for line in stream:
            row = json.loads(line)
            assert row['id'] not in meta
            meta[row['id']] = row

    scores = {}
    for folder in (earlier/'retrieved'/('card-'+model), cross/'retrieved'/('cross-'+model)):
        journal = (folder/'card.jsonl').read_bytes()
        receipt = json.loads((folder/'DONE.json').read_bytes())
        assert hashlib.sha256(journal).hexdigest() == receipt['panels']['card']['sha256']
        for line in journal.splitlines():
            record = json.loads(line)['value']
            row = meta[record['id']]
            assert record['model'] == model and record['id'] == row['id']
            key = tuple(row[k] for k in ('wording', 'dictionary', 'family', 'first', 'rule', 'cue', 'pol'))
            assert key not in scores
            yes, no = record['logprobs']
            top, other = record['logits']
            integer = round(yes*1e6)-round(no*1e6)
            assert integer == round(record['score']*1e6)
            # All operations are linear or sign tests. Keep the recorded column
            # in integer micro-nats to preserve exact ties.
            scores[key] = np.array([integer, yes-no, top-other])
    assert len(scores) == len(meta) == 3072
    return scores


def compare(scores, wording):
    families = sorted({key[2] for key in scores})
    assert len(families) == 32

    def gap(dictionary, family, first, rule):
        cell = (wording, dictionary, family, first, rule)
        values = [scores[cell+(cue, question)] for cue in 'AB' for question in 'sf']
        a, b, c, d = values
        return (a-b-c+d)/2

    def panel(dictionary):
        return np.array([[[gap(dictionary, family, order, rule) for rule in (18, 10, 2)]
                          for order in 'AB'] for family in families])

    bare, mapped = panel(False), panel(True)
    assert all(np.isfinite(x).all() for x in (bare, mapped))
    # Twice the displacement of the midpoint from the random baseline.
    before, after = [np.diff(x, n=2, axis=2).squeeze(axis=2) for x in (bare, mapped)]
    f0, n0, r0 = bare.mean(axis=1).transpose(1, 0, 2)
    f1, n1, r1 = mapped.mean(axis=1).transpose(1, 0, 2)
    conditions = {
        'opposing': (before[:,0] > 0) & (before[:,1] < 0),
        'both_positive': (after[:,0] > 0) & (after[:,1] > 0),
        'increase': after.sum(axis=1) > before.sum(axis=1),
        'weaker': abs(n1-r1) < abs(n0-r0),
        'joint_bare': (f0 > 0) & (r0 < 0),
        'joint_dictionary': (f1 > 0) & (r1 < 0),
    }
    columns = ('recorded', 'unrounded', 'logits')
    return {k:dict(zip(columns, map(int, mask.sum(axis=0)), strict=True)) for k, mask in conditions.items()}


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit('Run python analysis.py CROSS_DIR EARLIER_CARD_DIR with assertions enabled')
    cross, earlier = map(Path, sys.argv[1:])
    path = Path(__file__).resolve().parent.parent/'card_order_asymmetry_2026-12-28/metrics.json'
    anchor = json.loads(path.read_bytes())
    result = {}
    for model in ('gemma', 'qwen'):
        values = read_scores(cross, earlier, model)
        result[model] = {}
        for word in ('original', 'revised'):
            stats = result[model][word] = compare(values, word)
            base = anchor[model][word]
            assert stats['opposing']['recorded'] == base['without']['signs_first_second']['+-']
            assert stats['both_positive']['recorded'] == base['with']['signs_first_second']['++']
            assert stats['increase']['recorded'] == base['change']['larger_asymmetry']
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
