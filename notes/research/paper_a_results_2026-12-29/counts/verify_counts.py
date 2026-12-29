"""Independent count replay. Run with the compressed scores and reference as arguments."""
import argparse
from collections import defaultdict
import gzip
from itertools import product
import json

RULES = (18, 2, 10)
ORDERS = ('A', 'B', 'average')
SCALE = 4_000_000  # units of each cue score and gap


def read(scores, reference):
    groups = defaultdict(dict)

    def add(study, model, arm, house, order, rule, cue, polarity, odds):
        data = groups[study, model, arm]
        key = house, order, rule, cue, polarity
        assert key not in data and type(odds) is int, (study, model, arm, key)
        data[key] = odds

    with gzip.open(scores) as stream:
        header, rows = json.load(stream)
    for row in rows:
        x = dict(zip(header, row))
        if x['study'] == 'requests96' or (x['study'] == 'original' and
                x['arm'] in ('bare', 'aligned', 'swapped')):
            add(x['study'], x['model'], x['arm'], x['i'], x['o'], x['rule'],
                x['cue'], x['pol'], x['micro'])
    with gzip.open(reference) as stream:
        saved = json.load(stream)
    for model, observations in saved.items():
        for house, arm, rule, order, cue, pol, flip, yes, no, *_ in observations:
            assert flip == 0
            odds = round(round(yes, 6) * 1_000_000) - round(round(no, 6) * 1_000_000)
            add('reference64', model, arm, house, order, rule, cue, pol, odds)
    for (study, model, arm), data in groups.items():
        size = {'original': 32, 'requests96': 96, 'reference64': 64}[study]
        assert set(data) == set(product(range(size), 'AB', RULES, 'AB', 'sf'))
    assert len(groups) == 18
    return groups


def cues(data, house, listing):
    # For a single listing, count it twice in the two-listing average.
    orders = 'AB' if listing == 'average' else listing * 2
    return {(rule, cue): sum(data[house, order, rule, cue, 's'] -
                             data[house, order, rule, cue, 'f'] for order in orders)
            for rule, cue in product(RULES, 'AB')}


def describe(houses):
    n = len(houses)
    gaps = [{rule: c[rule, 'A'] - c[rule, 'B'] for rule in RULES} for c in houses]
    result = {'houses': n, 'cue_count': n * 4,
              'mean_gap': {str(r): sum(g[r] for g in gaps) / (SCALE * n) for r in RULES}}
    joint = {}
    for key, adjust in [('raw', 0), ('centered', 1)]:
        pairs = [(g[18] - adjust * g[10], g[2] - adjust * g[10]) for g in gaps]
        joint[key] = [f > 0 and r < 0 for f, r in pairs]
        sign_scores = [direction * (c[rule, cue] - adjust * c[10, cue])
                       for c in houses for rule, cue, direction in
                       [(18, 'A', 1), (18, 'B', -1), (2, 'A', -1), (2, 'B', 1)]]
        # Keep doubled midpoints, responses and margins exact until computing means.
        midpoint = [f + r for f, r in pairs]
        response = [f - r for f, r in pairs]
        margin = [o - abs(m) for m, o in zip(midpoint, response)]
        assert [x > 0 for x in margin] == joint[key]
        assert margin == [2 * min(f, -r) for f, r in pairs]
        result[key] = {
            'joint': sum(joint[key]),
            'favorable_ties': sum(f == 0 for f, r in pairs),
            'reversed_ties': sum(r == 0 for f, r in pairs),
            'margin_ties': margin.count(0),
            'cue_correct': sum(x > 0 for x in sign_scores),
            'cue_ties': sign_scores.count(0),
            'mean_midpoint': sum(midpoint) / (2 * SCALE * n),
            'mean_absolute_midpoint': sum(map(abs, midpoint)) / (2 * SCALE * n),
            'mean_response': sum(response) / (2 * SCALE * n),
            'mean_margin': sum(margin) / (2 * SCALE * n),
        }
    changes = list(zip(joint['raw'], joint['centered']))
    result['restored'] = changes.count((False, True))
    result['damaged'] = changes.count((True, False))
    assert result['raw']['joint'] + result['restored'] - result['damaged'] == result['centered']['joint']
    assert result['raw']['mean_response'] == result['centered']['mean_response']
    return result, gaps


def compare(a, b):
    assert len(a) == len(b)
    pairs = list(zip(a, b))
    by_rule = {}
    for r in RULES:
        by_rule[str(r)] = {
            'mean_half_difference': sum(x[r] - y[r] for x, y in pairs) / (2 * SCALE * len(a)),
            'directed_switches': sum(x[r] > 0 > y[r] for x, y in pairs),
            'opposite_switches': sum(x[r] < 0 < y[r] for x, y in pairs),
            'either_tied': sum(x[r] == 0 or y[r] == 0 for x, y in pairs),
        }
    return {'by_rule': by_rule, 'informative_pairs': 2 * len(a),
            'directed_switches': sum(by_rule[str(r)]['directed_switches'] for r in (18, 2))}


def replay(groups):
    output = {}
    for study, model in sorted({k[:2] for k in groups}):
        results = output.setdefault(study, {}).setdefault(model, {})
        arms = ('request',) if study == 'requests96' else ('bare', 'aligned', 'swapped')
        for order in ORDERS:
            gaps = {}
            for arm in arms:
                data = groups[study, model, arm]
                values = [cues(data, i, order) for i in range(len(data) // 24)]
                results.setdefault(arm, {})[order], gaps[arm] = describe(values)
            if 'aligned' in gaps:
                results.setdefault('aligned_vs_swapped', {})[order] = compare(gaps['aligned'], gaps['swapped'])
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores')
    parser.add_argument('reference')
    args = parser.parse_args()
    print(json.dumps(replay(read(args.scores, args.reference)), indent=2, allow_nan=False))
