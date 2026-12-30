"""Rebuild the DeepSeek V4 Pro dictionary tables from coded observations."""
from collections import Counter, defaultdict
import csv
import gzip
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ('bare', 'aligned', 'exchanged')
RULES = (18, 10, 2)
PRESENTATIONS = list(product('AB', 'sf'))


def calculate_interval(sums, counts, draws):
    # Repeated presentations and all houses sharing a code pair travel together.
    num = np.asarray(sums, dtype=float)[draws].sum(axis=1)
    den = np.asarray(counts, dtype=float)[draws].sum(axis=1)
    if not sum(counts):
        return None
    return dict(estimate=sum(sums) / sum(counts), units=sum(counts),
                interval=np.quantile(num[den > 0] / den[den > 0], [.025, .975]).tolist())


def sign_switch(a, b, rule):
    if a is None or b is None:
        return 'missing'
    if not a or not b:
        return 'tie'
    if a > 0 > b:
        return 'directed'
    if b > 0 > a:
        return 'opposite'
    if rule == 10:
        return 'invariant'
    return 'stable_correct' if (a > 0) == (rule == 18) else 'stable_incorrect'


def evaluate(rows, field, pooled):
    values = {}
    codes = {}
    for r in rows:
        h, block = int(r['house']), int(r['block'])
        assert codes.setdefault(h, block) == block
        key = h, r['mapping'], int(r['rule']), r['card'], r['first'], r['question']
        assert key not in values
        if field == 'score':
            v = float(r['yes_logp']) - float(r['no_logp'])
        else:
            v = int(r[field]) if r[field] else None
        values[key] = None if v is None else v * (1 if r['question'] == 's' else -1)
    assert len(values) == 72 * len(codes)

    def gap(h, arm, rule, presentations):
        terms = []
        for first, question in presentations:
            a, b = (values[h, arm, rule, c, first, question] for c in 'AB')
            if a is None or b is None:
                return None
            terms.append(a - b)
        return mean(terms)

    switches, random, joint = Counter(), Counter(), defaultdict(Counter)
    transitions = defaultdict(Counter)
    groups = defaultdict(list)
    house_data = []
    for h in sorted(codes):
        for view in ([PRESENTATIONS] if pooled else [[p] for p in PRESENTATIONS]):
            gaps = {arm: [gap(h, arm, t, view) for t in RULES] for arm in ARMS}
            a, b = gaps['aligned'], gaps['exchanged']
            gaps['averaged_mappings'] = [None if None in pair else mean(pair)
                                          for pair in zip(a, b)]
            unit = dict(house=h, view='average' if pooled else ''.join(view[0]), gaps=gaps)
            outcomes = [sign_switch(x, y, t) for x, y, t in zip(a, b, RULES)]
            unit['switches'] = outcomes
            switches.update([outcomes[0], outcomes[2]])
            random.update([outcomes[1]])
            answers = {}
            for arm, (f, _, rev) in gaps.items():
                verdict = ('missing' if f is None or rev is None else
                           'pass' if f > 0 > rev else 'fail')
                joint[arm][verdict] += 1
                answers[arm] = verdict
                if arm != 'bare':
                    transitions[arm][answers['bare'] + '_to_' + verdict] += 1
            if field == 'score':
                midpoint = ((a[0] + a[2]) - (b[0] + b[2])) / 2
                response = ((a[0] - a[2]) - (b[0] - b[2])) / 2
                unit.update(midpoint_change=midpoint, response_change=response,
                            excess=abs(midpoint) - abs(response))
            groups[codes[h]].append(unit)
            house_data.append(unit)
    blocks = list(groups.values())
    draws = np.random.default_rng(291229).integers(len(blocks), size=(10000, len(blocks)))
    available = [[u['switches'][i] for u in block for i in (0, 2)
                  if u['switches'][i] != 'missing'] for block in blocks]
    estimates = dict(directed_fraction=calculate_interval(
        [b.count('directed') for b in available], list(map(len, available)), draws))
    if field == 'score':
        for stat in ('midpoint_change', 'response_change', 'excess'):
            estimates[stat] = calculate_interval(
                [math.fsum(u[stat] for u in b) for b in blocks], list(map(len, blocks)), draws)
        estimates['larger_midpoint_count'] = sum(u['excess'] > 0 for u in house_data)
        estimates['mean_gaps'] = {a: [mean(u['gaps'][a][i] for u in house_data)
                                      for i in range(3)] for a in gaps}
        if pooled:
            estimates['leave_one_house_out_excess'] = [
                mean(u['excess'] for u in house_data if u['house'] != h) for h in sorted(codes)]
    return dict(switches=switches, random=random, joint=joint, against_bare=transitions,
                estimates=estimates), house_data


def analyse(rows):
    data = dict(houses=len({r['house'] for r in rows}), prompts=len(rows),
                status=Counter(r['status'] for r in rows))
    mass = [math.exp(float(r['yes_logp'])) + math.exp(float(r['no_logp'])) for r in rows]
    data['candidate_mass'] = dict(minimum=min(mass), median=median(mass))
    by_rule = defaultdict(list)
    for r in rows:
        value = float(r['yes_logp']) - float(r['no_logp'])
        by_rule[(r['mapping'], r['card'], int(r['rule']))].append(
            value if r['question'] == 's' else -value)
    data['mean_card_scores'] = {}
    for arm in ARMS:
        for card in 'AB':
            f, z, rev = [mean(by_rule[arm, card, rule]) for rule in RULES]
            data['mean_card_scores'][arm + '_' + card] = dict(
                favorable=f, random=z, reversed=rev,
                favorable_minus_random=f - z, reversed_minus_random=rev - z)
    units = {}
    for field in ('score', 'strict', 'relaxed'):
        data[field] = dict(observed=sum(field == 'score' or bool(r[field]) for r in rows))
        for pooled in (False, True):
            view = 'averaged' if pooled else 'individual'
            data[field][view], units[field + '_' + view] = evaluate(rows, field, pooled)
    return data, units


def main():
    with gzip.open(ROOT / 'observations.csv.gz', 'rt', newline='') as raw:
        rows = list(csv.DictReader(raw))
    original = [r for r in rows if r['cohort'] in ('initial', 'extension')]
    samples = {c: [r for r in original if r['cohort'] == c] for c in ('initial', 'extension')}
    samples['original32'] = original
    assert [len(v) for v in samples.values()] == [576, 1728, 2304]
    replication = [r for r in rows if r['cohort'] == 'replication']
    assert len(rows) == len(original) + len(replication)
    if replication:
        assert len(replication) == 7680
        for order in ('0', '1'):
            samples['replication_order' + order] = [
                r for r in replication if r['mapping'] == 'bare' or r['order'] == order]
    metrics, units = {}, {}
    for label, sample in samples.items():
        metrics[label], units[label] = analyse(sample)
    if replication:
        for field in ('score', 'strict', 'relaxed'):
            for view in ('individual', 'averaged'):
                key = field + '_' + view
                u, v = (units['replication_order' + str(i)][key] for i in (0, 1))
                paired = Counter()
                for a, b in zip(u, v, strict=True):
                    assert (a['house'], a['view']) == (b['house'], b['view'])
                    for i in (0, 2):
                        paired[a['switches'][i] + '_to_' + b['switches'][i]] += 1
                metrics.setdefault('order_pairs', {})[key] = paired
    (ROOT / 'metrics.json').write_text(json.dumps(metrics, indent=2, sort_keys=True,
                                                   allow_nan=False) + '\n')
    blob = json.dumps(units, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    (ROOT / 'units.json.gz').write_bytes(gzip.compress(blob, mtime=0))


if __name__ == '__main__':
    main()
