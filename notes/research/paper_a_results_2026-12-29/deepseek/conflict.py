"""Paired losses, agreement, ties and answer coverage from coded dictionary observations."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent
VIEWS = ('As', 'Af', 'Bs', 'Bf')
STATES = ('correct', 'incorrect', 'tie', 'missing')


def uncertainty(blocks):
    """Ratios of block totals. Omit undefined draws and report how many."""
    n = len(blocks)
    counts = np.random.default_rng(291229).multinomial(n, [1 / n] * n, 10000)
    omit = 1 - np.eye(n, dtype=int)

    def estimate(rows):
        data = np.zeros((n, 2), dtype=int)
        for block, value in rows:
            data[blocks.index(block)] += (value, 1)
        y, d = data.sum(axis=0).tolist()
        info = dict(numerator=y, denominator=d, contributing_blocks=int((data[:, 1] > 0).sum()))
        if d:
            x, k = (counts @ data).T
            u, v = (omit @ data).T
            info.update(estimate=y / d, undefined_draws=int((k == 0).sum()),
                        interval=np.quantile(x[k > 0] / k[k > 0], [.025, .975]).tolist(),
                        leave_one_out=[int(a) / int(b) if b else None for a, b in zip(u, v)])
        return info
    return estimate


def classify(gap, direction):
    if gap is None:
        return 'missing'
    if gap == 0:
        return 'tie'
    return 'correct' if direction * gap > 0 else 'incorrect'


def evaluate(rows, field):
    blocks = {}
    values = {}
    for r in rows:
        h = int(r['house'])
        blocks[h] = int(r['block'])
        key = (h, r['first'] + r['question'], int(r['rule']), r['mapping'], r['card'])
        assert key not in values
        x = (float(r['yes_logp']) - float(r['no_logp']) if field == 'score'
             else int(r[field]) if r[field] else None)
        values[key] = None if x is None else x * (1 if r['question'] == 's' else -1)
    estimate = uncertainty(sorted(set(blocks.values())))
    out, switches = {}, {}
    for view in (*VIEWS, 'individual', 'averaged'):
        groups = defaultdict(Counter)
        byblock = defaultdict(list)
        selected = VIEWS if view == 'individual' else [view]
        for h, mode in product(sorted(blocks), selected):
            seen = defaultdict(list)
            block = blocks[h]
            for rule, sign in ((18, 1), (2, -1)):
                verdicts, gaps = {}, {}
                for arm in ('bare', 'aligned', 'exchanged'):
                    name = 'bare' if arm == 'bare' else (
                        'agreement' if (arm == 'aligned') == (rule == 18) else 'conflict')
                    pair = []
                    for card in 'AB':
                        terms = [values[h, v, rule, arm, card]
                                 for v in (VIEWS if mode == 'averaged' else [mode])]
                        pair.append(None if None in terms else mean(terms))
                    gaps[arm] = None if None in pair else pair[0] - pair[1]
                    result = classify(gaps[arm], sign)
                    verdicts[name] = result
                    seen[name].append(result)
                    groups[name][result] += 1
                    groups[name + '_' + str(rule)][result] += 1
                    if field != 'score' and mode != 'averaged':
                        for y, truth in zip(pair, (sign, -sign)):
                            groups[name + '_answers']['missing' if y is None else
                                                      'correct' if y == truth else 'incorrect'] += 1
                        if result == 'tie':
                            groups[name + '_ties']['both_success' if pair[0] > 0 else 'both_failure'] += 1
                    for state in STATES:
                        byblock[name + '_' + state].append((block, int(result == state)))
                if verdicts['bare'] == 'correct':
                    groups['initially_correct'][verdicts['conflict']] += 1
                    for state in STATES:
                        byblock['loss_' + state].append((block, int(verdicts['conflict'] == state)))
                a, b = gaps['aligned'], gaps['exchanged']
                event = ('missing' if None in (a, b) else 'tie' if not a or not b else
                         'directed' if a > 0 > b else 'reverse' if b > 0 > a else
                         'stable_' + classify(a, sign))
                groups['exchange'][event] += 1
                switches[view, h, mode, rule] = event
                byblock['directed'].append((block, int(event == 'directed')))
                byblock['reverse'].append((block, int(event == 'reverse')))
                byblock['agreement_minus_conflict'].append(
                    (block, int(verdicts['agreement'] == 'correct') - int(verdicts['conflict'] == 'correct')))
            for j, rule in enumerate((18, 2)):
                switches[view, h, mode, rule] = (
                    switches[view, h, mode, rule], seen['bare'][j],
                    seen['conflict'][j], seen['bare'] == ['correct', 'correct'])
            if seen['bare'] == ['correct', 'correct']:
                for name in ('agreement', 'conflict'):
                    for outcome in seen[name]:
                        groups['joint_baseline_' + name][outcome] += 1
                        for state in STATES:
                            byblock['joint_baseline_' + name + '_' + state].append(
                                (block, int(outcome == state)))
            for name, results in seen.items():
                joint = 'missing' if 'missing' in results else 'pass' if results == ['correct'] * 2 else 'fail'
                groups[name + '_joint'][joint] += 1
                byblock[name + '_joint'].append((block, int(joint == 'pass')))
        bounds = {}
        for label in ('bare', 'agreement', 'conflict', 'initially_correct', 'exchange'):
            hist = groups[label]
            target = 'directed' if label == 'exchange' else 'incorrect' if label == 'initially_correct' else 'correct'
            if sum(hist.values()):
                bounds[label] = [hist[target] / sum(hist.values()),
                                 (hist[target] + hist['missing']) / sum(hist.values())]
        out[view] = dict(counts=groups, bounds=bounds,
                         paired={k: estimate(v) for k, v in byblock.items()})
    return out, switches, blocks


def main():
    with gzip.open(ROOT / 'observations.csv.gz', 'rt') as f:
        rows = list(csv.DictReader(f))
    samples = {name: [r for r in rows if r['cohort'] == name] for name in ('initial', 'extension')}
    samples['original32'] = samples['initial'] + samples['extension']
    for order in '01':
        samples['order' + order] = [r for r in rows if r['cohort'] == 'replication'
                                    and (r['order'] == order or r['mapping'] == 'bare')]
    out = {}
    for field in ('score', 'strict', 'relaxed'):
        paired = {}
        for name, sample in samples.items():
            metrics, events, blocks = evaluate(sample, field)
            out.setdefault(name, {})[field] = metrics
            if name.startswith('order'):
                paired[name] = events
        assert paired['order0'].keys() == paired['order1'].keys()
        estimate = uncertainty(sorted(set(blocks.values())))
        for view in (*VIEWS, 'individual', 'averaged'):
            counts = Counter()
            match, lost, joint_lost, possible = [], [], [], []
            for key, first in paired['order0'].items():
                if key[0] != view:
                    continue
                first, bare, loss, both = first
                second, other, other_loss, other_both = paired['order1'][key]
                assert (bare, both) == (other, other_both)
                if bare == 'correct':
                    item = (blocks[key[1]], int(loss == other_loss == 'incorrect'))
                    lost.append(item)
                    if both:
                        joint_lost.append(item)
                possible.append(first in ('missing', 'directed') and second in ('missing', 'directed'))
                counts[first + '_then_' + second] += 1
                match.append((blocks[key[1]], int(first == second == 'directed')))
            out.setdefault('both_orders', {}).setdefault(field, {})[view] = dict(
                pairs=counts, both_directed=estimate(match), upper_count=sum(possible),
                inverted_in_both=estimate(lost), joint_baseline_inverted_in_both=estimate(joint_lost))
    (ROOT / 'conflict.json').write_text(json.dumps(out, sort_keys=True, indent=1, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
