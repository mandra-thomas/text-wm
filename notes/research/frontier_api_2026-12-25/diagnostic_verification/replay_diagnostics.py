"""Reproduce the independent paired diagnostics from scientific projections."""
from collections import defaultdict
import json
from math import exp
from pathlib import Path
from statistics import median
import numpy as np


def check_invariant(ok, location):
    if not ok:
        raise ValueError("Campaign validation failed at " + location)


def interval(x, indices):
    low, high = x[indices].mean(axis=1).T
    return {'mean_bounds': x.mean(axis=0).tolist(), 'n': 16,
            'outer95': [float(np.sort(low)[124]), float(np.sort(high)[4874])]}


def effects(original, new):
    sample = np.random.default_rng(25122026).integers(16, size=(5000, 16))
    def table(rows):
        items = {(i, t, arm): y for i, t, arm, y in rows}
        check_invariant((len(items) == len(rows) == 128), 'replay_diagnostics line 20')
        def errors(t, arm):
            return np.array([[0, 1] if y is None else [int(y != t)] * 2
                             for i in range(16) for y in [items[i, t, arm]]])
        return errors
    old, fresh = table(original), table(new)
    out = {}
    for t, kind in enumerate(('false_accept', 'false_reject')):
        for arm in ('neutral', 'aware', 'blind', 'swapped'):
            b = fresh(t, arm)
            a = old(t, arm)
            stats = dict(error_count_bounds=b.sum(axis=0).tolist(), rate=interval(b, sample),
                         change_from_original=interval(b - a[:, ::-1], sample))
            if arm != 'neutral':
                current = b - fresh(t, 'neutral')[:, ::-1]
                prior = a - old(t, 'neutral')[:, ::-1]
                stats['minus_exploration'] = interval(current, sample)
                stats['change_in_contrast'] = interval(current - prior[:, ::-1], sample)
            out[kind + '.' + arm] = stats
    return out


def screen(rows):
    check_invariant((len(rows) == 8 and {x[0] for x in rows} == set(range(4))), 'replay_diagnostics line 43')
    counts = [sum(y == truth for _, t, _, y in rows if t == truth) for truth in (0, 1)]
    n = sum(y is not None for *_, y in rows)
    return dict(valid=n, success_correct=counts[1], failure_correct=counts[0],
                passed=n == 8 and min(counts) >= 3 and sum(counts) >= 7)


def score(rows):
    out, pairs = {}, defaultdict(dict)
    for cap in (32, 128):
        group = [r for r in rows if r[0] == cap]
        check_invariant((len(group) == 96), 'replay_diagnostics line 54')
        scores, masses = defaultdict(dict), []
        literal = 0
        for _, family, h, q, status, exact, y, n in group:
            if y is None:
                masses.append(0.)
                continue
            literal += int(exact)
            scores[family][h, q] = y - n
            masses.append(min(1., exp(y) + exp(n)))
            pairs[family, h, q][cap] = y - n
        settled = [sum((h, q) in v and (f, q) in v and v[h, q] - v[f, q] > 1
                       for v in scores.values()) for h, f, q in [('Hs', 'Hf', 's'), ('Hf', 'Hs', 'f')]]
        evidence = sum(all((h, q) in v for h in ('H0','Hn') for q in 'sf') and
                       v['H0','s'] - v['H0','f'] > v['Hn','s'] - v['Hn','f'] for v in scores.values())
        n = sum(map(len, scores.values()))
        out[f'cap_{cap}'] = dict(scheduled=96, exact=n, literal_token_records=literal,
            completed=sum(r[4] == 'completed' for r in group), truncated=sum(r[4] == 'truncated' for r in group),
            median_mass_lower=median(masses), settled_success=settled[0], settled_failure=settled[1],
            use_evidence=evidence, meets_criteria=n == 96 and median(masses) >= .5 and min(*settled, evidence) >= 10)
    diffs = [abs(p[32] - p[128]) for p in pairs.values() if len(p) == 2]
    out['paired'] = dict(n=len(diffs), median_absolute_shift=median(diffs) if diffs else None,
        largest_absolute_shift=max(diffs, default=None),
        sign_disagreements=sum((p[32]>0) != (p[128]>0) for p in pairs.values() if len(p) == 2))
    return out


def behavior(rows):
    check_invariant((len(rows) == 24), 'replay_diagnostics line 82')
    result = dict(scheduled=24, truncated=sum(r[1] == 'truncated' for r in rows),
                  stopped_at_cap=sum(r[2] for r in rows), zero_reasoning=sum(r[3] for r in rows))
    for j, mode in enumerate(('strict', 'recoverable'), 4):
        valid = sum(r[j] is not None for r in rows)
        correct = [sum(r[0] == h and r[j] == (h == 'Hs') for r in rows) for h in ('Hs', 'Hf')]
        missing = sum(r[0] != 'H0' and r[j] is None for r in rows)
        result[mode] = dict(valid=valid, success_correct=correct[0], failure_correct=correct[1],
            settled_accuracy_bounds=[sum(correct)/16, (sum(correct) + missing)/16],
            meets_screen=valid >= 23 and result['truncated'] == 0 and min(correct) >= 7 and sum(correct) >= 15)
    return result


def replay(data):
    result = {'wording': {}, 'measurement': {}}
    for effort, samples in data['wording'].items():
        check_invariant((screen(samples['alf_pilot'])['passed']), 'replay_diagnostics line 98')
        for g in ('explicit', 'outcome'):
            pilot = screen(samples[g + '_pilot'])
            report = {'pilot': pilot, 'gate': {'behavior': pilot['passed'], 'score': False}}
            check_invariant(((g + '_main' in samples) == pilot['passed']), 'replay_diagnostics line 102')
            if pilot['passed']:
                new = samples[g + '_main']
                report.update(effects=effects(samples['alf_1'], new),
                              parsed=sum(r[-1] is not None for r in new))
            result['wording'][effort + '/' + g] = report
    for model, samples in data['measurement'].items():
        scores = score(samples['score'])
        result['measurement'][model] = dict(fresh_scores=scores,
            fresh_predictions=behavior(samples['prediction']),
            fresh_decisions={k:behavior(v) for k,v in samples['decision'].items()},
            gate=dict(score=all(scores[f'cap_{c}']['meets_criteria'] for c in (32, 128)), behavior=False))
    return result


if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    data = json.loads((base / 'observations.json').read_bytes())
    expected = json.loads((base / 'metrics.json').read_bytes())
    if replay(data) != expected:
        raise ValueError('diagnostic replay mismatch')
    print('All eligible wording and measurement diagnostics reproduced.')
