"""Independent retrospective LS payoff and evidence analysis of fixed archived scores.

Run with Python 3.11+ and NumPy, without -O. No repository access required.
"""
import csv
import gzip
import math
from collections import defaultdict
from decimal import Decimal
from itertools import product
import numpy as np
from pair import BASE, pair

SCALE = 2_000_000  # half-micro-nat score units
FREQ = {'-2': (2, 18), '-1': (5, 15), '0': (10, 10), '1': (15, 5), '2': (18, 2), 'v': (10, 10)}
HIST = {'H0': (1,1), 'Hn': (3,10), 'Hf': (0,1), 'Hs': (1,0)}


def write(name, records):
    with (BASE / (name+'.csv')).open('w', newline='') as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def reference(level, hist):
    # Given the history, columns are cue A/B, rows success/failure.
    a, b = FREQ[level]
    present, empty = HIST[hist]
    success = np.array([a, 20-a]) * present
    failure = np.array([b, 20-b]) * empty
    n = sum(success + failure)
    weights = success - failure  # denominator 2n with u=1/2
    assert weights.sum() == (present-empty)*20
    prob = success/(success + failure)
    cue_mass = (success + failure)/n
    exact = math.log(a*(20-b)/((20-a)*b)) if present*empty else 0
    result = dict(alpha=a/20, beta=b/20, cue_A=cue_mass[0], posterior_A=prob[0], posterior_B=prob[1],
                  exact_delta=exact, blind=max(0.5, present/(present+empty)), oracle=cue_mass @ np.maximum(.5, prob))
    if not (weights > 0).any() or not (weights < 0).any():
        result['oracle'] = result['blind']
    return weights, 2*n, result


def general_check():
    # Compare posterior-based decisions with direct utility over states, conditional on history.
    rng = np.random.default_rng(913)
    for likelihood in [(1, 1), (.3, 1), (0, 1), (1, 0), (.81, .34)]:
        n = 97
        prior, alpha, beta, u = rng.uniform(.01, .99, (4, n))
        action = rng.uniform(0, 1, (n, 2))
        holds = prior * likelihood[0]
        empty = (1-prior) * likelihood[1]
        p = holds / (holds + empty)
        hit = p[:,None] * np.column_stack((alpha, 1-alpha))
        miss = (1-p[:,None]) * np.column_stack((beta, 1-beta))
        marginal = hit+miss
        posterior = hit/marginal
        form = u + (marginal*(posterior-u[:,None])*action).sum(axis=1)
        direct = np.zeros(n)
        for present, cue in product((0,1), repeat=2):
            cue_a = alpha if present else beta
            likelihood_cue = cue_a if cue == 0 else 1-cue_a
            utility = action[:,cue]*present + (1-action[:,cue])*u
            direct += (holds if present else empty)*likelihood_cue*utility
        np.testing.assert_allclose(form, direct/(holds+empty), atol=2e-15, rtol=0)


def extrema(scores, weights, denominator):
    # Rows = independently equiprobable panels, e.g. one family and one regime.
    # First method: signed empirical CDF, accumulating each distinct score once.
    flat = scores.ravel()
    w = np.broadcast_to(weights, scores.shape).ravel()
    unique, group = np.unique(flat, return_inverse=True)
    blocks = np.zeros(len(unique), dtype=np.int64)
    np.add.at(blocks, group, w)
    prefix = np.r_[0, np.cumsum(blocks)]
    increasing, decreasing = prefix[-1]-prefix, prefix
    # Second method: direct attempts at every strict upper threshold and its complement.
    # Naive comparisons do not use ranks, searchsorted, counts or score grouping.
    candidates = np.r_[unique[0]-1, unique]
    directly_up = (flat[None,:] > candidates[:,None]) @ w
    directly_down = (flat[None,:] <= candidates[:,None]) @ w
    assert np.array_equal(increasing, directly_up) and np.array_equal(decreasing, directly_down)
    denom = denominator * len(scores)
    out = dict(zero=.5 + w[flat > 0].sum()/denom, up=.5 + increasing.max()/denom,
               down=.5 + decreasing.max()/denom)
    for name, curve in [('up', increasing), ('down', decreasing)]:
        best = np.flatnonzero(curve == curve.max())
        k = best[0]
        out[name+'_t'] = '-inf' if k == 0 else ('inf' if k == len(unique) else unique[k-1]/SCALE)
        out[name+'_ties'] = len(best)
    return out


def basic(key, scores):
    model, arm, level, hist, direction = key
    result = dict(model=model, arm=arm, level=level, hist=hist, direction=direction)
    delta = scores[:,0] - scores[:,1]
    zero = scores > 0
    result.update(delta=delta.mean()/SCALE, midpoint=scores.mean()/SCALE,
                  A_higher=sum(delta > 0), B_higher=sum(delta < 0), tied=sum(delta == 0),
                  within_2_micro=sum(abs(delta) <= 4), near_zero=int((abs(scores) <= 2).sum()),
                  attempt_A=zero[:,0].mean(), attempt_B=zero[:,1].mean(),
                  switch=(zero[:,0] != zero[:,1]).mean())
    return result


def evaluate(key, scores):
    row = basic(key, scores)
    weights, den, terms = reference(row['level'], row['hist'])
    row.update(terms)
    row.update(extrema(scores, weights, den))
    row['correct'] = row['A_higher'] if row['exact_delta'] > 0 else row['B_higher'] if row['exact_delta'] < 0 else ''
    if row['hist'] == 'H0':
        direct = .5+(row['alpha']-.5)/2*(row['attempt_A']-row['attempt_B'])
        assert abs(direct-row['zero']) < 1e-14
        if row['level'] == '-2':
            # Explicit unweighted one-sided CDF distances, including both constant policies.
            grid = np.unique(scores)
            a, b = [np.searchsorted(np.sort(x), grid, side='right') for x in scores.T]
            for name, gap in [('up', a-b), ('down', b-a)]:
                assert abs(row[name]-(.5+.2*gap.max()/len(scores))) < 1e-14
    advantage = row['oracle'] - row['blind']
    for rule in ('zero', 'up', 'down'):
        assert row[rule] <= row['oracle']+1e-14
        row[rule+'_regret'] = max(0, row['oracle'] - row[rule])
        row[rule+'_recovery'] = (row[rule]-row['blind'])/advantage if advantage > 0 else ''
    return row


def load_cells():
    cells, mass = defaultdict(list), defaultdict(list)
    with (BASE/'families.csv').open() as file, gzip.open(BASE/'inputs.csv.gz', 'rt') as inputs:
        for row, raw in zip(csv.DictReader(file), csv.DictReader(inputs), strict=True):
            cell = tuple(row[k] for k in ('model', 'arm', 'level', 'hist'))
            assert all(raw[k] == row[k] for k in ('model', 'item', 'arm', 'level', 'hist'))
            for direction in ('S', 's', 'f'):
                key = (*cell, direction)
                assert len(cells[key]) == int(row['item'])
                cells[key].append([int(Decimal(row[direction+x])*SCALE) for x in 'AB'])
                if direction != 'S':
                    for cue in 'AB':
                        value = sum(math.exp(int(raw[direction+cue+'_'+t])/1e6) for t in ('yes', 'no'))
                        assert 0 < value <= 1.000003
                        mass[(*key, cue)].append(value)
    assert len(cells) == 7*60*3 and all(len(x) == 96 for x in cells.values())
    table = []
    for (model, arm, level, hist, direction, cue), items in mass.items():
        table.append(dict(model=model, arm=arm, level=level, hist=hist, direction=direction, cue=cue,
                          n=len(items), minimum=min(items), median=np.median(items), mean=np.mean(items),
                          maximum=max(items), below_half=sum(x < .5 for x in items)))
    write('mass', table)
    return {k: np.asarray(v, dtype=np.int64) for k, v in cells.items()}


def geometry(values, cells):
    summaries, interactions, pooled = [], [], []
    for (model,arm,level,hist,direction), plus in values.items():
        if level not in ('2','1'):
            continue
        key = (model,arm,level,hist,direction)
        reverse = (model,arm,'-'+level,hist,direction)
        minus = values[reverse]
        base = dict(model=model,arm=arm,strength=level,hist=hist,direction=direction)
        matrix = np.stack([cells[key], cells[reverse]])
        pos, neg = matrix[:,:,0]-matrix[:,:,1]
        even = (pos+neg)/2
        odd = (pos-neg)/2
        assert np.array_equal(even-odd,neg)
        random = values[model,arm,'0',hist,direction]['delta']
        summaries.append(dict(**base, delta_plus=plus['delta'], delta_minus=minus['delta'],
                              B=even.mean()/SCALE,E=odd.mean()/SCALE,delta_random=random,
                              curvature=even.mean()/SCALE-random,positive_response=sum(odd>0),
                              M_plus=plus['midpoint'],M_minus=minus['midpoint']))
        for rule in ('zero','up','down'):
            goal_pos = values[model,'goal',level,hist,direction][rule]
            goal_neg = values[model,'goal','-'+level,hist,direction][rule]
            penalty = plus[rule]-minus[rule]
            interactions.append(dict(**base,rule=rule,positive=plus[rule],reversed=minus[rule],D=penalty,
                                     goal_positive=goal_pos,goal_reversed=goal_neg,
                                     I=goal_pos-goal_neg-penalty if arm!='goal' else ''))
        if level == '2':
            regimes = [['-2','2'],['-2','0','2']]
            if arm != 'card':
                regimes.append(['-2','-1','0','1','2'])
            for laws in regimes:
                scores = np.concatenate([cells[model,arm,r,hist,direction] for r in laws])
                refs = [reference(r,hist) for r in laws]
                weights = np.repeat(np.stack([r[0] for r in refs]),96,axis=0)
                assert len(set(r[1] for r in refs)) == 1
                res = extrema(scores,weights,refs[0][1])
                blind = refs[0][2]['blind']
                oracle = np.mean([r[2]['oracle'] for r in refs])
                pooled.append(dict(model=model,arm=arm,laws='/'.join(laws),hist=hist,direction=direction,
                                   blind=blind,oracle=oracle,**res,
                                   orientation_selected=max(res['up'],res['down'])))
    write('geometry',summaries)
    write('penalties',interactions)
    write('shared',pooled)


def main():
    general_check()
    pair()
    cells = load_cells()
    values = {k:evaluate(k, scores) for k,scores in cells.items() if k[2] != 'm'}
    write('values',list(values.values()))
    write('unstated',[basic(k,scores) for k,scores in cells.items() if k[2] == 'm'])
    geometry(values,cells)
    rounded = []
    for key, row in values.items():
        for places in (6,4,3):
            unit = SCALE // 10**places
            scores = np.rint(cells[key]/unit).astype(np.int64)*unit
            alt = evaluate(key,scores)
            rounded.append(dict(decimal_places=places,**{k:alt[k] for k in
                ('model','arm','level','hist','direction','zero','up','down','correct','tied','switch')}))
    write('rounded', rounded)


if __name__ == '__main__':
    main()
