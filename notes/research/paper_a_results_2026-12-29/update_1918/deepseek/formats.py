"""Paired interval analysis of coded table and ticket observations."""
from collections import Counter, defaultdict
from itertools import product
from math import inf
import numpy as np

weights = np.random.default_rng(291529).multinomial(16, [1 / 16] * 16, 10000)


def summarize(rows):
    # Lower and upper possible event totals or signed differences, then denominator.
    z = np.zeros((16, 3), dtype=int)
    for block, (lower, upper) in rows:
        z[block] += [lower, upper, 1]
    a, b, n = map(int, z.sum(0))
    result = dict(n=n, lower=a, upper=b, blocks=int((z[:, 2] > 0).sum()))
    if n:
        lo, hi, k = (weights @ z).T
        u, v, d = (z.sum(0) - z).T
        result.update(bounds=[a/n, b/n], undefined=int((k == 0).sum()),
                      interval=[float(np.quantile(lo[k>0]/k[k>0], .025)),
                                float(np.quantile(hi[k>0]/k[k>0], .975))],
                      omitted=[[int(i)/int(m), int(j)/int(m)] if m else None
                               for i, j, m in zip(u, v, d)])
    return result


def minus(a, b):
    return a[0] - b[1], a[1] - b[0]


def known(x):
    return int(x), int(x)


def classify(pair, sign):
    # Each score is an interval. Unresolved includes overlapping censored bounds.
    lo, hi = minus(*pair[::sign])
    return 'correct' if lo > 0 else 'incorrect' if hi < 0 else 'tie' if lo == hi == 0 else 'unknown'


def event(category, target):
    return (0, 1) if category == 'unknown' else known(category == target)


def analyze(rows):
    data = {}
    coverage, counts = defaultdict(Counter), defaultdict(Counter)
    values = defaultdict(list)
    for x in rows:
        f, h, t, l, e, arm, c = (x[k] for k in ('form','house','rule','first','entry','arm','cue'))
        key = f,h,t,l,e,arm,c
        assert key not in data and t in (2, 18) and h in range(64)
        yes = x['answer']
        assert yes in (0, 1, None)
        coverage[f][x['status']] += 1
        coverage[f]['scored' if x['score'] is not None else 'unscored'] += 1
        coverage[f]['literal' if yes is not None else 'unavailable'] += 1
        score = ((x['score'],)*2 if x['score'] is not None else
                 (x.get('lower') if x.get('lower') is not None else -inf,
                  x.get('upper') if x.get('upper') is not None else inf))
        assert score[0] <= score[1]
        data[key] = dict(score=score, reply=(yes,yes) if yes is not None else (0,1))
    houses = sorted({k[1] for k in data})
    assert len(data) == len(houses)*80 and len(houses) in (16,32,64)
    for h,t,l in product(houses, (18,2), 'AB'):
        sign = 1 if t == 18 else -1
        def add(tag, x):
            values[tag].append((h//4, x))
        def result(f, field, e, cond):
            arm = 'bare' if cond == 'bare' else 'aligned' if (cond == 'agreement') == (t == 18) else 'exchanged'
            pair = [data[f,h,t,l,e,arm,c][field] for c in 'AB']
            state = classify(pair, sign)
            tag = f+'/'+field+'/'+cond
            counts[tag][state] += 1
            add(tag+'/correct',event(state,'correct'))
            if field == 'reply':
                if state == 'tie':
                    counts[tag+'/ties']['yes_yes' if pair[0][0] else 'no_no'] += 1
                for y, truth in zip(pair, (int(t == 18),int(t == 2))):
                    add(tag+'/accuracy',known(y[0] == truth) if y[0] == y[1] else (0,1))
            return state
        bare = {(f,field):result(f,field,'none','bare')
                for f,field in product(('table','tickets'),('score','reply'))}
        for e in 'AB':
            changes = {}
            for field in ('score','reply'):
                matched = all(bare[f,field]=='correct' for f in ('table','tickets'))
                inversions, switches = {}, {}
                for f in ('table','tickets'):
                    a, c = [result(f,field,e,cond) for cond in ('agreement','conflict')]
                    tag = f+'/'+field
                    add(tag+'/agreement_minus_conflict',minus(event(a,'correct'), event(c,'correct')))
                    if bare[f,field] == 'correct':
                        counts[tag+'/initially_correct'][c] += 1
                        for state in ('correct','incorrect','tie'):
                            add(tag+'/initially_correct/'+state,event(c,state))
                        if matched:
                            inversions[f] = event(c,'incorrect')
                            counts[tag+'/matched'][c] += 1
                            add(tag+'/matched_inversion',inversions[f])
                    # In either rule, following the name is correct in agreement and wrong in conflict.
                    switches[f] = tuple(i*j for i,j in zip(event(a,'correct'), event(c,'incorrect')))
                    add(tag+'/directed',switches[f])
                    k = ('tie' if 'tie' in (a,c) else 'unknown' if 'unknown' in (a,c) else
                         'stable_'+a if a == c else 'directed' if a == 'correct' else 'reverse')
                    counts[tag+'/exchange'][k] += 1
                if matched:
                    add(field+'/matched_inversion_change', minus(inversions['tickets'],inversions['table']))
                changes[field] = minus(switches['tickets'],switches['table'])
                add(field+'/ticket_minus_table',changes[field])
            add('interaction',minus(changes['reply'],changes['score']))
    for field in ('score','reply'):
        values.setdefault(field+'/matched_inversion_change',[])
    return dict(coverage=coverage, counts=counts, estimates={k:summarize(v) for k,v in values.items()})
