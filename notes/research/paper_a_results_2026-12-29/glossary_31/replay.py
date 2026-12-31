"""Reconstruct rankings from released rows. Run with Python 3.10+."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import fmean

out = Path(__file__).resolve().parent


def load(name):
    with gzip.open(out.parent / (name + '.json.gz')) as f:
        return json.load(f)


def save(name, columns, records):
    with (out / (name + '.csv')).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(columns.split())
        writer.writerows(records)


def sign(x):
    return int(x > 0) - int(x < 0)


def summarize(gaps):
    mid = [(a + b) / 2 for a, b in gaps]
    response = [(a - b) / 2 for a, b in gaps]
    margin = [o - abs(m) for o, m in zip(response, mid)]
    joint = sum(a > 0 > b for a, b in gaps)
    assert joint == sum(v > 0 for v in margin)
    return [joint, len(gaps), sum(v == 0 for v in margin),
            *[round(fmean(z), 6) for z in (mid, list(map(abs, mid)), response, margin)]]


# Historical complementary-question scores are stored in millionths of a nat.
cells = defaultdict(dict)
for study, model, h, block, mapping, listing, entry, law, code, pol, s, *_ in load('counts/scores'):
    if (study in ('original', 'glossary_exact') and model in ('gemma', 'qwen')
            and mapping in ('aligned', 'swapped') and law in ('F', 'R')):
        cell = cells[study, model, mapping, h, listing, entry]
        assert (law, code, pol) not in cell
        cell[law, code, pol] = s
assert len(cells) == 768
history = []
for average in ('none', 'listings', 'entries', 'both'):
    groups = defaultdict(lambda: defaultdict(list))
    for (study, model, mapping, h, listing, entry), scores in cells.items():
        if study == 'original' and average in ('entries', 'both'):
            continue
        assert len(scores) == 8
        gaps = []
        for r in ('F', 'R'):
            gaps.append(sum((scores[r, c, 's'] - scores[r, c, 'f']) * mult
                            for c, mult in [('A', 1), ('B', -1)]))
        i = (h, None if average in ('listings', 'both') else listing,
             None if average in ('entries', 'both') else entry)
        groups[model, study, mapping][i].append(gaps)
    for key, g in sorted(groups.items()):
        values = [[fmean(x) / 2_000_000 for x in zip(*v)] for v in g.values()]
        history.append([*key, average, *summarize(values)])
save('historical', 'model study mapping averaged joint n zero_margin M abs_M O margin', history)

# One context has two separate card observations and two counterbalanced choices.
direct = [v for v in load('rule_controls/controls') if v['variant'] == 'forced']
houses = {v['h'] for v in direct}
separate = [v for v in load('behavioral_rules/observations')
            if v['sample'] == 'fresh' and v['model'] == 'gemma' and v['mode'] == 'short'
            and v['precision'] == 'fp32' and v['h'] in houses]
assert len(houses) == 16 and len(direct) == len(separate) == 1280


def index(rows):
    data = defaultdict(dict)
    for v in rows:
        k = tuple(v[t] for t in ['form', 'h', 'l', 'd', 'r', 'm'])
        assert v['kind'] == 'literal' and v['y'] in (-1, 1) and v['x'] not in data[k]
        data[k][v['x']] = v
    assert all(set(z) == {-1, 1} for z in data.values())
    return data


D, S = index(direct), index(separate)
assert len(D) == 640 and D.keys() == S.keys()
matched, comparisons, rankings, switches = [], [], [], []
for fmt in ('table', 'tickets'):
    records = {}
    for key in sorted(k for k in D if k[0] == fmt):
        _, h, l, d, r, m = key
        a, b = S[key][1], S[key][-1]
        gap = a['score'] - b['score']
        choice = sign(D[key][1]['y'] + D[key][-1]['y'])
        reply = sign(a['y'] - b['y'])
        records[h, l, d, r, m] = [choice, reply, sign(gap), gap]
        matched.append([*key, choice, a['y'], b['y'], reply, sign(gap), gap])
    for j, outcome in enumerate(('choice', 'reply', 'score')):
        for group in ('bare', 'agreement', 'conflict'):
            vals = [(v[j], r, m) for (h, l, d, r, m), v in records.items()
                    if ('bare' if not m else 'agreement' if m == r else 'conflict') == group]
            comparisons.append([fmt, outcome, group, len(vals), sum(y == r for y, r, m in vals),
                                sum(y == 0 for y, r, m in vals),
                                sum(y == m for y, r, m in vals) if group != 'bare' else ''])
        pairs = [(v[j], records[h, l, d, r, -1][j])
                 for (h, l, d, r, m), v in records.items() if m == 1]
        assert len(pairs) == 128
        switches.append([fmt, outcome, len(pairs), pairs.count((1, -1)), pairs.count((-1, 1)),
                         sum(a == b != 0 for a, b in pairs), sum(0 in p for p in pairs)])
    for m in (0, 1, -1):
        raw = defaultdict(list)
        for (h, l, d, r, z), v in records.items():
            if m == z and r == 1:
                raw[h].append((v[3], records[h, l, d, -1, z][3]))
        assert len(raw) == 16 and all(len(v) == (4 if m else 2) for v in raw.values())
        for avg in (False, True):
            gaps = ([list(map(fmean, zip(*v))) for v in raw.values()] if avg
                    else [p for v in raw.values() for p in v])
            rankings.append([fmt, m, 'orders' if avg else 'none', *summarize(gaps)])
    rows = [v for v in separate if v['form'] == fmt]
    print(fmt, 'reply and score sign agree', sum(v['y'] == sign(v['score']) for v in rows), len(rows),
          'mean Yes/No mass', round(fmean(v['mass'] for v in rows), 6))
save('contexts', 'format house listing entry rule mapping direct yes_A yes_B replies score_order score_gap', matched)
save('comparisons', 'format outcome condition n correct unresolved named', comparisons)
save('exchanges', 'format outcome n follows_name opposite stable unresolved', switches)
save('separate', 'format mapping averaged joint n zero_margin M abs_M O margin', rankings)

by_listing = defaultdict(list)
for (study, model, mapping, h, listing, entry), scores in cells.items():
    if study == 'glossary_exact':
        gaps = [sum((scores[r, c, 's'] - scores[r, c, 'f']) * mult
                    for c, mult in [('A', 1), ('B', -1)]) / 2_000_000 for r in ('F', 'R')]
        by_listing[model, mapping, listing].append(gaps)
save('listing', 'model mapping listed_first joint n zero_margin M abs_M O margin',
     [[*k, *summarize(v)] for k, v in sorted(by_listing.items())])
for fmt in ('table', 'tickets'):
    mapped = [v for v in direct if v['form'] == fmt and v['m']]
    assert len(mapped) == 512 and all(v['y'] == v['m'] for v in mapped)
    assert sum(v['r'] != v['m'] for v in mapped) == 256
