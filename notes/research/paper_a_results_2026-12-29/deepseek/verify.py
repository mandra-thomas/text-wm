"""Cross-check the exchange counts using array operations on the public rows."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
with gzip.open(ROOT / 'observations.csv.gz', 'rt', newline='') as stream:
    records = list(csv.DictReader(stream))
metrics = json.loads((ROOT / 'metrics.json').read_bytes())
assert len(records) == 2304 + 7680
assert Counter(r['cohort'] for r in records) == {'initial': 576, 'extension': 1728,
                                               'replication': 7680}
assert all(r['status'] in ('completed', 'truncated') for r in records)
assert all(not r['strict'] and not r['relaxed'] for r in records if r['status'] == 'truncated')
assert all(r['strict'] in ('', '-1', '1') and r['relaxed'] in ('', '-1', '1')
           for r in records)
assert all(r['order'] == '0' for r in records if r['mapping'] == 'bare')
arms = ['bare', 'aligned', 'exchanged']
scores = {}
for name, size, order in [('initial', 8, 0), ('extension', 24, 0), ('original32', 32, 0),
                          ('replication_order0', 64, 0), ('replication_order1', 64, 1)]:
    cohorts = (['replication'] if size == 64 else
               ['initial', 'extension'] if size == 32 else [name])
    rows = [r for r in records if r['cohort'] in cohorts and
            (r['mapping'] == 'bare' or int(r['order']) == order)]
    ids = sorted(set(int(r['house']) for r in rows))
    assert len(ids) == size and len(rows) == size * 72
    assert set(Counter(r['block'] for r in rows).values()) == {72 * {8: 1, 24: 3, 32: 4, 64: 4}[size]}
    for readout in ['score', 'strict', 'relaxed']:
        data = np.full((size, 3, 3, 2, 2, 2), np.nan)
        seen = set()
        for r in rows:
            ix = (ids.index(int(r['house'])), arms.index(r['mapping']),
                  ['18', '10', '2'].index(r['rule']), 'AB'.index(r['first']),
                  'sf'.index(r['question']), 'AB'.index(r['card']))
            assert ix not in seen
            seen.add(ix)
            if readout == 'score':
                data[ix] = float(r['yes_logp']) - float(r['no_logp'])
            elif r[readout]:
                data[ix] = int(r[readout])
        assert np.isfinite(data).sum() == metrics[name][readout]['observed']
        data[:, :, :, :, 1, :] *= -1
        for view in ['individual', 'averaged']:
            z = data if view == 'individual' else data.mean(axis=(3, 4))
            gaps = z[..., 0] - z[..., 1]
            if readout == 'score' and view == 'averaged':
                scores[name] = gaps
            record = metrics[name][readout][view]
            a, b = gaps[:, 1, [0, 2]], gaps[:, 2, [0, 2]]
            direction = np.array([1, -1]).reshape((1, 2) + (1,) * (a.ndim - 2))
            expected = dict(directed=(a > 0) & (b < 0), opposite=(a < 0) & (b > 0),
                            stable_correct=(a * direction > 0) & (b * direction > 0),
                            stable_incorrect=(a * direction < 0) & (b * direction < 0),
                            missing=np.isnan(a + b),
                            tie=np.isfinite(a + b) & ((a == 0) | (b == 0)))
            assert sum(v.sum() for v in expected.values()) == a.size
            assert all(record['switches'].get(k, 0) == v.sum() for k, v in expected.items())
            for label, delta in zip(arms + ['averaged_mappings'],
                                    [gaps[:, i] for i in range(3)] + [gaps[:, 1:].mean(axis=1)]):
                passed = (delta[:, 0] > 0) & (delta[:, 2] < 0)
                assert record['joint'][label].get('pass', 0) == passed.sum()
                assert record['joint'][label].get('missing', 0) == np.isnan(delta[:, 0] + delta[:, 2]).sum()
    gap = scores[name][:, 1] - scores[name][:, 2]
    pref = (gap[:, 0] + gap[:, 2]) / 2
    response = (gap[:, 0] - gap[:, 2]) / 2
    estimates = metrics[name]['score']['averaged']['estimates']
    for key, values in [('midpoint_change', pref), ('response_change', response),
                        ('excess', abs(pref) - abs(response))]:
        assert abs(values.mean() - estimates[key]['estimate']) < 1e-10
    assert estimates['larger_midpoint_count'] == (abs(pref) > abs(response)).sum()
    print(name, 'verified', len(rows), 'prompt observations')
directed = [(scores['replication_order' + k][:, 1, [0, 2]] > 0) &
            (scores['replication_order' + k][:, 2, [0, 2]] < 0) for k in '01']
assert (directed[0] & directed[1]).sum() == metrics['order_pairs']['score_averaged']['directed_to_directed']
print('Verified paired order comparison and all individual and averaged switch tables.')
