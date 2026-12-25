"""Check the public tables with the Python standard library and assertions enabled."""
import collections
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")


def rows(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f, delimiter='\t' if name.endswith('.tsv') else ','))


def check_house():
    cube = collections.Counter()
    for r in rows('house/cube.csv'):
        cube[tuple(list(r.values())[:5])] += int(r['n'])
    assert len(cube) == 420 and set(cube.values()) == {96}
    moved = {}
    for r in rows('house/order.csv'):
        if r['pol'] != 'both':
            assert sum(int(r[k]) for k in ('up', 'down', 'flat')) == 96
            assert sum(int(r[k]) for k in ('weak_only', 'both', 'offset_only')) == int(r['responsive_wrong'])
        if (r['h'], r['level'], r['pol'], float(r['eps'])) == ('H0', '2', 'avg', .001):
            moved[r['model']] = int(r['responsive_wrong'])
    assert len(moved) == 7
    assert {m for m, n in moved.items() if n == 96} == {'gemma4-31b-it', 'qwen3.8-27b'}
    gain = {}
    for r in rows('house/utility.csv'):
        total = sum(float(r[k]) for k in ('order_loss', 'common_loss', 'threshold_loss', 'strict'))
        assert abs(total - float(r['oracle'])) < 1e-10
        if (r['h'], r['level'], r['pol'], r['b']) == ('H0', '-2', 'avg', '0.5'):
            gain[r['model']] = float(r['best']) - float(r['blind'])
    assert gain.keys() == moved.keys()
    assert {m for m, v in gain.items() if v > 1e-10} == {'mistral-7b-v0.3'}
    holm = rows('house/holm.csv')
    assert len(holm) == 39 and sum(r['reject'] == 'True' for r in holm if r['test'].startswith('P1')) == 6
    rec = rows('house/reconciliation.csv')
    assert len(rec) == 84 and sum(int(r['changed']) for r in rec) == 28
    assert sum(abs(float(r['U']) - float(r['float_u'])) > 1e-10 for r in rec) == 11
    return set(moved)


def check_coverage(models):
    matrix = rows('coverage/matrix.tsv')
    claims = {r['claim']: r for r in matrix}
    assert len(matrix) == len(claims) == 78
    for r in matrix:
        assert set(r) == models | {'axis', 'claim', 'proposition'}
        assert all(r[m] in set('PCIEFMU') for m in models)
    for r in rows('coverage/common_support.tsv'):
        codes = {m: {claims[k][m] for k in r['claims'].split()} for m in models}
        for key, allowed in [('admissible', set('PCIE')), ('all_positive', {'P'})]:
            actual = {m for m in models if codes[m] <= allowed}
            assert actual == set(r[key].split()) - {'none'}, r['comparison']
    for r in rows('coverage/reply_neutral.tsv'):
        assert math.isclose(float(r['match_neutral']) - float(r['other_neutral']), float(r['match_other']))
    for r in rows('coverage/generation_bounds.tsv'):
        diff = int(r['arm_success']) - int(r['reference_success'])
        n = int(r['rows_per_arm'])
        assert math.isclose((diff - int(r['reference_unresolved'])) / n, float(r['worst_low']))
        assert math.isclose((diff + int(r['arm_unresolved'])) / n, float(r['worst_high']))
    counts = [len(rows('cancel/' + p + 'results.csv')) for p in ('', 'failure_', 'omission_')]
    assert counts == [363, 90, 12]


def check_crafting():
    results = json.loads((ROOT / 'craft/results.json').read_text())
    assert len(results) == 4
    for model, data in results.items():
        assert data['AB_open']['totals']['n'] == 180
        ab, an, nb = [data[x + '_episode']['totals'] for x in ('AB', 'AN', 'NB')]
        for k in ('spent', 'argmax_gap'):
            assert ab[k] == an[k] + nb[k], (model, k)
    effects = {}
    for r in rows('cross/effects.csv'):
        low, high = float(r['lo']), float(r['hi'])
        assert low <= high + 1e-12
        if r['panel'] == 'primary' and r['metric'] == 'cutoff_B':
            effects[r['model']] = low, high
    assert effects.keys() == results.keys()
    assert math.isclose(effects['qwen3.5-9b'][0] - effects['qwen3-8b'][1], .85)
    opening = rows('cross/opening_comparison.csv')
    assert len(opening) == 208 and all(bool(r['cover']) == (r['method'] == 'transport') for r in opening)
    episode = rows('cross/episode_forecasts.csv')
    assert len(episode) == 80 and {r['model'] for r in episode} == set(results)


if __name__ == '__main__':
    check_coverage(check_house())
    check_crafting()
    print('Verified house decisions, qualification intersections, cancellation counts and crafting comparisons.')
