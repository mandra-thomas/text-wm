"""Post-release sensitivity only. Refit the complete model on source blocks."""
from collections import defaultdict
import numpy as np
from .transfer import BASES, MAIN, check, digest, families, fit_array, pairs, predict, source_blocks, source_folds
from .evaluate import observations, weights


def draw_source(rng, fs):
    # Preserve counts of reciprocal dyads and block sizes, sampling whole unordered pairs.
    strata = defaultdict(list)
    for members in source_blocks(fs):
        matched = list(pairs([fs[j] for j in members]))
        strata[(len(members), len(matched))].append((members, matched))
    ix, slots = [], []
    for blocks in strata.values():
        for j in rng.integers(len(blocks), size=len(blocks)):
            block, matched = blocks[j]
            slots.extend((len(ix)+a, len(ix)+b) for a,b in matched)
            ix.extend(block)
    return np.asarray(ix), slots


def draw_target(rng, target):
    blocks = defaultdict(list)
    for j, r in enumerate(target['rows']):
        blocks[r['family']].append(j)
    names = sorted(blocks)
    indices, rows = [], []
    for i, donor in enumerate(rng.choice(names, len(names), replace=True)):
        for j in blocks[donor]:
            indices.append(j)
            rows.append(dict(target['rows'][j], family=str(i)))
    return rows, indices


def refit(d, fitted, target, lock, y, prediction_sha, named_sha, comparator, draws=2000, seed=24122027):
    """Never call before the independent evaluator release and fixed-comparator lock."""
    check(digest(d) == fitted['training_sha256'] and digest(fitted) == lock['fit_sha256']
          and comparator in BASES and type(draws) is int and draws > 0, 'invalid bootstrap inputs')
    if lock['split'] == 'joint-evaluation':
        check(comparator == lock['policy']['comparator'], 'comparator differs from predeclared policy')
    observed = observations(lock, target, y, prediction_sha, named_sha)
    by_key = {(r['pair_id'], r['goal']):r for r in observed}
    x, fs = np.asarray(d['scores'], float), families('dev')
    rng = np.random.default_rng(seed)
    expected = {r['cell'] for r in observed if not r['equal'] and
                all(k in r['predictions'] for k in BASES)}
    estimates = []
    fit_fail = support_fail = 0
    for _ in range(draws):
        ix, dyads = draw_source(rng, fs)
        rows, orig = draw_target(rng, target)
        try:
            # Copies of one source family always stay together in residual cross-fitting.
            model = fit_array(x[ix], fs, source_folds(fs)[ix], dyads)
            new, _ = predict(model, rows)
        except (ValueError, np.linalg.LinAlgError):
            fit_fail += 1
            continue
        retained, gain = [], []
        for j, p in enumerate(new):
            ref = by_key[p['pair_id'], p['goal']]
            if ref['cell'] not in expected or not all(k in p['probabilities'] for k in BASES):
                continue
            # Recover exact coin-specific observed A choice only inside this evaluator.
            actual_A = ref['predictions'][MAIN]['observed_A']
            actual = np.array([actual_A == 1., actual_A > 0.])
            r = rows[j % len(orig)]
            best_A = r['prior'][0]+r['k'][0] > r['prior'][1]+r['k'][1]
            good = np.asarray(p['neutral']) == best_A
            def loss(name):
                return np.mean(good * (np.asarray(p['probabilities'][name])-actual)**2)
            gain.append(loss(comparator)-loss(MAIN))
            retained.append(dict(ref, family=r['family']))
        if retained and {r['cell'] for r in retained} == expected:
            w, _ = weights(retained)
            estimates.append(float(w @ np.asarray(gain)))
        else:
            support_fail += 1
    return dict(valid=len(estimates), fit_failures=fit_fail, support_failures=support_fail,
                draws=draws, seed=seed, comparator=comparator,
                interval=np.quantile(estimates, [.025, .975]).tolist()
                if draws >= 2000 and len(estimates) >= .95*draws and np.std(estimates) > 1e-14
                else None)
