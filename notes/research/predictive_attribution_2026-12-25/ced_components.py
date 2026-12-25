"""Post hoc diagnostic of locked forecasts. No fitting or raw mixed-archive access."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

COMMIT = '217ac6eb306670eb0e5d4e8e489c64217c906ca2'
RESULTS = 'notes/research/ced_craft_2026-12-24/results/'
TEST_HASH = 'b97817f3b585bac7fd4ba6d5f20396a4cb22e3a17f84b8484399402dbf2529f3'
B, SEED = 4000, 2026122404
METHODS = ('mean', 'structure', 'donor_geometry')


def require(cond, error):
    if not cond:
        raise ValueError(error)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def pinned_panel(panels, role, pin):
    require(role in ('current', 'outcomes'), 'only projected evaluation files')
    raw = (panels/role/'panel.json').read_bytes()
    require(sha(raw) == pin, 'panel digest before decoding')
    doc = json.loads(raw)
    require(doc['role'] == role and doc['synthetic'] is False, 'not empirical')
    return doc


def release(repo, panels):
    hashes = {}
    def get(name):
        raw = subprocess.check_output(['git', '-C', str(repo), 'show', COMMIT+':'+RESULTS+name])
        hashes[name] = sha(raw)
        return json.loads(raw)
    pins = get('input_pins.json')['pins']
    record = get('custody/04_outcome_release.json')
    ref = get('analysis/metrics.json')
    require(record['prior_commitments'] == ref['pins'] and
            pins['outcomes'] == record['outcome_sha256'] == ref['outcome_sha256'], 'custody drift')
    locks, prior = {}, {}
    for stage in ('blind', 'neutral', 'current'):
        path = 'locks/'+stage+'.json'
        lock = get(path)
        require(hashes[path] == record['prior_commitments'][stage] and lock['prior_pins'] == prior and
                lock['view_sha256'] == pins[stage] and lock['fit_sha256'] == pins['fit'] and
                lock['phase'] == stage and lock['synthetic'] is False, 'wrong lock')
        locks[stage] = lock
        prior[stage] = hashes[path]
    current = pinned_panel(panels, 'current', pins['current'])
    rows = current['rows']
    games = sorted({r['game'] for r in rows})
    require(len(rows) == 552 and len(games) == 81 and
            sha(('\n'.join(games)+'\n').encode()) == TEST_HASH and
            not any(int(sha(('CED-2026-12-22|'+g).encode())[:8], 16) % 2 for g in games), 'roster')
    ids = [r['id'] for r in rows]
    require(len(set(ids)) == len(ids) and all(lock['ids'] == ids and lock['split']['evaluation'] == games
            for lock in locks.values()), 'ordered lock roster')
    y = pinned_panel(panels, 'outcomes', pins['outcomes'])
    require([r['id'] for r in y['rows']] == ids and y['identity'] == current['identity'] == ref['identity'],
            'outcome alignment')
    for r, label in zip(rows, y['rows'], strict=True):
        rec = label['outcome']
        require(len(set(r['actions'])) == 5 and len(rec['regret']) == 5 and
                [1+a-rec['before'] for a in rec['after']] == rec['regret'], 'regret identity')
        r['cost'] = rec['regret']
    return rows, locks, ref, dict(commit=COMMIT, results_sha256=hashes, panel_pins=pins,
                                evaluation_roster_sha256=TEST_HASH)


def ratio(n, d):
    return np.divide(n, d, out=np.full(np.shape(d), np.nan), where=d > 0)


def interval(x, draws, support):
    good = draws[np.isfinite(draws)]
    reason = None
    if not np.isfinite(x):
        reason = 'undefined'
    elif support < 5:
        reason = 'under five supporting games (per class for direction and AUC)'
    elif len(good) < .95*len(draws):
        reason = 'fewer than 95% valid draws'
    elif np.ptp(good) < 1e-13:
        reason = 'constant'
    return dict(estimate=float(x) if np.isfinite(x) else None, support=int(support),
                invalid=len(draws)-len(good), suppressed=reason,
                interval=None if reason else np.quantile(good, [.025, .975]).tolist())


class Population:
    """Sample a game uniformly, then one menu uniformly, then condition."""
    def __init__(self, games):
        names, self.i, counts = np.unique(games, return_inverse=True, return_counts=True)
        self.n = len(names)
        self.w = 1./counts[self.i]
        self.all = np.ones(len(games), bool)
        ids = np.random.default_rng(SEED).integers(self.n, size=(B, self.n))
        self.draws = np.zeros((B, self.n))
        np.add.at(self.draws, (np.arange(B)[:, None], ids), 1)

    def bygame(self, x):
        return np.bincount(self.i, weights=self.w*x, minlength=self.n)

    def mean(self, x, mask=None, classes=None):
        mask = self.all if mask is None else mask
        num, den = self.bygame(x*mask), self.bygame(mask)
        support = (den > 0).sum()
        if classes is not None:
            support = min((self.bygame(mask & (classes == v)) > 0).sum() for v in (True, False))
        return interval(ratio(num.sum(), den.sum()), ratio(self.draws@num, self.draws@den), support)

    def stratum_contribution(self, values, members):
        """Keep the full population in the denominator, guard on event-bearing games."""
        weighted = self.bygame(values*members)
        support = (self.bygame(members)>0).sum()
        return interval(weighted.sum()/self.n, (self.draws@weighted)/self.n, support)

    def auc(self, x, y, mask, baseline=None):
        pos, neg = mask & y, mask & ~y
        a, b = self.bygame(pos), self.bygame(neg)
        diff = x[pos, None]-x[None, neg]
        credit = (diff > 0)+.5*(diff == 0)
        if baseline is not None:
            other = baseline[pos,None]-baseline[None,neg]
            credit -= (other > 0)+.5*(other == 0)
        wins = credit*self.w[pos, None]*self.w[None, neg]
        matrix = np.zeros((self.n, self.n))
        np.add.at(matrix, (self.i[pos, None], self.i[None, neg]), wins)
        numer = np.einsum('ij,ij->i', self.draws@matrix, self.draws)
        return interval(ratio(matrix.sum(), a.sum()*b.sum()),
                        ratio(numer, (self.draws@a)*(self.draws@b)), min((a>0).sum(), (b>0).sum()))


def diagnostic(pop, switch, delta, predictions):
    require(not np.any(delta[~switch]), 'nonzero cost without switch')
    require(set(np.unique(delta)) <= {-1, 0, 1}, 'non-unit severity needs separate analysis')
    hurt, help_ = delta > 0, delta < 0
    changed = hurt | help_
    masks = dict(same_action=~switch, tie_switch=switch & ~changed, worse=hurt, better=help_)
    facts = dict(n_menus=len(delta), switches=int(switch.sum()), n_direction=int(changed.sum()),
                 switch_rate=pop.mean(switch), conditional_cost=pop.mean(delta, switch),
                 cost=pop.mean(delta), nonzero_given_switch=pop.mean(changed, switch),
                 worse_given_nonzero=pop.mean(hurt, changed, hurt), strata={})
    for k, mask in masks.items():
        facts['strata'][k] = dict(count=int(mask.sum()), games=int((pop.bygame(mask)>0).sum()),
                                  mass=pop.stratum_contribution(pop.all, mask))
    if switch.any():
        require(np.isclose(facts['cost']['estimate'], facts['switch_rate']['estimate']*
                           facts['conditional_cost']['estimate']), 'switch factorization')
    scores = {}
    losses, rankings = {}, {}
    for name, p in predictions.items():
        sw, worse, better = p['switch'], p['worse'], p['better']
        require(np.all(worse+better > 0), 'direction undefined')
        sign = worse/(worse+better)
        rankings[name] = dict(switch=(sw,switch,pop.all), direction=(sign,hurt,changed),
                              change_given_switch=(worse+better,changed,switch))
        losses[name] = dict(switch_brier=(sw-switch)**2, direction_brier=(sign-hurt)**2,
                            cost_mse=(p['cost']-delta)**2)
        scores[name] = dict(
                            mean_switch_forecast=pop.mean(sw),
                            n_direction_mass_above_switch=int(((worse+better)-sw > 1e-12).sum()),
                            n_direction_mass_above_one=int(((worse+better) > 1+1e-12).sum()))
    for name, row in scores.items():
        for task, (x, y, mask) in rankings[name].items():
            row[task+'_auc'] = pop.auc(x, y, mask)
            if name=='donor_geometry':
                row[task+'_auc_minus_structure'] = pop.auc(x, y, mask, rankings['structure'][task][0])
        for metric, loss in losses[name].items():
            direction = metric == 'direction_brier'
            def score(x):
                return pop.mean(x, changed, hurt) if direction else pop.mean(x)
            row[metric] = score(loss)
            for other in ('mean', 'structure'):
                if other != name:
                    row[metric+'_minus_'+other] = score(loss-losses[other][metric])
        row['cost_mse_contributions'] = {}
        for label, base in [('zero', delta**2), ('structure', losses['structure']['cost_mse'])]:
            excess = losses[name]['cost_mse']-base
            parts = {k:pop.stratum_contribution(excess, mask) for k,mask in masks.items()}
            parts['all'] = pop.mean(excess)
            require(np.isclose(sum(parts[k]['estimate'] for k in masks), parts['all']['estimate']), 'MSE sum')
            row['cost_mse_contributions'][label] = parts
    return dict(observed=facts, diagnostics=scores)


def run(repo, panels):
    rows, locks, ref, provenance = release(repo, panels)
    pop = Population([r['game'] for r in rows])
    costs = np.array([r['cost'] for r in rows])
    require(set(costs.ravel()) == {0,1}, 'unexpected severity')
    result = dict(inputs=provenance, draws=B, seed=SEED, games=pop.n,
                  regret_histogram=np.bincount(costs.ravel()).tolist(), models={})
    for model, original in ref['models'].items():
        results = result['models'][model] = {}
        tau = original['tau']
        require(all(lock['models'][model]['tau'] == tau for lock in locks.values()), 'threshold mismatch')
        for key, metrics in original['prediction'].items():
            a,b = key.split('-')
            def action(k):
                return np.array([next((j for j,v in enumerate(r['scores'][model][k]) if v>tau[k]),0) for r in rows])
            j,k = action(a),action(b)
            idx = np.arange(len(rows))
            y = costs[idx,j]-costs[idx,k]
            targets = locks[b]['models'][model]['forecasts'][key]['targets']
            predictions = {m:{t:np.asarray(targets[t]['estimates'][m]) for t in
                                ('switch','cost','worse','better')} for m in METHODS}
            d = results[key] = diagnostic(pop, j!=k, y, predictions)
            for method in METHODS:
                for target, loss in (('switch','brier'),('cost','mse')):
                    orig = metrics[target]['methods'][method][loss]['estimate']
                    require(abs(d['diagnostics'][method][target+'_'+loss]['estimate']-orig)<1e-12,
                            'failed original metric anchor')
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('repo', type=Path)
    ap.add_argument('panels', type=Path)
    ap.add_argument('out', type=Path)
    args = ap.parse_args()
    args.out.write_text(json.dumps(run(args.repo,args.panels), indent=2, allow_nan=False)+'\n')
