"""Replay released DS-CL trajectories and bound missing first-divergence forks."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from wf.research.ds_pa.closed_loop_depdag import build_specs, topdown_chain_candidates
from wf.research.ds_pa.dep_env import EnvState

LINES = ('aware', 'swapped', 'neutral', 'blind')
COMPARISONS = (('aware', 'neutral'), ('swapped', 'neutral'), ('neutral', 'blind'),
               ('aware', 'blind'), ('swapped', 'blind'))
SOURCE = 'a240f399'
BUDGETS = {2: 14, 3: 22, 4: 32}


def require(test, message):
    if not test:
        raise ValueError(message)


def cost(state, action):
    after = state.copy()
    after.step(action)
    return 1 + after.cost_to_go() - state.cost_to_go()


def select(values, threshold):
    return next((i for i, x in enumerate(values) if np.isfinite(x) and x > threshold), 0)


def source_records(root, model):
    manifest = dict((p.removeprefix('./'), h) for h, p in
                    (line.split() for line in (root/'SHA256SUMS.txt').read_text().splitlines()))
    rows, thresholds, pins = defaultdict(dict), None, {}
    for path in sorted((root/model).glob('episodes_shard*.jsonl')):
        meta = path.with_name(path.name.replace('episodes_', 'meta_').replace('.jsonl', '.json'))
        for item in (path, meta):
            name = item.relative_to(root).as_posix()
            pins[name] = hashlib.sha256(item.read_bytes()).hexdigest()
            require(pins[name] == manifest[name], f'archived digest: {name}')
        meta = json.loads(meta.read_text())
        require(meta['model'] == model and meta['seed'] == 20261218
                and meta['n_per_cell'] == 30 and not meta['mock'], 'wrong run')
        require(thresholds is None or thresholds == meta['taus'], 'shard cuts disagree')
        thresholds = meta['taus']
        for line in path.read_text().splitlines():
            row = json.loads(line)
            group = rows[row['game_id']]
            require(row['cond'] not in group, 'duplicate condition')
            group[row['cond']] = row
    return rows, thresholds, pins


def replay(row, spec, thresholds, cache):
    state = EnvState(spec, list(spec.initial_inv))
    initial = state.cost_to_go()
    require(row['opt_steps'] == initial and row['budget'] == BUDGETS[spec.depth]
            and row.get('proposer','topdown_chain') == 'topdown_chain' and row['goal_item'] == spec.goal_item
            and row['swap_item'] == spec.swap_item, 'wrong episode recreation')
    line = row['cond'].removesuffix('_argmax')
    path = []
    for t, frame in enumerate(row['trace']):
        menu = topdown_chain_candidates(spec, state.history)
        require(not state.won and frame['t'] == t and frame['cands'] == menu
                and frame['feas'] == [state.is_feasible(a) for a in menu], 'menu replay')
        prefix = tuple(state.history)
        scores = frame['scores']
        vectors = {}
        if 'L' in scores and line in LINES:
            vectors[line] = scores['L']
        elif 'La' in scores and 'Lb' in scores:
            vectors = {'aware': scores['La'], 'blind': scores['Lb']}
        for k, values in vectors.items():
            require(len(values) == len(menu), 'score/menu length')
            key = (prefix, k)
            frozen = tuple(values)
            require(key not in cache or cache[key] == frozen, 'repeated score disagreement')
            cache[key] = frozen
        if row['cond'] in LINES and len(menu) > 1:
            require(scores['tau'] == thresholds[line] and
                    frame['chosen_idx'] == select(scores['L'], thresholds[line]), 'threshold replay')
        act = menu[frame['chosen_idx']]
        require(act == frame['action'], 'chosen action')
        before = state.copy()
        regret = cost(state, act)
        require(regret >= 0, 'negative optimal regret')
        ok, _ = state.step(act)
        require(ok == frame['ok'] and regret == int(not ok), 'transition replay')
        path.append((before, act, regret))
    require(state.step_idx == row['steps_used'] and state.won == row['won'], 'termination replay')
    residual = state.cost_to_go()
    regret = sum(p[2] for p in path)
    require(regret == state.step_idx + residual - initial and regret == row['n_fails'],
            'non-telescoping trajectory')
    require((state.won and residual == 0) or state.step_idx == row['budget'], 'non-cap stop')
    return path, residual


def legal_extrema(state, memo):
    """Completion steps and a scored-candidate upper bound over legal proposals."""
    if state.won:
        return 0, 0, 0
    completed, failed = set(), set()
    for action, observation in state.history:
        if observation == 'Nothing happens.':
            failed.add(action)
        else:
            completed.add(action)
            failed.clear()
    # Only the physical search uses this projection. Score lookup uses full history.
    key = (tuple(sorted(state.inv)), frozenset(completed), frozenset(failed))
    if key not in memo:
        menu = topdown_chain_candidates(state.spec,state.history)
        require(bool(menu), 'unfinished goal missing from menu')
        results = []
        for action in menu:
            child = state.copy()
            child.step(action)
            results.append(legal_extrema(child,memo))
        memo[key] = (1+min(x[0] for x in results),1+max(x[1] for x in results),
                     (len(menu) if len(menu)>1 else 0)+max(x[2] for x in results))
    return memo[key]


def advance(state, line, cache, thresholds, budget, memo):
    """Return inclusive total-step bounds, and the first missing menu if present."""
    while not state.won and state.step_idx < budget:
        menu = topdown_chain_candidates(state.spec, state.history)
        require(bool(menu), 'unfinished goal missing from menu')
        if len(menu) > 1:
            values = cache.get((tuple(state.history), line))
            if values is None:
                lower, upper, queries = legal_extrema(state,memo)
                require(lower==state.cost_to_go(), 'proposer omits optimal completion')
                return (min(budget,state.step_idx+lower), min(budget,state.step_idx+upper),
                        (tuple(state.history),line,tuple(menu),queries))
            index = select(values, thresholds[line])
        else:
            index = 0
        state.step(menu[index])
    return state.step_idx, state.step_idx, None


def policy_gap_bounds(path, own, other, cache, thresholds):
    lo_total = hi_total = n_known = 0
    for state, _, own_cost in path:
        menu = topdown_chain_candidates(state.spec, state.history)
        vector = cache.get((tuple(state.history), other))
        if vector is None and len(menu) > 1:
            values = [cost(state, a) - own_cost for a in menu]
            lo_total += min(values)
            hi_total += max(values)
        else:
            j = select(vector, thresholds[other]) if len(menu) > 1 else 0
            lo_total += cost(state, menu[j]) - own_cost
            n_known += 1
    return lo_total, hi_total, n_known


def reference_features(path, ref, cache, thresholds):
    features = []
    for state, _, _ in path:
        menu = topdown_chain_candidates(state.spec, state.history)
        if len(menu) > 1:
            m = np.asarray(cache[tuple(state.history), ref]) - thresholds[ref]
            features.append([len(menu), (m>0).sum(), np.abs(m).min(), m[0],
                             np.max(m), float(np.max(m)<=0)])
    averages = np.mean(features, axis=0).tolist() if features else [0.] * 6
    return [len(path), len(features), *averages]


def compare(paths, target, ref, cache, thresholds, budget, memo):
    p0, r0 = paths[ref]
    p1, r1 = paths[target]
    stop = next((i for i, (a,b) in enumerate(zip(p0,p1)) if a[1] != b[1]), None)
    y00, y11 = len(p0), len(p1)
    facts = dict(spent=y11-y00, residual=r1-r0,
                 completion_adjusted=y11+r1-y00-r0, diverged=float(stop is not None))
    gaps = policy_gap_bounds(p0, ref, target, cache, thresholds)
    facts.update(ref_path_local_lower=gaps[0], ref_path_local_upper=gaps[1],
                 ref_path_menus=len(p0), ref_path_known=gaps[2],
                 visitation_lower=facts['completion_adjusted']-gaps[1],
                 visitation_upper=facts['completion_adjusted']-gaps[0])
    facts['reference_features'] = reference_features(p0, ref, cache, thresholds)
    if stop is None:
        require(y00 == y11 and r0 == r1, 'equal prefixes terminate deterministically')
        return dict(**facts, first=0, after=0, initial_lo=0, initial_hi=0,
                    continuation_lo=0, continuation_hi=0,
                    interaction_lo=0, interaction_hi=0, full=1, missing=(), delay_to_progress=0)
    s0, a0, c0 = p0[stop]
    s1, a1, c1 = p1[stop]
    require(s0.history == s1.history, 'wrong divergence alignment')
    first = c1-c0
    after = sum(p[2] for p in p1[stop+1:]) - sum(p[2] for p in p0[stop+1:])
    require(first+after == facts['completion_adjusted'], 'paired telescoping')
    s0, s1 = s0.copy(), s1.copy()
    s0.step(a0)
    s1.step(a1)
    l10, u10, m10 = advance(s1, ref, cache, thresholds, budget, memo)
    l01, u01, m01 = advance(s0, target, cache, thresholds, budget, memo)
    def delay(path):
        return next((i for i,step in enumerate(path[stop+1:]) if step[2]==0),
                    max(0,len(path)-stop-1))
    return dict(**facts, first=first, after=after, time=stop+1,
                delay_to_progress=delay(p1)-delay(p0),
                initial_lo=l10-y00, initial_hi=u10-y00,
                continuation_lo=l01-y00, continuation_hi=u01-y00,
                interaction_lo=y11-u10-u01+y00, interaction_hi=y11-l10-l01+y00,
                full=int(l10==u10 and l01==u01),
                missing=tuple(x for x in (m10,m01) if x is not None))


def intervals(rows, mask, draws):
    metrics = [k for k,v in rows[0].items()
               if isinstance(v,(int,float)) and all(k in r for r in rows)]
    values = np.asarray([[r[k] for k in metrics] for r in rows], dtype=float)
    masked = values * mask[:,None]
    numerator = masked[draws].sum(axis=1)
    denominator = mask[draws].sum(axis=1)
    denom = int(mask.sum())
    if not denom:
        return None
    by = numerator[denominator>0] / denominator[denominator>0,None]
    return {m: [float(masked[:,i].sum()/denom), *np.quantile(by[:,i],[.025,.975]).tolist()]
            for i,m in enumerate(metrics)}


def episode_forecast(rows, specs, outcome):
    # Six original scenario cells; newer games within each cell reserved for scoring
    # in this replay. The underlying archive was previously opened.
    train = np.asarray([int(s.game_id.rsplit('_',1)[1]) < 15 for s in specs])
    y = np.asarray([r[outcome] for r in rows])
    base = np.asarray([[s.depth, s.depth**2, s.obs_mode=='explicit'] for s in specs])
    trace = np.asarray([r['reference_features'] for r in rows])
    features = {'design':base, 'reference_length':np.column_stack((base,trace[:,:1])),
                'reference_geometry':np.column_stack((base,trace))}
    def predict(train_ids,test_ids):
        fit_y = y[train_ids]
        intercept = fit_y.mean()
        hypotheses = {'zero':np.zeros(len(test_ids)), 'mean':np.full(len(test_ids),intercept)}
        for name,x in features.items():
            fit_x = x[train_ids]
            center = fit_x.mean(axis=0)
            scale = fit_x.std(axis=0)
            scale[scale==0] = 1
            design = (fit_x-center)/scale
            beta = np.linalg.solve(design.T@design/len(design) + np.eye(x.shape[1]),
                                   design.T@fit_y/len(design))
            hypotheses[name] = intercept + (x[test_ids]-center)/scale@beta
        return hypotheses
    ids_train = np.flatnonzero(train)
    ids_test = np.flatnonzero(~train)
    predictions = predict(ids_train,ids_test)
    rng = np.random.default_rng(2026122502)
    keys = [(s.depth,s.obs_mode) for s in specs]
    def samples(ids,n):
        bins = [[i for i in ids if keys[i]==key] for key in sorted(set(keys))]
        return np.concatenate([rng.choice(b,(n,len(b))) for b in bins],axis=1)
    refits = defaultdict(list)
    for tt,ee in zip(samples(ids_train,800),samples(ids_test,800),strict=True):
        f = predict(tt,ee)
        losses = {k:(p-y[ee])**2 for k,p in f.items()}
        for baseline in ('mean','reference_length'):
            refits[baseline].append(float((losses['reference_geometry']-losses[baseline]).mean()))
    truth = y[ids_test]
    return dict(n_train=len(ids_train), n_test=len(ids_test), actual_eval_mean=float(truth.mean()),
                refit_draws=800,
                geometry_paired_refit_mse={
                    k:[float(np.mean((predictions['reference_geometry']-truth)**2-(predictions[k]-truth)**2)),
                       *np.quantile(v,[.025,.975]).tolist()] for k,v in refits.items()},
                methods={name: dict(mean=float(p.mean()), rmse=float(np.sqrt(np.mean((p-truth)**2))))
                         for name,p in predictions.items()})


def run(root, original):
    specs = build_specs(30,20261218)
    strata = [[i for i,s in enumerate(specs) if (s.depth,s.obs_mode)==key]
              for key in sorted({(s.depth,s.obs_mode) for s in specs})]
    rng = np.random.default_rng(2026122501)
    draws = np.concatenate([rng.choice(g,(4000,len(g))) for g in strata],axis=1)
    results = {}
    for model, old in original['models'].items():
        records, thresholds, pins = source_records(root,model)
        require(set(records)=={s.game_id for s in specs}, 'wrong game roster')
        cells = defaultdict(list)
        n_paths = n_steps = 0
        for spec in specs:
            cache = {}
            group = records[spec.game_id]
            paths = {k: replay(row,spec,thresholds,cache) for k,row in group.items()}
            n_paths += len(paths)
            n_steps += sum(len(v[0]) for v in paths.values())
            memo = {}
            for target, ref in COMPARISONS:
                cells[f'{target}-{ref}'].append(compare(paths,target,ref,cache,thresholds,
                                                        BUDGETS[spec.depth],memo))
        for k in LINES:
            replayed = np.mean([v[k]['steps_used'] for v in records.values()])
            require(round(replayed,4)==old['conditions'][k]['steps_mean'], 'published mean anchor')
        model_out = results[model] = dict(
            inputs=pins, original_utility_gate=old['gate_blind_beats_none'],
            paths=n_paths, steps=n_steps, comparisons={})
        for k,rows in cells.items():
            mask = np.asarray([bool(r['diverged']) for r in rows])
            missing = sum(sum(len(m[2]) for m in set(r['missing'])) for r in rows)
            times = [r['time'] for r in rows if 'time' in r]
            model_out['comparisons'][k] = dict(
                unconditional=intervals(rows,np.ones(len(rows),bool),draws),
                among_divergences=intervals(rows,mask,draws),
                n_diverged=int(mask.sum()), games=len(rows),
                n_resolved_fork_costs=sum(r['full'] for r in rows if r['diverged']),
                n_exact_cache_forks=sum(not r['missing'] for r in rows if r['diverged']),
                n_opening=sum(t==1 for t in times),
                n_first_worse=sum(r['first']>0 for r in rows),
                n_first_better=sum(r['first']<0 for r in rows),
                first_missing_action_requests=missing,
                all_remaining_candidate_visits_upper_bound=sum(
                    sum(m[3] for m in set(r['missing'])) for r in rows),
                first_divergence_time=dict(mean=float(np.mean(times)),median=float(np.median(times))) if times else None,
                forecast={endpoint:episode_forecast(rows,specs,endpoint) for endpoint in
                          ('spent','first','after')})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('repository',type=Path)
    parser.add_argument('output',type=Path)
    arg = parser.parse_args()
    original = subprocess.check_output(['git','-C',str(arg.repository),'show',
                                        f'{SOURCE}:notes/research/DS/dscl_depdag/metrics.json'])
    metrics = run(arg.archive,json.loads(original))
    arg.output.write_text(json.dumps(dict(source=SOURCE,models=metrics),indent=2,allow_nan=False)+'\n')
