"""Independent finite-state check using released interactive crafting traces and order projections.

From the main checkout: .venv/bin/python -B /path/to/order_reach.py ../text-wm-runs-archive
The output contains only aggregate observations. No model is queried.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


def check(cond, label):
    if not cond:
        raise ValueError(label)


def load(root, model):
    manifest = {s.removeprefix('./'): h for h, s in
                (r.split() for r in (root / 'SHA256SUMS.txt').read_text().splitlines())}
    rows = defaultdict(dict)
    thresholds = None
    for file in sorted((root / model).glob('episodes_shard*.jsonl')):
        meta = file.with_name(file.name.replace('episodes', 'meta')).with_suffix('.json')
        for f in [file, meta]:
            check(hashlib.sha256(f.read_bytes()).hexdigest() == manifest[str(f.relative_to(root))],
                  'archive digest')
        setup = json.loads(meta.read_text())
        check(setup['model'] == model and not setup['mock'] and setup['seed'] == 20261218, 'run')
        check(thresholds is None or setup['taus'] == thresholds, 'cutoffs')
        thresholds = setup['taus']
        for line in file.read_text().splitlines():
            r = json.loads(line)
            group = rows[r['game_id']]
            check(r['cond'] not in group, 'duplicate')
            group[r['cond']] = r
    check(len(rows) == 180 and all(len(r)==13 for r in rows.values()), 'roster')
    return rows, thresholds


# Positive tier = craft and negative tier = gather the raw input for that tier.
# Top-down order is descending crafts and then gathers in descending absolute tier.
# A successful transition never requires the same action twice.
def menu(state):
    remaining, blocked = state
    return sorted(remaining - blocked, key=lambda i: (i < 0, -abs(i)))


def works(state, a):
    return a < 0 or not ({a-1, -a} & state[0])


def transition(state, a):
    remaining, blocked = state
    if works(state, a):
        return (remaining - {a}, frozenset())
    return (remaining, blocked | {a})


def upstream(actions):
    # Stable descending depth, dropping a constant common to every item.
    return sorted(actions, key=lambda a: abs(a) - int(a<0))


@lru_cache(None)
def support(state):
    """Shortest, longest and expected length under fresh uniform random order, no score."""
    actions = menu(state)
    if not state[0]:
        return 0, 0, 0.
    check(actions and works(state, upstream(actions)[0]), 'no useful prerequisite')
    children = [support(transition(state, a)) for a in actions]
    return (1 + min(x[0] for x in children), 1 + max(x[1] for x in children),
            1 + sum(x[2] for x in children) / len(children))


def choice(actions, scores, cutoff, reorder=False):
    passed = {a for a, x in zip(actions, scores, strict=True) if x > cutoff}
    order = upstream(actions) if reorder else actions
    return next((a for a in order if a in passed), order[0]), not passed


def game(rows, thresholds):
    native = rows['none']
    depth = native['depth']
    opening = native['trace'][0]['cands']
    initial = (frozenset(list(range(1,depth+1)) + [-a for a in range(depth,2*depth-len(opening),-1)]),
               frozenset())
    labels = dict(zip(menu(initial), opening, strict=True))
    low, high, random_cost = support(initial)
    check(labels[depth] == 'craft '+native['goal_item'] and low == rows['oracle']['steps_used']
          and high == native['steps_used'] <= native['budget'], 'structural bounds')
    score_cache = defaultdict(dict)
    histories = set()
    paths = {}
    lines = ('aware','neutral','blind')
    for arm, r in rows.items():
        check(r['won'] and r['opt_steps']==low and r['steps_used']==len(r['trace']), 'path')
        state, prefix = initial, ()
        failures = Counter()
        path = []
        for step in r['trace']:
            candidates = menu(state)
            check([labels[a] for a in candidates] == step['cands'] and
                  [works(state,a) for a in candidates] == step['feas'], 'proposer or feasibility')
            a = candidates[step['chosen_idx']]
            check(labels[a]==step['action'] and works(state,a)==step['ok'], 'execution')
            histories.add(prefix)
            scores = step['scores']
            if 'La' in scores:
                records = {'aware': scores['La'], 'blind': scores['Lb']}
            elif 'L' in scores:
                records = {arm.removesuffix('_argmax'): scores['L']}
            else:
                records = {}
            for line, vector in records.items():
                check(np.isfinite(vector).all() and len(vector)==len(candidates), 'score')
                check(score_cache[line].setdefault(prefix,vector)==vector, 'cache disagreement')
            if arm in lines and len(candidates)>1:
                decision = choice(candidates,scores['L'],thresholds[arm])
                check(decision == (a,step['fb']) and thresholds[arm]==scores['tau'], 'action replay')
            if not step['ok']:
                kind = 'goal' if a==depth else 'intermediate'
                failures[kind+('_fallback' if step['fb'] else '_accepted')] += 1
                if arm in lines:
                    check(len(candidates)>1, 'singleton failure')
            path.append((state,prefix,a,int(not step['ok'])))
            prefix += (a,)
            state = transition(state,a)
        check(not state[0] and sum(failures.values()) == r['n_fails'] == len(path)-low,'identity')
        paths[arm] = path, failures

    def bounds(state,prefix,line,reorder=False):
        if not state[0]:
            return len(prefix),len(prefix),True
        actions = menu(state)
        known = score_cache[line].get(prefix)
        if len(actions)==1:
            possible = actions
        elif known is not None:
            possible = [choice(actions,known,thresholds[line],reorder)[0]]
        elif prefix not in histories:
            lo,hi,_ = support(state)
            return len(prefix)+lo,len(prefix)+hi,False
        else:
            possible = actions
        outcomes = [bounds(transition(state,a),prefix+(a,),line,reorder) for a in possible]
        return min(x[0] for x in outcomes),max(x[1] for x in outcomes),len(possible)==1 and outcomes[0][2]

    reorder = {k:bounds(initial,(),k,True) for k in lines}
    for k in lines:
        n = len(paths[k][0])
        check(bounds(initial,(),k) == (n,n,True), 'diagonal cache')
    z = {}
    for ref in ['blind','neutral']:
        target = 'aware'
        p1,c1 = paths[target]
        p0,c0 = paths[ref]
        stop = next((i for i,(x,y) in enumerate(zip(p1,p0)) if x[2]!=y[2]),None)
        gap = len(p1)-len(p0)
        first = 0
        if stop is None:
            check(gap==0,'same path')
            y10 = y01 = (len(p1),len(p1),True)
        else:
            check(p1[stop][:2]==p0[stop][:2],'common prefix')
            first = p1[stop][3]-p0[stop][3]
            def force(path,line):
                state,prefix,a,_ = path[stop]
                return bounds(transition(state,a),prefix+(a,),line)
            y10 = force(p1,ref)
            y01 = force(p0,target)
        n1,n0 = len(p1),len(p0)
        parts = {k:c1[k]-c0[k] for k in
                 ('goal_fallback','goal_accepted','intermediate_fallback','intermediate_accepted')}
        check(sum(parts.values())==gap,'failure decomposition')
        z[ref] = dict(**parts, gap=gap, immediate=first, later=gap-first, divergent=int(stop is not None),
                      cached_forks=int(stop is not None and y10[2] and y01[2]),
                      resolved_forks=int(stop is not None and y10[0]==y10[1] and y01[0]==y01[1]),
                      action_under_reference_low=y10[0]-n0, action_under_reference_high=y10[1]-n0,
                      action_under_target_low=n1-y01[1], action_under_target_high=n1-y01[0],
                      continuation_after_ref_low=y01[0]-n0, continuation_after_ref_high=y01[1]-n0,
                      fork_interaction_low=n1+n0-y10[1]-y01[1],fork_interaction_high=n1+n0-y10[0]-y01[0],
                      order_interaction_low=gap-reorder[target][1]+reorder[ref][0],
                      order_interaction_high=gap-reorder[target][0]+reorder[ref][1],
                      prerequisite_gap_low=reorder[target][0]-reorder[ref][1],
                      prerequisite_gap_high=reorder[target][1]-reorder[ref][0],
                      top_down_no_verifier=high, prereq_no_verifier=low, oracle=low,
                      random_no_verifier=random_cost,
                      useful_rejections=rows[target]['n_useful_rejected']-rows[ref]['n_useful_rejected'],
                      all_rejected=rows[target]['n_all_rejected_fallback']-rows[ref]['n_all_rejected_fallback'])
    return z


def paired(rows,draws):
    out = {}
    for k in rows[0]:
        x = np.array([r[k] for r in rows])
        out[k] = dict(mean=float(x.mean()),sum=float(x.sum()),
                      ci95=np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist())
    return out


def order_metrics(archive):
    source = archive / 'paperA_order_2026-12-24/run-v1/analysis/per_game.json'
    check(hashlib.sha256(source.read_bytes()).hexdigest() ==
          '89a9e7bdf9a5c2e210788ebbfce74fd91c4237fe617b114f74da654b6595531b','order projection')
    obs = json.loads(source.read_text())['metrics']
    results = {}
    for model in ['qwen3.5-9b','gemma4-31b-it']:
        results[model] = {}
        for ref in ['blind','neutral']:
            def means(order,key):
                record=obs[f'{model}/aware-{ref}/obs/{order}/{key}']
                check(not record['total'] and not record['pooled'] and sum(record['n'])==552,'menu weights')
                return np.asarray(record['sum'])/np.asarray(record['n'])
            differences = {}
            for order in ('native','prerequisite','uniform'):
                differences[order] = means(order,'a1_target')-means(order,'a1_ref')
                check(np.allclose(differences[order],means(order,'penalty_a1')),'policy')
                for k in ['f_target','f_reference']:
                    check(np.allclose(means(order,k),means('native',k)),'rejection changed under order')
            differences['order_interaction'] = differences['native']-differences['prerequisite']
            differences['fallback_order_interaction'] = means('native','gamma')-means('uniform','gamma')
            draws = np.random.default_rng(2026122419).integers(81,size=(20000,81))
            results[model][ref] = {k: [float(x.mean()),*np.quantile(x[draws].mean(1),[.025,.975]).tolist()]
                                   for k,x in differences.items()}
    return results


def run(archive):
    root = archive/'research_2026-12/DSPA/runs/dscl_depdag'
    output = {'fixed_menus':order_metrics(archive),'episodes':{}}
    for model in ['qwen3.5-9b','qwen3-8b','gemma4-31b-it','mistral-7b-v0.3']:
        records, thresholds = load(root,model)
        ids = sorted(records)
        strata = defaultdict(list)
        games = []
        for i, key in enumerate(ids):
            r = records[key]['none']
            strata[r['depth'],r['obs_mode']].append(i)
            games.append(game(records[key],thresholds))
        check(len(strata)==6 and all(len(g)==30 for g in strata.values()),'design cells')
        rng = np.random.default_rng(2026122501)
        draws = np.concatenate([rng.choice(strata[k],(4000,30)) for k in sorted(strata)],axis=1)
        output['episodes'][model] = {ref:paired([g[ref] for g in games],draws)
                                    for ref in ['blind','neutral']}
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.archive),indent=2,allow_nan=False))
