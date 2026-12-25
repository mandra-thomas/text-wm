"""Exploratory paired replay. Rebuilding the menu-level calculation requires authorized inputs."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import re
import numpy as np

REPS, SEED, CAL_SEED = 20000, 2026122419, 2026122420
BOTH = {'B': 'blind', 'A': 'aware'}
P120 = np.array(list(permutations(range(5))))
ORDERS = {'N':'native','P':'prerequisite','U':'uniform'}
OLD = {'first': 'a1', 'best': 'a3'}


def prerequisite_first(history, target, actions):
    """Independent implementation checked against every frozen ordering."""
    recipes = {}
    for line in history.splitlines():
        hit = re.fullmatch(r"- craft ([a-z ]+): requires 1 ([a-z ]+) and 1 ([a-z ]+)",line)
        if hit:
            recipes[hit[1]] = (hit[2],hit[3])
    assert target in recipes
    levels = {}
    pending = [(target,0,())]
    while pending:
        item,d,ancestors = pending.pop()
        assert item not in ancestors
        levels[item] = max(d,levels.get(item,-1))
        pending.extend((part,d+1,ancestors+(item,)) for part in recipes.get(item,()))
    return sorted(range(len(actions)),key=lambda j:-levels.get(actions[j].partition(' ')[2],-1))


def paired_draws():
    return np.random.Generator(np.random.PCG64(SEED)).integers(81,size=(REPS,81))


def intervals(x):
    """Retain only four adjacent order statistics of the aggregate replicates."""
    assert x.shape==(REPS,) and np.isfinite(x).all()
    q = np.array([.025,.975])*(len(x)-1)
    k = np.floor(q).astype(int)
    b = np.sort(x)[np.stack([k,k+1],axis=1)]
    return dict(ci=np.quantile(x,[.025,.975]).tolist(),brackets=b.tolist())


def summary(y, draw):
    y = np.asarray(y, float)
    assert y.shape==(81,)
    values, counts = np.unique(y.round(14),return_counts=True)
    loo = (y.sum()-y)/80
    return dict(mean=float(y.mean()),**intervals(y[draw].mean(1)),
                frequency=list(zip(values.tolist(),counts.tolist())),
                leave_one_out=[float(loo.min()),float(loo.max())])


def counts(x, rows):
    return dict(n=int(rows.sum()),improve=int(((x>0)&rows).sum()),
                worsen=int(((x<0)&rows).sum()),tie=int(((x==0)&rows).sum()))


def breakdown(a,p,cost,passing,order):
    """Counts use menus. Contributions below use equal games and the full denominator."""
    n = np.arange(len(a))
    gain = cost[n,a]-cost[n,p]
    yes = passing.any(1)
    def subset(mask):
        z = counts(gain,mask)
        z['unchanged'] = int(((a==p)&mask).sum())
        z['changed_equal_cost'] = z['tie']-z['unchanged']
        return z
    default = order[:,0]!=0
    reshuffled = np.array([list(np.flatnonzero(m))!=list(o[m[o]]) for m,o in zip(passing,order)])
    return dict(all=subset(np.ones(len(a),bool)),passed=subset(yes),rejected=subset(~yes),
                passing_order_only=int((reshuffled & ~default).sum()),
                default_only=int((~reshuffled & default).sum()),
                both=int((reshuffled & default).sum()),
                neither=int((~reshuffled & ~default).sum()),
                first_passer_changed=int(((a!=p)&yes).sum()))


def menu(scores,tau,cost,order,policy):
    passing = scores>tau
    hit = passing.any(1)
    best = scores==scores.max(1,keepdims=True)
    n = np.arange(len(scores))
    def pick(o):
        ranked = np.take_along_axis(passing,o,axis=1)
        assert np.array_equal(ranked.any(1),hit)
        assert np.array_equal(np.take_along_axis(ranked,o.argsort(1),axis=1),passing)
        w = ranked.argmax(1)
        if policy=='best':
            w = np.where(hit,w,np.take_along_axis(best,o,axis=1).argmax(1))
        return o[n,w]
    a,p = pick(np.broadcast_to(np.arange(5),order.shape)),pick(order)
    allowed = np.where(hit[:,None],passing,best if policy=='best' else True)
    uniform = (cost*allowed).sum(1)/allowed.sum(1)
    return {'N':cost[n,a],'P':cost[n,p],'U':uniform},passing,a,p


def verify_all(scores,tau,cost,order,policy,expected,passing,a,p):
    # Coupled uniform order, scalar N and P decisions, score ties by rank.
    expanded = passing[:,P120]
    never = ~expanded.any(2)
    assert np.array_equal(never,np.broadcast_to(~passing.any(1)[:,None],never.shape))
    bits = 1 << np.arange(5)
    assert np.all((expanded*bits[P120]).sum(2) == (passing @ bits)[:,None])
    w = expanded.argmax(2)
    if policy=='best':
        w = np.where(never,scores[:,P120].argmax(2),w)
    wins = P120[np.arange(120),w]
    uniform = np.take_along_axis(cost,wins,axis=1).mean(1)
    np.testing.assert_allclose(uniform,expected['U'],atol=1e-14,rtol=0)
    for i,s in enumerate(scores):
        for o,chosen in ((range(5),a[i]),(order[i],p[i])):
            fallback = o[0] if policy=='first' else max(o,key=s.__getitem__)
            assert next((j for j in o if s[j]>tau),fallback)==chosen


def contrasts(c):
    r = {**c}
    for o in ORDERS:
        r['delta_'+o]=c[o+'A']-c[o+'B']
    for k in BOTH:
        r['G_'+k]=c['N'+k]-c['P'+k]
        for part in ('pass','reject'):
            if 'N'+k+'_'+part in c:
                r['G_'+k+'_'+part]=c['N'+k+'_'+part]-c['P'+k+'_'+part]
    r['D']=r['G_A']-r['G_B']
    np.testing.assert_allclose(r['D'],r['delta_N']-r['delta_P'],atol=1e-12,rtol=0)
    if 'G_A_pass' in r:
        for part in ('pass','reject'):
            r['D_'+part] = r['G_A_'+part]-r['G_B_'+part]
        for key in ('D','G_A','G_B'):
            np.testing.assert_allclose(r[key],r[key+'_pass']+r[key+'_reject'],atol=1e-12,rtol=0)
    return {k:v for k,v in r.items() if len(k)<3 or k.startswith(('delta','G_','D_'))}


def calibration_draws(cal_games,stratified):
    rng = np.random.Generator(np.random.PCG64(CAL_SEED+int(stratified)))
    if not stratified:
        return rng.integers(18,size=(REPS,18))
    layers = np.array([x.split('_qual_')[0] for x in cal_games])
    assert len(np.unique(layers))==6
    return np.column_stack([rng.choice(np.flatnonzero(layers==layer),size=(REPS,3))
                            for layer in np.unique(layers)])


def refit(cal,cal_games,cal_ix,d,order,group,draw):
    by_arm, thresholds = {}, {}
    for tag,k in BOTH.items():
        # Repeating an entire calibration game repeats all of its failed candidates.
        failures = [np.sort(cal.s[k][(cal.games==g)[:,None] & ~cal.y]) for g in cal_games]
        grid = np.unique(np.concatenate(failures))
        hist = np.array([np.bincount(np.searchsorted(grid,s),minlength=len(grid)) for s in failures])
        multiplicities = np.array([(cal_ix==i).sum(1) for i in range(len(cal_games))]).T
        pooled = multiplicities @ hist
        m = pooled.sum(1)
        assert m.min()>=10
        tau = grid[(np.cumsum(pooled,axis=1) >= (m-m//10)[:,None]).argmax(1)]
        for i in range(0,REPS,73):
            v = np.sort(np.concatenate([failures[j] for j in cal_ix[i]]))
            assert tau[i]==v[-(len(v)//10)-1]
        thresholds[tag]=np.quantile(tau,[.025,.5,.975]).tolist()
        for o in ORDERS:
            by_arm[o+tag] = np.empty(REPS)
        for t in np.unique(tau):
            costs = menu(d.s[k],t,d.cost,order,'first')[0]
            keep = tau==t
            for o in ORDERS:
                by_arm[o+tag][keep]=group(costs[o])[draw[keep]].mean(1)
    return dict(cutoff_quantiles=thresholds,metrics={k:intervals(v) for k,v in contrasts(by_arm).items()})


def evaluate(rows,cal_rows,cuts,old):
    from wf.research.ced_craft.common import Data,threshold
    from order_engine import visible_order
    order = np.vstack([visible_order(row,'aware') for row in rows])
    assert np.all(np.sort(order,axis=1) == np.arange(5))
    for row,ranks in zip(rows,order,strict=True):
        target = row['tasks']['aware'].removeprefix('Your task is to: craft a ').removesuffix('.')
        assert prerequisite_first(row['history'],target,row['actions'])==ranks.tolist()
    games,ix=np.unique([r['game'] for r in rows],return_inverse=True)
    assert list(games)==old['games'] and len(games)==81
    depth = np.array([int(re.search(r'_d([234])_',g)[1]) for g in games])
    def group(v):
        return np.bincount(ix,weights=v)/np.bincount(ix)
    draws = paired_draws()
    report = dict(replicates=REPS,evaluation_seed=SEED,calibration_seed=CAL_SEED,
                  stratified_calibration_seed=CAL_SEED+1,games=len(games),menus=len(rows),
                  calibration_menus=len(cal_rows),models={})
    for model,cut in cuts.items():
        d,cal = Data(rows,model,True),Data(cal_rows,model,True)
        assert all(threshold(cal.s[k],cal.y)==v for k,v in cut.items())
        records = report['models'][model] = dict(cutoffs={k:cut[k] for k in BOTH.values()},
                 calibration_failed_candidates=int((~cal.y).sum()),conditions={})
        rank_one = {'N':d.cost[:,0],'P':np.take_along_axis(d.cost,order,axis=1)[:,0],
                    'U':d.cost.mean(1)}
        differences = {}
        for key,policy,shared in [('main','first',False),('best','best',False),
                                  ('shared','first',True),('shared_best','best',True)]:
            menu_costs,diag = {},{}
            for tag,k in BOTH.items():
                tau = cut['blind'] if shared else cut[k]
                scores = d.s[k]
                c,passing,a,p = menu(scores,tau,d.cost,order,policy)
                verify_all(scores,tau,d.cost,order,policy,c,passing,a,p)
                diag[tag] = breakdown(a,p,d.cost,passing,order)
                diag[tag]['exact_cutoff_candidates']=int((scores==tau).sum())
                diag[tag]['tied_best_on_reject']=int(((~passing.any(1)) &
                     ((scores==scores.max(1,keepdims=True)).sum(1)>1)).sum())
                for o,v in c.items():
                    if not shared:
                        arm = 'ref' if tag=='B' else 'target'
                        rec = old['metrics'][f'{model}/aware-blind/obs/{ORDERS[o]}/{OLD[policy]}_{arm}']
                        np.testing.assert_allclose(group(v),np.array(rec['sum'])/rec['n'],atol=1e-12,rtol=0)
                    menu_costs[o+tag]=v
                    for part,mask in [('pass',passing.any(1)),('reject',~passing.any(1))]:
                        menu_costs[o+tag+'_'+part]=v*mask
            metrics = {k:group(v) for k,v in contrasts(menu_costs).items()}
            differences[key] = metrics['D']
            if key=='main':
                for o,v in rank_one.items():
                    metrics['unverified_'+o]=group(v)
                    for tag in BOTH:
                        metrics['verification_gain_'+o+tag]=group(v)-metrics[o+tag]
                metrics['unverified_order_gain']=group(rank_one['N']-rank_one['P'])
            out = records['conditions'][key]=dict(counts=diag,
                 metrics={k:summary(v,draws) for k,v in metrics.items()})
            if key=='main':
                out['concentration']={}
                for k in ('D','G_A','G_B','delta_P','delta_N'):
                    y=metrics[k]
                    out['concentration'][k] = dict(positive=int((y>0).sum()),negative=int((y<0).sum()),zero=int((y==0).sum()),
                        largest_absolute_game_contribution=float(np.abs(y).max()/81),
                        depth={str(h):dict(games=int((depth==h).sum()),
                           mean=float(y[depth==h].mean()),contribution=float(y[depth==h].sum()/81))
                           for h in (2,3,4)})
        records['paired_D_changes'] = {'main_minus_'+key:summary(differences['main']-v,draws)
                                      for key,v in differences.items() if key!='main'}
        cg = np.unique(cal.games)
        for flag in (False,True):
            records['calibration_stratified' if flag else 'calibration'] = refit(
                cal,cg,calibration_draws(cg,flag),d,order,group,draws)
    return report
