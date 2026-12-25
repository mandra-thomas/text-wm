"""Independently reconstruct four alternative calibrated-policy bounds and paired utility."""
from functools import lru_cache
import csv
import json
import statistics
import numpy as np
import game
from native_check import read, PATH, MODEL
from science import contrast


@lru_cache(None)
def costs(depth,n,done,excluded):
    if done&1:
        if done.bit_count()!=n:
            raise ValueError('premature terminal')
        return (0,0)
    vals=[]
    for i in range(n):
        if (done|excluded)&(1<<i):
            continue
        needed=0
        if i<depth:
            if i+1<depth:
                needed|=1<<(i+1)
            if i+depth<n:
                needed|=1<<(i+depth)
        vals.append(costs(depth,n,done,excluded|(1<<i)) if needed&~done else costs(depth,n,done|(1<<i),0))
    return (1+min(x[0] for x in vals),1+max(x[1] for x in vals))


def replay(spec,table,arm,cutoff,best):
    state=game.fresh(spec)
    original=game.menu(state)
    done=excluded=0
    while not state.won:
        actions=game.menu(state)
        chosen=0
        if len(actions)>1:
            scores=[table.get(game.sha(game.encoded(state.messages_for(action,arm)))) for action in actions]
            if any(v is None for v in scores):
                m,M=costs(spec.depth,len(original),done,excluded)
                if m!=state.cost_to_go() or M+state.step_idx>game.BUDGETS[spec.depth]:
                    raise ValueError('suffix bound mismatch')
                return state.step_idx+m,state.step_idx+M,0
            eligible=[j for j,v in enumerate(scores) if v>cutoff]
            if eligible:
                chosen=eligible[0]
            elif best:
                chosen=max(range(len(actions)),key=lambda i:scores[i])
        bit=1<<original.index(actions[chosen])
        if game.execute(state,actions,chosen):
            done|=bit
            excluded=0
        else:
            excluded|=bit
    return state.step_idx,state.step_idx,1


def analyze():
    csvrows=read('notes/research/decision_verification_2026-12-25/crafting/games.csv').decode().splitlines()
    prior=[r for r in csv.DictReader(csvrows) if r['model']==MODEL]
    table=json.loads(read(PATH+'cache.json'))
    calibration=json.loads(read('data/ds_pa/dscl_calib_v1.json'))['models'][MODEL]
    precalibrated={k:v['tau_fpr10'] for k,v in calibration.items()}
    out={'source_model':MODEL}
    baseline={k:[] for k in ('first','oracle','shown','omitted','neutral')}
    measured={k:[] for k in ('AB','BA','AA_fallback','BB_fallback')}
    for spec,reference,cache in zip(game.specifications('full'),prior,table,strict=True):
        if spec.game_id!=cache['game']:
            raise ValueError('unpaired game')
        for old,new in [('AA','shown'),('BB','omitted'),('NN','neutral')]:
            baseline[new].append(int(reference[old]))
        for name in ('first','oracle'):
            baseline[name].append(game.baseline(spec,name))
        for k in measured:
            arm='aware' if k[0]=='A' else 'blind'
            source='aware' if k[1]=='A' else 'blind'
            value=replay(spec,cache['table'],arm,precalibrated[source],k.endswith('_fallback'))
            if tuple(int(reference[k+'_'+field]) for field in ('lo','hi','complete'))!=value:
                raise ValueError('archived alternative not reproduced')
            measured[k].append(value)
    out['means']={k:statistics.mean(v) for k,v in baseline.items()}
    out['paired']={x+'_minus_'+y:contrast(baseline[x],baseline[y],True)
                   for x,y in (('omitted','first'),('shown','omitted'),('shown','neutral'),
                               ('omitted','neutral'),('omitted','oracle'),('shown','oracle'))}
    out['competent']=out['paired']['omitted_minus_first']['ci95'][1]<0
    out['alternatives']={k:dict(complete=sum(x[2] for x in v),mean_bounds=np.asarray(v)[:,:2].mean(axis=0).tolist()) for k,v in measured.items()}
    b={k:np.stack((v,v),axis=1) for k,v in baseline.items()}
    a={k:np.asarray(v)[:,:2] for k,v in measured.items()}
    def minus(x,y):
        return x-y[:,::-1]
    original=minus(b['shown'],b['omitted'])
    changed=minus(a['AA_fallback'],a['BB_fallback'])
    out['effect_bounds']={k:v.mean(axis=0).tolist() for k,v in {
        'common_omitted_cutoff':minus(a['AB'],b['omitted']),
        'common_shown_cutoff':minus(b['shown'],a['BA']),
        'best_rejected_shown_minus_omitted':changed,
        'reduction_with_best_rejected':minus(original,changed)}.items()}
    return out

if __name__=='__main__':
    print(json.dumps(analyze(),indent=2,sort_keys=True))
