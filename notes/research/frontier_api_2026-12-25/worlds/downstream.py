"""Opening replay, independently estimated joint versus marginal forecasts and optional real games."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np
from panels import ARMS, state, menu, write
from proposer import topdown_chain_candidates


def replay(unit,rs,bits,policy):
    st=state(unit)
    order=list(range(len(rs)))
    if policy=='prerequisite_first':
        order.reverse()
    hit=next((j for j in order if bits[j]),None)
    j=(order[-1] if policy=='last_fallback' else order[0]) if hit is None else hit
    before=st.cost_to_go()
    ok,obs=st.step(rs[j]['action'])
    gain=before-st.cost_to_go()
    if not (int(ok)==rs[j]['truth'] and gain==int(ok)):
        raise ValueError("downstream.py invariant failed: int(ok)==rs[j]['truth'] and gain==int(ok)")
    return dict(all_rejected=int(hit is None),wrong_accept=int(not ok and hit is not None),
                harmful_fallback=int(not ok and hit is None),executed_failure=int(not ok),cost_reduction=gain)


def estimate(train,truth):
    """A top-down menu comprises a nonempty infeasible prefix then feasible actions."""
    x=np.asarray(train,float)
    if not (x.ndim==2 and len(x) and list(truth)==sorted(truth) and min(truth)==0 and max(truth)==1):
        raise ValueError('downstream.py invariant failed: x.ndim==2 and len(x) and list(truth)==sorted(truth) and min(truth)==0 and max(truth)==1')
    n=truth.index(1)
    p=x.mean(axis=0)
    rejected=float((x.sum(axis=1)==0).mean())
    wrong=float((x[:,:n].sum(axis=1)>0).mean())
    ind_rej=math.prod(1-p)
    ind_wrong=1-math.prod(1-p[:n])
    independent=ind_wrong+ind_rej
    adjusted=rejected+(1-rejected)*ind_wrong/(1-ind_rej) if ind_rej<1 else 1.
    return dict(n=len(x),acceptance=p.tolist(),all_rejected=rejected,independent_all_rejected=ind_rej,
                wrong_accept=wrong,independent_wrong_accept=ind_wrong,independent=independent,
                rejection_adjusted=adjusted,joint=wrong+rejected,
                mean_pairwise_covariance=float(np.mean([np.mean(x[:,i]*x[:,j])-p[i]*p[j]
                    for i in range(len(p)) for j in range(i)])))


def predict(games,metric):
    train=defaultdict(list)
    test=[]
    for unit,(rs,bits) in sorted(games.items()):
        truth=tuple(r['truth'] for r in rs)
        key=rs[0]['depth'],truth
        if unit<36:
            train[key].append(bits)
        else:
            test.append((key,replay(unit,rs,bits,'original')['executed_failure']))
    if not (len(test)==32 and sum(map(len,train.values()))==32):
        raise ValueError('downstream.py invariant failed: len(test)==32 and sum(map(len,train.values()))==32')
    predictions={k:estimate(v,k[1]) for k,v in train.items()}
    results={'fits':{str(k):v for k,v in predictions.items()},'test_failure':metric(y for k,y in test)}
    for forecast in ('joint','independent','rejection_adjusted'):
        loss=[(predictions[k][forecast]-y)**2 for k,y in test]
        results[forecast+'_loss']=metric(loss)
        if forecast=='joint':
            joint=loss
        else:
            results[forecast+'_minus_joint_loss']=metric(x-y for x,y in zip(loss,joint))
    return results


def analyze(rows,parse,metric):
    opening=[r for r in rows if r['stage']=='opening']
    groups=defaultdict(list)
    for r in opening:
        groups[r['unit'],r['arm']].append(r)
    missing=sum(any(parse(r) is None for r in rs) for rs in groups.values())
    out=dict(menus=len(groups),incomplete_menus=missing)
    if missing:
        out['status']='not assessable with incomplete menus'
        return out
    outcomes={}
    for arm in ARMS:
        games={}
        for (unit,a),rs in sorted(groups.items()):
            if a!=arm:
                continue
            rs=sorted(rs,key=lambda r:r['rank'])
            st=state(unit)
            if not ([r['action'] for r in rs]==topdown_chain_candidates(st.spec,[])):
                raise ValueError("downstream.py invariant failed: [r['action'] for r in rs]==topdown_chain_candidates(st.spec,[])")
            bits=[parse(r) for r in rs]
            games[unit]=(rs,bits)
        metrics={}
        for policy in ('original','last_fallback','prerequisite_first'):
            y=[replay(i,rs,bits,policy) for i,(rs,bits) in games.items()]
            outcomes[arm,policy]=[v['executed_failure'] for v in y]
            metrics[policy]={field:metric(v[field] for v in y) for field in y[0]}
            if policy!='original':
                metrics[policy]['paired_failure_change']=metric(x-y for x,y in zip(outcomes[arm,policy],
                                                                                   outcomes[arm,'original']))
        metrics['candidate_accuracy']=metric(np.mean([r['truth']==b for r,b in zip(rs,bits)]) for rs,bits in games.values())
        metrics['predictive_test']=predict(games,metric) if len(games)==64 else 'requires both tiers'
        out[arm]=metrics
    for arm in ('aware','swapped','blind'):
        out[arm+'_minus_neutral']=metric(x-y for x,y in zip(outcomes[arm,'original'],outcomes['neutral','original']))
    out['masked_minus_aware']=metric(x-y for x,y in zip(outcomes['blind','original'],outcomes['aware','original']))
    return out


def next_round(known,parse):
    """Resume deterministically from history. Never make a call from an analysis process."""
    pending=[]
    episodes=[]
    used=set()
    for unit in range(4,20,2):
        for arm in ('aware','blind'):
            st=state(unit)
            optimal=st.cost_to_go()
            trace=[]
            status='budget'
            if not 1<=optimal<=2*st.spec.depth+1:
                raise ValueError('invalid rollout horizon')
            for _ in range(optimal+2):
                if st.won or st.step_idx>=optimal+2:
                    break
                stage=f'game{st.step_idx}' if st.step_idx else 'opening'
                requests=list(menu(unit,st,arm,stage))
                if not requests:
                    raise ValueError('empty menu')
                if len(requests)==1:
                    action=requests[0]['action']
                    mode='singleton'
                else:
                    bits=[]
                    for request in requests:
                        k=request['id']
                        if k not in known:
                            if stage=='opening':
                                raise ValueError('missing opening')
                            pending.append(request)
                            continue
                        used.add(k)
                        if any(known[k].get(name)!=value for name,value in request.items()):
                            raise ValueError('observation path or request mismatch')
                        bits.append(parse(known[k]))
                    if len(bits)<len(requests):
                        status='pending'
                        break
                    if None in bits:
                        raise ValueError('incomplete trajectory, no outcome imputation')
                    index=bits.index(1) if any(bits) else 0
                    mode='accept' if any(bits) else 'fallback'
                    action=requests[index]['action']
                step=st.step_idx
                ok,obs=st.step(action)
                if st.step_idx!=step+1:
                    raise ValueError('rollout failed to advance')
                trace.append(dict(action=action,mode=mode,success=ok,observation=obs))
            if st.won:
                status='won'
            episodes.append(dict(unit=unit,arm=arm,steps=st.step_idx,status=status,trace=trace,
                                 wasted_steps=sum(not r['success'] for r in trace),cost_remaining=st.cost_to_go()))
    if any(r.get('stage','').startswith('game') and k not in used for k,r in known.items()):
        raise ValueError('unreachable trajectory')
    return pending,episodes


def rollout(pilot,tier1,rounds,output):
    from analysis import checked,parse,gate,identity,dump,metric
    p=checked('craft_pilot',pilot)
    if not gate(p)['behavior']:
        raise ValueError('unqualified behavior')
    rows=checked('craft_1',tier1)
    if any(parse(r) is None for r in rows if r['stage']=='opening'):
        raise ValueError('opening panel incomplete')
    for path in rounds:
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
    version=identity(p+rows)
    known={r['id']:r for r in rows}
    if len(known)!=len(rows) or any(r.get('draw',0) or r.get('temperature') is not None for r in rows):
        raise ValueError('noncanonical experiment or duplicate request')
    pending,episodes=next_round(known,parse)
    out=dict(version=version,pending=len(pending),episodes=episodes)
    if pending:
        out['next_manifest']=write(pending,output)
    else:
        for e in episodes:
            e['win']=int(e['status']=='won')
        for field in ('win','wasted_steps','cost_remaining'):
            out[field+'_blind_minus_aware']=metric(b[field]-a[field] for a,b in zip(episodes[::2],episodes[1::2]))
    return dump(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot',type=Path)
    parser.add_argument('tier1',type=Path)
    parser.add_argument('rounds',type=Path,nargs='*')
    parser.add_argument('--next',type=Path,required=True)
    a=parser.parse_args()
    print(rollout(a.pilot,a.tier1,a.rounds,a.next))
