"""Numeric release and paired analysis for the separately gated generated-answer instrument."""
from collections import Counter
import numpy as np
try:
    from . import game
except ImportError:
    import game


def contrast(x,y,flip=False):
    d=np.subtract(x,y,dtype=float)
    n=len(d)
    rng=np.random.default_rng(20261218)
    bm=d[rng.integers(0,n,size=(2000,n))].mean(axis=1)
    lo,hi=np.quantile(bm,[.025,.975])
    out=dict(n=n,mean=round(float(d.mean()),4),ci95=[round(float(lo),4),round(float(hi),4)],
             worse=int((d>0).sum()),better=int((d<0).sum()),tied=int((d==0).sum()))
    if flip:
        null=np.abs((rng.choice((-1.,1.),size=(10000,n))*d).mean(axis=1))
        out['p_flip']=float((int((null>=abs(d.mean())-1e-12).sum())+1)/10001)
    return out


def project(scope,records):
    out=[]
    for g in records:
        item=[]
        for name in game.SCOPE[scope][2]:
            path=g['paths'][name]
            # Keep only acceptance bits and terminal category, ordered by game and policy.
            item.append([('won','budget','incomplete').index(path['status']),[x[3] for x in path['trace']]])
        out.append(item)
    return out


def reconstruct(scope,compact):
    records=[]
    consistent={}
    for spec,item in zip(game.specifications(scope),compact,strict=True):
        rec=dict(game=spec.game_id,mode=spec.obs_mode,depth=spec.depth,
                 first=game.baseline(spec,'first'),last=game.baseline(spec,'last'),oracle=game.baseline(spec,'oracle'),paths={})
        for name,(code,steps) in zip(game.SCOPE[scope][2],item,strict=True):
            if type(code)!=int or code not in range(3) or type(steps)!=list:
                raise ValueError('invalid path')
            st=game.fresh(spec)
            trace=[]
            for bits in steps:
                if st.won or st.step_idx>=game.BUDGETS[spec.depth]:
                    raise ValueError('path exceeds horizon')
                acts=game.menu(st)
                i,fb=0,False
                if not isinstance(bits,list) or len(bits)!=(len(acts) if len(acts)>1 else 0):
                    raise ValueError('menu width')
                if len(acts)>1:
                    i,fb=game.choice(name,bits)
                    for a,b in zip(acts,bits):
                        key=game.sha(game.encoded(st.messages_for(a,game.ARMS[name])))
                        if consistent.setdefault(key,b)!=b:
                            raise ValueError('conflicting shared draw')
                feas=[int(st.is_feasible(a)) for a in acts]
                ok=game.execute(st,acts,i)
                trace.append([i,int(ok),int(fb),bits,feas])
            if code!=(0 if st.won else 1 if st.step_idx==game.BUDGETS[spec.depth] else 2):
                raise ValueError('invalid terminal category')
            if code==2 and len(game.menu(st))<2:
                raise ValueError('impossible missing singleton')
            rec['paths'][name]=dict(status=('won','budget','incomplete')[code],trace=trace)
        records.append(rec)
    return records


def analyze(scope,records):
    if len(records)!=6*game.SCOPE[scope][1]:
        raise ValueError('scheduled count')
    a={v:[r[v] for r in records] for v in ('first','last','oracle')}
    report=dict(games=len(records),development=scope=='development',full=scope=='full',
                original_calibrated='not assessable',policies={},references={k:sum(v)/len(v) for k,v in a.items()})
    for arm in game.SCOPE[scope][2]:
        paths=[r['paths'][arm] for r in records]
        n_missing=sum(p['status']=='incomplete' for p in paths)
        v=report['policies'][arm]=dict(incomplete=n_missing,scheduled=len(paths),
                                       won=sum(p['status']=='won' for p in paths))
        if n_missing:
            v['analysis']='not assessable'
            continue
        a[arm]=[len(p['trace']) for p in paths]
        failure=[]
        for p in paths:
            failure.append(sum(1-ok for _,ok,_,_,_ in p['trace']))
        v.update(steps_mean=sum(a[arm])/len(paths),failures_mean=sum(failure)/len(paths),
                 steps_by_stratum={f'{mode}_{d}':float(np.mean([t for t,g in zip(a[arm],records)
                        if g['mode']==mode and g['depth']==d]))
                        for d in game.BUDGETS for mode in ('explicit','history_only')})
        counts=Counter()
        for p in paths:
            for i,ok,fb,bits,feas in p['trace']:
                counts.update(fallbacks=fb,harmful_fallbacks=fb*(1-ok),wrong_acceptances=int(bool(bits) and not fb and not ok),
                              useful_rejections=sum(int(y and not b) for b,y in zip(bits,feas)),
                              gross_judgments=len(bits))
                for b,y in zip(bits,feas):
                    counts['feasible' if y else 'infeasible']+=1
                    counts['feasible_accepted' if y else 'infeasible_accepted']+=b
        v['counts']=dict(counts)
    gate=contrast(a['blind'],a['first'],True) if 'blind' in a else None
    passed=bool(gate and gate['ci95'][1]<0)
    report.update(competence=gate,competent=passed)
    if scope=='development':
        return report
    report['effects']='not assessable'
    if not passed or not all(p in a for p in game.ARMS):
        return report
    effects={}
    pairs=[('aware','blind'),('aware','neutral'),('blind','neutral'),('aware_reverse','blind_reverse'),
           ('blind_reverse','blind'),('aware_reverse','aware'),('aware_last_fallback','aware')]
    for left,right in pairs:
        effects[left+'_minus_'+right]=contrast(a[left],a[right],(left,right)==('aware','blind'))
    effects['order_attenuation']=contrast(np.subtract(a['aware'],a['blind']),np.subtract(a['aware_reverse'],a['blind_reverse']))
    report['effects']=effects
    return report
