"""Stratified whole-game uncertainty for absolute costs, direct contrasts and bound endpoints."""
import argparse, numpy as np
from core import *
RNG = np.random.default_rng(2026122503)
W = np.zeros((20000,180))
for i in range(6):
    idx=RNG.integers(0,30,size=(len(W),30))
    W[:,i*30:(i+1)*30]=np.stack([(idx==k).sum(1) for k in range(30)],1)
req(np.all(W.sum(1)==180),'weights')
def interval(est,boot):
    valid=boot[np.isfinite(boot)]
    return dict(estimate=float(est),ci95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,invalid=len(boot)-len(valid))
def many(x):
    keys=list(x);mat=np.array(list(x.values()),dtype=float).T
    boot=(W@mat)/180
    return {k:interval(mat[:,j].mean(),boot[:,j]) for j,k in enumerate(keys)}
def endpoints(cells):
    ratios=dict(false_accept=('infeas_acc','infeas'),true_accept=('feas_acc','feas'),
       failure_if_passed=('failed_passed','passed'),failure_if_default=('failed_default','default'),
       default_rate=('default','scored'),coverage=('passed','scored'),recovery=('recovered','followed'),
       lag_to_progress=('lag','progress'),missed_if_feasible=('missed','feas'))
    names=sorted(set.union(*(set(x) for x in cells))|set(sum(ratios.values(),())))
    mat=np.array([[x.get(k,0) for k in names] for x in cells],dtype=float)
    total=dict(zip(names,mat.sum(0)));boots=dict(zip(names,(W@mat).T))
    stats={k:interval(total[k]/180,boots[k]/180) for k in names}
    for label,(a,b) in ratios.items():
        if total[b]==0: stats[label]=None;continue
        stats[label]=interval(total[a]/total[b],np.divide(boots[a],boots[b],out=np.full(len(W),np.nan),where=boots[b]!=0))
    return dict(totals=total,stats=stats)
CONTRASTS=dict(D_B={'AB':1,'BB':-1},D_A={'AA':1,'BA':-1},T_A={'AA':1,'AB':-1},T_B={'BA':1,'BB':-1},
               interaction={'AA':1,'BA':-1,'AB':-1,'BB':1},diagonal={'AA':1,'BB':-1},
               shown_neutral={'AA':1,'NN':-1},neutral_omission={'NN':1,'BB':-1})
FALL=dict(shown_saving={'AA':1,'AA_fallback':-1},omission_saving={'BB':1,'BB_fallback':-1},
          fallback_gap={'AA_fallback':1,'BB_fallback':-1},
          gap_attenuation={'AA':1,'BB':-1,'AA_fallback':-1,'BB_fallback':1})
def cpu(path):
    data=read(path/'replay.json')
    req([x['game'] for x in data]==[s.game_id for s in SPEC],'roster')
    exact={p:np.array([x['cells'][p]['steps'] for x in data]) for p in data[0]['cells']}
    exact.update({k:np.array([x['controls'][k] for x in data]) for k in data[0]['controls']})
    endpoints_by_policy={k:endpoints([x['cells'][k] for x in data]) for k in ('BB','AA','NN')}
    vec={k:np.stack([v,v]) for k,v in exact.items()}
    inventory={}
    for p in data[0]['partial']:
        vec[p]=np.array([[x['partial'][p][k] for x in data] for k in ['lo','hi']])
        inventory[p]={k:sum(x['partial'][p][k] for x in data) for k in ['complete','seen','missing_now','remaining_max']}
    for k,c in {**CONTRASTS,**FALL}.items():
        vec[k]=sum(w*(vec[p] if w>0 else vec[p][::-1]) for p,w in c.items())
    req(all((x[0]<=x[1]).all() for x in vec.values()),'inverted endpoints')
    bounds={side:many({k:v[i] for k,v in vec.items()}) for i,side in enumerate(['lo','hi'])}
    open_data={k:[x['openings'][k] for x in data] for k in data[0]['openings']}
    openings={}
    for label,v in open_data.items():
        z=endpoints([dict(x,scored=1,passed=x['covered']) for x in v])
        z['stats']={k:f for k,f in z['stats'].items() if k in set(v[0])|{'coverage','false_accept','true_accept','default_rate'}}
        z['totals']={k:f for k,f in z['totals'].items() if k in set(v[0])}
        openings[label]=z
    contrast={}
    for a,b in [('A_B','B_B'),('A_A','B_A'),('A_A','B_B'),('A_A','A_B'),('B_A','B_B'),('A_N','N_N'),('A_A','N_N'),('N_N','B_B')]:
        for k in ('fail','default','infeas_acc','feas_acc'):
            num=np.array([x[k]-y[k] for x,y in zip(open_data[a],open_data[b])])
            den=np.array([x[k.split('_')[0]] if k.endswith('_acc') else 1 for x in open_data[a]])
            contrast[f'{a}-{b}/{k}']=interval(num.sum()/den.sum(),(W@num)/(W@den))
    write(path/'metrics.json',dict(inventory=inventory,bounds=bounds,original=endpoints_by_policy,
                                  opening=openings,opening_differences=contrast))
    for k in ('D_B','D_A','T_A','T_B','interaction','diagonal','AA_fallback','BB_fallback',
              'shown_saving','omission_saving','fallback_gap','gap_attenuation'):
        print(path.name,k,*[(round(bounds[s][k]['estimate'],5),np.round(bounds[s][k]['ci95'],4).tolist()) for s in ['lo','hi']])
def divergence(a,b):
    for i,(u,v) in enumerate(zip(a['trace'],b['trace'])):
        req(u['cands']==v['cands'] and u['feas']==v['feas'],'prior to divergence')
        if u['action']!=v['action']:
            r=dict(different=1,position=i+1)
            for side,t,row in [('left',u,a),('right',v,b)]:
                r[side+'_failed']=int(not t['ok']);r[side+'_default']=int(t['fb'])
                delay=next((j-i for j in range(i,len(row['trace'])) if row['trace'][j]['ok']),None)
                if delay is not None:r[side+'_delay']=delay;r[side+'_progress']=1
            return r
    req(len(a['trace'])==len(b['trace']),'missing action')
    return dict(different=0)
def finalize(all_rows):
    req(len(all_rows)==180 and all(set(r)=={'AA','AB','BA','BB','NN'} and
        all(v['game_id']==sp.game_id for v in r.values()) for r,sp in zip(all_rows,SPEC)), 'incomplete cohort')
    sums=[{p:summarize(v) for p,v in row.items()} for row in all_rows]
    results={p:endpoints([r[p] for r in sums]) for p in sums[0]}
    pairs={}
    for p,q in [('AB','BB'),('AA','BA'),('AA','AB'),('BA','BB'),('AA','BB'),('AA','NN'),('NN','BB')]:
        rows=[divergence(r[p],r[q]) for r in all_rows]
        stat=endpoints(rows)
        labels=set().union(*(r.keys() for r in rows))
        for field in ('stats','totals'):
            stat[field]={k:v for k,v in stat[field].items() if k in labels}
        for name,u,v in [('mean_position','position','different'),('left_mean_delay','left_delay','left_progress'),
                         ('right_mean_delay','right_delay','right_progress')]:
            a,b=[np.array([r.get(k,0) for r in rows]) for k in [u,v]]
            if b.sum():
                denom=W@b
                stat[name]=interval(a.sum()/b.sum(),np.divide(W@a,denom,out=np.full(len(W),np.nan),where=denom!=0))
        pairs[f'{p}-{q}']=stat
    labels=['steps','win','fail','missed','default','passed','failed_default','failed_passed','recovered',
            'feas','feas_acc','infeas','infeas_acc','bypass','scored']
    diffs={}
    for label in labels:
        contrasts={k:np.array([sum(r[p][label]*w for p,w in cf.items()) for r in sums]) for k,cf in CONTRASTS.items()}
        for left,right in [('D_B','T_A'),('D_A','T_B')]:
            req(np.array_equal(contrasts[left]+contrasts[right],contrasts['diagonal']),'identity')
        req(np.array_equal(contrasts['D_A']-contrasts['D_B'],contrasts['T_A']-contrasts['T_B']),'interaction')
        diffs[label]=many(contrasts)
    return dict(by_policy=results,differences=diffs,first_divergence=pairs)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args=parser.parse_args()
    for model in MODELS: cpu(args.out/model)
