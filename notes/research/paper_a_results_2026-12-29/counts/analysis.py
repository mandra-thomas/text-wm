"""Run in place with NumPy. Inputs store candidate log odds in integer millionths."""
import csv, gzip, json, itertools, functools, collections
from pathlib import Path
import numpy as np
from decimal import Decimal, getcontext
getcontext().prec=100
root=Path(__file__).resolve().parent
def load(f):return json.load(gzip.open(root/f))
def csvout(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
@functools.lru_cache(None)
def draws(n):return np.random.default_rng(291205).multinomial(n,[1/n]*n,size=10000)/n
def summarize(meta,b,values,t):
    keys=list(values);x=np.array(list(values.values()),float).T
    blocks=np.unique(b);n=len(blocks)
    means=np.stack([x[b==j].mean(0) for j in blocks])
    assert np.allclose(means.mean(0),x.mean(0))
    ci=np.quantile(draws(n)@means,[.025,.975],axis=0);loo=(means.sum(0)-means)/(n-1)
    for j,k in enumerate(keys):
        z=means[:,j]
        t['intervals'].append(dict(**meta,measure=k,mean=float(z.mean()),low=ci[0,j],high=ci[1,j],omit_min=loo[:,j].min(),omit_max=loo[:,j].max(),positive=int((z>0).sum()),negative=int((z<0).sum()),zero=int((z==0).sum()),blocks=' '.join(map(str,z))))
def cube(rows,mode='micro'):
    hs=sorted({r[2] for r in rows});bi={r[2]:r[3] for r in rows}
    assert len({(r[2],r[3]) for r in rows})==len(hs)
    arms=sorted({r[4] for r in rows});laws=[p for p in 'FRNUL' if any(r[7]==p for r in rows)]
    both=len({r[6] for r in rows if r[2]==hs[0]})==2
    x=np.full((len(hs),len(arms),2,2 if both else 1,len(laws),2,2),np.nan)
    if mode=='unrounded':x=x.astype(object)
    for st,m,i,b,arm,o,d,law,c,p,s,y,n,g in rows:
        key=hs.index(i),arms.index(arm),'AB'.index(o),'AB'.index(d) if both else 0,laws.index(law),'AB'.index(c),'sf'.index(p)
        assert np.isnan(x[key])
        if mode=='unrounded':
            dec=(lambda x:Decimal(str(x))) if (round(y,6),round(n,6))==(y,n) else Decimal.from_float
            x[key]=dec(y)-dec(n)
        else:x[key]=s if mode=='micro' else g
    assert np.isfinite(x.astype(float)).all()
    return (x[...,0]-x[...,1])/2,np.array([bi[i] for i in hs]),arms,laws,hs
def views(s):
    for o in ['A','B','mean']:
        for d in (['A','B','mean'] if s.shape[3]==2 else ['fixed']):
            u=s if o=='mean' else s[:,:,'AB'.index(o):'AB'.index(o)+1]
            if d in ['A','B']:u=u[:,:,:,'AB'.index(d):'AB'.index(d)+1]
            yield o,d,u.mean((2,3))
def estimates(x):
    f,r,n=x[:,:3].T;M=(f+r)/2;O=(f-r)/2;H=O-abs(M)
    assert np.array_equal(H>0,(f>0)&(r<0))
    return dict(M=M/1e6,abs_M=abs(M)/1e6,O=O/1e6,H=H/1e6,asymmetry=2*(M-n)/1e6,abs_asymmetry=abs(2*(M-n))/1e6,joint=(H>0)*1.)
def analyze(data,verified=None):
    groups=collections.defaultdict(list);t=collections.defaultdict(list);evidence={};matched={}
    subset={r[2] for r in data if r[0]=='reverse_card'}
    for row in data:
        st,m,i,b,arm,o,d,law,c,p,s,y,n,g=row
        if st!='reverse_card':groups[st,m,'bare' if arm=='bare' else 'other'].append(row)
        if st in ['original','reverse_card'] and i in subset and arm in ('aligned','swapped'):
            groups['historical16',m,'other'].append(row)
            groups['initial16' if st=='original' else 'opposite16',m,'other'].append(row)
        if st=='integrated32' and row[6]==historical_entry[i]:groups['same_order32',m,'other'].append(row)
    for (st,m,family),rs in sorted(groups.items()):
        s,blocks,arms,laws,hs=cube(rs)
        meta=dict(panel=st,model=m,houses=len(hs))
        if len(arms)==2 and s.shape[3]==2:
            gaps=(s[...,0]-s[...,1])/1e6;factors={}
            for name in ['1','m','o','d','mo','md','od','mod']:
                w=np.array([(-1)**sum(a for a,l in zip(k,'mod') if l in name) for k in itertools.product(range(2),repeat=3)]).reshape(1,2,2,2,1)
                beta=(gaps*w).mean((1,2,3));factors[name]=(w,beta)
                vals={law:beta[:,j] for j,law in enumerate(laws)}
                vals.update(M=(beta[:,0]+beta[:,1])/2,O=(beta[:,0]-beta[:,1])/2)
                t['factorial'].append(dict(**meta,term=name,**{k:v.mean() for k,v in vals.items()}))
                summarize(dict(**meta,term=name,kind='coefficient'),blocks,vals,t)
            assert np.allclose(gaps,sum(w*v[:,None,None,None,:] for w,v in factors.values()))
        for o,d,u in views(s):
            info=dict(**meta,listing=o,entry=d)
            pair=u[...,0]-u[...,1];vals={}
            for j,arm in enumerate(arms):
                z=pair[:,j];a=estimates(z);y=z-z[:,2:3];adj=estimates(y)
                ok=a['joint'].astype(bool);after=adj['joint'].astype(bool)
                assert np.array_equal(after,(z[:,0]>z[:,2])&(z[:,2]>z[:,1]))
                scores=u[:,j];sign=np.array([[1,-1],[-1,1]])
                def payoff(v):return (.5+.4*(v>0)*sign).mean((1,2))
                raw=scores[:,:2];sub=raw-scores[:,2:3]
                change=dict(restored=~ok&after,damaged=ok&~after)
                count=dict(favorable=int((z[:,0]>0).sum()),reversed=int((z[:,1]<0).sum()),ties_F=int((z[:,0]==0).sum()),ties_R=int((z[:,1]==0).sum()),joint=int(ok.sum()),corrected=int(after.sum()),restored=int(change['restored'].sum()),damaged=int(change['damaged'].sum()),cue_correct=int((raw*sign>0).sum()),cue_after=int((sub*sign>0).sum()),cue_ties=int((raw==0).sum()),cue_ties_after=int((sub==0).sum()))
                q=dict(**info,arm=arm)
                v={**a,**change,'adjusted_joint':adj['joint'],'adjusted_H':adj['H'],'joint_change':adj['joint']-a['joint'],'reward':payoff(raw),'reward_after':payoff(sub),'reward_change':payoff(sub)-payoff(raw)}
                for ix,l in enumerate(laws):
                    v['gap_'+l]=z[:,ix]/1e6;v['abs_gap_'+l]=abs(z[:,ix])/1e6
                t['rankings'].append(dict(**q,**count,**{k:x.mean() for k,x in v.items() if k not in count}))
                summarize(dict(**q,kind='rank'),blocks,v,t)
                if len(arms)==2:matched[st,m,o,d,arm]=(hs,blocks,a)
                if verified and st in verified and m in verified[st]:
                    check=verified[st][m][arm]['average' if o=='mean' else o]
                    assert [count[k] for k in ('joint','corrected','restored','damaged','cue_correct','cue_after')]==[check['raw']['joint'],check['centered']['joint'],check['restored'],check['damaged'],check['raw']['cue_correct'],check['centered']['cue_correct']]
                    for k,tag in [('M','midpoint'),('abs_M','absolute_midpoint'),('H','margin'),('O','response')]:assert abs(a[k].mean()-check['raw']['mean_'+tag])<1e-10
            if len(arms)!=2:continue
            assert arms==['aligned','swapped']
            x,y=pair[:,0],pair[:,1];k=(x-y)/2e6
            if o==d=='mean':assert np.allclose(k,factors['m'][1])
            v={'K_'+l:k[:,j] for j,l in enumerate(laws)}
            v['K_info']=k[:,:2].mean(1);v['total']=v['K_info']-k[:,2];v['delta_O']=k[:,0]-k[:,1]
            if len(laws)==5:
                v['K_unequal']=k[:,3:].mean(1);v['frequency']=v['K_unequal']-k[:,2];v['residual']=v['K_info']-v['K_unequal']
                assert np.allclose(v['total'],v['frequency']+v['residual'])
            x=x[:,:2];y=y[:,:2]
            parts=dict(directed=(x>0)&(y<0),reverse=(x<0)&(y>0),ties=(x==0)|(y==0),unchanged=x*y>0)
            assert np.all(sum(parts.values())==1)
            parts.update(agreement=np.column_stack([x[:,0]>0,y[:,1]<0]),conflict=np.column_stack([y[:,0]>0,x[:,1]<0]),aligned_correct_exchanged_wrong=np.column_stack([x[:,0]>0,x[:,1]<0])&np.column_stack([y[:,0]<0,y[:,1]>0]),exchanged_correct_aligned_wrong=np.column_stack([y[:,0]>0,y[:,1]<0])&np.column_stack([x[:,0]<0,x[:,1]>0]))
            assert np.array_equal(parts['directed'],parts['agreement']&np.column_stack([y[:,0]<0,x[:,1]>0]))
            t['mapping'].append(dict(**info,**{k:w.mean() for k,w in v.items()},**{k:int(w.sum()) for k,w in parts.items()}))
            if verified and st in verified and m in verified[st]:
                check=verified[st][m]['aligned_vs_swapped']['average' if o=='mean' else o]
                assert parts['directed'].sum()==check['directed_switches']
                for label,n in zip('FRN',['18','2','10']):assert abs(v['K_'+label].mean()-check['by_rule'][n]['mean_half_difference'])<1e-10
            v.update({k:w.mean(1) for k,w in parts.items()})
            v['agreement_minus_conflict']=v['agreement']-v['conflict']
            summarize(dict(**info,kind='mapping'),blocks,v,t)
            if st=='integrated32':evidence[o,d]=k
    for src,dst in [('initial16','opposite16'),('initial16','historical16'),('original','same_order32'),('same_order32','integrated32'),('original','integrated32')]:
        for (name,m,o,d,arm),(hs,b,x) in matched.items():
            if name!=src:continue
            key=dst,m,o,('mean' if dst in ('historical16','integrated32') else 'fixed'),arm
            if key not in matched:continue
            ids,blocks,y=matched[key];assert ids==hs and np.array_equal(blocks,b)
            v={k:y[k]-x[k] for k in ['O','abs_M','H','joint','M']}
            assert np.allclose(v['H'],v['O']-v['abs_M'])
            info=dict(panel=src+'_to_'+dst,model=m,listing=o,entry=d,arm=arm,houses=len(hs))
            t['matched'].append(dict(**info,**{k:z.mean() for k,z in v.items()}))
            summarize(dict(**info,kind='change'),blocks,v,t)
    return t
def external():
    z=collections.defaultdict(dict)
    for m,mode,i,o,r,c,ans in load('answers.json.gz'):z[m,mode,i,o][r,c]=ans
    rows=[]
    for (m,mode,i,o),v in sorted(z.items()):
        assert len(v)==6
        labels=[]
        for r in 'FR':
            a,b=v[r,'A'],v[r,'B']
            labels.append('unresolved' if None in (a,b) else 'constant_'+a if a==b else 'correct' if (a=='Yes')==(r=='F') else 'inverted')
        rows.append(dict(model=m,mode=mode,scene=i,order=o,F=labels[0],R=labels[1],joint=int(labels==['correct']*2),constant_all=int(len({v[r,c] for r in 'FR' for c in 'AB'})==1 and None not in v.values()),unresolved=sum(a is None for a in v.values())))
    assert sum(r['joint'] for r in rows if r['model']=='qwen' and r['mode']=='deliberate')==9
    return rows
def run():
    data=load('scores.json.gz');global historical_entry
    historical_entry={r[2]:r[6] for r in data if r[0]=='original' and r[4]=='aligned'}
    for f in sorted(root.glob('integrated-*.json.gz')):data+=json.load(gzip.open(f))
    t=analyze(data,json.loads((root/'verified.json').read_text()));t['retrieval']=external()
    for k,rs in t.items():csvout(k,rs)
    print({k:len(v) for k,v in t.items()})
if __name__=='__main__':run()
