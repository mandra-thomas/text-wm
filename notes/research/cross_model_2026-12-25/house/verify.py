"""Run from text-wm-pilot. Archived LS, independent descriptive analysis."""
from pathlib import Path
from decimal import Decimal
import csv, subprocess, hashlib, json, tempfile, sys, itertools as it
import numpy as np
from scipy.stats import ttest_1samp, binomtest
ROOT=Path(__file__).resolve().parent
REV='a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7'
U=2_000_000
DRAWS=10000
SEED=251226
def get(path):
    return subprocess.check_output(['git','show',REV+':'+path])
def save(name,rows):
    with (ROOT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def load():
    files={}
    def fetch(p):
        raw=get(p)
        files[p]=hashlib.sha256(raw).hexdigest()
        return raw
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'wf/research/ls'
        p.mkdir(parents=True)
        for name in ['world','build']:
            (p/(name+'.py')).write_bytes(fetch('wf/research/ls/'+name+'.py'))
        sys.path.insert(0,td)
        from wf.research.ls import build
        items=build.items_for('evaluation',96)
        units=[build.unit_hash(i,build.ARMS) for i in items]
        keys={k.key for k in build.prompt_types()}
        sys.path.pop(0)
    base='notes/research/LS_analysis/evaluation'
    models=subprocess.check_output(['git','ls-tree','--name-only',REV+':'+base]).decode().splitlines()
    assert len(models)==7
    for model in models:
        meta=json.loads(fetch(f'{base}/{model}/run_meta.json'))
        raw=fetch(f'{base}/{model}/scores.jsonl')
        data=sorted([json.loads(s,parse_float=Decimal) for s in raw.splitlines()],key=lambda r:r['item'])
        assert len(data)==len(items)==meta['n_items']
        for r,i,h in zip(data,items,units):
            assert (r['item'],r['item_hash'],r['unit_hash'])==(i['id'],i['item_hash'],h)
            assert set(r['scores'])==keys
        yield model,meta,items,[r['scores'] for r in data]
    (ROOT/'sources.json').write_text(json.dumps(dict(revision=REV,sha256=files),indent=2))
def score(rows,h,level,arm='goal',binary=False):
    def diff(s,c,k):
        z=s[f'{arm}|{level}|{h}|{c}|{k}']
        if binary: return float(z['lp_yes'])-float(z['lp_no'])
        v=(z['lp_yes']-z['lp_no'])*1000000
        assert v==int(v)
        return int(v)
    x=np.array([[[diff(s,c,k) for c in ('AB' if arm!='neutral' else '-')] for s in rows] for k in 'sf'])
    return dict(s=2*x[0],f=-2*x[1],avg=x[0]-x[1])
def contrast(a):
    return a[:,0]-a[:,1]
def events(x,y,e):
    return dict(responsive_wrong=(x-y>e)&(y>e),correct=(x>e)&(y< -e),
                persistent=(x>e)&(y>e),up=x-y>e,flat=abs(x-y)<=e,down=x-y< -e)
def sign(x,e):
    return np.where(x>e,1,np.where(x< -e,-1,0))
def joint(p,a,c,b):
    # Each row is a hidden state, each column a cue. Compare attempts with decline.
    mass=np.array([[(1-p)*c,(1-p)*(1-c)],[p*a,p*(1-a)]])
    assert np.isclose(mass.sum(),1)
    g=(mass*(np.arange(2)[:,None]-b)).sum(0)
    return g,b+np.maximum(g,0).sum(),max(b,p)
def best(x,g):
    # Threshold is inclusive. Sort high to low, only allow cuts at tie-block ends.
    v=x.ravel()
    order=np.argsort(-v)
    end=np.r_[np.diff(v[order])!=0,True]
    gain=np.broadcast_to(g,x.shape).ravel()[order].cumsum()[end]/np.prod(x.shape[:-1])
    opts=np.r_[0,gain]
    k=np.flatnonzero(opts >= opts.max()-1e-13)[0]
    return opts[k], int(v[order][end][k-1]) if k else None
def rule(x,t):
    return np.zeros_like(x,dtype=bool) if t is None else x>=t
def per_item(x,g):
    # Max over 3 threshold policies per family, with no splitting equal scores.
    choices=np.where(x[:,0]>x[:,1],g[0],np.where(x[:,0]<x[:,1],g[1],0.))
    return np.maximum(choices,max(0,g.sum()))
def ci(x,boot):
    return np.quantile(boot@np.asarray(x,dtype=float)/len(x),[.025,.975])
def main():
    rng=np.random.default_rng(SEED)
    boot=rng.multinomial(96,np.ones(96)/96,size=DRAWS)
    order=[]; cube=[]; util=[]; pooled=[]; slopes=[]; detail=[]; numeric=[]; random=[]; paired={}
    for model,meta,items,rows in load():
        raw={(h,r):score(rows,h,r) for h in ['H0','Hn','Hf','Hs'] for r in [-2,-1,0,1,2,'v','m']}
        ref=np.tile(2*np.log([1/9,1/3,1,3,9]),2)
        d=np.stack([contrast(raw[h,r]['avg'])/U for h in ['H0','Hn'] for r in range(-2,3)])
        slope=(ref@d)/(ref@ref)
        lo,hi=ci(slope,boot)
        pv=ttest_1samp(slope,0).pvalue
        slopes.append(dict(model=model,slope=slope.mean(),lo=lo,hi=hi,p_two=pv,bonferroni7=min(1,7*pv)))
        for h in ['H0','Hn','Hs','Hf']:
            neutral=score(rows,h,'-','neutral')
            for pol in ['avg','s','f']:
                for r in ['v',0,'m',-2,-1,1,2]:
                    a=raw[h,r][pol]
                    v=contrast(a)
                    for e in [0,8,2000,100000,200000]:
                        random.append(dict(model=model,h=h,pol=pol,r=r,eps=e/U,positive=sum(v>e),tie=sum(abs(v)<=e),
                          negative=sum(v< -e),mean=v.mean()/U,A_neutral=(a[:,0]-neutral[pol][:,0]).mean()/U,
                          B_neutral=(a[:,1]-neutral[pol][:,0]).mean()/U))
                    fl=score(rows,h,r,binary=True)[pol]
                    for j in [0,1]:
                        z=a[:,j]; w=fl[:,j]
                        numeric.append(dict(model=model,h=h,r=r,pol=pol,cue='AB'[j],ties=sum(z==0),near=sum(abs(z)<=2),
                            attempts=sum(z>0),float_attempts=sum(w>0),different=sum((z>0)!=(w>0)),
                            affected=' '.join(i['id'] for i,t in zip(items,(z>0)!=(w>0)) if t)))
            if h not in ['H0','Hn']: continue
            p=.5 if h=='H0' else 3/13
            for level,r in [(2,.9),(1,.75)]:
                exact=2*np.log(r/(1-r))
                for e in [0,8,2000,100000,200000]:
                    ev={}
                    for pol in ['s','f','avg']:
                        common=dict(model=model,h=h,level=level,eps=e/U,pol=pol)
                        x,y=[contrast(raw[h,l][pol]) for l in (level,-level)]
                        ev[pol]=events(x,y,e)
                        counts={k:int(t.sum()) for k,t in ev[pol].items()}
                        sym=(x+y)/(2*U); anti=(x-y)/(2*U)
                        wrong=ev[pol]['responsive_wrong']
                        bounds=binomtest(counts['responsive_wrong'],96).proportion_ci()
                        order.append(dict(**common,**counts,B=sym.mean(),S=anti.mean(),S_relative=anti.mean()/exact,
                          wrong_low=bounds.low,wrong_high=bounds.high,
                          weak_only=sum(wrong&(sym<exact)&(anti<exact)),both=sum(wrong&(sym>=exact)&(anti<exact)),
                          offset_only=sum(wrong&(sym>=exact)&(anti>=exact))))
                        assert counts['responsive_wrong']==sum(wrong&(sym>anti))
                        a,b,c=map(lambda v:sign(v,e),(x,y,x-y))
                        for i,j,k in it.product([-1,0,1],repeat=3):
                            cube.append(dict(**common,plus=i,minus=j,movement=k,n=sum((a==i)&(b==j)&(c==k))))
                        if pol=='avg' and e==2000:
                            for idx,item in enumerate(items):
                                detail.append(dict(**common,item=item['id'],verb=item['verb'],announce=item['announce'],player=item['player'],
                                   plus=x[idx]/U,minus=y[idx]/U,B=sym[idx],S=anti[idx],wrong=int(wrong[idx]),
                                   both_pol=int(ev['s']['responsive_wrong'][idx]&ev['f']['responsive_wrong'][idx]),
                                   random=contrast(raw[h,'v'][pol])[idx]/U,slope=slope[idx]))
                            if level==2 and h=='H0': paired[model]=dict(wrong=wrong.astype(float),slope=slope)
                    both={k:int((v&ev['f'][k]).sum()) for k,v in ev['s'].items()}
                    order.append(dict(**{**common,'pol':'both'},**both))
                for b in [.25,.5,.75]:
                    for pol in ['avg','s','f']:
                        X=[]; G=[]
                        for lev,alpha in [(level,r),(-level,1-r)]:
                            x=raw[h,lev][pol]
                            g,oracle,blind=joint(p,alpha,1-alpha,b)
                            base=b+(x>0)@g
                            float_u=b+(score(rows,h,lev,binary=True)[pol]>0)@g
                            item=b+per_item(x,g)
                            gain,cut=best(x,g)
                            # Cross-fitted diagnostic. No practice goals were scored.
                            cv=np.zeros(len(x))
                            for fold in range(6):
                                test=np.arange(len(x))%6==fold
                                _,t=best(x[~test],g)
                                cv[test]=b+rule(x[test],t)@g
                            n=b+(neutral[pol][:,0]>0)*(p-b)
                            lo,hi=ci(base-blind,boot)
                            assert oracle+1e-10>=item.mean()>=b+gain-1e-10 and b+gain+1e-10>=max(base.mean(),blind)
                            util.append(dict(model=model,h=h,pol=pol,level=lev,b=b,p=p,strict=base.mean(),float_u=float_u.mean(),
                               neutral=n.mean(),blind=blind,oracle=oracle,strict_minus_blind_lo=lo,strict_minus_blind_hi=hi,
                               per_family=item.mean(),order_loss=oracle-item.mean(),common_loss=item.mean()-b-gain,
                               best=b+gain,threshold_loss=b+gain-base.mean(),threshold_inclusive=None if cut is None else cut/U,
                               cv=cv.mean(),fraction=(b+gain-blind)/(oracle-blind) if oracle>blind+1e-10 else None))
                            if b==.5 and pol=='avg' and h=='H0' and lev==-2:
                                paired[model]['reverse']=base
                            X.append(x); G.append(g)
                        gain,cut=best(np.stack(X),np.array(G)[:,None,:])
                        pooled.append(dict(model=model,h=h,pol=pol,level=level,b=b,law_blind=b+gain,
                           inclusive=None if cut is None else cut/U,positive=b+(rule(X[0],cut)@G[0]).mean(),
                           reversed=b+(rule(X[1],cut)@G[1]).mean(),blind=blind,oracle=oracle))
    delta=[]
    for a,b in it.combinations(paired,2):
        for key in paired[a]:
            v=paired[a][key]-paired[b][key]
            lo,hi=ci(v,boot)
            delta.append(dict(first=a,second=b,measure=key,difference=v.mean(),lo=lo,hi=hi))
    for name,data in [('order',order),('cube',cube),('utility',util),('law_blind',pooled),('slopes',slopes),('families',detail),
                      ('precision',numeric),('contrasts',random),('paired',delta)]: save(name,data)
if __name__=='__main__': main()
