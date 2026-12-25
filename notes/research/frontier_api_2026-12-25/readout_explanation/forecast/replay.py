"""Offline, retrospective behavioral forecasting. Public coded panels only."""
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction as F
import argparse, hashlib, json, sys, csv, itertools
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
TARGETS=(('deepseek-v4-pro','none','prediction'),('gpt-6.3-astra','low','prediction'),
         ('gpt-6.1-terra','none','decision'),('gpt-6.2-sol','low','decision'),('gpt-6.3-astra','low','decision'))
def require(ok,why):
    if not ok: raise ValueError(why)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def identity(r):
    return tuple(tuple(r[k]) if type(r[k])==list else r[k] for k in
                 ('family','section','level','cue','hist','prior','posterior','treatment'))
def context(r):
    text,sep,_=r['messages'][-1]['content'].rpartition('\n\nQuestion:')
    require(bool(sep),'renderer question');return text

def read(base):
    h=base/'reliability_interventions';v=base/'variable_thresholds'
    sys.path[:0]=list(map(str,(h,v,h/'score')))
    import panels,analyze,instrument,threshold_design as td,threshold_analysis as ta
    require(Path(panels.__file__).resolve().parent==h and Path(td.__file__).resolve().parent==v,'renderer location')
    generator=panels.configure(base/'house').ls
    files={};status={};data={};scores={};lex={}
    def pin(f): files[str(f.relative_to(base))]=digest(f)
    def get(f): pin(f);return json.loads(f.read_bytes())
    for f in (h/'panels.py',h/'analyze.py',h/'index.json',h/'score/instrument.py',v/'threshold_design.py',
              v/'threshold_analysis.py',base/'house/pilot.py'):pin(f)
    def item(i):
        if i not in lex:
            a=generator.make_item('evaluation',i)
            lex[i]=(set([a['A'],a['B']]),a['verb'])
            require(len(lex[i][0])==2,'lexical identity')
        return lex[i]
    def row(r,y,c=.5,x=None):
        i=int(r['family'].split('-')[-1]);item(i)
        prior=F(*r['prior']); w=F(5+(-2 if r['cue']=='B' else 2)*r['level'],10)
        p={'H0':prior*w/(prior*w+(1-prior)*(1-w)),'Hs':1,'Hf':0}[r['hist']]
        require(p==F(*r['posterior']),'posterior mismatch')
        return dict(f=i,p=float(p),c=c,level=r['level'],cue=r['cue'],prior=float(prior),t=r['treatment'],
                    label=r['attempt_label'],first=r['attempt_first'],x=np.nan if x is None else x,y=y)
    def pair(d,stem):
        a,b=[d/(stem+'.'+k+'.json') for k in ('observations','summary')]
        if not (a.exists() and b.exists()):return None
        return get(a),get(b)
    for m,e,t in TARGETS:
        d=h/'live'/m/e
        for stage in ('core8','fixed8','to24'):
            stem='hetero_'+t+'_'+stage; name='/'.join([m,e,t,stage])
            pair0=pair(d,stem)
            if pair0 is None:status[name]='no complete released pair';continue
            src,report=pair0
            require((src['model'],src['effort'],src['readout'])==(m,e,t),'wrong model, effort or instrument')
            require(panels.canonical(analyze.replay(src))==panels.canonical(report) and report['gate']['behavior'] is True,'behavioral qualification')
            rows=analyze.templates(stem);bits=src['panels'][stem]
            data[m,e,t,stage]={identity(r):(r,b) for r,b in zip(rows,bits)}
            require(len(data[m,e,t,stage])==len(rows),'nonunique intervention')
            status[name]=dict(Counter(str(b) for b in bits))
            if m!='deepseek-v4-pro':continue
            pair1=pair(d,'hetero_score_'+stage);key=name.replace('/prediction/','/score/')
            if pair1 is None:status[key]='no complete released pair';continue
            obs,summary=pair1
            if stage == 'to24':
                # These observations cover the additional sixteen families only.
                summary = summary['additional_16']
            require(get(d/'hetero_score_pilot.summary.json')['gate']['score'] is True,'score qualification')
            require(len(obs)==2*len(rows)==summary['scheduled'],'score roster')
            require(sum(a['odds'] is not None for a in obs)==summary['exact'],'score counts')
            mapped={a['id']:a for a in obs};require(len(mapped)==len(obs),'duplicate score')
            for r in rows:
                u=[]
                for q in ('s','f'):
                    expected=instrument.polarize(r,q);o=mapped[expected['id']]
                    require(identity(r)==identity(o) and o['readout']==q and context(expected)==context(r),'score match')
                    u.append(o['odds'])
                val=np.nan if None in u else (u[0]-u[1])/2
                require(None in u or np.isfinite(val),'nonfinite odds')
                scores[stage,identity(r)]=val
            status[key]=dict(exact=summary['exact'],scheduled=len(obs))
    sets=[]
    for (m,e,t,stage),d in data.items():
        pred=data.get((m,e,'prediction',stage)) if t=='decision' else None
        if pred:require(pred.keys()==d.keys(),'readout support mismatch')
        channel='binary' if pred else ('event' if m=='deepseek-v4-pro' and (stage,next(iter(d))) in scores else 'none')
        sections=defaultdict(list)
        for k,(r,y) in d.items():
            x=None
            if pred:
                rp,z=pred[k]; require(context(rp)==context(r),'different context')
                x=z if z>=0 else None
            if channel=='event':x=scores[stage,k]
            sections[r['section']].append(row(r,y,x=x))
        for section,rs in sections.items():
            sets.append(((m,e,t,stage,section,channel),rs))
    for m in td.MODELS:
        pair0=pair(v/'live',m);key=m+'/low/price'
        if not pair0:status[key]='unavailable';continue
        src,report=pair0
        require(src['model']==m and panels.canonical(ta.summary(src))==panels.canonical(report),'price replay')
        if 'grid' not in src or 'anchors' not in src or not report['gate']['passed']:
            status[key]='no admitted complete price and anchor panel';continue
        dec=data[m,'low','decision','fixed8']
        pred=data.get((m,'low','prediction','fixed8')) if 'predictions' in src else None
        roster={(int(r['family'].split('-')[-1]),F(*r['posterior'])*100,r['level'],r['cue'],r['hist'],r['treatment']):k for k,(r,y) in dec.items()}
        require(len(roster)==len(dec),'price roster')
        observations={True:iter(src['anchors']),False:iter(src['grid'])}
        anchors=[];xs=[];group=[]
        for i,p,l,q,hist,t,c in td.design():
            k=roster[i,p,l,q,hist,t];r,b=dec[k]
            y=next(observations[c==50])
            if c==50:anchors.append(b)
            if t not in td.ARM:continue
            x=None
            if pred:
                rp,z=pred[k];require(context(rp)==context(r),'price predictor mismatch')
                if c==50:xs.append(z)
                x=z if z>=0 else None
            group.append(row(r,y,c=c/100,x=x))
        require(anchors==src['anchors'] and xs==src.get('predictions',[]),'price linkage mismatch')
        require(len(group)==80,'main price denominator')
        status[key]=dict(anchors=len(anchors),predictors=len(xs),main=len(group))
        sets.append(((m,'low','decision','price','offset','binary' if pred else 'none'),group))
    return sets,lex,dict(sources=files,admission=status)


def splits(ids,lex,mode):
    families=sorted(set(ids))
    groups=defaultdict(set)
    for f in families:groups[lex[f][1] if mode=='verb' else f].add(f)
    out=[]
    for test in groups.values():
        banned=set().union(*(lex[f][0] for f in test))
        train=[f for f in families if f not in test and banned.isdisjoint(lex[f][0])]
        if not train:return []
        out.append((np.isin(ids,train),np.isin(ids,list(test))))
    return out

def logistic(X,y,tr,te):
    """Ridge logistic MAP, L2 penalty one including intercept, no data tuning."""
    a=X[tr]; b=y[tr]
    if len(b)==0:return np.full(te.sum(),.5)
    v=np.zeros(a.shape[1]);eye=np.eye(len(v))
    for _ in range(80):
        r=expit(a@v)
        grad=a.T@(r-b)+v
        step=np.linalg.solve(eye+a.T@((r*(1-r))[:,None]*a),grad)
        if max(abs(step))<1e-10:break
        def objective(u):return np.logaddexp(0,(1-2*b)*(a@u)).sum()+.5*(u@u)
        old=objective(v);alpha=1
        while alpha>1e-8 and objective(v-alpha*step)>old+1e-12:alpha*=.5
        v-=alpha*step
    else:raise ArithmeticError('fit did not converge')
    return expit(X[te]@v)

def indicators(values):
    index={v:j for j,v in enumerate(sorted(set(values)))}
    return np.eye(len(index))[[index[v] for v in values]]
def fit(rs,lex,mode):
    col=lambda k:np.array([r[k] for r in rs])
    f,y,p,c,x=map(col,['f','y','p','c','x']);n=len(y)
    folds=splits(f,lex,mode)
    if not folds:return None
    style=indicators(col('t'));cue=np.where(col('cue')=='A',1.,-1.)
    law=col('level')/2;prior=2*col('prior')-1
    cells=list(zip(p,c,col('t'),law,cue,prior));cell=indicators(cells)
    m=p-c
    base=np.column_stack((np.ones(n),indicators(list(zip(p,c))),2*m,np.sign(m)))
    opt=np.column_stack((col('label')=='X',col('first')==True)).astype(float)
    if rs[0]['label'] is not None:opt=2*opt-1
    nuisance=np.column_stack((base,style,style*np.sign(m)[:,None],opt))
    goal=np.column_stack((nuisance,cue,style*cue[:,None]))
    interaction=np.column_stack((goal,cue*(2*p-1),style*(cue*(2*p-1))[:,None]))
    rich=np.column_stack((interaction,prior,law,law*cue,cell))
    models={'M0':base,'M0_format':nuisance,'M1':goal,'M2':interaction,'route':rich}
    out={'half':np.full(n,.5),'physical':p.copy(),'optimal':np.where(m==0,.5,(m>0).astype(float))}
    def save(name,idx,q):
        if name not in out:out[name]=np.full(n,np.nan)
        out[name][idx]=q
    counts={}
    for train,test in folds:
        tr=train&(y>=0)
        require(tr.any(),'all training responses unresolved')
        save('model',test,(.5+y[tr].sum())/(1+tr.sum()))
        count=cell[tr].sum(axis=0)
        save('condition',test,cell[test]@((.5+cell[tr].T@y[tr])/(1+count)))
        for key,A in models.items():save(key,test,logistic(A,y,tr,test))
        support=np.zeros(n,dtype=bool)
        if any(r.get('channel','none')!='none' for r in rs):
            known=tr&np.isfinite(x)
            center=cell[known].sum(axis=0)
            support=np.isfinite(x)&((cell@center)>0)
            # Only within-cell deviations are allowed to add information.
            raw=2*expit(x)-1 if rs[0]['channel']=='event' else 2*x-1
            u=cell@((cell[known].T@raw[known])/np.maximum(center,1))
            residual=np.where(support,raw-u,0.)
            save('within',test,logistic(np.column_stack((rich,residual)),y,tr,test))
            save('raw',test,logistic(np.column_stack((rich,np.nan_to_num(raw))),y,tr,test))
            save('M0_readout',test,logistic(np.column_stack((base,np.nan_to_num(raw))),y,tr,test))
        for j in set(f[test]):
            sel=f==j
            counts[int(j)]=dict(training_families=len(set(f[train])),training_answers=int(tr.sum()),
                              support=int((support&sel).sum()),known_predictors=int((np.isfinite(x)&sel).sum()),
                              seen_cells=int(((cell@count>0)&sel).sum()))
    require(all(np.isfinite(q).all() for q in out.values()),'incomplete folds')
    return f,p,c,y,out,counts

PAIRS=[('M0','model'),('M0_format','M0'),('M1','M0_format'),('M2','M1'),('M2','M0_format'),
       ('route','M2'),('M0_readout','M0'),('raw','route'),('within','route'),
       ('within','condition'),('within','model'),('within','M0'),('raw','condition')]
def losses(q,p,c):
    """Columns correspond to all possible target labels, preserving paired differences."""
    eps=1.e-6
    ll=np.clip(q,eps,1-eps)
    b=(q[:,None]-np.arange(2))**2
    return dict(brier=b,logloss=-np.log(np.column_stack((1-ll,ll))),regret_mse=b*(p-c)[:,None]**2)

def endpoints(a,y):
    known=y>=0;chosen=a[np.arange(len(a)),np.maximum(0,y)]
    return np.column_stack((np.where(known,chosen,a.min(axis=1)),np.where(known,chosen,a.max(axis=1))))
def auc(q,y):
    require(len(q)==len(y) and (y>=0).all(),'AUC coverage');n=y.sum()
    if n==0 or n==len(y):return None
    return float((rankdata(np.round(q,12))[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))
def regret(p,c,a):
    return np.maximum(p,c)-p*a-c*(1-a)
def mean(a):
    return float(np.mean(a)) if len(a) else None
def stats(result,mask=None):
    f,p,c,y,out,counts=result
    if mask is None:mask=np.ones(len(y),dtype=bool)
    f,p,c,y=[v[mask] for v in (f,p,c,y)]
    known=y>=0
    all_f=sorted(set(f))
    rates=np.column_stack([regret(p,c,a) for a in (0,1)])
    observed=endpoints(rates,y)
    roster=dict(rows=len(y),valid=int(known.sum()),ties=int((p==c).sum()),families=len(all_f),
                affirmative=int((y==1).sum()),observed_regret_lo=observed[:,0].mean(),
                observed_regret_hi=observed[:,1].mean(),observed_regret_valid=mean(observed[known,0]))
    scores={};aggregate=[];folds=[];contrasts=[]
    for key,Q in out.items():
        q=Q[mask];scores[key]=losses(q,p,c)
        z=dict(estimator=key,**roster)
        for k,a in scores[key].items():
            bounds=endpoints(a,y)
            z[k]=mean(bounds[known,0]);z[k+'_lo'],z[k+'_hi']=bounds.mean(axis=0)
        ranks=[]
        for family in all_f:
            sel=f==family;ok=known&sel
            a=auc(q[ok],y[ok])
            if a is not None:ranks.append(a)
            folds.append(dict(estimator=key,fold=int(family),rows=int(sel.sum()),valid=int(ok.sum()),auc=a,
                              **{k:mean(endpoints(v,y)[ok,0]) for k,v in scores[key].items()},
                              **counts[int(family)]))
        z.update(auc=mean(ranks),auc_families=len(ranks),predicted_regret=mean(regret(p,c,q)),
                 policy_regret=mean(regret(p,c,np.where(np.isclose(q,.5,rtol=0,atol=1e-12),.5,q>.5))))
        aggregate.append(z)
    rng=np.random.default_rng(4425)
    boot=rng.integers(0,len(all_f),(5000,len(all_f)))
    for new,ref in PAIRS:
        if new not in scores:continue
        for k in scores[new]:
            a=endpoints(scores[new][k]-scores[ref][k],y)
            fam=np.array([a[f==j].mean(axis=0) for j in all_f])
            require(np.allclose(fam.mean(axis=0),a.mean(axis=0)),'unbalanced families')
            draws=fam[boot].mean(axis=1)
            contrasts.append(dict(estimator=new,reference=ref,loss=k,valid_delta=mean(a[known,0]),
                                  lo=a[:,0].mean(),hi=a[:,1].mean(),boot_lo=np.quantile(draws[:,0],.025),
                                  boot_hi=np.quantile(draws[:,1],.975),families=len(all_f),
                                  better=int((fam[:,1]<-1e-12).sum()),worse=int((fam[:,0]>1e-12).sum())))
    return aggregate,folds,contrasts

def sensitivity(rows,lex):
    # All largest pairwise noun-disjoint subsets of the eight-family panel.
    ids=sorted(set(r['f'] for r in rows))
    require(len(ids)==8,'disjoint-subset domain')
    for n in range(len(ids),1,-1):
        groups=[g for g in itertools.combinations(ids,n)
                if all(lex[i][0].isdisjoint(lex[j][0]) for i,j in itertools.combinations(g,2))]
        if groups:break
    for g in [tuple(ids)]+groups:
        for extended in [True,False]:
            cohort=[r for r in rows if r['f'] in g and (extended or r['t']!='original')]
            _,_,_,y,forecast,_=fit(cohort,lex,'family')
            for loss in ('brier','logloss'):
                def score(k):
                    return losses(forecast[k],np.full(len(y),.5),np.full(len(y),.5))[loss]
                a=endpoints(score('M1')-score('M0_format'),y)
                yield dict(folds='-'.join(map(str,g)),with_original=extended,loss=loss,rows=len(y),
                           valid=int((y>=0).sum()),valid_delta=mean(a[y>=0,0]),lo=a[:,0].mean(),hi=a[:,1].mean())

def run(base,dest):
    sets,lex,meta=read(base);tables=defaultdict(list)
    meta['skipped_splits']=[]
    for key,rows in sets:
        for r in rows:r['channel']=key[-1]
        if key[3:5]==('fixed8','random'):
            tables['random_sensitivity'].extend(dict(model=key[0],effort=key[1],target=key[2],**r) for r in sensitivity(rows,lex))
        for mode in ('family','verb'):
            label=dict(zip(['model','effort','target','stage','section','predictor'],key),split=mode)
            ans=fit(rows,lex,mode)
            if ans is None:
                meta['skipped_splits'].append(label);continue
            for table,values in zip(('metrics','folds','paired'),stats(ans)):
                tables[table].extend(dict(**label,**r) for r in values)
    dest.mkdir(exist_ok=True,parents=True)
    for table,values in tables.items():
        with (dest/(table+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]),lineterminator='\n')
            writer.writeheader()
            for row in values:writer.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    (dest/'inputs.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print(len(sets),'panels.',{k:len(v) for k,v in tables.items()})

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--release',type=Path,default=HERE.parent)
    a.add_argument('--out',type=Path,default=HERE/'results')
    args=a.parse_args()
    run(args.release.resolve(),args.out)
