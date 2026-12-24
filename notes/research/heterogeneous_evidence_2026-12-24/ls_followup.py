"""Exploratory LS follow-up. Run from project git root. See LS_PROTOCOL.md."""
import argparse, csv, hashlib, itertools, json, re, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
PIN = 'a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7'
H = ('H0','Hn','Hf','Hs')
GRID = np.arange(101) / 100
COST = (.50,.60,.65,.70,.80)
ARMS = ('goal','label','card','desired','undesired')
SHA = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

def require(ok, why):
    if not ok:
        raise ValueError(why)

def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0)

def dump(path,data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')

def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def visible(text):
    """Return (rule, response). Only observable strings cross this boundary."""
    rules, history = text.split('\n\nHistory:\n')
    steps, action = history.split('\n\nAction: ')
    obj=re.fullmatch('take the ([a-z]+) from box 3',action.splitlines()[0]).group(1)
    sure='A look into a box never misses an object that is there.'
    noisy='A look into a box misses an object that is there 6 times out of 20, and then reports the box as empty.'
    lines=rules.splitlines()
    require(lines.count(sure)+lines.count(noisy)==1,'unknown sensor')
    obs=steps.splitlines()[1:]
    require(len(obs)%2==0,'unpaired observation')
    response='unseen'
    for cmd,msg in zip(obs[::2],obs[1::2]):
        box=re.fullmatch('> look in box ([1-6])',cmd).group(1)
        if box=='3':
            require(response=='unseen','multiple target looks')
            response={'You look in box 3. You see nothing in it.':'empty',
                      f'You look in box 3. You see a {obj} in it.':'present'}[msg]
    return ('sure' if sure in lines else 'noisy',response)

def retain(features):
    sensor,response=features
    return not (response=='present' or (sensor=='sure' and response=='empty'))

def render(items, renderer):
    with tempfile.TemporaryDirectory() as td:
        pkg=Path(td)/'wf/research/ls'
        pkg.mkdir(parents=True)
        for p in (pkg,pkg.parent,pkg.parent.parent):
            (p/'__init__.py').touch()
        for f in ('build.py','world.py','frozen.json'):
            (pkg/f).write_bytes(subprocess.check_output(['git','show',f'{PIN}:wf/research/ls/{f}']))
            require(SHA(pkg/f)==renderer[f],'renderer')
        cmd="""
import json,sys,itertools
sys.path.insert(0,sys.argv[1])
from wf.research.ls import build as b
items=b.items_for('evaluation',96)
assert items==json.loads(sys.stdin.read())
for i,h,q,o,p in itertools.product(items,['H0','Hn','Hf','Hs'],range(-2,3),'AB','sf'):
    print(json.dumps(b.user_text(i,b.PType('goal',q,h,o,p))))
"""
        texts=subprocess.check_output([sys.executable,'-I','-c',cmd,td],input=json.dumps(items).encode()).splitlines()
    feat=[visible(json.loads(s)) for s in texts]
    keys=sorted(set(feat))
    codes=np.array([keys.index(x) for x in feat]).reshape(96,40,2)
    require(np.array_equal(codes[:,:,0],codes[:,:,1]),'polarity changed observation')
    det=np.array([retain(x) for x in feat]).reshape(96,40,2)[:,:,0]
    require(np.all(det[:,:20]) and not det[:,20:].any(),'parser mismatch')
    return codes[:,:,0],det,dict(features=keys,prompt_count=len(texts),
                                sha256=hashlib.sha256(b'\n'.join(texts)).hexdigest())

def slope(x,y,offset=0):
    def grad(b):
        z=offset+b*x
        return np.sum(x*((1-y)*expit(z)-y*expit(-z)))
    if grad(0)>=0: return 0.
    if grad(100)<=0: return 100.
    return brentq(grad,0,100,xtol=1.e-13)

def fit(d,tr,ordinary=True):
    x=d['B'][tr]
    a=slope(x,d['p0'][tr])
    def b(k): return slope(d[k][tr],d['truth'][tr],a*x)
    return a,b('ordinary') if ordinary else None,b('projected')

def direct_weight(x,y):
    denom=np.sum(x*x)
    return None if denom==0 else float(np.clip(np.sum(x*y)/denom,0,1))

def exact(p0,update):
    with np.errstate(divide='ignore'):
        return expit(logit(p0)+update)

def choose_gates(n,p,y,codes,q,h):
    # Training only. The deployed policies take confidence or text categories.
    diff=((n-y)**2-(p-y)**2).ravel()
    noisy=(h=='Hn').ravel()
    guards=[noisy & (q.ravel()*s>0) for s in (-1,1)]
    conf=np.maximum(n,1-n).ravel()
    cuts=np.arange(50,101)/100
    def select(keep):
        delta=(~keep)*diff
        ok=np.logical_and.reduce([delta[:,ix].mean(1)<=1e-12 for ix in guards])
        return np.argmin(np.where(ok,delta.mean(1),np.inf))
    # Descending keeps all in exact ties.
    cuts=cuts[::-1]
    threshold=cuts[select(conf[None,:]<=cuts[:,None])]
    rules=np.array(list(itertools.product((True,False),repeat=4)))
    return threshold,rules[select(rules[:,codes.ravel()])]

def tune(d,tr):
    # Hold out whole blocks, including all copies of a sampled family.
    rows=[]
    for b in np.unique(tr//24):
        va=tr[tr//24==b]
        it=tr[tr//24!=b]
        a,_,v=fit(d,it,False)
        raw=d['projected'][va]
        mean=d['projected'][it].mean(0)
        rows.append((va,a*d['B'][va],v*raw,np.broadcast_to(v*mean,raw.shape)))
    ix,z,u,m=(np.concatenate(t) for t in zip(*rows))
    y=d['truth'][ix]
    threshold,rule=choose_gates(expit(z),expit(z+u),y,d['code'][ix],d['q'][ix],d['h'][ix])
    mask=(d['q'][ix]!=0)&np.isin(d['h'][ix],H[:2])
    r=u[mask]-m[mask]
    dw=direct_weight(r,d['e'][ix][mask]-m[mask])
    def optimal(base):
        path=expit((base+m[mask])[:,None]+r[:,None]*GRID)
        return GRID[np.argmin(((path-y[mask,None])**2).mean(0))]
    return dict(confidence=threshold,learned=rule,direct=dw,
                probability=optimal(z[mask]),exact_probability=optimal(logit(d['p0'][ix][mask])))

def predict(d,tr,te,coef=None):
    a,b,v=fit(d,tr) if coef is None else coef
    pars=tune(d,tr)
    B,U,V,y,p0=[d[k][te] for k in ('B','ordinary','projected','truth','p0')]
    pred,updates={},{}
    for c,baseline in [('raw',B),('cal',a*B)]:
        pred[c+'_zero']=expit(baseline)
        for w,x in [('U',U),('V',V)]:
            for j,s in [('one',1),('u',b),('v',v)]:
                key=f'{c}_{w}_{j}'
                pred[key]=expit(baseline+s*x)
                updates[key]=s*x
    n=pred['cal_zero']
    prop=pred['cal_V_v']
    decisions=dict(parser=d['keep'][te],learned=pars['learned'][d['code'][te]],
                   confidence=np.maximum(n,1-n)<=pars['confidence'])
    for k,keep in decisions.items():
        pred[k]=np.where(keep,prop,n)
        updates[k]=np.where(keep,v*V,0)
    mean=d['projected'][tr].mean(0)
    for k,wgt in dict(mean=0.,individual=1.,**{k:pars[k] for k in ('direct','probability','exact_probability')}).items():
        # At a zero denominator use population as a labeled prediction fallback.
        t=v*(mean+(0. if wgt is None else wgt)*(V-mean))
        updates['mix_'+k]=t
        pred['mix_'+k]=expit(a*B+t)
        pred['exact_'+k]=exact(p0,t)
    pars.update(a=a,b=b,v=v,train_n=len(tr),mean=mean)
    return pred,updates,decisions,pars

def folds(d,ids,coef=None,purge=False):
    results=[]
    for f in (0,1):
        tr=ids[ids//48!=f]
        te=ids[ids//48==f]
        if purge: tr=tr[tr!=(48-f)]
        results.append(predict(d,tr,te,None if coef is None else coef[f]))
    return (*[{k:np.concatenate([r[j][k] for r in results]) for k in results[0][j]} for j in range(3)],
            [r[3] for r in results])

def strata(d):
    h,q=d['h'][0],d['q'][0]
    masks={'all':q==q,'open_nonzero':np.isin(h,H[:2])&(q!=0),'settled':np.isin(h,H[2:])}
    for x in H:
        masks[x]=h==x
        for k,s in [('anti',-1),('random',0),('informative',1)]:
            masks[x+'_'+k]=(h==x)&(np.sign(q)==s)
    return masks

def decomp(loss):
    p,o=loss['cal_V_v'],loss['cal_U_u']
    r={'endpoint':p-o,'swap_first':loss['cal_V_u']-o,'slope_second':p-loss['cal_V_u'],
       'slope_first':loss['cal_U_v']-o,'swap_second':p-loss['cal_U_v'],
       'neutral_change':loss['cal_zero']-loss['raw_zero'],
       'V_minus_zero':p-loss['cal_zero']}
    for j in ['one','u','v']:
        r['interaction_'+j]=(loss['cal_V_'+j]-loss['cal_U_'+j])-(loss['raw_V_'+j]-loss['raw_U_'+j])
        r['swap_cal_'+j]=loss['cal_V_'+j]-loss['cal_U_'+j]
    for w in ['U','V']:
        r['slope_cal_'+w]=loss['cal_'+w+'_v']-loss['cal_'+w+'_u']
    return r

def contrasts(d,ids,res):
    pred,upd,dec,_=res
    y,e,p0=(d[k][ids] for k in ('truth','e','p0'))
    loss={k:((p-y)**2).mean(0) for k,p in pred.items()}
    delta=decomp(loss)
    delta['neutral_change']=((pred['cal_zero']-p0)**2-(pred['raw_zero']-p0)**2).mean(0)
    for k in dec:
        delta[k+'_minus_projected']=loss[k]-loss['cal_V_v']
        delta[k+'_minus_zero']=loss[k]-loss['cal_zero']
    for k in ['cal_V_v','parser','confidence','learned','mix_probability','mix_mean']:
        delta[k+'_regret65_minus_ordinary']=(regret(pred[k],y,.65)-regret(pred['cal_U_u'],y,.65)).mean(0)
    for prefix in ('mix_','exact_'):
        for k in ['individual','probability','exact_probability','direct']:
            delta[prefix+k+'_minus_mean']=loss[prefix+k]-loss[prefix+'mean']
    op=np.isin(d['h'][ids],H[:2])
    for k in ['individual','direct','probability','exact_probability']:
        signed=np.full(e.shape,np.nan)
        signed[op]=(upd['mix_'+k][op]-e[op])**2-(upd['mix_mean'][op]-e[op])**2
        delta['signed_'+k+'_minus_mean']=signed.mean(0)
    return delta

def regret(p,y,c): return np.maximum(c,y)-np.where(p>c,y,c)

def switches(p,ref,y,c):
    change=regret(p,y,c)-regret(ref,y,c)
    return np.sum(change>1e-14),np.sum(change< -1e-14),np.sum((p>c)!=(ref>c))

def describe(model,d,res,masks,failed):
    pred,upd,dec,_=res
    metrics,choices=[],[]
    for s,mask in masks.items():
        y,e,p0=(d[k][:,mask] for k in ['truth','e','p0'])
        op=np.isin(d['h'][:,mask],H[:2])
        for k,allp in pred.items():
            p=allp[:,mask]
            n=(p0 if k.startswith('exact_') else pred['raw_zero' if k.startswith('raw_') else 'cal_zero'][:,mask])
            x=upd.get(k.replace('exact_','mix_',1) if k.startswith('exact_') else k)
            x=x[:,mask] if x is not None else np.zeros_like(p)
            row=dict(model=model,failures=failed,stratum=s,method=k,n=p.size,
                     mse=np.mean((p-y)**2),neutral_mse=np.mean((n-p0)**2),
                     retain=dec[k][:,mask].mean() if k in dec else None)
            for name,t in [('A',1),('B',-1)]:
                take=d['s'][:,mask]==t
                row[name+'_minus_neutral']=np.mean((p-n)[take])
            settled=~op
            correct=(n>.5)==(y>.5)
            correct2=(p>.5)==(y>.5)
            adverse=(p-n)*(2*y-1)< -1e-12
            for name,event in dict(erosion=correct&correct2&adverse,wrong_to_wrong_worse=~correct&~correct2&adverse,
                                   away=adverse,toward=(p-n)*(2*y-1)>1e-12,harm_cross=correct&~correct2,
                                   rescue_cross=~correct&correct2,baseline_wrong=~correct).items():
                row[name]=int(np.sum(event&settled)) if settled.any() else None
            row['settled_n']=int(settled.sum())
            row['open_n']=int(op.sum())
            row['open_update_mse']=np.mean((x-e)[op]**2) if op.any() else None
            row['open_update_bias']=np.mean((x-e)[op]) if op.any() else None
            row['open_wrong_sign']=int(np.sum(op&(x*e<0))) if op.any() else None
            row['open_overshoot']=int(np.sum(op&(x*e>0)&(abs(x)>abs(e)))) if op.any() else None
            row['amplified_vs_ordinary']=int(np.sum(abs(x)>abs(upd['cal_U_u'][:,mask])+1e-12))
            row['reversed_vs_ordinary']=int(np.sum(x*upd['cal_U_u'][:,mask]<0))
            metrics.append(row)
            for c in COST:
                a,b,t=switches(p,n,y,c)
                u,v,w=switches(p,pred['cal_U_u'][:,mask],y,c)
                choices.append(dict(model=model,failures=failed,stratum=s,method=k,cost=c,n=p.size,
                               regret=regret(p,y,c).mean(),harm_vs_baseline=a,benefit_vs_baseline=b,
                               switches_vs_baseline=t,harm_vs_ordinary=u,benefit_vs_ordinary=v,switches_vs_ordinary=w))
    return metrics,choices

def surfaces(d,arms):
    """Keep signed errors on open support and probability errors on each support."""
    out=[]
    B=np.stack([d['Bs'],d['Bf']],-1).reshape(96,4,5,2,2)
    L=np.stack([d['Ls'],d['Lf']],-1).reshape(B.shape)
    D=L[:,:,:,0]-L[:,:,:,1]
    V=(D-D[:,:,::-1])[:,:,:,None,:]*np.array([1,-1])[None,None,None,:,None]/4
    close(V.mean(-1).reshape(96,40),d['projected'])
    def add(base,x,z,targ,axes):
        for method,u in x.items():
            n=targ['open']
            out.append((base,method,'signed_open',axes,u[:,:n]-targ['e'][:,:n]))
            prob=expit(z+u)-targ['truth']
            out.append((base,method,'probability_open',axes,prob[:,:targ['open']]))
            out.append((base,method,'probability_settled',axes,prob[:,targ['open']:]))
    t={k:d[k].reshape(96,4,5,2,1) for k in ['e','truth']}
    add('goal',dict(U=L-B,V=V),B,dict(**t,open=2),['history','reliability','role','polarity'])
    cols=[i for i,(h,q) in enumerate(zip(d['h'][0],d['q'][0])) if h!='Hn' and abs(q)!=1]
    def common(k):
        return np.stack([arm[k] for arm in arms],-1).reshape(96,3,3,2,5)
    Z=common('B')
    close(Z[...,0].reshape(96,18),d['B'][:,cols])
    close(common('L')[...,0].reshape(96,18),d['L'][:,cols])
    close(common('U')[...,0].reshape(96,18),d['projected'][:,cols])
    for k in ('truth','e'):
        close(common(k),np.broadcast_to(d[k][:,cols,None].reshape(96,3,3,2,1),Z.shape))
    add('carrier',dict(U=common('L')-Z,V=common('U')),Z,
        dict(e=common('e'),truth=common('truth'),open=1),['history','reliability','role','carrier'])
    return out

def variation(surface,verbs,samples,purge=False):
    """Bootstrap OOF risks by frequency weights. Refits all cell means per replicate."""
    panel,method,outcome,axes,X=surface
    n=len(samples)
    indices=np.arange(n)[:,None]
    counts=np.zeros((n,96))
    np.add.at(counts,(indices,samples),1)
    x=X.reshape(96,-1)
    def means(w):
        return ((w@x)/np.maximum(1,w.sum(1,keepdims=True))).reshape((n,)+X.shape[1:])
    def mean(z): return z.reshape(n,-1).mean(1)
    sums={}
    for fold in (0,1):
        tr=counts*((np.arange(96)//48)!=fold)
        te=counts-tr
        if purge: tr[:,48-fold]=0
        train,test=means(tr),means(te)
        risk0=(te@(x*x).mean(1))/48
        def risk(pred):
            return risk0+mean(pred*(pred-2*test))
        full=risk(train)
        vals={'risk_full':full,'gain_vs_zero':risk0-full}
        active=[i for i in range(1,5) if train.shape[i]>1]
        marg={i:train.mean(i,keepdims=True) for i in active}
        for i in active:
            vals[axes[i-1]]=risk(marg[i])-full
        for i,j in itertools.combinations(active,2):
            additive=marg[i]+marg[j]-train.mean((i,j),keepdims=True)
            vals[axes[i-1]+'*'+axes[j-1]]=risk(additive)-full
        if panel=='goal':
            riskverb=risk0.copy()
            for v in np.unique(verbs):
                train_w=tr*(verbs==v)
                test_w=te*(verbs==v)
                mu=np.where((train_w.sum(1)>0)[:,None],means(train_w).reshape(n,-1),train.reshape(n,-1))
                riskverb+=mean(mu*(mu*test_w.sum(1,keepdims=True)-2*(test_w@x)))/48
            vals['verb']=full-riskverb
        for k,v in vals.items():
            sums[k]=sums.get(k,0)+v/2
    return sums

def data(root,model,digests,used,items):
    def load(rel):
        path=root/rel
        used[rel]=SHA(path)
        require(used[rel]==digests[rel],rel)
        with np.load(path) as z: return {k:z[k] for k in z.files}
    d={k:v.reshape(96,40) for k,v in load(f'independent_outputs/{model}.npz').items()}
    for k,z in [('item',np.arange(96)[:,None]),('fold',np.arange(96)[:,None]//48),
                ('h',np.repeat(H,10)),('q',np.tile(np.repeat(np.arange(-2,3),2),4)),('s',np.tile([1,-1],20))]:
        require((d[k]==z).all(),k)
    require(all(np.isfinite(v).all() for v in d.values() if v.dtype.kind=='f'),'nonfinite')
    close(d['ordinary'],d['L']-d['B'])
    close(d['e'],d['s']*d['q']*np.log(3))
    close(d['truth'],exact(d['p0'],d['e']))
    arms=[]
    for name in ARMS:
        a=load(f'transfer_outputs/LS_{name}_{model}.npz')
        keep=(a['h']!='Hn')&~a['verbal']&(abs(a['q'])!=1)
        for k,x in [('unit',np.repeat(np.arange(96),18)),('h',np.tile(np.repeat(['H0','Hf','Hs'],6),96)),
                    ('q',np.tile(np.repeat([-2,0,2],2),288)),('s',np.tile([1,-1],864))]:
            require((a[k][keep]==x).all(),k)
        arms.append({k:a[k][keep] for k in ['B','L','U','truth','e']})
    return d,arms

def interval(x):
    lo,hi=np.quantile(x,[.025,.975])
    return dict(lo=lo,hi=hi)

def run(root,out,count,only):
    start=time.monotonic()
    out.mkdir(exist_ok=True,parents=True)
    digests={r.split(maxsplit=1)[1]:r.split()[0] for r in (root/'SHA256SUMS_FINAL').read_text().splitlines()}
    used={}
    def read(rel):
        path=root/rel
        used[rel]=SHA(path)
        require(used[rel]==digests[rel],rel)
        return json.loads(path.read_text())
    items=read('independent_outputs/items.json')
    audit=read('independent_outputs/source_audit.json')
    saved=read('independent_outputs/metrics.json')
    code,keep,check=render(items,audit['renderer'])
    require(len(np.unique(code))==4,'unknown categories')
    require(SHA(HERE/'LS_PROTOCOL.md')=='35d2d3aaf88a64d06269d20af155aaaba4e7301fd925bfa12e09d3f4c76baba4','protocol hash')
    links=[(i['k'],j['k']) for i in items[:48] for j in items[48:] if {i['A'],i['B']}&{j['A'],j['B']}]
    require(links==[(47,48)],'lexical overlap')
    verbs=np.array([i['verb'] for i in items])
    require(set(verbs[:48])==set(verbs[48:]),'verb support')
    rng=np.random.default_rng(241224)
    ids=np.arange(96)
    samples=np.vstack([ids,np.hstack([rng.integers(b,b+24,(count,24)) for b in range(0,96,24)])])
    np.save(out/'samples.npy',samples)
    models=sorted(audit['models']) if only is None else [only]
    for model in models:
        print(model,'start',round(time.monotonic()-start,2),flush=True)
        gate=audit['models'][model]['gates']
        failed='|'.join(k for k,v in gate.items() if not v) or 'none'
        d,arms=data(root,model,digests,used,items)
        d.update(code=code,keep=keep)
        methods={r['method']:r for r in saved if r['regime']=='all' and r['model']==model}
        co=[]
        for f in range(2):
            u,v=[methods[m]['fits'][f] for m in ('ordinary','projected')]
            require(u['fold']==v['fold']==f and u['a']==v['a'],'inconsistent archive')
            co.append((u['a'],u['b'],v['b']))
        point=folds(d,ids,co)
        pp,uu,dd,params=point
        masks=strata(d)
        for name,k in [('ordinary','cal_U_u'),('projected','cal_V_v'),('neutral','cal_zero')]:
            close(pp[k],d['all__'+name])
            if name!='neutral':
                close(np.mean((pp[k][:,20:]-d['truth'][:,20:])**2),methods[name]['subsets']['settled']['mse'])
        close(pp['parser'][:,:20],pp['cal_V_v'][:,:20])
        close(pp['parser'][:,20:],pp['cal_zero'][:,20:])
        close(pp['mix_individual'],pp['cal_V_v'])
        np.savez_compressed(out/f'{model}.npz',**{k:d[k] for k in ('item','fold','h','q','s','truth','p0','code')},
                            **{'p_'+k:v for k,v in pp.items()},**{'u_'+k:v for k,v in uu.items()},
                            **{'keep_'+k:v for k,v in dd.items()})
        measures,decisions=describe(model,d,point,masks,failed)
        table(out/f'{model}_metrics.csv',measures)
        table(out/f'{model}_decisions.csv',decisions)
        purged=folds(d,ids,purge=True)
        dump(out/f'{model}_fit.json',dict(folds=params,purged=purged[-1],gates=gate,dtype=audit['models'][model]['dtype']))
        c0=contrasts(d,ids,point)
        cp=contrasts(d,ids,purged)
        boot={k:[] for k in c0}
        for idraw in samples[1:]:
            vals=contrasts(d,idraw,folds(d,idraw))
            for k,v in vals.items(): boot[k].append(v)
        rows=[]
        for k,v in c0.items():
            draws=np.array(boot[k])
            for label,mask in masks.items():
                if k.startswith('signed_') and mask[20:].any(): continue
                rows.append(dict(model=model,failures=failed,stratum=label,contrast=k,
                                 estimate=v[mask].mean(),purged=cp[k][mask].mean(),**interval(draws[:,mask].mean(1))))
        table(out/f'{model}_contrasts.csv',rows)
        rows=[]
        for surf in surfaces(d,arms):
            vals=variation(surf,verbs,samples)
            purged_vals=variation(surf,verbs,samples[:1],True)
            for k,v in vals.items():
                rows.append(dict(model=model,failures=failed,panel=surf[0],method=surf[1],outcome=surf[2],
                                 component=k,estimate=v[0],purged=purged_vals[k][0],**interval(v[1:])))
        table(out/f'{model}_variation.csv',rows)
        print(model,'done',round(time.monotonic()-start,2),flush=True)
    dump(out/'provenance.json',dict(commit=PIN,renderer=audit['renderer'],parser=check,inputs=used,
        linked_items=links,unique_objects=len({x[k] for x in items for k in ('A','B')}),
        verb_counts={k:[sum(verbs[:48]==k),sum(verbs[48:]==k)] for k in sorted(set(verbs))},
        seed=241224,reps=count,protocol=SHA(HERE/'LS_PROTOCOL.md'),script=SHA(Path(__file__)),models=models))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,default=Path('../text-wm-runs-archive/selective_mitigation_2026-12-24'))
    ap.add_argument('--out',type=Path,default=HERE/'ls_outputs')
    ap.add_argument('--count',type=int,default=200)
    ap.add_argument('--model')
    a=ap.parse_args()
    run(a.archive,a.out,a.count,a.model)
