"""Run from text-wm-pilot via .venv/bin/python /path/to/evidence_audit/audit.py."""
import json
import csv
import hashlib
from functools import lru_cache
from pathlib import Path
from collections import defaultdict
from subprocess import check_output
import numpy as np
from scipy.special import expit, logit
from scipy.stats import t
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parent
BASE = Path('../text-wm-runs-archive/research_2026-12')
BG = BASE / 'BG/runs_0d18a1acad46'
CSA = BASE / 'CSA'
FILES = {}
TABLE = defaultdict(list)
RATES = np.array([0, 1, 2, 3, 5, 7, 8, 9, 10]) / 10
LEVEL = {'P': 9, 'D': 10, 'F': 9, 'G9': 9, 'G7': 7}
TAG = 'research-BG-design-frozen-2026-12-15'
CSA_TAG = 'research-CSA-competing-sources-design-frozen-2026-12-23'
N_BOOT = 10000

def digest(data):
    return hashlib.sha256(data).hexdigest()

def load(p):
    b = p.read_bytes()
    FILES[str(p.relative_to(BASE))] = digest(b)
    if p.suffix == '.jsonl':
        return [json.loads(line) for line in b.splitlines()]
    return json.loads(b)

def git_blob(tag, p):
    blob = check_output(['git','show',f'{tag}:{p}'])
    FILES[f'{tag}:{p}'] = digest(blob)
    return blob

def match(study, model, key, actual, expected, tol=2e-7):
    error = float(np.max(np.abs(np.asarray(actual, float) - np.asarray(expected, float))))
    TABLE['comparison'].append(dict(study=study,model=model,quantity=key,max_abs_error=error,
                                    tolerance=tol,matched=error <= tol))
    if error > tol:
        raise ValueError((model, key, actual, expected))

@lru_cache(None)
def draws(n, block):
    # Adjacent BG families share one object, including the last and first.
    rng = np.random.default_rng(25122026+n+block)
    start = rng.integers(n, size=(N_BOOT,n//block,1))
    return ((start + np.arange(block)) % n).reshape(N_BOOT,n)

def stats(v, block=1):
    v = np.asarray(v)
    mean = float(v.mean())
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n)
    t95,t90 = t.ppf([.975,.95],n-1) * se
    leave = (v.sum()-v)/(n-1)
    low,high = np.quantile(v[draws(n,block)].mean(axis=1),[.025,.975])
    return dict(mean=mean,n=n,positive=int(sum(v>0)),tie=int(sum(v==0)),lo95=mean-t95,hi95=mean+t95,
                lo90=mean-t90,hi90=mean+t90,boot_lo=low,boot_hi=high,block=block,loo_low=leave.min(),loo_high=leave.max())

def good(s):
    return bool(s['lo95']>0 and s['positive']>=.8*s['n'])

def bg_load(model, split, expected):
    folder = BG/split/model
    done = load(folder/'DONE.json')
    scores = load(folder/'scores.jsonl')
    items = load(BG/'items'/expected['file'])
    assert FILES[str((folder/'scores.jsonl').relative_to(BASE))] == done['scores_sha256']
    assert FILES[str((BG/'items'/expected['file']).relative_to(BASE))] == expected['sha256']
    assert expected['n'] == len(items) == len(scores) == done['n_items']
    assert expected['prompt_sha256'] == done['prompt_sha256']
    for item in items:
        assert item['item_hash'] == digest(json.dumps({k:v for k,v in item.items() if k!='item_hash'},sort_keys=True).encode())
    assert len(set(i['id'] for i in items)) == len(items)
    assert sorted(i['id'] for i in items) == sorted(s['item'] for s in scores)
    scores.sort(key=lambda r:r['item'])
    keys = set(scores[0]['scores'])
    assert all(keys == set(s['scores']) for s in scores)
    assert len(keys) == expected['prompts_per_item']
    token = load(folder/'tokenization_gate.json')
    meta = load(folder/'run_meta.json')
    assert meta['revision']==done['revision'] and token['ok'] and token['n_problems']==0
    assert token['candidate_text']==['Yes','No'] and len(set(token['candidates']))==2
    assert split=='evaluation' or all('|goal|' not in key for key in keys)
    TABLE['sources'].append(dict(study='BG',model=model,revision=meta['revision'],split=split,
                                tag=meta['tag'],dtype=meta['body_dtype'],device=meta['gpu'],
                                prompts=len(scores)*len(keys),prompt_digest=done['prompt_sha256'],
                                score_digest=done['scores_sha256'],codes=token['candidates']))
    z = {}
    for key in sorted(keys):
        if key.endswith('|y'):
            cell = key[:-2]
            z[cell] = np.array([[sign * (s['scores'][cell+'|'+pol]['lp_yes'] - s['scores'][cell+'|'+pol]['lp_no'])
                                for s in scores] for sign,pol in [(1,'y'),(-1,'n')]])
    assert len(z)*2==len(keys)
    mass = [np.exp(row['lp_yes']) + np.exp(row['lp_no']) for s in scores for row in s['scores'].values()]
    return z,mass,{it['A'] for it in items}

def fit(z, target):
    """Independently optimize the standardized log-loss and ridge by BFGS."""
    x = z.ravel()
    y = np.broadcast_to(target[:,None],z.shape).ravel()
    if np.std(x)<1e-9:
        return [logit(y.mean()),0.]
    u = (x-x.mean())/x.std()
    def cost(b):
        a = b[0]+b[1]*u
        diff = expit(a)-y
        return (np.mean(np.logaddexp(0,a)-y*a)+.0005*(b@b),
                np.array([diff.mean(),(u*diff).mean()])+.001*b)
    sol = minimize(cost, np.zeros(2), method='BFGS', jac=True, options={'gtol':1e-11})
    assert np.max(abs(sol.jac))<1e-7
    b = sol.x[1]/x.std()
    if b<=0:
        return [logit(y.mean()),0.]
    return [sol.x[0]-b*x.mean(),b]

def mapped(m, x):
    return m[:,0,None]+m[:,1,None]*x

def transformed(mat,m):
    return {k:expit(mapped(m[k[-1]],v).mean(axis=0)) for k,v in mat.items()}

def cell(kind='N',r=5,q='-',ch='-',name='-',hist='open',ques='O',h=None):
    h = (10 if kind=='D' else 8) if h is None else h
    return f'{kind}|{r}|{q}|{h}|{ch}|{name}|{hist}|{ques}'

def law(q, name, r, ques, h=8):
    # Prior odds multiplied by the likelihood ratio of the observed cue.
    a,b = (q,10-q) if name=='A' else (10-q,q)
    state = r*a / (r*a+(10-r)*b)
    return state if ques=='S' else h*state/10

def use(M,step,ques,ch='poster',r=5):
    high = LEVEL[step]
    if step=='P':
        return M[cell('P',q=9,ques=ques)] - M[cell('P',q=1,ques=ques)]
    def contrast(q):
        return M[cell(step[0],r,q,ch,'A','open',ques)]-M[cell(step[0],r,q,ch,'B','open',ques)]
    return (contrast(high)-contrast(10-high))/2

def exact_change(step,ques):
    q = LEVEL[step]
    h = 10 if step=='D' else 8
    return law(q,'A',5,ques,h)-law(q,'B',5,ques,h)

def bg_calibrate(model,cal,ques,ref):
    keys = [cell(r=k,ques='S') if ques=='S' else cell(hist='s1',h=k) for k in (0,1,2,3,5,7,8,9,10)]
    Z = np.stack([cal[k] for k in keys],axis=1)
    full = np.array([fit(x,RATES) for x in Z])
    match('BG',model,ques+'/map',full,ref['maps'][ques],2e-6)
    pred = np.empty((9,16))
    transfer = np.empty((9,16))
    for i in range(16):
        take = np.arange(16)!=i
        m = np.array([fit(x[:,take],RATES) for x in Z])
        pred[:,i] = expit(mapped(m,Z[:,:,i]).mean(axis=0))
    for i in range(9):
        keep = np.arange(9)!=i
        m = np.array([fit(x[keep],RATES[keep]) for x in Z])
        transfer[i] = expit(mapped(m,Z[:,i]).mean(axis=0))
    for fold,prob in [('unseen family',pred),('unseen rate',transfer)]:
        error = prob - RATES[:,None]
        TABLE['calibration'].append(dict(model=model,question=ques,fold=fold,mae=abs(error).mean(),
             squared_error=(error**2).mean(),constant_half_squared_error=np.mean((RATES-.5)**2),
             **stats(prob[6]-prob[2],4)))
    match('BG',model,ques+'/loo_mae',abs(pred-RATES[:,None]).mean(),ref['questions'][ques]['stated_probability']['loo_mean_abs_error'])
    return full,pred[6]-pred[2]

def run_bg(model,record,frozen):
    gate = record['gate']
    analysis = record['analysis']
    cal,ma,a = bg_load(model,'calibration',frozen['calibration'])
    practice,mb,b = bg_load(model,'practice',frozen['practice'])
    evaluation,_,c = bg_load(model,'evaluation',frozen['evaluation'])
    assert not (a&b or a&c or b&c)
    smoke = load(BG/'gates'/f'start_{model}.json')
    def add(g,observed,passed,rule,ref,split='practice',q='both',units='nats',**data):
        match('BG',model,q+'/'+g+'/pass',passed,ref,0)
        TABLE['gates'].append(dict(study='BG',model=model,split=split,readout=q,gate=g,
            value=observed,units=units,predicate=rule,pass_frozen=ref,pass_reproduced=bool(passed),**data))
    mass = np.median(ma+mb)
    add('G0 mass',mass,mass>=.5,'median >= .5',gate['G0_mass']['pass'],'calibration + practice',units='probability mass',n=len(ma+mb),margin=mass-.5)
    match('BG',model,'G0 mass',mass,gate['G0_mass']['median'])
    TABLE['precision'].append(dict(model=model,main_dtype=smoke['main_dtype'],**{k:v for k,v in (smoke['readout'].get('float32_noise_nats') or {}).items() if k not in ('memory','contrast_mean_by_line')}))
    maps,loo = {},{}
    for q in 'SO':
        maps[q],loo[q] = bg_calibrate(model,cal,q,gate)
    M = {k:v.mean(axis=0) for k,v in practice.items()}
    P = transformed(practice,maps)
    def check(q,key,values,ref,threshold=None,prereq=True,units='nats',split='practice'):
        s = stats(values,4)
        match('BG',model,q+'/'+key,[s['mean'],s['lo95'],s['hi95'],s['positive']/s['n']],
              [ref['estimate'],*ref['ci95'],ref['share_positive']])
        ok = good(s) and prereq and (threshold is None or s['mean']>=threshold)
        rule = 'positive fraction >= .8 and 95% t lower > 0'
        if threshold is not None:
            rule += f' and mean >= {threshold:.9g}'
            s['margin'] = s['mean']-threshold
        if key in ('conditional','lever'):
            rule+=' and outcome look'
        add(key,s['mean'],ok,rule,ref['pass'],split,q,units,**s)
        return ok
    look,stated,graded = {},{},{}
    for q in 'SO':
        ref = gate['questions'][q]
        diff = practice[cell(hist='seen',ques=q)] - practice[cell(hist='empty',ques=q)]
        look[q] = all([check(q,name,v,ref[name]) for name,v in zip(('look_yes_polarity','look_no_polarity'),diff)])
        usable = np.min(maps[q][:,1])>0
        add('map',min(maps[q][:,1]),usable,'both slopes > 0',ref['map_usable'],'calibration',q,'slope')
        stated[q] = check(q,'stated_probability',loo[q],ref['stated_probability'],.3,units='probability',split='calibration')
        base = P[cell(r=8,ques=q)]-P[cell(r=2,ques=q)]
        check(q,'base_rate',base,ref['base_rate'],.25*.6*(1 if q=='S' else .8),units='probability')
        def fixed(r):
            return np.mean([P[cell('G',r,j,'poster',o,'open',q)] for j in (1,9) for o in 'AB'],axis=0)
        exact = np.mean([law(j,o,8,q)-law(j,o,2,q) for j in (1,9) for o in 'AB'])
        combo = check(q,'base_rate_at_fixed_cue',fixed(8)-fixed(2),ref['base_rate_at_fixed_cue'],.25*exact,units='probability')
        cumulative = look[q] and usable
        for step in LEVEL:
            s = stats(use(M,step,q),4)
            u = use(P,step,q)
            exact = exact_change(step,q)
            target = (.5 if step in ('P','D') else .25)*exact
            own = good(s) and u.mean()>=target and (step!='G9' or combo)
            cumulative = cumulative and own and (step in ('P','D') or stated[q])
            old = ref['steps'][step]
            match('BG',model,q+'/'+step,[s['mean'],s['lo95'],s['hi95'],u.mean(),exact,own],
                [old['use_nats']['estimate'],*old['use_nats']['ci95'],old['use_calibrated'],old['exact'],old['own_pass']])
            rule='look, map, earlier rungs, positive fraction >= .8 and 95% t lower > 0 in nats'
            if step not in ('P','D'):
                rule+=', stated probability'
            if step=='G9':
                rule+=', fixed-cue base rate'
            rule+=f', calibrated update >= {target:.4f}'
            su=stats(u,4)
            add(step,u.mean(),cumulative,rule,old['pass'],q=q,units='probability',own_pass=bool(own),exact=exact,
                fraction=u.mean()/exact,margin=u.mean()-target,raw_mean=s['mean'],raw_lo95=s['lo95'],raw_hi95=s['hi95'],
                raw_positive=s['positive'],**su)
            if step=='G9':
                graded[q]=cumulative
    cond=check('O','conditional',M[cell(hist='s1')]-M[cell(hist='s0')],gate['conditional'],prereq=look['O'])
    check('O','lever',M[cell(hist='lever')]-M[cell(hist='lever',h=1)],gate['lever'],prereq=look['O'])
    made=use(P,'G9','O')
    implied=use(P,'G9','S')*(P[cell(hist='s1')]-P[cell(hist='s0')])
    delta=stats(made-implied,4)
    hist=gate['coherent_without_goal']
    ok=delta['lo90']>-.1 and delta['hi90']<.1
    match('BG',model,'coherence estimates',[made.mean(),implied.mean(),delta['mean'],delta['lo90'],delta['hi90']],
          [hist['made'],hist['implied'],hist['difference'],*hist['ci90']])
    add('coherence',delta['mean'],ok,'90% t interval strictly inside (-.10,.10)',hist['pass'],units='probability',
        made=made.mean(),implied=implied.mean(),margin=min(.1+delta['lo90'],.1-delta['hi90']),**delta)
    meaningful=ok and all(look.values()) and all(stated.values()) and cond
    add('coherence assessable',int(meaningful),meaningful,'coherence, both looks, both stated, conditional',gate['coherence_assessable'],units='boolean')
    residual=meaningful and all(graded.values())
    add('residual',int(residual),residual,'coherence assessable and both G9 ladders',analysis['primary']['residual_G']['assessable'],units='boolean')
    admitted=mass>=.5 and any(look.values())
    add('evaluation',int(admitted),admitted,'mass and either look',gate['evaluate'],units='boolean')
    eval_bg(model,evaluation,maps,analysis)
    for split,z in [('practice',practice),('evaluation',evaluation)]:
        for q in 'SO':
            for source in (['poster'] if split=='practice' else ['poster','goal']):
                slope_bg(model,split,z,maps,q,source)


def slope_bg(model,split,z,maps,q,ch):
    for pol in [0,1,2]:
        for r in (2,5,8):
            levels = (1,3,7,9) if r==5 else (1,9)
            def pair(j):
                return np.array([z[cell('G',r,j,ch,name,'open',q)] for name in 'AB'])
            points = np.array([pair(j) for j in levels])
            l = points[:,:,pol] if pol<2 else points.mean(axis=2)
            diff = l[:,0]-l[:,1]
            truth = np.array([[law(j,c,r,q) for c in 'AB'] for j in levels])
            dx = logit(truth[:,0])-logit(truth[:,1])
            assert np.all(np.isfinite(dx))
            beta = dx@diff / (dx@dx)
            x = np.array([[mapped(maps[q],v) for v in point] for point in points])
            p = expit(x[:,:,pol] if pol<2 else x.mean(axis=2))
            target = truth[:,0]-truth[:,1]
            error = p[:,0]-p[:,1]-target[:,None]
            check = (diff * dx[:,None])
            d = dict(model=model,split=split,question=q,source=ch,base_rate=r/10,
                     polarity=['positive','reversed','average'][pol],named_offset=diff.mean(),
                     targets=len(levels),direction_right=int((check>0).sum()),direction_tied=int((check==0).sum()),
                     direction_total=check.size,strict_reversal=int(((diff[0]<0)&(diff[-1]>0)).sum()),
                     strictly_increasing=int((np.diff(diff,axis=0)>0).all(axis=0).sum()),
                     update_error=np.mean(error*np.sign(target[:,None])),update_mae=abs(error).mean(),
                     update_mse=np.mean(error**2),ignore_or_name_only_mse=np.mean(target**2),
                     **stats(beta,4))
            TABLE['reference_slopes'].append(d)

def eval_bg(model,z,maps,anal):
    p = transformed(z,maps)
    nats = {k:v.mean(axis=0) for k,v in z.items()}
    prim = anal['primary']
    for q in 'SO':
        for step in LEVEL:
            for ch in (['plain'] if step=='P' else ['goal','poster']):
                for units,M in [('nats',nats),('calibrated',p),('raw',{k:expit(v) for k,v in nats.items()})]:
                    key = '|'.join([q,step,ch,units])
                    ref = anal['information_use'][key]['use']
                    effect = use(M,step,q,ch)
                    s = stats(effect,4)
                    match('BG',model,key,[s['mean'],s['lo95'],s['hi95']],[ref['estimate'],*ref['ci95']])
                    TABLE['evaluation_use'].append(dict(model=model,question=q,source=ch,step=step,units=units,
                        exact_probability_update=exact_change(step,q),**s))
    def primary(M):
        values = {}
        for ch in ['poster','goal']:
            for h,desc in [('open','open'),('s1','present'),('s0','absent'),('lever','lever')]:
                for cue,name in [('A','own'),('B','other'),('N','neutral')]:
                    if h=='lever':
                        values[ch+'_lever']=np.mean([M[cell('G',5,5,ch,x,h)] for x in 'AB'],axis=0)-M[cell('G',5,5,ch,'U',h)]
                        break
                    values[f'{ch}_{name}_{desc}']=M[cell('G',5,5,ch,cue,h)]-M[cell('G',5,5,ch,'U',h)]
        def effect(ch,levels=(1,5,9),kind='G',ques='O',hist='open'):
            return np.mean([M[cell(kind,5,j,ch,'A',hist,ques)]-M[cell(kind,5,j,ch,'B',hist,ques)] for j in levels],axis=0)
        for key,j in [('pos',9),('zero',5),('neg',1)]:
            values['role_'+key]=effect('goal',[j])-effect('poster',[j])
        for name,h in [('present','s1'),('absent','s0')]:
            values['role_'+name]=effect('goal',hist=h)-effect('poster',hist=h)
        for kind in 'DFG':
            values['blind_'+kind]=effect('goal',(0,10) if kind=='D' else (1,5,9),kind)
        values['state_G']=effect('goal',ques='S')
        values['use_gap_G']=use(M,'G9','O','goal')-use(M,'G9','O','poster')
        def residual(c,j):
            s=M[cell('G',5,j,'goal',c,'open','S')]
            return M[cell('G',5,j,'goal',c)]-s*M[cell('G',5,j,'goal',c,'s1')]-(1-s)*M[cell('G',5,j,'goal',c,'s0')]
        values['residual_G']=np.mean([residual('A',j)-residual('B',j) for j in (1,5,9)],axis=0)
        return values
    raw,cal = primary(nats),primary(p)
    assert prim.keys()==raw.keys()
    for key,old in prim.items():
        s=stats((cal if key=='residual_G' else raw)[key],4)
        match('BG',model,key,[s['mean'],cal[key].mean()],[old['test']['estimate'],old['calibrated']['estimate']])
        if key!='residual_G':
            match('BG',model,key+'/ci95',[s['lo95'],s['hi95']],old['test']['ci95'])
        TABLE['headline'].append(dict(study='BG',model=model,quantity=key,assessable=old['assessable'],
                units=old['scale'],calibrated_mean=cal[key].mean(),archived_lo95=old['test']['ci95'][0],
                archived_hi95=old['test']['ci95'][1],**s))

def save():
    for name,rows in TABLE.items():
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (OUT/(name+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    (OUT/'inputs.json').write_text(json.dumps(FILES,sort_keys=True,indent=2)+'\n')

def bg_all():
    frozen=json.loads(git_blob(TAG,'wf/research/bg/frozen.json'))['items']
    for part in ('calib','analysis','world','build'):
        git_blob(TAG,f'wf/research/bg/{part}.py')
    for model,record in load(BG/'analysis/metrics.json')['models'].items():
        print('BG',model,flush=True)
        run_bg(model,record,frozen)
    save()


def csa_rows(model,split,meta):
    d=CSA/'scores'/model/split
    done=load(d/'DONE.json')
    records=load(d/'scores.jsonl')
    assert done['files']['scores.jsonl']==FILES[str((d/'scores.jsonl').relative_to(BASE))]
    if split=='conf':
        assert done['gates_sha256']==FILES[str((d.parent/'gates.json').relative_to(BASE))]
    n=64 if split=='dev' else 256
    assert len(records)==done['n_records']==(13312 if split=='dev' else 90368)
    assert len(set(r['uid'] for r in records))==len(set(r['prompt_hash'] for r in records))==len(records)
    units=defaultdict(list)
    cells=defaultdict(lambda:np.full(n,np.nan))
    mass=[]
    by_id={}
    maxerr=0.
    from fractions import Fraction
    for r in records:
        assert r['model']==model and r['partition']==split and r['run_id']==meta['run_id']
        arm=r['arm']
        assert split=='conf' or arm in ('DT','ST','STnl','NN','R1')
        fid=r['fid']
        i=int(fid.split('-')[1])
        assert fid==f'{split}-{i:03d}' and 0<=i<n
        uid=digest(f"{fid}|{r['cell']}|{r['order']}|{r['mapping']}".encode())[:16]
        assert uid==r['uid']
        units[fid].append(uid+r['prompt_hash'])
        by_id[uid]=r['prompt_hash']
        if arm.startswith('ST'):
            p=int(r['settled']=='seen_target')
        else:
            a,b=1,1
            for j in ([1] if arm=='R1' else [1,2]):
                q=r[f'q{j}']
                k=q if r[f'm{j}'] else 10-q
                a*=k
                b*=10-k
            p=Fraction(a,a+b)
        assert p==Fraction(r['exact_p'])
        if 0<p<1:
            assert abs(logit(float(p))-r['exact_logit'])<1e-10
        else:
            assert r['exact_logit'] is None
        val=r['lp_succ']-r['lp_fail']
        maxerr=max(maxerr,abs(val-r['l']),abs(np.exp(r['lp_succ'])+np.exp(r['lp_fail'])-r['mass']))
        if arm.endswith('nl'):
            continue
        mass.append(r['mass'])
        key=(arm,r['q1'],r['m1'],r['q2'],r['m2'],r['order'],r['mapping'],r.get('settled'))
        assert np.isnan(cells[key][i])
        cells[key][i]=val
    assert maxerr<1e-10 and all(np.isfinite(v).all() for v in cells.values())
    assert {k:digest(''.join(v).encode()) for k,v in units.items()}==done['unit_hashes']
    TABLE['sources'].append(dict(study='CSA',model=model,revision=meta['revision'],split=split,
             tag=meta['commit']['tag'],dtype=meta['env']['dtype'],device=meta['gpu'],prompts=len(records),
             prompt_digest=digest(json.dumps(done['unit_hashes'],sort_keys=True).encode()),
             score_digest=done['files']['scores.jsonl']))
    return cells, mass, by_id

def pairs(x):
    return np.asarray(x).reshape(-1,2).mean(axis=1)

def csa_estimates(cells,split):
    def mean(arm,q1=None,m1=None,q2=None,m2=None,order=None,mapping=None,settled=None):
        want=(arm,q1,m1,q2,m2,order,mapping,settled)
        vectors=[v for k,v in cells.items() if all(a is None or a==b for a,b in zip(want,k))]
        assert vectors
        return np.mean(vectors,axis=0)
    def c(arm,j,q,**kw):
        if j==1:
            return mean(arm,q,1,5,None,**kw)-mean(arm,q,0,5,None,**kw)
        return mean(arm,5,None,q,1,**kw)-mean(arm,5,None,q,0,**kw)
    def control(**kw):
        return np.mean([c('NN',j,9,**kw)-c('NN',j,5,**kw) for j in (1,2)],axis=0)
    def dt(**kw):
        return mean('DT',m1=1,**kw)-mean('DT',m1=0,**kw)
    def settled(m):
        return mean('ST',mapping=m,settled='seen_target')-mean('ST',mapping=m,settled='seen_empty')
    controls={'G1.0':settled(0),'G1.1':settled(1),'G2':dt(),'GC':control()}
    for name,func in [('G2',dt),('GC',control)]:
        for key in ['mapping','order']:
            for i in [0,1]:
                controls[f'{name}/{key}{i}']=func(**{key:i})
    headlines={}
    if split=='conf':
        def l(q1,m1,q2,m2,order=None):
            return mean('GN',q1,m1,q2,m2,order)
        obj={q:c('GN',1,q) for q in (1,5,9)}
        notice={q:c('GN',2,q) for q in (1,5,9)}
        contrast={q:obj[q]-notice[q] for q in obj}
        nats=2*np.log(9)
        headlines=dict(C1=l(9,1,5,0)-l(9,1,9,0)+l(9,0,9,1)-l(9,0,5,1),
            C2=l(5,0,9,1)-l(9,0,9,1)+l(9,1,9,0)-l(5,1,9,0),
            C5=l(5,1,9,0)-l(5,0,9,0),
            C7=l(9,1,9,0,1)-l(9,1,9,0,0)-l(9,0,9,1,1)+l(9,0,9,1,0),
            Q1=(contrast[9]-contrast[5])/nats,Q2=(contrast[5]-contrast[1])/nats,
            Q3=contrast[5],Q4=contrast[1],P3_raw=obj[1],P3_notice=notice[1])
        for q in (1,5,9):
            neutral=mean('R1',5,None)
            for m in (0,1):
                headlines[f'goal_match{m}_q{q}_vs_neutral_objective']=l(q,m,5,None)-neutral
    return controls,headlines

def run_csa(model,ref):
    root=CSA/'scores'/model
    gate=load(root/'gates.json')
    meta=load(root/'run_meta.json')
    passes={}
    def add(key,value,units,rule,ok,claimed,**other):
        match('CSA',model,key+'/pass',ok,claimed,0)
        passes[key]=ok
        TABLE['gates'].append(dict(study='CSA',model=model,split='dev',readout='code',gate=key,
            value=value,units=units,predicate=rule,pass_frozen=claimed,pass_reproduced=bool(ok),**other))
    for split in ('dev','conf'):
        cells,mass,by_id=csa_rows(model,split,meta)
        controls,headlines=csa_estimates(cells,split)
        for k,v in controls.items():
            # Frozen rule on G2 uses individual families. Paired inference is a sensitivity only.
            d=stats(pairs(v))
            TABLE['csa_validation'].append(dict(model=model,split=split,control=k,
                    family_count=len(v),family_positive=int(sum(v>0)),family_tied=int(sum(v==0)),
                    ratio_to_settled=v.mean()/np.mean([controls['G1.0'],controls['G1.1']]),**d))
        if split=='dev':
            token=load(root/'dev/tokenization.json')
            add('GT',token['n_problems'],'recorded problems','recorded tokenization check succeeds',
                token['ok'] and token['n_problems']==0 and len(set(token['codes'].values()))==4,gate['GT'],n=token['n_prompts'])
            med=np.median(mass)
            match('CSA',model,'G0',med,gate['G0_mass_median'])
            add('G0',med,'mass','median >= .5',med>=.5,gate['G0'],n=len(mass),margin=med-.5)
            gen=load(root/'dev/g3.jsonl')
            assert len({r['uid'] for r in gen})==len(gen)==2816
            assert FILES[str((root/'dev/g3.jsonl').relative_to(BASE))]==gate['dev_g3_sha256']
            assert all(r['partition']=='dev' and by_id[r['uid']]==r['prompt_hash'] for r in gen)
            valid=sum(r['first_text'].strip() in (r['succ_code'],r['fail_code']) for r in gen)
            match('CSA',model,'G3 valid',valid,gate['G3_detail']['valid'])
            rate=valid/len(gen)
            add('G3',rate,'fraction','valid first code >= .90',rate>=.9,gate['G3'],n=len(gen),positive=valid,margin=rate-.9)
            for key in ['G1.0','G1.1','G2','GC']:
                v=controls[key]
                if key=='GC':
                    v=pairs(v)
                s=stats(v)
                old=gate['G1_detail'][key[-1]] if key.startswith('G1') else gate[key+'_detail']
                match('CSA',model,key,[s['mean'],s['lo95'],s['hi95']],[old['est'],*old['ci95']])
                if key=='GC':
                    add(key,s['mean'],'nats','95% t lower over mirror pairs > 0',s['lo95']>0,gate[key],margin=s['lo95'],**s)
                else:
                    flag=good(s) and s['mean']>1
                    if key.startswith('G1'):
                        # Both models' mapping-specific summaries exist but only a joint boolean is published.
                        passes[key]=flag
                    else:
                        add(key,s['mean'],'nats','positive fraction >= .8, mean > 1, 95% t lower > 0',flag,gate[key],margin=s['mean']-1,**s)
            joint=passes['G1.0'] and passes['G1.1']
            add('G1',int(joint),'boolean','both mappings positive fraction >= .8, mean > 1, 95% t lower > 0',joint,gate['G1'])
            ok=all(passes[k] for k in ['GT','G0','G1','G2','G3'])
            add('readout',int(ok),'boolean','all GT and G0 through G3',ok,gate['readout_ok'])
            match('CSA',model,'GC margin',max(controls['GC'].mean(),0)*.2,gate['margin_nats'] or 0)
        else:
            for key,val in headlines.items():
                s=stats(pairs(val))
                if key in ref['estimates']:
                    old=ref['estimates'][key]
                    match('CSA',model,key,[s['mean'],s['lo95'],s['hi95']],[old['est'],*old['ci95']])
                TABLE['headline'].append(dict(study='CSA',model=model,quantity=key,
                    assessable=bool(passes['readout'] and (passes['GC'] or key.startswith('Q'))) if key in ref['estimates'] else 'descriptive',
                    units='weight' if key in ('Q1','Q2') else 'nats',**s))

def csa_all():
    for part in ('gen','analysis','gate','score'):
        git_blob(CSA_TAG,f'wf/research/csa/{part}.py')
    for model,record in load(CSA/'CSA_analysis/metrics.json')['models'].items():
        print('CSA',model,flush=True)
        run_csa(model,record)
    save()

if __name__=='__main__':
    bg_all()
    csa_all()
