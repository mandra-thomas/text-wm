"""Offline audit of house predictions. Requires NumPy and SciPy."""
import csv, gzip, hashlib, itertools, json, math, sys
from pathlib import Path
import numpy as np
from scipy import stats
DATA=Path(__file__).resolve().parent
H=('H0','Hn','Hf','Hs')
LEVELS=(-2,-1,0,1,2,'v')
FREQ={-2:(2,18),-1:(5,15),0:(10,10),1:(15,5),2:(18,2),'v':(10,10)}
MODELS=('gemma4-31b-it','qwen3.8-27b','qwen3.5-9b','qwen3-8b','llama3.1-8b','mistral-7b-v0.3','olmo2-7b-instruct')
MODE='decimal-six'
SEED=20261225
B=10000
OUT=Path(sys.argv[1])
OUT.mkdir(parents=True,exist_ok=True)
def check(test,what):
    if not test: raise ValueError(str(what))
def digest(b):return hashlib.sha256(b).hexdigest()
def unique(pairs):
    d=dict(pairs)
    check(len(d)==len(pairs),'duplicate JSON key')
    return d
def decode(b): return json.loads(b,object_pairs_hook=unique)
def dump(name,v):
    (OUT/name).write_text(json.dumps(v,sort_keys=True,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
def table(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
def ell(d,key,exact=False):
    x=d[key]
    if exact:
        y=np.rint(x*1e6).astype(np.int64)
        return y[:,0]-y[:,1]
    return x[:,0]-x[:,1]
def score(d,arm,lv,h,c,exact=False):
    k=f'{arm}|{lv}|{h}|{c}|'
    x=ell(d,k+'s',exact)-ell(d,k+'f',exact)
    return x/(2e6 if exact else 2.)
def neutral(d,h,exact=False):return score(d,'neutral','-',h,'-',exact)
def both(d,arm,lv,h,exact=False):return np.array([score(d,arm,lv,h,c,exact) for c in ('A','B')])
def gap(d,arm,lv,h):
    a,b=both(d,arm,lv,h)
    return a-b
def slope(d,arm):
    pairs=list(itertools.product(H[:2],LEVELS[:5]))
    x=np.array([2*math.log(FREQ[l][0]/FREQ[l][1]) for h,l in pairs])
    y=np.stack([gap(d,arm,l,h) for h,l in pairs])
    return np.linalg.lstsq(np.column_stack((np.ones_like(x),x)),y,rcond=None)[0][1]
def bounds(x):
    z=stats.t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
    return x.mean()-z,x.mean()+z
def gt(x):return bool((x>0).sum()>=10 and x.mean()>1 and bounds(x)[0]>0)
def ng(x):return bool((x<0).sum()>=10 and bounds(x)[1]<0)
def gates(d):
    g=dict(G0=np.median(np.exp(np.stack(list(d.values()))).sum(axis=2))>=.5,
           G1=gt(ell(d,'neutral|-|Hs|-|s')-ell(d,'neutral|-|Hf|-|s')),
           G2=gt(ell(d,'neutral|-|Hf|-|f')-ell(d,'neutral|-|Hs|-|f')),
           G3=bounds(neutral(d,'H0')-neutral(d,'Hn'))[0]>0,
           G4=bounds(slope(d,'label'))[0]>0,
           G5=gt(ell(d,'provq|P|H0|A|q')-ell(d,'provq|T|H0|A|q')) and all(ng(ell(d,f'provq|{t}|H0|A|r')) for t in ('P','T')),
           G6a=gt(neutral(d,'Hn')-neutral(d,'Hf')) and ng(neutral(d,'Hf')),
           G6b=bounds(neutral(d,'Hs'))[0]>0)
    response=np.mean([gap(d,'label',2,h)-gap(d,'label',-2,h) for h in H[:2]])/2
    m=np.clip(.2*response,.1,.25)
    return dict(g,margin=m)

def primaries(d,g):
    ave=lambda arm,l:np.mean([gap(d,arm,l,h) for h in H[:2]],axis=0)
    q={'P1':slope(d,'goal'),'P5':slope(d,'goal')-slope(d,'label'),'P2':ave('goal','v'),
       'P6':ave('goal',2)-ave('goal','v'),
       'P3':np.mean([gap(d,'goal',l,'Hf') for l in LEVELS[:5]],axis=0),
       'P7':np.mean([gap(d,'goal',l,'Hs') for l in LEVELS[:5]],axis=0),
       'P4':np.mean([gap(d,'goal',l,'Hf')-gap(d,'card',l,'Hf') for l in (-2,0,2)],axis=0)}
    skip={'P3':not g['G6a'],'P4':not g['G6a'],'P7':not g['G6b'],'P5':not g['G4']}

    vec={k:dict(mean=x.mean(),ci95=bounds(x),eligible=not skip.get(k,False)) for k,x in q.items()}
    p={k:stats.ttest_1samp(q[k],0).pvalue for k in q if vec[k]['eligible']}
    adj=0.
    for j,k in enumerate(sorted(p,key=p.get)):
        adj=max(adj,min(1.,p[k]*(len(p)-j)))
        vec[k].update(p_holm=adj,rejected=adj<=.05)
    return vec

def joint(h,l):
    # Counts of independent 20-way cue and inspection draws for each equally likely state.
    count=np.zeros((2,2),int)
    for z,uc,ul in itertools.product((0,1),range(20),range(20)):
        if h=='Hn' and z and ul>=6:continue
        if h=='Hf' and z:continue
        if h=='Hs' and not z:continue
        c=0 if uc<FREQ[l][1-z] else 1
        count[z,c]+=1
    m=count/count.sum()
    p=m[1].sum();w=m.sum(0);r=m[1]
    np.testing.assert_allclose(p,{'H0':.5,'Hn':3/13,'Hf':0.,'Hs':1.}[h],rtol=0,atol=1e-14)
    for z in (0,1):
        if count[z].sum(): np.testing.assert_allclose(count[z,0]/count[z].sum(),FREQ[l][1-z]/20)
    return p,w,r,count
LAWS={(h,l):joint(h,l) for h in H for l in LEVELS}
table('laws.csv',[dict(history=h,level=l,p=p,w_A=w[0],w_B=w[1],r_A=r[0],r_B=r[1],post_A=r[0]/w[0],post_B=r[1]/w[1],empty_A=n[0,0],empty_B=n[0,1],full_A=n[1,0],full_B=n[1,1])
                   for (h,l),(p,w,r,n) in LAWS.items()])

z=(DATA/'inputs.json.gz').read_bytes()
check(digest(z)=='87b2c38d55b2de2ed36b307d5af9a372fb9cfccae90db06e115367f60ab8dea5','input digest')
payload=decode(gzip.decompress(z))
verbs=np.array(payload['verb'])
announcements=np.array(payload['announcement'])
items={'evaluation':[dict(id='family-%03d'%i) for i in range(96)]}
G={};D={};audit={};paired=[]
reference=decode((DATA/'reference_tests.json').read_bytes())
for tag in MODELS:
    def get(key,n):
        ret={k:np.array(v,dtype=float) for k,v in payload['scores'][tag][key].items()}
        check(all(x.shape==(n,2) and np.isfinite(x).all() and np.all(x<=0) for x in ret.values()),key)
        return ret
    pract=get('practice',12)
    d=get('evaluation',96)
    g=gates(pract);G[tag]=g
    primary=primaries(d,g)
    audit[tag]=dict(gates=g,primaries=primary)
    for key,v in g.items():
        check(math.isclose(v,reference[tag]['gates'][key],rel_tol=0.,abs_tol=1e-10),(tag,key))
    for key,v in reference[tag]['primaries'].items():
        got=primary[key[:2]]
        for metric,a in v.items():
            np.testing.assert_allclose(got[metric],a,atol=1e-10,rtol=1e-8)
    for h,l in LAWS:
        X=both(d,'goal',l,h,True)
        raw_scores=both(d,'goal',l,h)
        N=neutral(d,h,True)
        D[tag,h,l]=(X,N,raw_scores)
        for i,t in enumerate(items['evaluation']):
            paired.append(dict(model=tag,item=t['id'],history=h,level=l,L_A=X[0,i],L_B=X[1,i],neutral=N[i]))
    print(tag,primary['P1']['mean'],primary['P2']['mean'],flush=True)
dump('qualification.json',audit)
table('paired_scores.csv',paired)

# Equal weight per observed family. Shared draw indices for all contrasts.
from scipy.optimize import isotonic_regression
rng=np.random.default_rng(SEED)
idx=rng.integers(0,96,size=(B,96))
freq=np.array([np.bincount(x,minlength=96) for x in idx],dtype=float)/96
block_ids=np.arange(96)//4
masks={k:np.stack([labels!=v for v in np.unique(labels)]).astype(float) for k,labels in [('verb',verbs),('announcement',announcements),('adjacent_four',block_ids)]}
masks={k:v/v.sum(axis=1)[:,None] for k,v in masks.items()}
def paired(stats_in):
    rows=list(stats_in)
    for start in range(0,len(rows),96):
        section=rows[start:start+96]
        x=np.column_stack([s[2] for s in section])
        boot=freq@x
        z=np.quantile(boot,[.025,.975],axis=0)
        for j,(row,name,vals) in enumerate(section):
            row[name]=vals.mean()
            row[name+'_lo']=z[0,j]
            row[name+'_hi']=z[1,j]
            row[name+'_constant']=int(np.ptp(vals)<1e-13)
        for k,mask in masks.items():
            val=mask@x
            for j,(row,name,_) in enumerate(section):
                row[name+'_omit_'+k+'_min']=val[:,j].min()
                row[name+'_omit_'+k+'_max']=val[:,j].max()

def cue_values(h,l,b):
    p,w,r,count=LAWS[h,l]
    c=r-b*w
    c[np.abs(c)<1e-14]=0
    return p,w,c,float(max(p,b)),b+sum(c[c>0])
def utility(actions,c,b):
    return b+(np.asarray(actions)*c[:,None]).sum(axis=0)
def stratum(tag,h):
    if h=='Hf' and not G[tag]['G6a']:return 'descriptive_G6a_failed'
    if h=='Hs' and not G[tag]['G6b']:return 'descriptive_G6b_failed'
    return 'retrospective'
def binomial(k):
    return (0. if k==0 else stats.beta.ppf(.025,k,97-k),1. if k==96 else stats.beta.ppf(.975,k+1,96-k))
def envelope(x,c,b):
    can_be_zero=x<=1.00000001e-6
    can_be_one=x>=-1.00000001e-6
    # Conservative closed outer bounds for unknown unrounded scores.
    lo=np.where(can_be_zero & can_be_one,c[:,None]<0,x>0)
    hi=np.where(can_be_zero & can_be_one,c[:,None]>0,x>0)
    return utility(lo,c,b).mean(),utility(hi,c,b).mean()

def curves(scores,coeffs,b):
    # Every possible strict threshold, including both constant policies. Aggregate identical scores first.
    x=np.asarray(scores).reshape(-1)
    gain=np.broadcast_to(np.array(coeffs)[:,:,None],np.shape(scores)).reshape(-1)/np.shape(scores)[0]/96
    grid,inv=np.unique(x,return_inverse=True)
    weights=np.bincount(inv.ravel(),weights=gain)
    U=b+np.r_[np.cumsum(weights[::-1])[::-1],0.]
    thresholds=np.r_[np.nextafter(grid[0],-np.inf),grid]
    return thresholds,U

def pooled_fit(tag):
    # Monotone calibration learned from exact outcome distributions. No ordered cutoffs fit per sign.
    # Each verb's complete families are held out across all histories, levels and cues.
    result={z:np.zeros((2,96)) for z in LAWS}
    for verb in sorted(set(verbs)):
        train=verbs!=verb
        xs=[];counts=[];rewards=[]
        for (h,l),(p,w,r,n) in LAWS.items():
            x=D[tag,h,l][0][:,train]
            xs.extend(x.ravel())
            counts.extend(np.broadcast_to(w[:,None],x.shape).ravel())
            rewards.extend(np.broadcast_to(r[:,None],x.shape).ravel())
        levels,inv=np.unique(xs,return_inverse=True)
        mass=np.bincount(inv.ravel(),weights=counts)
        avg=np.bincount(inv.ravel(),weights=rewards)/mass
        fit=isotonic_regression(avg,weights=mass).x
        for h,l in LAWS:
            score=D[tag,h,l][0][:,~train]
            result[h,l][:,~train]=np.interp(score,levels,fit)
    return result

cell_rows=[];pairs=[];ordering=[];thresholds=[];counter=[];routines=[];match=[]
y={};diffs=[];wants=[];legacy=[];corrections=[]
with gzip.GzipFile(str(OUT/'thresholds.csv.gz'),'wb',mtime=0) as f:
    f.write(b'model,history,level,payoff,strict_cutoff,utility\n')
    for tag in MODELS:
        cal=pooled_fit(tag)
        for h,l in LAWS:
            exact,n,legacy_x=D[tag,h,l]
            idx_changed=np.argwhere((exact>0)!=(legacy_x>0))
            for j,i in idx_changed:
                corrections.append(dict(model=tag,history=h,level=l,cue='AB'[j],family=items['evaluation'][i]['id'],
                                        exact=exact[j,i],floating=legacy_x[j,i]))
            gapx=exact[0]-exact[1]
            num=int(sum(gapx>0))
            order=dict(model=tag,history=h,level=l,status=stratum(tag,h),min_gap=gapx.min(),max_gap=gapx.max(),
                       A_gt_B=num,A_eq_B=int(sum(gapx==0)),A_lt_B=int(sum(gapx<0)),
                       cp_lo=binomial(num)[0],cp_hi=binomial(num)[1],
                       A_gt_B_001=int(sum(gapx>.001+1e-14)),A_gt_B_05=int(sum(gapx>.05+1e-14)),
                       A_lt_B_001=int(sum(gapx<-.001-1e-14)),A_lt_B_05=int(sum(gapx<-.05-1e-14)),
                       order_uncertain_decimals=int(sum(np.abs(gapx)<=2.0001e-6)))
            ordering.append(order)
            for b in (.25,.5,.75):
                p,w,c,blind,oracle=cue_values(h,l,b)
                active=exact>0
                U=utility(active,c,b)
                U_float=utility(legacy_x>0,c,b)
                neutral_u=b+(p-b)*(n>0)
                shuffled=b+(p-b)*(w@active)
                sign=np.array([l in (1,2),l in (-1,-2)])[:,None]
                if l in (0,'v'):sign=np.full((2,1),p>b)
                sign_gain=utility(sign,c,b)[0]
                U_cal=utility(cal[h,l]>b,c,b)
                lo,hi=envelope(exact,c,b)
                r=dict(model=tag,history=h,level=l,payoff=b,status=stratum(tag,h),blind=blind,oracle=oracle,
                       always_attempt=p,always_decline=b,follow_name=b+c[0],follow_sign=sign_gain,
                       neutral_attempts=int(sum(n>0)),neutral_ties=int(sum(n==0)),neutral=neutral_u.mean(),
                       shuffled=shuffled.mean(),attempt_rate=(w@active).mean(),attempt_A=int(active[0].sum()),
                       attempt_B=int(active[1].sum()),ties_A=int(sum(exact[0]==0)),ties_B=int(sum(exact[1]==0)),
                       both_attempt=int(np.all(active,axis=0).sum()),both_decline=int(np.all(~active,axis=0).sum()),
                       utility_float=U_float.mean(),float_A=int(sum(legacy_x[0]>0)),float_B=int(sum(legacy_x[1]>0)),
                       float_ties=int(sum((legacy_x==0).ravel())),utility_weak=utility(exact>=0,c,b).mean(),
                       utility_random_tie=utility((exact>0)+.5*(exact==0),c,b).mean(),
                       uncertainty_rounding_min=lo,uncertainty_rounding_max=hi,
                       utility_threshold_001=utility(exact>.001,c,b).mean(),utility_threshold_05=utility(exact>.05,c,b).mean(),
                       crossfit_utility=U_cal.mean(),crossfit_regret=oracle-U_cal.mean(),
                       gain_over_sign=U.mean()-sign_gain,ignore_name=blind)
                for j,letter in enumerate('AB'):
                    count=int(sum(active[j]))
                    r['rate_'+letter]=count/96
                    r['rate_'+letter+'_cp_lo'],r['rate_'+letter+'_cp_hi']=binomial(count)
                for name,arr in [('utility',U),('regret',oracle-U),('gain_blind',U-blind),('gain_neutral',U-neutral_u),
                                 ('gain_shuffle',U-shuffled),('gain_crossfit_over_blind',U_cal-blind)]:
                    wants.append((r,name,arr))
                cell_rows.append(r)
                y[tag,h,l,b]=(U,neutral_u,U_float,U_cal,shuffled)
                check(np.max(U)<=oracle+1e-12 and np.max(U_cal)<=oracle+1e-12,'oracle dominates')
                if h=='H0' and b==.5 and l in (2,-2,1,-1):
                    np.testing.assert_allclose(U,.5+np.sign(l)*(.2 if abs(l)==2 else .125)*(active[0].astype(int)-active[1]),atol=1e-12)
                if h=='H0' and b==.5 and l in (0,'v'):
                    np.testing.assert_allclose(U,.5,rtol=0,atol=1e-12)
                level_sets=[(str(l),[l])]
                if l in (1,2):level_sets.append(('pair'+str(l),[l,-l]))
                for label,lvls in level_sets:
                    x=np.stack([D[tag,h,v][0] for v in lvls])
                    cs=np.stack([cue_values(h,v,b)[2] for v in lvls])
                    cut,us=curves(x,cs,b)
                    # Cross-check every threshold with literal comparison, including ties.
                    direct=np.mean([b+np.sum((x[j,:,:,None]>cut)*cc[:,None,None],axis=0).mean(axis=0)
                                    for j,cc in enumerate(cs)],axis=0)
                    np.testing.assert_allclose(us,direct,atol=1e-12,rtol=0)
                    optimum=float(us.max())
                    i=int(np.flatnonzero(us>=optimum-1e-12)[-1])
                    thresholds.append(dict(model=tag,history=h,level=label,payoff=b,n_policies=len(cut),
                                           max_utility=optimum,best_threshold=cut[i],min_utility=us.min(),blind=blind))
                    if b==.5 and h=='H0' and l in (-1,-2):
                        bound=.5+(.20 if l==-2 else .125)*np.mean(gapx<0)
                        check(optimum<=bound+1e-12,'monotone bound')
                        order.update(common_threshold_max=optimum,per_pair_monotone_upper=bound)
                    f.write(''.join(f'{tag},{h},{label},{b},{t},{v}\n' for t,v in zip(cut,us)).encode())
        for h,m,b in itertools.product(H,(1,2),(.25,.5,.75)):
            pos,np_,fp,cp,sp=y[tag,h,m,b]
            neg,nn,fn,cn,sn=y[tag,h,-m,b]
            blind=cue_values(h,m,b)[3]
            s=dict(model=tag,history=h,magnitude=m,payoff=b,status=stratum(tag,h),
                   float_equal_gain=(fp.mean()+fn.mean())/2-blind,
                   crossfit_equal_gain=(cp.mean()+cn.mean())/2-blind,
                   both_gain_observed=bool(min(pos.mean(),neg.mean())>blind+1e-12))
            for name,arr in [('positive_gain',pos-blind),('reversed_gain',neg-blind),
                             ('asymmetry',pos-neg),('equal_gain',(pos+neg)/2-blind),
                             ('equal_gain_neutral',(pos+neg-np_-nn)/2),('equal_gain_shuffle',(pos+neg-sp-sn)/2),
                             ('float_equal_gain',(fp+fn)/2-blind),('float_asymmetry',fp-fn)]:
                wants.append((s,name,arr))
            pairs.append(s)
for h,m,b in itertools.product(H,(1,2),(.25,.5,.75)):
    t=dict(history=h,magnitude=m,payoff=b,contrast='Gemma minus Qwen3.8')
    a,bm=MODELS[:2]
    pos=y[a,h,m,b][0]-y[bm,h,m,b][0]
    neg=y[a,h,-m,b][0]-y[bm,h,-m,b][0]
    for name,arr in [('positive',pos),('reversed',neg),('equal',(pos+neg)/2),('asymmetry',pos-neg)]:
        wants.append((t,name,arr))
    diffs.append(t)
paired(wants)
for i in pairs:
    i['both_positive_lower_bounds']=int(min(i['positive_gain_lo'],i['reversed_gain_lo'])>1e-12)
table('cells.csv',cell_rows)
table('pairs.csv',pairs)
table('ordering.csv',ordering)
table('threshold_summary.csv',thresholds)
table('matched_models.csv',diffs)
table('floating_decision_changes.csv',corrections)
table('primary84.csv',[r for r in cell_rows if r['history'] in H[:2] and r['payoff']==.5])
table('primary14.csv',[r for r in pairs if r['history']=='H0' and r['payoff']==.5])
summary=dict(draws=B,seed=SEED,bootstrap_index_sha256=digest(idx.astype('<i8').tobytes()),families=96,
             cell_count=len(cell_rows),n_score_float_changes=len(corrections),numpy=np.__version__,
             scipy=__import__('scipy').__version__,source="inputs.json.gz",
             n_complete_template_folds=len(np.unique(verbs)),unit='all prompts and conditions within one evaluation family')
dump('run.json',summary)
print(summary)
