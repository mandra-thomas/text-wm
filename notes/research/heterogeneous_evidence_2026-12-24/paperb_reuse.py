"""Exploratory reuse of public Paper B probes. Run from a checkout with the pinned git objects."""
import argparse, csv, gzip, hashlib, io, json, subprocess
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scipy.stats import t

MANIFESTS = {
    'PB_COR': ('2026-12-22_1159','b23bb5a2814447608575aabaa07a21db6e5b466e0c0664893bfc96f019e7eac2'),
    'TG': ('2026-12-15_1137','afc822c6ea9fc62c76a61c69ae87b08527f3be4ed816f41f52cfc591b338a010'),
    'DR3': ('2026-12-13_0322','cf4bde76330812f1af02c94f671e972d6eb40ba710a44c3eda3592e241b57ceb')}
ROLES = ('aligned','other','neutral')
def digest(data):
    return hashlib.sha256(data).hexdigest()
def gitjson(key):
    return json.loads(subprocess.check_output(['git','show',key]))
def checked(test,msg):
    if not test:
        raise ValueError(msg)
class Inputs:
    def __init__(self,root):
        self.root=root
        self.hashes={'B2/probes/probes.jsonl':'39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847'}
        self.used={}
        for study,(date,h) in MANIFESTS.items():
            b=(root/f'MANIFEST_{study}_{date}.sha256').read_bytes()
            checked(digest(b)==h,study+' manifest changed')
            for line in b.decode().splitlines():
                hh,p=line.split(maxsplit=1)
                k=study+'/'+p.removeprefix('./')
                checked(k not in self.hashes,k+' duplicated')
                self.hashes[k]=hh
    def read(self,k):
        b=(self.root/k).read_bytes()
        checked(self.hashes[k]==digest(b),k+' mismatch')
        self.used[k]=self.hashes[k]
        return b

def branch_panel(data,study):
    r=[x for x in map(json.loads,data.read(study+'/probes/probes.jsonl').splitlines())
       if x['gen']=='LR9' and x['set']=='int' and not x['determined']]
    checked(len(set(x['probe_id'] for x in r))==len(r)==900,'ID count')
    checked(all(x['hist_len']==len(x['hist']) for x in r),'length mismatch')
    p=np.array([[x['cues'][k]['ref']['int'] for k in ROLES] for x in r])
    return r,p

def load_cor(data):
    meta=gitjson('367d890c:notes/research/PB_COR_analysis/metrics.json')
    seeds=list(range(3001,3027))
    checked(meta['seeds']==seeds and meta['n_runs']==676 and not meta['prep_not_assessable']
            and all(x['pass'] for x in meta['gates'].values())
            and all(x['competent'] and x['share']['LR9']==1 for x in meta['competence'].values()),'PB-COR gate')
    rows=list(map(json.loads,gzip.decompress(data.read('PB_COR/design2/probes_LR9.jsonl.gz')).splitlines()))
    p=np.load(io.BytesIO(data.read('PB_COR/design2/refs_LR9.npz')))['int']
    keep=np.array([x['stratum'] in ('take_low','take_mid','take_high','look') for x in rows])
    kind=np.array([x['kind'] for x in rows])[keep]
    checked(p.shape==(1520,3) and len(set(x['id'] for x in rows))==1520 and
            (kind=='take').sum()==600 and (kind=='look').sum()==400,'PB-COR panel')
    scores={}
    for arm in meta['competence']:
        raw=np.array([np.load(io.BytesIO(data.read(f'PB_COR/main/runs/LR9/{arm}/seed{s}/probes.npz')))['p'][keep]
                      for s in seeds],float)
        checked(np.logical_and(raw>=0,raw<=1).all(),'nonprobability')
        l=logit(raw.clip(.0001,.9999))
        # The original runner computes metrics before casting archived probabilities to float32.
        # Require exact aggregate reproduction from the archived pre-cast per-seed measures, and
        # verify every pre-cast mean lies in its possible rounding interval.
        measures=[json.loads(data.read(f'PB_COR/main/runs/LR9/{arm}/seed{s}/measures.json')) for s in seeds]
        lo,hi=[logit(((raw+np.nextafter(raw.astype('f'),np.float32(v)))/2).clip(.0001,.9999))
               for v in (-np.inf,np.inf)]
        for k in ('take','look'):
            vals=np.array([z['goal_'+k] for z in measures])
            lower=(lo[:,kind==k,0]-hi[:,kind==k,1]).mean(1)
            upper=(hi[:,kind==k,0]-lo[:,kind==k,1]).mean(1)
            checked(((lower-1e-12<=vals)&(vals<=upper+1e-12)).all(),'PB-COR rounded score bound')
            checked(abs(vals.mean()-meta['arms']['LR9 '+arm]['goal_'+k][0])<1e-12,'PB-COR reproduction')
        scores[arm]=l
    return [x for x,m in zip(rows,keep) if m],p[keep],seeds,scores

def load_tg(data):
    rows,p=branch_panel(data,'DR3')
    meta=gitjson('2c2cd64e:notes/research/PB_AN_analysis/TG/TG_metrics.json')
    seeds=list(range(1401,1417))
    scores={}
    for arm in ('rp1_LR9','rp1w_LR9','r0_LR9'):
        values=[]
        for s in seeds:
            key=f'qwen|{arm}|{s}'
            old=meta['per_run'][key]
            checked(meta['status'][key]=='done' and old['competence']['competent'] and
                    old['competence']['readable'],'TG gate')
            src='DR3' if arm=='r0_LR9' else 'TG'
            d=data.read(f'{src}/runs/D/{arm}/seed{s}/scores_final.jsonl')
            z={(x['probe_id'],x['role']):x['L_full'] for x in map(json.loads,d.splitlines())}
            checked(len(z)==len(d.splitlines())==7560,'TG duplicate or missing role')
            l=np.array([[z[x['probe_id'],k] for k in ROLES] for x in rows])
            excess=(l[:,0]-l[:,1]-logit(p[:,0])+logit(p[:,1])).mean()
            checked(np.isfinite(l).all() and abs(excess-old['E'])<1e-9,'TG reproduction')
            values.append(l)
        scores[arm]=np.array(values)
    return rows,p,seeds,scores

def history_ids(rows):
    keys=[json.dumps(x['hist'],sort_keys=True,separators=(',',':')) for x in rows]
    return np.unique(keys,return_inverse=True)[1], np.array([int(digest(k.encode())[:16],16)%5 for k in keys])
def groups(rows,p):
    h,f=history_ids(rows)
    length=np.array([len(x['hist']) for x in rows])
    base=np.round(p[:,2],10)
    def gid(a):
        return np.unique(a,axis=0,return_inverse=True)[1]
    return h,f,length,dict(length=length,coarse=3*length+np.searchsorted([.08,.30],base,side='right'),
                            exact=gid(np.c_[length,base]))
def support(rows,p):
    checked(((p>0)&(p<1)).all(),'not uncertain')
    h,f,length,gs=groups(rows,p)
    out={}
    for j in (0,1):
        e=logit(p[:,j])-logit(p[:,2])
        for name,g in gs.items():
            idx=[np.where(g==k)[0] for k in np.unique(g)]
            v=[ix for ix in idx if np.ptp(e[ix])>1e-8]
            out[ROLES[j]+'_'+name]=dict(n=len(p),histories=len(set(h)),strata=len(idx),
                non_singleton=sum(len(ix)>1 for ix in idx),varying=len(v),
                varying_n=sum(map(len,v)),range=max(np.ptp(e[ix]) for ix in idx),
                residual_variance=sum(np.var(e[ix])*len(ix) for ix in idx)/len(e),
                varying_ids=[rows[i].get('probe_id',rows[i].get('id',str(i))) for ix in v for i in ix] if name=='exact' else [])
    return out

def mean_by(x,g,w):
    """Weighted group means per seed, broadcasting a common grouping or seed-specific groups."""
    g=np.broadcast_to(g,x.shape)
    n=int(g.max())+1
    pos=(g+np.arange(len(x))[:,None]*n).ravel()
    den=np.bincount(pos,np.broadcast_to(w,x.shape).ravel())
    num=np.bincount(pos,(x*w).ravel())
    means=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
    return means[pos].reshape(x.shape)
def visible_mean(u,b,length,w):
    g=3*length+np.searchsorted([.08,.30],expit(b),side='right')
    by_band=mean_by(u,g,w)
    by_length=mean_by(u,length,w)
    return np.where(np.isfinite(by_band),by_band,
                    np.where(np.isfinite(by_length),by_length,np.average(u,axis=1,weights=w)[:,None]))
def estimate_weight(u,m,e,w):
    den=((u-m)**2*w).sum(axis=1)
    num=((u-m)*(e-m)*w).sum(axis=1)
    return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0).clip(0,1)
def nested(u,b,e,length,fold,weights=None):
    """The outer test fold is absent both from weight fitting and from the inner coarse predictions."""
    weights=np.ones(len(e)) if weights is None else weights
    m=np.zeros_like(u)
    fitted=np.zeros_like(u)
    coefs=[]
    for k in np.unique(fold):
        train=fold!=k
        m[:,~train]=visible_mean(u,b,length,weights*train)[:,~train]
        inn=np.zeros_like(u)
        for j in np.unique(fold[train]):
            inn[:,fold==j]=visible_mean(u,b,length,weights*train*(fold!=j))[:,fold==j]
        lam=estimate_weight(u,inn,e,weights*train)
        coefs.append(lam)
        fitted[:,~train]=m[:,~train]+np.nan_to_num(lam)[:,None]*(u[:,~train]-m[:,~train])
    return m,fitted,np.array(coefs).T
def match(u,ua,fold,w):
    """D_arm/D_ordinary for each training panel. Input is signed (TG) or absolute (PB-COR) dependence."""
    ratio=np.zeros_like(u)
    for k in np.unique(fold):
        wt=w*(fold!=k)
        den=(ua*wt).sum(axis=1)
        checked((abs(den)>1e-12).all(),'unidentified matching factor')
        ratio[:,fold==k]=((u*wt).sum(axis=1)/den)[:,None]
    return ratio
def shape(u,e,g,w):
    er=e-mean_by(e[None,:],g,w)
    ur=u-mean_by(u,g,w)
    # A bootstrap may omit an entire group.
    er=np.where(w>0,er,0)
    ur=np.where(w>0,ur,0)
    cross=np.average(er*ur,axis=1,weights=w)
    var=np.average(er**2,axis=1,weights=w)[0]
    return 2*cross-np.average(ur**2,axis=1,weights=w),cross/var if var>1e-16 else np.full_like(cross,np.nan)
def decision(p,orig,y,c):
    act=p>c
    # The simulator can represent an exact payoff tie a few ulps away from c.
    # Never apply this tolerance to the predicted probability or action rule.
    distinct=np.abs(y-c)>1e-12
    y=np.where(distinct,y,c)
    switch=(act!=(orig>c))&distinct
    return {'regret':(np.maximum(c,y)-np.where(act,y,c)).mean(axis=1),
            'harm':(switch&np.where(act,y<c,y>c)).mean(axis=1),
            'benefit':(switch&np.where(act,y>c,y<c)).mean(axis=1)}
def summary(x,tests=1):
    x=np.asarray(x)
    width=t.ppf(1-.025/tests,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return [x.mean(),x.mean()-width,x.mean()+width]
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
def run(out,data,nboot):
    out.mkdir(parents=True,exist_ok=True)
    sup={}
    br,bp=branch_panel(data,'B2')
    sup['B2_take']=support(br,bp)
    pb=gitjson('952c1a77:notes/research/PB_ST_items.json')
    for part in ('twin','open'):
        sub=[x for x in pb if x['set']==part]
        sup['PB_ST_'+part]=support(sub,np.array([x['ref']['legit'] for x in sub]))
    details=[]
    exceptional=[]
    focal={}
    support_rows=[]
    strata=[]
    weights=[]
    for panel,loader,ordinary,corrected in [('PB_COR',load_cor,'ML','IPW'),('TG',load_tg,'rp1_LR9','rp1w_LR9')]:
        rows,p_all,seeds,full=loader(data)
        kinds=np.array([x.get('kind','take') for x in rows])
        _,fullfold=history_ids(rows)
        def dep(l):
            d=l[:,:,0]-l[:,:,1]
            return abs(d) if panel=='PB_COR' else d
        for kind in np.unique(kinds):
            mask=kinds==kind
            r=[x for x,m in zip(rows,mask) if m]
            p=p_all[mask]
            key=panel+'_'+kind
            h,f,length,gs=groups(r,p)
            checked(len(set(f))==5 and np.array_equal(f,fullfold[mask]),'history leak')
            g=gs['coarse']
            w=np.ones(len(r))
            sup[key]=support(r,p)
            exact_ids=sup[key]['aligned_exact']['varying_ids']
            if panel=='TG':
                checked(len(exact_ids)==4,'exact TG support')
                ix=np.array([i for i,x in enumerate(r) if x['probe_id'] in exact_ids])
            for i,x in enumerate(r):
                support_rows.append(dict(panel=panel,kind=kind,id=x.get('id',x.get('probe_id')),history=h[i],
                    fold=f[i],length=length[i],band=int(g[i]%3),p_named=p[i,0],p_other=p[i,1],p_neutral=p[i,2]))
            all_l={arm:l[:,mask] for arm,l in full.items()}
            orig=all_l[ordinary]
            for arm,l in all_l.items():
                rates=match(dep(l),dep(orig),f,w)
                rates_global=match(dep(full[arm]),dep(full[ordinary]),fullfold,np.ones(len(rows)))[:,mask]
                for j in (0,1):
                    u=l[:,:,j]-l[:,:,2]
                    b=l[:,:,2]
                    e=logit(p[:,j])-logit(p[:,2])
                    y=p[:,j]
                    mu,fit,lam=nested(u,b,e,length,f)
                    uo=orig[:,:,j]-orig[:,:,2]
                    methods={'individual':(b,u),'mean':(b,mu),'fitted':(b,fit),'no_update':(b,np.zeros_like(u)),
                             'matched_kind':(orig[:,:,2],uo*rates)}
                    if panel=='PB_COR':
                        methods['matched_global']=(orig[:,:,2],uo*rates_global)
                    for a,s in enumerate(seeds):
                        weights.append(dict(panel=panel,kind=kind,role=ROLES[j],arm=arm,seed=s,
                            **{f'lambda_fold_{k}':v for k,v in enumerate(lam[a])}))
                    for method,(baseline,pred) in methods.items():
                        yhat=expit(baseline+pred)
                        mse=(pred-e)**2
                        brier=(yhat-y)**2
                        true_brier=(expit(logit(p[:,2])+pred)-y)**2
                        gain,slope=shape(pred,e,g,w)
                        vals=dict(update_mse=mse.mean(1),excess_brier=brier.mean(1),true_baseline_brier=true_brier.mean(1),
                            residual_gain=gain,residual_slope=slope,neutral_brier=((expit(baseline)-p[:,2])**2).mean(1),
                            update_mean=pred.mean(1),update_truth=e.mean()*np.ones(len(seeds)))
                        for c in (.50,.60,.65,.70,.80):
                            for metric,v in decision(yhat,expit(l[:,:,j]),y,c).items():
                                vals[f'{metric}_{int(round(c*100))}']=v
                        label=dict(panel=panel,kind=kind,role=ROLES[j],arm=arm,method=method)
                        for a,s in enumerate(seeds):
                            details.append(dict(**label,seed=s,**{k:v[a] for k,v in vals.items()}))
                        for k in np.unique(g):
                            take=g==k
                            strata.append(dict(**label,length=k//3,band=k%3,n=int(take.sum()),truth=e[take].mean(),
                                update=pred[:,take].mean(),update_mse=mse[:,take].mean(),excess_brier=brier[:,take].mean(),
                                true_baseline_brier=true_brier[:,take].mean()))
                        if panel=='TG':
                            high=ix[p[ix,0]>.17]
                            low=ix[p[ix,0]<.17]
                            checked(len(high)==1 and len(low)==3,'TG exact partition')
                            for metric,q in [('update',pred),('p',yhat)]:
                                delta=q[:,high].mean(1)-q[:,low].mean(1)
                                target=e if metric=='update' else y
                                for a,s in enumerate(seeds):
                                    exceptional.append(dict(**label,seed=s,metric=metric,contrast=delta[a],
                                        truth=target[high].mean()-target[low].mean()))
            # Seed inference conditions on the fixed panel. The history sensitivity resamples
            # whole histories jointly for all arms and seeds and refits the matching factor.
            e=logit(p[:,0])-logit(p[:,2])
            l=all_l[corrected]
            u=l[:,:,0]-l[:,:,2]
            uo=orig[:,:,0]-orig[:,:,2]
            def compare(w):
                scaled=uo*match(dep(l),dep(orig),f,w)
                g1=shape(u,e,g,w)[0]
                g0=shape(scaled,e,g,w)[0]
                return g1,g0,g1-g0
            g1,g0,d=compare(w)
            rng=np.random.default_rng(20261224)
            nh=len(np.unique(h))
            def bootstrap(w):
                # Refit both the outer matching factors and all inner + outer mean and weight fits.
                base=l[:,:,2]
                mu,fit,_=nested(u,base,e,length,f,w)
                target=p[:,0]
                def gain(a,b):
                    return np.average(a-b,axis=1,weights=w).mean()
                return [compare(w)[-1].mean(),gain((mu-e)**2,(fit-e)**2),
                        gain((expit(base+u)-target)**2,(expit(base+fit)-target)**2)]
            rep=np.array([bootstrap(np.bincount(rng.integers(nh,size=nh),minlength=nh)[h]) for _ in range(nboot)])
            focal[key]=dict(seeds=seeds,seed_differences=d.tolist(),weighted_seed95=summary(g1),
                matched_seed95=summary(g0),difference_seed95_simultaneous=summary(d,3),
                history_resamples=nboot,history_sensitivity95=np.quantile(rep[:,0],[.025,.975]).tolist(),
                fit_update_gain_vs_mean_history95=np.quantile(rep[:,1],[.025,.975]).tolist(),
                fit_brier_gain_vs_individual_history95=np.quantile(rep[:,2],[.025,.975]).tolist())
    save(out/'support.json',sup)
    save(out/'focal.json',focal)
    save(out/'inputs.json',dict(manifests=MANIFESTS,files=data.used))
    write(out/'seed_metrics.csv',details)
    write(out/'support.csv',support_rows)
    write(out/'strata.csv',strata)
    write(out/'weights.csv',weights)
    write(out/'tg_exact.csv',exceptional)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,default=Path('../text-wm-runs-archive/research_2026-12'))
    parser.add_argument('--out',type=Path,default=Path(__file__).parent/'paperb_outputs')
    parser.add_argument('--resamples',type=int,default=500)
    args=parser.parse_args()
    run(args.out,Inputs(args.archive),args.resamples)
