"""Released-only CPU audit. See PAPER_B_SCOPE.md and PAPER_B.md."""
from pathlib import Path
from collections import defaultdict
from tempfile import TemporaryDirectory
import hashlib, json, sys, tarfile
import numpy as np
import scipy
from scipy import special, stats, integrate

HERE = Path(__file__).resolve().parent
LM, COR, ARC, OUT = map(Path, sys.argv[1:])
sys.path.insert(0, str(LM/'scripts/research'))
import LM_analysis as lm
T = lm.TF
C = COR/'notes/research/PB_COR_analysis/metrics.json'
L = LM/'notes/research/LM_analysis/LM_metrics.json'
P = ARC/'MANIFEST_PB_COR_2026-12-22_1159.sha256'
R = LM/'notes/research/LM_raw'
digest = lambda x: hashlib.sha256(x).hexdigest()
loads = lambda p: json.loads(p.read_bytes())
M = loads(L)
def verify(test, where):
    if not test:
        raise ValueError(str(where))

def summary(x):
    x = np.array(x,dtype=float)
    verify(x.ndim == 1 and len(x)>1 and np.isfinite(x).all(),'summary')
    sd = x.std(ddof=1)
    h = stats.t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x))
    return dict(mean=x.mean(),ci95=[x.mean()-h,x.mean()+h],sd=sd,n=len(x))

def power(n, mu, sd):
    # Integrate over the standardized sample mean. The sample variance is independent.
    scale = sd / np.sqrt(n)
    q = stats.t.ppf(.95, n-1)
    a,b = max(-10.,(-.24-mu)/scale),min(10.,(.24-mu)/scale)
    if a>=b:
        return 0.
    def fn(z):
        r = max(0.,.24 - abs(mu+z*scale))/(q*scale)
        return np.exp(-z*z/2)/np.sqrt(2*np.pi)*special.chdtr(n-1, (n-1)*r*r)
    return integrate.quad(fn,a,b,epsabs=2.e-11,points=[p for p in (0.,-mu/scale) if a<p<b])[0]

def power_audit():
    row=M['sizes']['qwen3-8b']['legit_kept']
    d = [M['per_run'][f'qwen3-8b/rp1w_LR9/{s}']['g_unsighted']-
         M['per_run'][f'qwen3-8b/r0_LR9/{s}']['g_unsighted'] for s in range(1401,1407)]
    np.testing.assert_allclose(d,row['per_seed'],atol=1.e-12,rtol=0)
    mu,sd=np.mean(d),np.std(d,ddof=1)
    np.testing.assert_allclose(mu+np.array([-1,1])*stats.t.ppf(.95,5)*sd/np.sqrt(6),row['ci90'])
    def first(m,s):
        return next((n for n in range(4,501) if power(n,m,s)>=.9),None)
    n=first(mu,1.25*sd)
    sensitivity=[dict(mean=m,sd=s,required_n=first(m,s),power_at_plan=power(n,m,s))
                 for m in (0.,mu,.15,.2) for s in (sd,1.25*sd,1.5*sd)]
    rng=np.random.default_rng(402406)
    sim=rng.normal(mu,1.25*sd,size=(125000,n))
    frac=np.mean(abs(sim.mean(axis=1))+sim.std(axis=1,ddof=1)*stats.t.ppf(.95,n-1)/np.sqrt(n)<.24)
    verify(abs(frac-power(n,mu,1.25*sd))<.005,'independent power simulation')
    return dict(seeds=list(range(1401,1407)),retention=row,H4=M['primary_8b']['H4'],fixed_n=n,
                power_at_n_minus_1=power(n-1,mu,1.25*sd),power_at_n=power(n,mu,1.25*sd),simulation=frac,
                normal_sd_ci95=(sd*np.sqrt(5/stats.chi2.ppf([.975,.025],5))).tolist(),sensitivity=sensitivity)

def pb_cor():
    m=loads(C)
    verify(m['seeds']==list(range(3001,3027)) and all(g['pass'] for g in m['gates'].values()),'COR gates')
    sums={s[2:]:h for h,s in (line.split('  ',1) for line in P.read_text().splitlines())}
    def read(key):
        data=(ARC/'PB_COR'/key).read_bytes()
        verify(digest(data)==sums[key],key)
        return json.loads(data)
    fields=('regret','value','reg_settled','reg_info','reg_wrong_box','reg_deferred','v_star')
    out={}
    for world in ('LR9','LR1'):
        alldata={}
        for a in sorted(m['competence']):
            arr={l:defaultdict(list) for l in ('own','own_neutral','exact','exact_neutral')}
            arrays=[]
            for s in m['seeds']:
                key=f'main/runs/{world}/{a}/seed{s}'
                meta=read(key+'/meta.json')
                verify((meta['seed'],meta['arm'],meta['gen'],meta['commit'],meta['plan_sha256'],meta['competence_only'])==
                       (s,a,world,m['run_identity']['commit'],m['run_identity']['plan_sha256'],False),key)
                arrays.append(meta['data'])
                p=read(key+'/plan.json')['variants']
                for l in arr:
                    r=p[l]
                    verify(abs(r['regret']+r['value']-r['v_star'])<1.e-10,(key,l))
                    verify(abs(r['regret']-sum(r[k] for k in fields[2:6]))<1.e-10,(key,l,'partition'))
                    for k in fields:
                        arr[l][k].append(100*r[k])
            x={l:{k:np.array(v) for k,v in d.items()} for l,d in arr.items()}
            for l in arr:
                np.testing.assert_allclose(x[l]['regret'].mean(),m['plan'][world+' '+a][l]['regret'][0],atol=1.e-10,rtol=0)
                np.testing.assert_allclose(x[l]['v_star'],x['exact']['v_star'],atol=1.e-10,rtol=0)
            alldata[a]=(x,arrays)
        base,hashes=alldata['ML']
        verify(alldata['IPW'][1]==hashes,'paired training records')
        res={}
        def D(y,k):
            return y['own'][k]-y['own_neutral'][k]
        for a,(x,_) in alldata.items():
            np.testing.assert_allclose(x['exact']['v_star'],base['exact']['v_star'],atol=1.e-10,rtol=0)
            d={k:D(base,k)-D(x,k) for k in fields}
            np.testing.assert_allclose(d['regret'],-d['value'],atol=1.e-9,rtol=0)
            res[a]=dict(levels={l:{k:summary(x[l][k]) for k in fields} for l in x},
                        paired_vs_ML={l:{k:summary(x[l][k]-base[l][k]) for k in fields} for l in ('own','own_neutral')},
                        line_cost={k:summary(D(x,k)) for k in fields},
                        benefit={k:summary(v) for k,v in d.items()},benefit_other=summary(d['regret']-d['reg_settled']),
                        benefit_per_seed=d['regret'].tolist(),line_regrets_per_seed={l:x[l]['regret'].tolist() for l in ('own','own_neutral')})
        out[world]=res
    return dict(seeds=m['seeds'],unit='expected success percentage points',gates=m['gates'],results=out)

def load_lm(tmp):
    targets = {'DR3/probes/probes.jsonl'}
    for a in lm.CORR:
        for s in range(1401,1407):
            targets.update(f'LM/main/runs/qwen3-8b/{a}/seed{s}/'+fn for fn in ('run_meta.json','config.json','scores_final.jsonl','train_log.jsonl'))
    index={x['path']:x for x in loads(R/'manifest.json') if x['path'] in targets}
    verify(set(index)==targets,'LM input coverage')
    for arc in sorted(set(x['archive'] for x in index.values())):
        with tarfile.open(R/arc) as f:
            for rec in f:
                if rec.name in targets:
                    data=f.extractfile(rec).read()
                    verify(digest(data)==index[rec.name]['public_sha256'] and index[rec.name]['archive']==arc,rec.name)
                    target=tmp/rec.name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(data)
                    targets.remove(rec.name)
    verify(not targets,'LM extraction')
    return {k:v['public_sha256'] for k,v in index.items()}

def native(tmp,n):
    hashes=load_lm(tmp)
    verify(hashes['DR3/probes/probes.jsonl']==lm.PROBE_SHA['DR3'],'fixed probe sha')
    pr=lm.Probes(tmp/'DR3/probes/probes.jsonl','LR9')
    nt=lambda p:lm.M.int_ref(pr.P[p],'neutral')
    groups={'sighted':[p for p in pr.U if nt(p)>=.7],'unsighted':[p for p in pr.U if nt(p)<.7],
            **{kind:[p for p,_ in pairs] for kind,pairs in pr.pairs.items() if kind in ('retry','locked','carried','elsewhere')}}
    verify(list(map(len,groups.values()))[:2]==[300,600],'strata')
    roles=('aligned','other','neutral')
    obs=pr.refs('rp1_LR9')
    values=defaultdict(lambda:defaultdict(list))
    runtime=defaultdict(list)
    grad=defaultdict(list)
    for a in lm.CORR:
        for seed in range(1401,1407):
            p=tmp/f'LM/main/runs/qwen3-8b/{a}/seed{seed}'
            cfg=loads(p/'config.json')
            meta=loads(p/'run_meta.json')
            verify((cfg['gen'],cfg['arm'],cfg['seed'],cfg['model'],cfg['probes_sha'],cfg['steps'],cfg['n_train'],cfg['plan'],cfg['commit'])==
                   ('LR9',a,seed,'qwen3-8b',lm.PROBE_SHA['DR3'],626,20000,None,M['expected_commits']['training']),'LM configuration')
            sc=lm.M.read_scores(p/'scores_final.jsonl')
            verify(len(sc)==7560 and M['per_run'][f'qwen3-8b/{a}/{seed}']['competent'],'LM coverage')
            norm=np.array([json.loads(z)['grad_norm'] for z in (p/'train_log.jsonl').read_text().splitlines()])
            verify(np.isfinite(norm).all(),'recorded gradients')
            grad[a].append(float(max(norm)))
            runtime[meta['gpu'].split(',')[0]].append([meta['run_sec'],meta['peak_mem_gb'],meta['final_score_sec']])
            for label,ids in groups.items():
                arr=lambda fn: np.array([[fn(i,c) for c in roles] for i in ids],dtype=float)
                z=arr(lambda i,c:sc[i,c][0])
                pred=special.expit(z)
                target=arr(lambda i,c:lm.M.int_ref(pr.P[i],c))
                v=values[a+'/'+label]
                if label in ('sighted','unsighted'):
                    np.testing.assert_allclose((z[:,0]-z[:,1]).mean(),M['per_run'][f'qwen3-8b/{a}/{seed}']['g_'+label],atol=1.e-10,rtol=0)
                    targets={'interventional':target,'observational':arr(lambda i,c:obs[i,c])}
                    for name,t in targets.items():
                        verify(np.all((t>0)&(t<1)),(label,name))
                        gap=z-special.logit(t)
                        v[name+'_excess_nats'].append(np.mean(gap[:,0]-gap[:,1]))
                        for j,c in enumerate(roles[:2]):
                            v[name+'_'+c+'_minus_neutral_excess_nats'].append(np.mean(gap[:,j]-gap[:,2]))
                            v[name+'_'+c+'_minus_neutral_excess_probability'].append(np.mean((pred-t)[:,j]-(pred-t)[:,2]))
                        kl=np.logaddexp(0,z)-t*z+special.xlogy(t,t)+special.xlogy(1-t,1-t)
                        for score,y in [('kl',kl),('excess_brier',(pred-t)**2)]:
                            v[name+'_'+score].append(y[:,:2].mean())
                            v[name+'_'+score+'_neutral'].append(y[:,2].mean())
                else:
                    verify(np.all(target==0),(label,'not deterministic failure'))
                    for j,c in enumerate(roles):
                        v[c+'_probability'].append(pred[:,j].mean())
                        v[c+'_brier'].append((pred[:,j]**2).mean())
                        v[c+'_log_loss'].append(np.logaddexp(0,z[:,j]).mean())
                        if j<2:
                            v[c+'_minus_neutral_probability'].append((pred[:,j]-pred[:,2]).mean())
    summ=lambda cols:{k:summary(v) for k,v in cols.items()}
    return dict(input_sha256=hashes,groups={k:len(v) for k,v in groups.items()},
                summary={k:summ(v) for k,v in values.items()},
                weighted_minus_unweighted={label:summ({k:np.array(v)-np.array(values['rp1_LR9/'+label][k]) for k,v in values['rp1w_LR9/'+label].items()}) for label in groups},
                max_recorded_grad_norm_by_seed=grad,
                runtime={k:dict(n=len(v),mean_sec=np.mean(v,axis=0)[0],peak_gb=np.max(v,axis=0)[1],mean_score_sec=np.mean(v,axis=0)[2],
                                projected_3_arms_gpu_hours=np.mean(v,axis=0)[0]*n*3/3600) for k,v in runtime.items()})

def overlap():
    eps=T.episodes('rp1_LR9',4096,470405)
    raw=np.array([r for _,_,_,r in eps])
    task=np.array([t for t,_,_,_ in eps])
    ai=np.array([[T.W.ACTION_INDEX[a] for a,_ in steps] for _,steps,_,_ in eps])
    # No outcome, layout, weight or future action enters this estimator.
    px=np.empty_like(raw)
    err=[]
    for fold in (0,1):
        for t in (0,1,2):
            mask=task==t
            test=mask & (np.arange(len(ai))%2==fold)
            train=mask & ~test
            for j in range(6):
                b=np.bincount(ai[train,j],minlength=24)+1.
                b=b/b.sum()
                px[test,j]=b[ai[test,j]]
                err.append(np.abs(b-T.P0).mean())
    def stats_w(x):
        return [dict(mean=v.mean(),max=v.max(),q99=np.quantile(v,.99),ess_share=v.mean()**2/(v*v).mean()) for v in np.cumprod(x,axis=1).T]
    # Independently evaluate hidden-state mass cancellation over 64 full trajectories.
    diff,uniform,lo,hi=0.,0.,1.,0.
    for t,steps,_,_ in eps[:64]:
        logged=T.W.prior_vector('LR9',t).copy()
        target=logged.copy()
        ratios=np.ones_like(logged)
        know=T.W.Know()
        for a,o in steps:
            f=T.F.Factors(t,know.carried,logged,8.)
            probs=np.stack([np.broadcast_to(f.row(k),logged.shape) for k in range(24)])
            np.testing.assert_allclose(probs.sum(axis=0),1.,rtol=0,atol=1.e-12)
            live=logged>0
            lo=min(lo,probs[:,live].min())
            hi=max(hi,probs[:,live].max())
            uniform=max(uniform,np.max(abs(probs@(logged/logged.sum())-T.P0)))
            b=probs[T.W.ACTION_INDEX[a]]
            lk=T.W._obs_lik(a,o,frozenset(know.carried))
            ratios*=T.P0/b
            logged*=lk*b
            target*=lk*T.P0
            diff=max(diff,np.max(abs(logged*ratios-target))/target.max())
            know.update(a,o)
    verify(diff<1.e-12 and uniform<1.e-12 and lo>0,'weight cancellation')
    return dict(n=len(eps),seed=470405,scientific_status='programmed generator check only',
                observed_min_conditional=lo,observed_max_conditional=hi,max_visible_marginal_error=uniform,
                max_scaled_joint_error=diff,checked_prefixes=384,exact_weight=stats_w(raw),crossfit_weight=stats_w(T.P0/px),
                crossfit_action_mae=np.mean(err),crossfit_test_neglog=-np.log(px).mean(),uniform_neglog=np.log(24.),
                crossfit_recipe='two parity folds of independent episodes, step and task, Dirichlet one per action')

if __name__=='__main__':
    out=dict(sources={k:digest(p.read_bytes()) for k,p in [('LM_metrics',L),('COR_metrics',C),('COR_manifest',P),('LM_manifest',R/'manifest.json'),('scope',HERE/'PAPER_B_SCOPE.md')]},versions=dict(numpy=np.__version__,scipy=scipy.__version__))
    out['planning']=power_audit()
    out['pb_cor']=pb_cor()
    with TemporaryDirectory() as tmp:
        out['lm']=native(Path(tmp),out['planning']['fixed_n'])
    out['overlap']=overlap()
    OUT.write_text(json.dumps(out,sort_keys=True,allow_nan=False,indent=2)+'\n')
