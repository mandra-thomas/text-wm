"""Exploratory matched menu replay. Run from text-wm-pilot with .venv/bin/python -B."""
from pathlib import Path
import os
import sys, random, hashlib, subprocess, json, itertools, csv
from collections import defaultdict, Counter
import numpy as np
OUT=Path(__file__).resolve().parent
A=Path(os.environ.get('WM_DATA_ROOT','inputs')).resolve()
C=OUT.parent/'replay'
P=OUT.parent.parent/'predictive_downstream_2026-12-25'
ROOT=A/'research_2026-12/DSPA/runs'
sys.path[:0]=[str(C),str(P)]
import core as c, audit, episode as ep
from core import req,sha,cutoffs,SPEC,MODELS
SEED=2026122503
NBOOT=10000
PAIRS=['AB','AN','NB','SN','SB']
L=c.LETTERS
def load_shams(model,tau):
    root=ROOT/'dscl_depdag_sham'
    manifest=root/'SHA256SUMS.txt'
    files={s.split()[1]:s.split()[0] for s in manifest.read_text().splitlines() if s.split()[1].startswith('./'+model+'/')}
    if not files:
        req(model=='gemma4-31b-it','unexpected absent control')
        return {},{},None
    req(all(sha(root/k)==v for k,v in files.items()),'sham checksum mismatch')
    records=defaultdict(dict)
    rate=None
    for path in sorted((root/model).glob('meta_shard*.json')):
        meta=c.read(path)
        req(meta['spec']==c.cl.ROSTER[model].record() and meta['model']==model and meta['calib_sha256']==c.PIN
            and meta['taus']==tau and not meta['mock'] and meta['seed']==20261218 and not meta['prefix_cache_enabled'],'sham metadata')
        req(rate in (None,meta['sham_rate']),'sham rate')
        rate=meta['sham_rate']
        rowfile=path.with_name(path.name.replace('meta_', 'episodes_').replace('.json','.jsonl'))
        req(all('./'+p.relative_to(root).as_posix() in files for p in (rowfile,path)),'unmanifested sham')
        for r in c.lines(rowfile):
            g=records[r['game_id']]
            req(r['cond'] not in g,'duplicate sham')
            g[r['cond']]=r
    req(set(records)=={s.game_id for s in SPEC} and all(set(g)=={'corr_sham_'+k for k in ('rand','signflip','anti')} for g in records.values()),'sham roster')
    return records,files,rate

def check_sham(r,tau,rate):
    count=0
    for t in r['trace']:
        d=t['scores']
        if len(t['cands'])==1:
            req(not d and not t['chosen_idx'] and not t['fb'],'singleton sham')
            continue
        zs=[]
        for j,(a,b,ok) in enumerate(zip(d['La'],d['Lb'],t['feas'],strict=True)):
            seed=f"{r['game_id']}|{r['cond']}|{t['t']}|{j}".encode()
            rng=random.Random(int.from_bytes(hashlib.blake2b(seed,digest_size=8).digest(),'big'))
            x,y=a-tau['aware'],b-tau['blind']
            z=x
            if r['cond']=='corr_sham_rand' and rng.random()<rate:
                z=y;count+=1
            if r['cond']=='corr_sham_signflip' and x!=y and rng.random()<rate:
                z=x+abs(x-y)*(1 if rng.random()<.5 else -1);count+=1
            if r['cond']=='corr_sham_anti' and (x>0)==ok and (y>0)!=ok:
                z=y;count+=1
            zs.append(z)
        req(d['acc']==[z>0 for z in zs] and d['z']==[round(z,4) for z in zs] and
            ep.select(zs,0)==t['chosen_idx'] and t['fb']==(max(zs)<=0),'sham policy')
    req(count==r['n_sham_intervened'],'sham exposure')

def choose(bits):return next((i for i,v in enumerate(bits) if v),0)
def interventions(pa,pb,feas,cost,va):
    # Compare index-preserving pass-bit edits at the identical menu, including null cases.
    enable=[i for i,(x,y,f) in enumerate(zip(pa,pb,feas)) if not x and y and f]
    disable=[i for i,(x,y,f) in enumerate(zip(pa,pb,feas)) if x and not y and not f]
    base=cost[choose(pa)]
    out={}
    for tag,on,off in [('restore',enable,[]),('remove',[],disable),('both',enable,disable)]:
        def change(u,v):
            return cost[choose([i in u or (p and i not in v) for i,p in enumerate(pa)])]-base
        out[tag]=change(on,off)
        out[tag+'_n']=len(on)+len(off)
        for label,cross in [('random',False),('cross',True)]:
            eligible=[j for j,x in enumerate(pa) if not cross or x!=pb[j]]
            vals=[change(u,v) for u in itertools.combinations([i for i in eligible if not pa[i]],len(on))
                  for v in itertools.combinations([i for i in eligible if pa[i]],len(off))]
            z=sum(vals)/len(vals)
            out[tag+'_'+label]=z
            out[tag+'_minus_'+label]=out[tag]-z
            out[tag+'_'+label+'_choice']=int(len(vals)>1)
    high=cost[max(range(len(va)),key=va.__getitem__)]-base
    rand=sum(cost)/len(cost)-base
    out.update(fallback_high=0 if any(pa) else high,fallback_uniform=0 if any(pa) else rand,
               high=high,uniform=rand,fallback_last=0 if any(pa) else cost[-1]-base,
               fallback_high_minus_uniform=0 if any(pa) else high-rand,high_minus_uniform=high-rand)
    return out

def discrim(v,f):
    pairs=[(x,y) for x,ok in zip(v,f) if ok for y,b in zip(v,f) if not b]
    return sum((x>y)+.5*(x==y) for x,y in pairs)/len(pairs) if pairs else 0

def local(model,pair,st,x,y,tau):
    a,b=map(L.get,pair)
    ta,tb=tau[a],tau[b]
    menu=c.menu(st)
    ok=[st.is_feasible(q) for q in menu]
    cost=[ep.cost(st,q) for q in menu]
    req(cost==[int(not v) for v in ok] and len(x)==len(y)==len(menu)>1,'menu regret')
    pa=[v>ta for v in x];pb=[v>tb for v in y]
    i,j=choose(pa),choose(pb)
    d=cost[i]-cost[j]
    route=('P' if any(pb) else 'F')+('P' if any(pa) else 'F')
    def sense(u,v):return cost[ep.select(x,u)]-cost[ep.select(y,v)]
    cal=c.CAL['models'][model]
    z=dict(n=1,ref_fallback=int(not any(pb)),target_fallback=int(not any(pa)),ref_regret=cost[j],target_regret=cost[i],
        changed=int(i!=j),harm=max(0,d),benefit=min(0,d),delta=d,
        ref_tie=int(tb in y),target_tie=int(ta in x),inclusive=sense(ta-1/64,tb-1/64),strict_plus_grid=sense(ta+1/64,tb+1/64),
        target_plus_grid=sense(ta+1/64,tb),target_minus_grid=sense(ta-1/64,tb),ref_plus_grid=sense(ta,tb+1/64),ref_minus_grid=sense(ta,tb-1/64),
        fpr20=sense(cal[a]['tau_fpr20'],cal[b]['tau_fpr20']),
        mixed=int(any(ok) and not all(ok)),ref_auc=discrim(y,ok),target_auc=discrim(x,ok))
    z['auc_delta']=z['target_auc']-z['ref_auc']
    for k in ('PF','FP','PP','FF'):
        z[k+'_count']=int(route==k)
        z[k+'_changed']=int(route==k and i!=j)
        z[k+'_delta']=int(route==k)*d
        z[k+'_harm']=int(route==k)*max(0,d)
        z[k+'_benefit']=int(route==k)*min(0,d)
    for k in ('feas','infeas','craft','gather'):
        ids=[h for h,q in enumerate(menu) if (ok[h] if k=='feas' else not ok[h] if k=='infeas' else q.startswith(k+' '))]
        z[k+'_n']=len(ids)
        for name,vals in dict(ref_margin=[v-tb for v in y],delta_score=[u-v for u,v in zip(x,y)],
                delta_margin=[u-v-ta+tb for u,v in zip(x,y)],new_reject=[u and not v for u,v in zip(pb,pa)],
                new_pass=[not u and v for u,v in zip(pb,pa)],ref_pass=pb,target_pass=pa).items():
            z[k+'_'+name]=sum(vals[h] for h in ids)
    z.update(interventions(pa,pb,ok,cost,x))
    return z,(route,'same' if i==j else 'change','feasible' if ok[j] else 'infeasible','feasible' if ok[i] else 'infeasible')

def add(d,s):
    for k,v in s.items(): d[k]+=v

def boot_weights():
    rng=np.random.default_rng(SEED)
    w=np.zeros((NBOOT,len(SPEC)))
    for key in sorted({(sp.depth,sp.obs_mode) for sp in SPEC}):
        ids=[i for i,sp in enumerate(SPEC) if (sp.depth,sp.obs_mode)==key]
        req(len(ids)==30,'strata')
        w[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=NBOOT)
    return w

def summarize(rows,w,local_panel=False):
    keys=list(rows[0])
    Y=np.array([[r[k] for k in keys] for r in rows],float)
    Z=w@Y
    out={}
    for j,k in enumerate(keys):
        den='n' if local_panel else None
        if local_panel:
            if k in ('target_auc','ref_auc','auc_delta'):den='mixed'
            for name in ('feas','infeas','craft','gather'):
                if k.startswith(name+'_') and k!=name+'_n':den=name+'_n'
        d=keys.index(den) if den else None
        ma=Z[:,d]>0 if den else np.ones(NBOOT,bool)
        if not ma.any():
            out[k]=None;continue
        m=Y[:,j].sum()/(Y[:,d].sum() if den else len(rows))
        bs=Z[ma,j]/(Z[ma,d] if den else len(rows))
        out[k]=[float(m),*np.quantile(bs,[.025,.975]).tolist()]
    return out
def episode_metrics(rows,paths,a,b,cache,tau,budget,memo):
    stats=ep.compare(paths,a,b,cache,tau,budget,memo)
    z={k:v for k,v in stats.items() if k not in ('time','reference_features','missing')}
    z['cache_fork']=int(z['diverged'] and not stats['missing'])
    z['resolved_fork']=int(z['diverged'] and z['full'])
    z['first_harm']=max(0,z['first']);z['first_benefit']=min(0,z['first'])
    z['spent_harm']=max(0,z['spent']);z['spent_benefit']=min(0,z['spent'])
    z['worse']=int(z['spent']>0);z['better']=int(z['spent']<0)
    z['opening_divergence']=int(stats.get('time')==1)
    z['argmax_gap']=len(paths[a+'_argmax'][0])-len(paths[b+'_argmax'][0])
    z['gap_change_argmax']=z['argmax_gap']-z['spent']
    def routes(k):
        return {tag:sum((f['fb'] if tag=='fallback' else bool(f['scores']) and not f['fb']) and not f['ok'] for f in rows[k]['trace']) for tag in ('fallback','passing')}
    ra,rb=routes(a),routes(b)
    for tag in ra:z[tag+'_failure_delta']=ra[tag]-rb[tag]
    req(z['residual']==0 and z['spent']==sum(ra.values())-sum(rb.values()),'episode route identity')
    return z

def writecsv(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def main():
    w=boot_weights()
    raw=subprocess.check_output(['git','show','a240f399:notes/research/DS/dscl_depdag/metrics.json'])
    old=json.loads(raw)
    sources=dict(code={str(p.relative_to(OUT.parent.parent)):sha(p) for p in [P/'episode.py',C/'core.py',C/'audit.py',c.CALIB,*sorted((C/'d3/wf').rglob('*.py'))]},
        runner=sha(Path(__file__)),numpy=np.__version__,python=sys.version,draws=NBOOT,seed=SEED,original_metrics=hashlib.sha256(raw).hexdigest(),
        sham_manifest=sha(ROOT/'dscl_depdag_sham/SHA256SUMS.txt'),models={})
    results={};partition=defaultdict(lambda:[0,0]);games=[];layers=[];cross=defaultdict(dict)
    for m in MODELS:
        print(m,flush=True)
        tau=cutoffs(m)
        data,files,_,manifest=audit.archive(ROOT,m)
        shams,control_files,rate=load_shams(m,tau)
        anchor=old['models'][m]
        sources['models'][m]=dict(files=files,manifest=manifest,sham_files=control_files,sham_rate=rate,revision=c.cl.ROSTER[m].revision,cutoffs=tau,
            original_gate=anchor['gate_blind_beats_none'])
        panels=defaultdict(list)
        for sp in SPEC:
            gid=sp.game_id
            rows=data[gid]
            cache={};memo={}
            paths={k:ep.replay(r,sp,tau,cache) for k,r in rows.items()}
            owners=shams.get(gid,{})
            for r in owners.values():
                check_sham(r,tau,rate)
                # No control scores may extend the primary intervention cache.
                ep.replay(r,sp,tau,{})
            arm={}
            for k,r in {**rows,**owners}.items():
                req(r['won'] and not r['censored'] and r['steps_used']==r['opt_steps']+r['n_fails'],'terminal')
                arm[k]=r['steps_used']
                arm[k+'_vs_shown']=arm[k]-rows['aware']['steps_used']
                arm[k+'_vs_neutral']=arm[k]-rows['neutral']['steps_used']
                arm[k+'_fallback']=r['n_all_rejected_fallback']
                arm[k+'_edits']=r.get('n_sham_intervened',0)+r['n_supp_corrected']+r['n_infl_corrected']
                if k.startswith('corr_') and 'sham' not in k:
                    for t in r['trace']:
                        sc=t['scores']
                        if not sc:continue
                        aa=[v>tau['aware'] for v in sc['La']];bb=[v>tau['blind'] for v in sc['Lb']]
                        repaired=[y if x!=f and y==f and (k=='corr_both' or (k=='corr_suppression')==f) else x for x,y,f in zip(aa,bb,t['feas'])]
                        req(repaired==sc['acc'] and choose(repaired)==t['chosen_idx'] and (not any(repaired))==t['fb'],'oracle match')
            for k in owners:
                arm['both_minus_'+k]=arm['corr_both']-arm[k]
            panels['arms'].append(arm)
            for pair in PAIRS:
                a,b=map(L.get,pair)
                d=episode_metrics(rows,paths,a,b,cache,tau,rows[a]['budget'],memo)
                panels[pair+'_episode'].append(d)
                local_rows=defaultdict(Counter)
                first=0
                for t,((st,act,r),(st2,other,q)) in enumerate(zip(paths[a][0],paths[b][0])):
                    req(st.history==st2.history,'prefix')
                    if len(c.menu(st))>1:
                        z,key=local(m,pair,st,cache[tuple(st.history),a],cache[tuple(st.history),b],tau)
                        req(z['delta']==r-q and z['changed']==int(act!=other),'paired replay')
                        if t==0:add(local_rows['open'],z)
                        add(local_rows['prefix'],z)
                        for panel in (['open','prefix'] if t==0 else ['prefix']):
                            bucket=partition[(m,pair,panel,*key)]
                            bucket[0]+=1;bucket[1]+=r-q
                        if act!=other:first=r-q
                    if act!=other:break
                req(first==d['first'] and local_rows['prefix']['delta']==first,'first divergence')
                for panel,z in local_rows.items():
                    panels[pair+'_'+panel].append(dict(z))
                games.append(dict(model=m,game=gid,depth=sp.depth,history=sp.obs_mode,pair=pair,**d,
                    **{'open_'+k:v for k,v in local_rows['open'].items()},**{'prefix_'+k:v for k,v in local_rows['prefix'].items()},
                    **({'arm_'+k:v for k,v in arm.items()} if pair=='AB' else {})))
        results[m]={}
        for panel,rows in panels.items():
            req(len(rows)==180,'missing menu')
            is_local=panel.endswith(('_open','_prefix'))
            sums={k:sum(r[k] for r in rows) for k in rows[0]}
            if is_local:
                req(sum(sums[q+'_delta'] for q in ('PP','PF','FP','FF'))==sums['delta'],'partition total')
            stats=summarize(rows,w,is_local)
            results[m][panel]=dict(totals=sums,estimate=stats)
            if panel=='arms':
                for k,v in anchor['conditions'].items():
                    req(round(stats[k][0],4)==v['steps_mean'],('released mean',m,k))
            for key in (['spent','first','after','argmax_gap','gap_change_argmax','fallback_failure_delta','passing_failure_delta'] if panel.endswith('episode')
                        else ['delta','PF_delta','FP_delta','PP_delta','harm','benefit','ref_fallback','target_fallback','restore','remove','both'] if panel.endswith('open')
                        else ['corr_suppression_vs_shown','corr_inflation_vs_shown','corr_both_vs_shown'] if panel=='arms' else []):
                cross[panel+'_'+key][m]=np.asarray([r[key] for r in rows])
                for field in ('depth','obs_mode'):
                    for level in sorted({getattr(s,field) for s in SPEC}):
                        ids=[i for i,s in enumerate(SPEC) if getattr(s,field)==level]
                        v=cross[panel+'_'+key][m][ids]
                        layers.append(dict(model=m,panel=panel,key=key,field=field,level=level,n=len(ids),mean=np.mean(v)))
    pairs=[]
    for left,right in itertools.combinations(MODELS,2):
        D={k:p[left]-p[right] for k,p in cross.items()}
        for key,(mu,lo,hi) in summarize([{k:v[i] for k,v in D.items()} for i in range(180)],w).items():
            pairs.append(dict(left=left,right=right,key=key,difference=mu,lo=lo,hi=hi))
    detail=[]
    for (m,pair,panel,route,change,ref,target),(n,s) in sorted(partition.items()):
        totals=results[m][pair+'_'+panel]['totals']
        detail.append(dict(model=m,pair=pair,panel=panel,route=route,choice=change,reference=ref,target=target,n=n,signed=s,per_menu=s/totals['n'],per_game=s/180))
    for model in MODELS:
        for pair in PAIRS:
            for panel in ('open','prefix'):
                t=results[model][pair+'_'+panel]['totals']
                pieces=[r for r in detail if (r['model'],r['pair'],r['panel'])==(model,pair,panel)]
                req(sum(r['n'] for r in pieces)==t['n'] and sum(r['signed'] for r in pieces)==t['delta'],'route leaf check')
    for filename,arr in [('games.csv',games),('routes.csv',detail),('subgroups.csv',layers),('model_differences.csv',pairs)]:writecsv(filename,arr)
    for name,obj in [('results.json',results),('sources.json',sources)]:
        (OUT/name).write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    print('verified',len(games),'game/comparison pairs',len(detail),'route cells')
if __name__=='__main__':main()
