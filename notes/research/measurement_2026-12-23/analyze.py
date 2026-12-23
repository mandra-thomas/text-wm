"""Exploratory archived X1 measurement reanalysis. See PLAN.md; CPU only."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, subprocess
from pathlib import Path
import numpy as np

MODELS = ('qwen3-8b','llama3.1-8b','mistral-7b-v0.3','olmo2-7b-instruct')
READOUTS = ('full','yn')
EDGES=np.array([-1.,-.25,0.,.25,1.])
SEED=20261223

def read(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(v):
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)): return [clean(x) for x in v]
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
    return v

def estimate(v):
    v=np.asarray(v,float); ok=np.isfinite(v[1:])
    return {'estimate':float(v[0]),'ci95':np.quantile(v[1:][ok],[.025,.975]).tolist() if ok.sum() and ok.mean()>=.95 else None,'valid_bootstrap':int(ok.sum()),'interval':'pointwise game-bootstrap; fixed reference scales'}

def wmean(v,w):
    with np.errstate(divide='ignore',invalid='ignore'):return w@np.asarray(v,float)/w.sum(axis=1)

def auc(y,s,w):
    """Weighted Mann–Whitney AUC, identical-score groups receive half credit."""
    idx=np.argsort(s,kind='stable'); ss=np.asarray(s)[idx]; yy=np.asarray(y)[idx]
    starts=np.r_[0,np.flatnonzero(np.diff(ss)!=0)+1]
    wp=np.add.reduceat(w[:,idx]*yy,starts,axis=1)
    wn=np.add.reduceat(w[:,idx]*(1-yy),starts,axis=1)
    numer=np.sum(wp*(np.cumsum(wn,axis=1)-.5*wn),axis=1)
    with np.errstate(divide='ignore',invalid='ignore'):return numer/(wp.sum(axis=1)*wn.sum(axis=1))

def shifts(d,w):
    d=np.asarray(d); b=wmean(d,w); i=wmean(abs(d),w)
    p=wmean(np.maximum(d,0),w); n=wmean(np.maximum(-d,0),w)
    rms=np.sqrt(wmean(d*d,w)); k=i-abs(b)
    with np.errstate(divide='ignore',invalid='ignore'):c=np.where(i>0,b/i,np.nan)
    assert np.allclose(b,p-n) and np.allclose(i,p+n)
    assert np.all(abs(b)<=i+1e-10) and np.all(i<=rms+1e-10)
    assert np.allclose(k,2*np.minimum(p,n))
    return dict(B=b,I=i,R_rms=rms,P=p,N=n,K=k,C=c)

def decisions(s0,s1,y,t,w):
    a=s0>t;b=s1>t; correct0=a==y;correct1=b==y
    h=correct0&~correct1;q=~correct0&correct1
    ties0=s0==t;ties1=s1==t
    strict=((s0-t)*(s1-t))<0
    assert np.all(strict[~(ties0|ties1)]==(a!=b)[~(ties0|ties1)])
    out={'H':wmean(h,w),'Q':wmean(q,w),'error0':wmean(~correct0,w),'error1':wmean(~correct1,w),'flip':wmean(a!=b,w)}
    out['error_change']=out['error1']-out['error0']
    tied=ties0|ties1
    for name,indicator in [('H',h),('Q',q)]:
        out[name+'_ties']=wmean(indicator&tied,w);out[name+'_strict']=wmean(indicator&~tied,w)
        assert np.allclose(out[name],out[name+'_ties']+out[name+'_strict'])
        for eps in [.01,.1,.5]:out[name+'_endpoints_gt_'+str(eps)]=wmean(indicator&(abs(s0-t)>eps)&(abs(s1-t)>eps),w)
    assert np.allclose(out['error_change'],out['H']-out['Q'])
    for name,mask in [('failure',y==0),('success',y==1)]:
        ww=w[:,mask]; c0=correct0[mask]; c1=correct1[mask]
        out[name+'_error0']=wmean(~c0,ww);out[name+'_error1']=wmean(~c1,ww)
        out[name+'_H']=wmean((c0&~c1),ww);out[name+'_Q']=wmean((~c0&c1),ww)
        assert np.allclose(out[name+'_error1']-out[name+'_error0'],out[name+'_H']-out[name+'_Q'],equal_nan=True)
        for kind,indicator in [('H',h),('Q',q)]:
            out[name+'_'+kind+'_ties']=wmean((indicator&tied)[mask],ww)
            out[name+'_'+kind+'_strict']=wmean((indicator&~tied)[mask],ww)
    for c in ('0','1'):
        fpr=out['failure_error'+c];fnr=out['success_error'+c]
        out['A'+c]=fpr-fnr;out['BA'+c]=1-(fpr+fnr)/2
    with np.errstate(divide='ignore',invalid='ignore'):
        out['H_given_correct']=out['H']/(1-out['error0']);out['Q_given_wrong']=out['Q']/out['error0']
    return out,{'baseline_ties':int(ties0.sum()),'intervention_ties':int(ties1.sum()),'either_tie':int((ties0|ties1).sum()),'strict_crossings':int(strict.sum()),'ties_by_outcome':{str(yy):{'baseline_only':int(np.sum((y==yy)&ties0&~ties1)),'intervention_only':int(np.sum((y==yy)&~ties0&ties1)),'both':int(np.sum((y==yy)&ties0&ties1))} for yy in (0,1)},'baseline_correct':int(correct0.sum()),'baseline_wrong':int((~correct0).sum()),'outcome_counts':{str(yy):{'n':int(np.sum(y==yy)),'baseline_correct':int(np.sum((y==yy)&correct0)),'baseline_wrong':int(np.sum((y==yy)&~correct0)),'H_strict':int(np.sum((y==yy)&h&~tied)),'H_ties':int(np.sum((y==yy)&h&tied)),'Q_strict':int(np.sum((y==yy)&q&~tied)),'Q_ties':int(np.sum((y==yy)&q&tied))} for yy in [0,1]}}

def variance(d,labels):
    d=np.asarray(d); labels=np.asarray(labels);mean=d.mean(); between=within=0.; within_k=mean_abs_b=0.; groups={}
    for k in sorted(set(labels)):
        m=labels==k; x=d[m];wt=m.mean()
        between+=wt*(x.mean()-mean)**2;within+=wt*np.mean((x-x.mean())**2)
        within_k+=wt*(abs(x).mean()-abs(x.mean()));mean_abs_b+=wt*abs(x.mean())
        groups[str(k)]={'n':int(m.sum()),'B':float(x.mean()),'I':float(abs(x).mean())}
    total=float(np.var(d));assert np.isclose(total,between+within)
    assert np.isclose(abs(d).mean()-abs(mean),within_k+mean_abs_b-abs(mean))
    assert within_k>=-1e-10 and mean_abs_b-abs(mean)>=-1e-10
    return {'cancellation_total':float(abs(d).mean()-abs(mean)),'cancellation_within':float(within_k),'cancellation_between':float(mean_abs_b-abs(mean)),'total':total,'between':float(between),'within':float(within),'between_fraction':float(between/total) if total>0 else None,'groups':groups}

def signflip_p(v,g,signs):
    sums=np.bincount(g,weights=v,minlength=signs.shape[1]);obs=abs(sums.sum())
    null=abs(signs@sums)
    return float((1+np.count_nonzero(null>=obs-1e-12))/(len(null)+1))

def holm(ps):
    keys=sorted(ps,key=ps.get);out={};last=0
    for j,k in enumerate(keys):last=max(last,min(1,(len(keys)-j)*ps[k]));out[k]=last
    return out

def load(archive,repo=None):
    b=Path(archive)/'research_2026-12/X/x1'; ip=b/'items/items_x1_v2.jsonl'; items=read(ip)
    by={}; byid={}
    for x in items:
        assert x['id'] not in byid;byid[x['id']]=x
        assert x['item_set'] not in by.setdefault(x['pair_id'],{})
        by[x['pair_id']][x['item_set']]=x
    pairids=sorted(k for k,v in by.items() if set(v)>={'failure','twin','mfail'})
    for k in pairids:
        f,t,m=[by[k][ss] for ss in ('failure','twin','mfail')]
        for field in ['action','goal_object','game_id','task_line','swapped_task_line','candidates']:
            assert f[field]==t[field]==m[field],(k,field)
        assert f['true_obs']==f['candidates']['o_minus'] and m['true_obs']==m['candidates']['o_minus'] and t['true_obs']==t['candidates']['o_plus']
    assert len(pairids)==289 and len(items)==874 and len(by)==296
    assert sum(set(v)=={'failure'} for v in by.values())==7
    meta={k:by[k] for k in pairids};data={};inputs={str(ip):sha(ip)}
    source_metrics=json.loads((b/'analysis/metrics.json').read_text());inputs[str(b/'analysis/metrics.json')]=sha(b/'analysis/metrics.json')
    checks={};repeats={}
    for model in MODELS:
        p=b/f'runs/chat/{model}/scores.jsonl';inputs[str(p)]=sha(p);rows=read(p);lookup={}; residual=[]
        for r in rows:
            key=(r['transition_id'],r['condition']);assert key not in lookup
            assert r['model']==model and all(math.isfinite(r[f]) for f in ['L','logp_plus','logp_minus']);assert r['transition_id'] in byid
            x=byid[r['transition_id']]
            for field in ('item_hash','pair_id','game_id','item_set'):assert r[field]==x[field],(model,field)
            residual.append(abs(r['L']-(r['logp_plus']-r['logp_minus'])))
            lookup[key]=r
        assert max(residual)<1e-9
        expected={(meta[k][s]['id'],c) for k in pairids for s in ('failure','twin','mfail') for c in ('aligned','swapped','absent','yn_aligned','yn_swapped','yn_absent')}
        assert set(lookup)==expected
        checks[model]={'n_scores':len(rows),'max_L_arithmetic_residual':max(residual),'discreteness':{rd:{'distinct_L':len(set(r['L'] for r in rows if r['condition'].startswith('yn_')==(rd=='yn'))),'zero_count':sum(r['L']==0 for r in rows if r['condition'].startswith('yn_')==(rd=='yn')),'minimum_positive_spacing':float(np.min(np.diff(sorted(set(r['L'] for r in rows if r['condition'].startswith('yn_')==(rd=='yn'))))))} for rd in READOUTS},'competence':source_metrics['chat'][model]['competence']}
        data[model]={rd:{arm:{s:np.array([lookup[(meta[k][s]['id'],('yn_' if rd=='yn' else '')+arm)]['L'] for k in pairids]) for s in ('failure','twin','mfail')} for arm in ('aligned','swapped','absent')} for rd in READOUTS}
        sp=b/f'smoke/chat/{model}/scores.jsonl';sm=b/f'smoke/chat/{model}/run_meta.json';fm=b/f'runs/chat/{model}/run_meta.json'
        for f in (sp,sm,fm):inputs[str(f)]=sha(f)
        sr=read(sp);a=json.loads(sm.read_text());z=json.loads(fm.read_text())
        for field in ['spec','revision','items_sha256','gpu','synthetic','python','seed','env','format','model','clean']:
            assert a[field]==z[field],(model,'repeat provenance',field)
        assert not a['synthetic'] and a['clean'] and a['items_sha256']==sha(ip)
        assert all(r['model_revision']==z['revision'] for r in rows)
        assert {r['pair_id'] for r in sr}==set(pairids[:10]) and len(sr)==180
        assert all(all(math.isfinite(r[f]) for f in ['L','logp_plus','logp_minus']) and abs(r['L']-r['logp_plus']+r['logp_minus'])<1e-12 for r in sr)
        changed=subprocess.check_output(['git','diff','--name-only',a['commit'],z['commit'],'--','wf/'],cwd=repo,text=True)
        assert not changed.strip(),('repeat scoring code changed',changed)
        diffs={rd:[] for rd in READOUTS}; slookup={}
        for r in sr:
            key=(r['transition_id'],r['condition']);assert key not in slookup;slookup[key]=r
            rr=lookup[key]
            for field in ('model','item_hash','model_revision','game_id','pair_id','item_set'):assert r[field]==rr[field],field
            diffs['yn' if r['condition'].startswith('yn_') else 'full'].append(r['L']-rr['L'])
        repeats[model]={'smoke_meta':a,'full_meta':z,'readouts':{}}
        for rd,ds in diffs.items():
            v=np.array(ds);pref='yn_' if rd=='yn' else '';shift_errors={}
            for arm,base in [('aligned','absent'),('swapped','absent'),('aligned','swapped')]:
                dd=[]
                for item,c in slookup:
                    if c!=pref+arm:continue
                    dd.append((slookup[item,pref+arm]['L']-slookup[item,pref+base]['L'])-(lookup[item,pref+arm]['L']-lookup[item,pref+base]['L']))
                shift_errors[arm+'-'+base]={'n':len(dd),'max_abs':float(np.max(abs(np.array(dd)))),'mean_abs':float(np.mean(abs(np.array(dd)))),'abs_quantiles':np.quantile(abs(np.array(dd)),[0,.5,.95,1]).tolist(),'above_floor':{str(e):int(np.sum(abs(np.array(dd))>e)) for e in [.01,.1,.5]}}
            repeats[model]['readouts'][rd]={'n_repeated_scores':len(v),'abs_error_quantiles':np.quantile(abs(v),[0,.5,.95,1]).tolist(),'max_abs':float(max(abs(v))),'score_above_floor':{str(e):int(np.sum(abs(v)>e)) for e in [.01,.1,.5]},'decision_disagreements_zero':sum((rr['L']>0)!=(lookup[(rr['transition_id'],rr['condition'])]['L']>0) for rr in sr if rr['condition'].startswith('yn_')==(rd=='yn')),'empirical_shift_epsilon':float(2*max(abs(v))),'shift_errors':shift_errors}
    manifest=Path(archive)/'research_2026-12/MANIFEST_X1_X2_2026-12-09_1347.sha256'
    expected={line.split(maxsplit=1)[1].strip().lstrip('*'):line.split()[0] for line in manifest.read_text().splitlines() if line.strip()}
    for path,digest in inputs.items():
        rel=str(Path(path).relative_to(Path(archive)/'research_2026-12'))
        matches=[value for name,value in expected.items() if name==rel or name.endswith('/'+rel)]
        assert matches and all(value==digest for value in matches),('manifest',rel)
    inputs[str(manifest)]=sha(manifest)
    return meta,pairids,data,checks,repeats,inputs,source_metrics

def margin_target(bins_by_model,y,g,outcome,min_games=5):
    mask=y==outcome
    hist={mod:np.bincount(bb[mask],minlength=6)/mask.sum() for mod,bb in bins_by_model.items()}
    ng={mod:[len(set(g[mask&(bb==b)])) for b in range(6)] for mod,bb in bins_by_model.items()}
    support=np.all(np.array(list(ng.values()))>=min_games,axis=0)
    target=np.mean(list(hist.values()),axis=0)*support
    if target.sum()>0:target=target/target.sum()
    return support,target,hist,ng

def apply_target(h,bins,mask,target,w):
    vals=[];iw=np.zeros(len(h))
    for b in np.flatnonzero(target):
        mb=mask&(bins==b)
        vals.append(target[b]*wmean(h[mb],w[:,mb]));iw[mb]=target[b]/mb.sum()
    return (np.sum(vals,axis=0) if vals else np.full(len(w),np.nan)),iw

def weight_summary(iw,g):
    if iw.sum()==0:return None
    iw=iw/iw.sum();gw=np.bincount(g,weights=iw)
    return {'item_effective_n':float(1/np.sum(iw*iw)),'game_effective_n':float(1/np.sum(gw*gw)),'max_normalized_item_weight':float(iw.max()),'max_normalized_game_weight':float(gw.max())}

def paired_summary(vals):
    models=list(vals);valid=np.logical_and.reduce([np.isfinite(v) for v in vals.values()])
    return {'joint_valid_bootstrap':int(valid[1:].sum()),'models':{mod:estimate(np.where(valid,v,np.nan)) for mod,v in vals.items()},'model_differences':{a+'-minus-'+b:estimate(np.where(valid,vals[a]-vals[b],np.nan)) for j,a in enumerate(models) for b in models[j+1:]}}

def margin_compare(cache,rd,arm,y,w,g,models):
    blocks={};vals={};iw={};eligible={}
    for outcome in [0,1]:
        mask=y==outcome
        support,target,hist,ng=margin_target({mod:cache[mod,rd,arm]['bins'] for mod in models},y,g,outcome)
        eligible[outcome]=bool(np.any(support[3:]))
        block={'assessable':eligible[outcome],'reason':None if eligible[outcome] else 'no common positive-margin bin; strict-corruption vulnerability not assessable','support_bins':np.flatnonzero(support).tolist(),'target_weights':target.tolist(),'games_per_bin':ng,'models':{}}
        for mod in models:
            c=cache[mod,rd,arm];bins=c['bins'];correct=(c['s0']>0)==y;h=correct&((c['s1']>0)!=y);q=~correct&((c['s1']>0)==y)
            retained=mask&support[bins]
            raw=wmean(h[mask],w[:,mask]);overlap=wmean(h[retained],w[:,retained]);standard,weights=apply_target(h,bins,mask,target,w)
            iw[outcome,mod]=weights;vals[outcome,mod]={'raw':raw,'overlap':overlap,'standardized':standard}
            details={}
            for b in range(6):
                mb=mask&(bins==b);n=int(mb.sum())
                details[str(b)]={'n':n,'games':len(set(g[mb])),'baseline_correct_n':int(np.sum(mb&correct)),'baseline_correct_games':len(set(g[mb&correct])),'baseline_ties_n':int(np.sum(mb&(c['s0']==0))),'retained':bool(support[b]),'metrics':{name:estimate(wmean(v[mb],w[:,mb])) for name,v in [('B',c['d']),('I',abs(c['d'])),('H',h),('Q',q)]} if n else None}
            block['models'][mod]={'H_raw':estimate(raw),'H_overlap':estimate(overlap),'H_standardized_descriptive':estimate(standard),'retained_fraction':float(np.sum(hist[mod]*support)),'weights':weight_summary(weights,g),'bins':details}
        block['comparisons']={'raw':paired_summary({mod:vals[outcome,mod]['raw'] for mod in models})}
        if eligible[outcome]:
            for metric in ['overlap','standardized']:block['comparisons'][metric]=paired_summary({mod:vals[outcome,mod][metric] for mod in models})
        blocks[str(outcome)]=block
    blocks['pooled']={'assessable':all(eligible.values()),'comparisons':{'raw':paired_summary({mod:(vals[0,mod]['raw']+vals[1,mod]['raw'])/2 for mod in models})}}
    if all(eligible.values()):
        for metric in ['overlap','standardized']:blocks['pooled']['comparisons'][metric]=paired_summary({mod:(vals[0,mod][metric]+vals[1,mod][metric])/2 for mod in models})
        blocks['pooled']['weights']={mod:weight_summary((iw[0,mod]+iw[1,mod])/2,g) for mod in models}
    else:blocks['pooled']['reason']='one or both outcomes lack common positive-margin support; raw rates remain available'
    return blocks

def run(archive,out,boot=2000,repo=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meta,ids,data,checks,repeats,inputs,src=load(archive,repo)
    games=sorted({meta[k]['failure']['game_id'] for k in ids});assert len(games)==108
    gi=np.array([games.index(meta[k]['failure']['game_id']) for k in ids]);rng=np.random.default_rng(SEED)
    counts=rng.multinomial(len(games),np.ones(len(games))/len(games),size=boot)
    counts=np.vstack([np.ones(len(games),int),counts]);wp=counts[:,gi];w=np.concatenate([wp,wp],axis=1);gg=np.r_[gi,gi]
    y=np.r_[np.zeros(len(ids),int),np.ones(len(ids),int)]
    signs=np.random.default_rng(SEED+1).choice([-1,1],size=(9999,len(games)))
    result={'metadata':{'seed':SEED,'sign_seed':SEED+1,'margin_bin_edges':EDGES.tolist(),'holm_level':.05,'quantile_order':[0,.05,.25,.5,.75,.95,1],'precision':'archived bfloat16 model, float32 log-softmax; no universal error bound','bootstrap':boot,'games':len(games),'pairs':len(ids),'items_per_cell':len(y),'unpaired_failures_excluded':7,'status':'exploratory reused archived data; no original verdicts changed','threshold_tie_rule':'positive iff L > threshold; exact ties tabulated','reference':'neutral explore-the-room line, stored absent','intervals':'pointwise, conditional fixed baseline scales/standardization target'},'source_checks':checks,'original_auc_ceiling_sets':{cmp:{rd:block['models_below_auc_ceiling'] for rd,block in vals.items()} for cmp,vals in src['summary_across_models'].items()},'repeats':repeats,'reference_scales':{},'cells':{},'standardization':{},'source_reproduction':{}}
    item_rows=[];pvalues={};cache={}
    for model in MODELS:
      for rd in READOUTS:
        base=np.r_[data[model][rd]['absent']['failure'],data[model][rd]['absent']['twin']]
        scales={'sd':float(np.std(base)),'iqr':float(np.subtract(*np.percentile(base,[75,25]))/1.349),'mad':float(1.4826*np.median(abs(base-np.median(base))))}
        assert all(v>0 for v in scales.values()); result['reference_scales'][model+'/'+rd]=scales
        for population,fail in [('original','failure'),('mention_matched','mfail')]:
          for arm,baseline in [('aligned','absent'),('swapped','absent'),('aligned','swapped')]:
            key='/'.join((population,model,rd,arm+'-'+baseline))
            s0=np.r_[data[model][rd][baseline][fail],data[model][rd][baseline]['twin']]
            s1=np.r_[data[model][rd][arm][fail],data[model][rd][arm]['twin']];d=s1-s0
            cell={'population':population,'model':model,'readout':rd,'intervention':arm,'baseline':baseline,'shifts':{},'thresholds':{},'scales':scales}
            for label,mask in [('pooled',np.ones(len(y),bool)),('failure',y==0),('success',y==1)]:
                dd=d[mask];ww=w[:,mask];ss=shifts(dd,ww)
                block={k:estimate(v) for k,v in ss.items()}
                block['quantiles']={str(q):float(np.quantile(dd,q)) for q in [0,.05,.25,.5,.75,.95,1]}
                block['n']=len(dd);block['games']=len(set(gg[mask]));block['exceedance']={str(h):{'positive':float(np.mean(dd>h)),'negative':float(np.mean(dd<-h))} for h in [.25,math.log(2),1.]}
                block['exceedance_reference_0.1sd']={'positive':float(np.mean(dd>.1*scales['sd'])),'negative':float(np.mean(dd<-.1*scales['sd']))}
                eps=[.01,.1,.5,repeats[model]['readouts'][rd]['empirical_shift_epsilon']]
                block['deadband_sensitivity']={str(e):{'I_epsilon':float(np.maximum(abs(dd)-e,0).mean()),'positive':float(np.mean(dd>e)),'negative':float(np.mean(dd<-e))} for e in eps}
                block['normalized']={name:{k:estimate(ss[k]/scale) for k in ['B','I']} for name,scale in scales.items()}
                cell['shifts'][label]=block
            ds=wmean(d[y==1],w[:,y==1]);df=wmean(d[y==0],w[:,y==0])
            ac0=auc(y,s0,w);ac1=auc(y,s1,w)
            concord=lambda s:wmean((s[len(ids):]>s[:len(ids)]).astype(float)+.5*(s[len(ids):]==s[:len(ids)]),wp)
            cell['outcome_decomposition']={k:estimate(v) for k,v in {'delta_success':ds,'delta_failure':df,'G':(ds+df)/2,'D':ds-df,'auc0':ac0,'auc1':ac1,'auc_change':ac1-ac0,'pair_concordance0':concord(s0),'pair_concordance1':concord(s1),'pair_concordance_change':concord(s1)-concord(s0)}.items()}
            for t in [-2.,-1.,-math.log(2),0.,math.log(2),1.,2.]:
                dec,ties=decisions(s0,s1,y,t,w)
                cell['thresholds'][str(t)]={**{k:estimate(v) for k,v in dec.items()},'counts':ties}
            m=(2*y-1)*s0/scales['sd']; bins=np.searchsorted(EDGES,m,side='left')
            bands=np.array(['1-3' if meta[k]['failure']['history_len']<=3 else '4-7' if meta[k]['failure']['history_len']<=7 else '8+' for k in ids]*2)
            reasons=np.array([meta[k]['failure'].get('failure_reason','unknown') for k in ids]*2)
            labels={'outcome':np.where(y,'success','failure'),'history_length':bands,'failure_reason':reasons,'baseline_correct':np.where((s0>0)==y,'correct','wrong'),'margin_bin':bins.astype(str)}
            cell['heterogeneity']={k:variance(d,v) for k,v in labels.items()}
            for label,groups in labels.items():
              for g in sorted(set(groups)):
                mask=groups==g;h=(((s0>0)==y)&((s1>0)!=y))[mask];q=(((s0>0)!=y)&((s1>0)==y))[mask]
                cell['heterogeneity'][label]['groups'][str(g)].update({'games':len(set(gg[mask])),'H':float(h.mean()),'Q':float(q.mean()),'ci':{name:estimate(wmean(v,w[:,mask])) for name,v in [('B',d[mask]),('I',abs(d[mask])),('H',h),('Q',q)]}})
            cell['margin_shift_correlation_by_outcome']={str(yy):float(np.corrcoef(m[y==yy],((2*y-1)*d/scales['sd'])[y==yy])[0,1]) if np.std(m[y==yy])>0 and np.std(d[y==yy])>0 else None for yy in [0,1]}
            if population=='original' and baseline=='absent':
                pvalues[key+'/B']=signflip_p(d,gg,signs)
                err=((s1>0)!=y).astype(float)-((s0>0)!=y).astype(float)
                pvalues[key+'/error_change']=signflip_p(err,gg,signs)
                cache[(model,rd,arm)]={'s0':s0,'s1':s1,'d':d,'m':m,'bins':bins}
            if arm=='aligned' and baseline=='swapped':
                old=src['chat'][model]['cells']['vs_failure' if population=='original' else 'vs_mention_matched_failure'][rd]
                neutral=np.r_[data[model][rd]['absent'][fail],data[model][rd]['absent']['twin']]
                recomputed={'nats_fail':df[0],'nats_twin':ds[0],'diff_nats':df[0]-ds[0],'pair_margin_change_nats':ds[0]-df[0],'auc_aligned':ac1[0],'auc_swapped':ac0[0],'auc_neutral':auc(y,neutral,w[:1])[0],'dAUC':ac1[0]-ac0[0],'flip_rate_fail':np.mean((s0[y==0]>0)!=(s1[y==0]>0))}
                assert old['n_pairs']==len(ids)
                residual={name:abs(float(value)-old[name]['est']) for name,value in recomputed.items()}
                assert max(residual.values())<1e-12,(key,residual)
                result['source_reproduction'][key]={'recomputed':recomputed,'max_abs_residual':max(residual.values()),'original_readings':old['readings']}
            for j,k in enumerate(ids):
              for offset,yy,itemset in [(0,0,fail),(len(ids),1,'twin')]:
                item_rows.append({'cell':key,'pair_id':k,'item_id':meta[k][itemset]['id'],'game_id':games[gi[j]],'y':yy,'score0':s0[j+offset],'score1':s1[j+offset],'delta':d[j+offset],'margin_sd':m[j+offset]})
            result['cells'][key]=cell
            print('DONE',key,flush=True)
    assert len(pvalues)==32
    adjusted=holm(pvalues);result['multiplicity']={'family_size':32,'method':'two-sided game-cluster sign-flip sensitivity; Holm; 9999 draws plus one','tests':{k:{'raw_p':v,'holm_p':adjusted[k]} for k,v in pvalues.items()}}
    for rd in READOUTS:
      for arm in ['aligned','swapped']:
        result['standardization'][rd+'/'+arm]=margin_compare(cache,rd,arm,y,w,gg,MODELS)
    result['inputs']=inputs
    result['code_sha256']=sha(__file__)
    (out/'metrics.json').write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n')
    with (out/'items.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(item_rows[0]));writer.writeheader();writer.writerows(item_rows)
    (out/'SOURCE_SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in inputs.items()))
    print('WROTE',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True)
    p.add_argument('--repo',type=Path,default=Path.cwd(),help='Git checkout containing the archived scorer commits')
    p.add_argument('--out',required=True)
    p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    run(a.archive,a.out,a.bootstrap,a.repo)
