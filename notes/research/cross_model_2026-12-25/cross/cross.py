"""Supplement primary-cache bounds using exact messages from later diagnostic controls."""
from pathlib import Path
import os
import sys, json, csv, collections, numpy as np
out=Path(__file__).resolve().parent
archive=Path(os.environ.get('WM_DATA_ROOT','inputs'))
src=out.parent/'replay'
runs=archive/'research_2026-12/DSPA/runs'
sys.path.insert(0,str(src.resolve()))
import audit as au
import core as c

def controls(m):
    base=runs/'dscl_depdag_sham'
    if m=='gemma4-31b-it':return {}
    for line in (base/'SHA256SUMS.txt').read_text().splitlines():
        h,p=line.split('  ')
        if p.startswith('./'+m+'/'):assert c.sha(base/p)==h
    d=base/m
    meta=c.read(d/'meta_shard00.json')
    assert meta['spec']==c.cl.ROSTER[m].record() and meta['calib_sha256']==c.PIN
    assert not meta['mock'] and not meta['prefix_cache_enabled'] and meta['seed']==20261218
    assert meta['taus']==c.cutoffs(m) and meta['proposer']=='topdown_chain'
    a=collections.defaultdict(dict)
    for shard in sorted(d.glob('episodes_shard*.jsonl')):
      info=c.read(d/shard.name.replace('episodes','meta').replace('.jsonl','.json'))
      assert all(info[k]==meta[k] for k in ['spec','calib_sha256','taus','seed','mock','prefix_cache_enabled','proposer','conds'])
      for r in c.lines(shard):
        assert r['cond'] not in a[r['game_id']] and r['won']
        a[r['game_id']][r['cond']]=r
    assert len(a)==180 and all(set(t)==set(meta['conds']) for t in a.values())
    return a

def effects(BB,AB,BA,AA):
    u,v=AB-BB,AA-BA
    w,z=BA-BB,AA-AB
    assert np.allclose((u+v+w+z)/2,AA-BB)
    return dict(BB=BB,AB=AB,BA=BA,AA=AA,score_B=u,score_A=v,cutoff_B=w,cutoff_A=z,
        interaction=v-u,score=(u+v)/2,cutoff=(w+z)/2,diagonal=AA-BB)
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run():
    table=[];cost=[];detail=[];op=[]; inputs={}
    rng=np.random.default_rng(251225)
    for m in c.MODELS:
        games,_,bench,h=au.archive(runs,m)
        assert h=='1a41b8b01658180a56f3a450c4f8bd5150982bee514010cdac0eefd6fedac9bd'
        cc=controls(m);tau=c.cutoffs(m)
        old=c.read(src/'results'/m/'replay.json')
        inputs[m]=dict(replay=c.sha(src/'results'/m/'replay.json'),main=h,extra=c.sha(runs/'dscl_depdag_sham/SHA256SUMS.txt'))
        extra=common=conflict=0
        cells=['BB','AB','BA','AA']
        records=[]
        for sp,row in zip(c.SPEC,old,strict=True):
            name=sp.game_id
            assert row['game']==name
            g=games[name]
            orig=c.source(g,sp)
            plus=c.source(cc[name],sp) if cc else {}
            overlap=orig.keys()&plus.keys()
            common+=len(overlap)
            conflicts=sum(orig[k]!=plus[k] for k in overlap)
            conflict+=conflicts
            # Quarantine a game for disagreement. No favorable choice between duplicate answers.
            merged=orig if conflicts else {**plus,**orig}
            extra+=len(merged)-len(orig)
            memo={}
            rr={}
            for k in cells:
                o=row['openings'][k[0]+'_'+k[1]]
                assert o==au.sweep(g,tau,m)[k[0]+'_'+k[1]]
                rr[k]=o['fail']
            for a in ['B','A','N']:
                t=g[c.LETTERS[a]]['trace'][0]
                op.append(dict(model=m,game=name,depth=sp.depth,obs=sp.obs_mode,arm=a,
                      scores=t['scores']['L'],feas=t['feas'],actions=t['cands'],cut=tau[c.LETTERS[a]],
                      cut20=c.CAL['models'][m][c.LETTERS[a]]['tau_fpr20']))
            for source,cache in [('primary',orig),('augmented',merged)]:
                for k in cells:
                    r=c.prefix(sp,k,tau,cache,memo)
                    if k in ['BB','AA']:
                        assert r['complete'] and r['lo']==row['cells'][k]['steps']
                    else:
                        ref=row['partial'][k]
                        if source=='primary':assert r==ref
                        assert ref['lo']<=r['lo']<=r['hi']<=ref['hi']
                    detail.append(dict(model=m,source=source,game=name,cell=k,**r))
                    rr[source+k]=r
            records.append(rr)
        print(m,'overlap',common,'extra',extra,'conflicts',conflict,flush=True)
        assert not cc or common>0
        ix=np.array([np.where([s.depth==d and s.obs_mode==a for s in c.SPEC])[0] for d,a in sorted({(s.depth,s.obs_mode) for s in c.SPEC})])
        assert ix.shape==(6,30)
        draws=np.random.default_rng(251225).integers(30,size=(10000,6,30))
        ids=ix[np.arange(6)[None,:,None],draws].reshape(10000,180)
        for k,x in effects(*[np.array([r[j] for r in records]) for j in cells]).items():
            lo,hi=np.quantile(x[ids].mean(1),[.025,.975])
            table.append(dict(model=m,panel='opening',metric=k,lo=x.mean(),hi=x.mean(),boot_low=lo,boot_high=hi))
        for source in ['primary','augmented']:
            xx={j:{end:np.array([r[source+j][end] for r in records]) for end in ('lo','hi')} for j in cells}
            corners=[effects(xx['BB']['lo'],xx['AB'][a],xx['BA'][b],xx['AA']['lo']) for a in xx['AB'] for b in xx['BA']]
            for k in corners[0]:
                ar=np.stack([z[k] for z in corners])
                low=ar.min(0);high=ar.max(0)
                table.append(dict(model=m,panel=source,metric=k,lo=low.mean(),hi=high.mean(),
                    boot_low=np.quantile(low[ids].mean(1),.025),boot_high=np.quantile(high[ids].mean(1),.975)))
            for k in ['AB','BA']:
                z=[r[source+k] for r in records]; maxq=sum(r['remaining_max'] for r in z)
                sec=[b['seconds_per_query'] for b in bench]
                cost.append(dict(model=m,source=source,cell=k,complete=sum(r['complete'] for r in z),
                    identified=sum(r['lo']==r['hi'] for r in z),overlap=common,conflict=conflict,additional=extra,
                    first_missing=sum(r['missing_now'] for r in z),candidate_cap=maxq,fast=min(sec),slow=max(sec),cap_gpu_h=maxq*max(sec)/3600))
        save('effects',table);save('budget',cost);save('paths',detail)
    (out/'openings.json').write_text(json.dumps(op))
    (out/'inputs.json').write_text(json.dumps(inputs,indent=2))
if __name__=='__main__':run()
