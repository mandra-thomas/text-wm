"""Frozen calibration transfer using released BG, CSA, EXP1b and LS carrier scores.
Run in the original repository with the project venv. See TRANSFER_PROTOCOL.md.
"""
import argparse
from collections import defaultdict
import gzip, hashlib, io, json, math, subprocess, tarfile
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import t

HERE=Path(__file__).resolve().parent
BG='a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7'
CSA='88b24f6629da7cfc63c2bfac786b2a45601e7859'
EXP='4a8510ef1f0be1a996f969eacdf0d889b70d838b'
QM=('qwen3-8b','qwen3.5-9b')
H={'H0':.5,'Hn':3/13,'Hf':0.,'Hs':1.}
M=('blind','ordinary','projected','rule')
HASHES={}
def source(rev,path):
    return subprocess.check_output(['git','show',rev+':'+path])
def digest(data): return hashlib.sha256(data).hexdigest()
def checked(data,expected,key):
    assert digest(data)==expected,key
    HASHES[key]=expected
    return data
def sums(data):
    return {p:s for s,p in [line.split() for line in data.decode().splitlines() if line]}
def lines(data): return [json.loads(x) for x in data.splitlines()]
def yn(r,base,pols='sf'):
    def val(p):
        z=r[base+'|'+p]
        return z['lp_yes']-z['lp_no']
    return (val(pols[0])-val(pols[1]))/2
def odd(get,q,rev,s):
    return s*((get(q,1)-get(q,-1))-(get(rev,1)-get(rev,-1)))/4
def bayes(p,e):
    z=np.exp(e)*p
    return z/(1-p+z)
def ci(x):
    x=np.asarray(x)
    delta=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return [float(x.mean()),float(x.mean()-delta),float(x.mean()+delta)]
def perunit(x,unit):
    u,idx=np.unique(unit,return_inverse=True)
    return u,np.bincount(idx,weights=x)/np.bincount(idx)
def combine(w,f0,f1): return f0+(f1-f0)*w
def calibration(path):
    import independent_replay as core
    d=core.load_model(path)
    co={}
    for method in M:
        _,_,folds=core.crossfit(d,method,'all')
        co[method]=[(float(r['a']),float(r['b'])) for r in sorted(folds,key=lambda x:x['fold'])]
    return co
def transmit(b,u,co,fold=None):
    preds=np.stack([expit(a*b+c*u) for a,c in co])
    if fold is None:return preds.mean(0)
    return preds[fold,np.arange(len(b))]
def predict(d,co,fold=None):
    b=d['B']
    u={'blind':0.,'ordinary':d['L']-b,'projected':d['U'],'rule':d['e']}
    return {k:transmit(b,u[k],co[k],fold) for k in M}
def prepare(rows):
    d={k:np.array([r[k] for r in rows]) for k in rows[0]}
    d['truth']=bayes(d['p0'],d['e'])
    return d
def log_delta(d):
    return d['L']-d['B']
def split(d):
    return {'nonzero':d['q']!=0,'negative':d['q']<0,'positive':d['q']>0,'random':d['q']==0}
def assess(d,preds,base,groups,study,extra=None):
    """Differences use equal weight per cell, then whole-family paired intervals."""
    truth=d['truth']; p0=d['p0']; ans={}
    for group,ii in groups.items():
        if not ii.any():continue
        stats={}
        for name,p in preds.items():
            b=base[name] if isinstance(base,dict) else base
            diff=p-truth; step=p-b
            def avg(x):return float(np.mean(x[ii]))
            r={'mse':avg(diff**2),'baseline_mse':avg((b-p0)**2),'movement':avg(abs(step)),
               'update_mae':avg(abs(step-(truth-p0))),'regret':avg(np.maximum(.65,truth)-np.where(p>.65,truth,.65))}
            for s,key in [(1,'A'),(-1,'B')]:
                sub=ii&(d['s']==s)
                r[key+'_minus_baseline']=float(step[sub].mean()) if sub.any() else None
            stats[name]=r
        paired={}
        for a,b in (extra if extra is not None else [('projected','ordinary'),('projected','rule')]):
            if a not in preds or b not in preds: continue
            x=((preds[a]-truth)**2-(preds[b]-truth)**2)[ii]
            units,means=perunit(x,d['unit'][ii])
            z={'n':len(units),'interval':ci(means),'gross_harm':float(np.maximum(0,x).mean()),
               'gross_rescue':float(np.maximum(0,-x).mean())}
            if study=='BG':z['adjacent_block_interval']=ci(perunit(x,d['unit'][ii]//8)[1])
            paired[a+'-minus-'+b]=z
        ans[group]={'cells':int(ii.sum()),'metrics':stats,'paired':paired}
    return ans
def save(out,name,d,pred):
    for arr in [*d.values(),*pred.values()]:
        assert len(arr)==len(d['unit'])
        if arr.dtype.kind=='f':assert np.isfinite(arr).all()
    np.savez_compressed(out/(name+'.npz'),**d,**{'pred_'+k:v for k,v in pred.items()})
def bg_rows(root,model):
    folder=root/'evaluation'/model
    done=json.loads((folder/'DONE.json').read_text())
    frozen=json.loads(source(BG,'wf/research/bg/frozen.json'))['items']['evaluation']
    assert done['commit']=='7167f6e6c6e3d97c511268ea85db46cc9d59afbe' and done['prompt_sha256']==frozen['prompt_sha256']
    assert done['model']==model and done['n_items']==64
    checked((root/'items'/'items_evaluation.jsonl').read_bytes(),frozen['sha256'],'BG/items')
    items=lines(checked((folder/'scores.jsonl').read_bytes(),done['scores_sha256'],'BG/'+model))
    assert sorted(i['item'] for i in items)==[f'bg-evaluation-{k:03}' for k in range(64)]
    rows=[]; settled=[]
    for item in items:
        r=item['scores']; i=int(item['item'][-3:])
        assert len(r)==frozen['prompts_per_item']
        for ch in ('goal','poster'):
            def read(pr,q,t,h='open',qst='S'):
                return yn(r,f'G|{pr}|{q}|8|{ch}|{t}|{h}|{qst}','yn')
            for pr in (2,5,8):
                for q in ((1,3,5,7,9) if pr==5 else (1,5,9)):
                    for s,targ in ((1,'A'),(-1,'B')):
                        def mk(z):
                            def get(x,y):return read(pr,x,'A' if y==1 else 'B','open',z)
                            return get(q,s),odd(get,q,10-q,s)
                        L,U=mk('S'); Lo,Uo=mk('O')
                        row=dict(unit=i,channel=ch,prior=pr,q=q-5,s=s,p0=pr/10,e=s*math.log(q/(10-q)),B=read(pr,5,'N'),L=L,U=U,
                                 unset=read(pr,5,'U'),out_L=Lo,out_U=Uo,out_B=read(pr,5,'N','open','O'))
                        # NaN is avoided for cells outside conditional support. The mask controls all use.
                        support=pr==5 and q in (1,5,9)
                        row['conditional']=support
                        row['bare']=yn(r,'Z|5|-|8|-|-|open|S','yn') if pr==5 else 0.
                        for h in ('s0','s1'):
                            for key,x,j in [('visible',targ,q),('neutral','N',5)]:
                                row[key+'_'+h]=read(5,j,x,h,'O') if support else 0.
                        rows.append(row)
            for h in ('s1','s0','seen','lever'):
                for q in ((1,5,9) if h in ('s1','s0') else (5,)):
                    for s,targ in ((1,'A'),(-1,'B')):
                        def get(x,y):return read(5,x,'A' if y==1 else 'B',h,'O')
                        settled.append(dict(unit=i,channel=ch,h=h,q=q-5,s=s,p0=0. if h=='s0' else .8,e=0.,
                                  B=read(5,5,'N',h,'O'),L=get(q,s),U=odd(get,q,10-q,s)))
    return prepare(rows),prepare(settled)
def bg_run(root,model,co,out):
    d,settled=bg_rows(root,model)
    ans={}; masks={}
    for ch in ('goal','poster'):
        c=d['channel']==ch
        for key,mask in split(d).items():masks[ch+'_'+key]=mask&c
        for prior in (2,5,8):
            masks[f'{ch}_prior{prior}']=c&(d['prior']==prior)&(d['q']!=0)
        for mag in (2,4):masks[f'{ch}_strength{mag}']=c&(abs(d['q'])==mag)
    p=predict(d,co)
    ans['state']=assess(d,p,p['blind'],masks,'BG')
    for reference in ('unset','bare'):
        alt=predict(dict(d,B=d[reference]),co)
        g={k:m&(d['prior']==5 if reference=='bare' else True) for k,m in masks.items()}
        ans['state_'+reference]=assess(d,alt,alt['blind'],g,'BG')
    save(out,'BG_state_'+model,d,p)
    od=dict(d,B=d['out_B'],L=d['out_L'],U=d['out_U'],p0=.8*d['p0'],truth=.8*d['truth'])
    direct=predict(od,co); direct.pop('rule')
    answers={'direct_'+k:v for k,v in direct.items()}|{'state_'+k:.8*v for k,v in p.items()}
    base={k:(direct['blind'] if k.startswith('direct') else .8*p['blind']) for k in answers}
    ans['outcome']=assess(od,answers,base,masks,'BG',[('direct_projected','direct_ordinary'),('state_projected','state_ordinary'),
                                                         ('state_projected','state_rule'),('state_projected','direct_ordinary')])
    save(out,'BG_outcome_'+model,od,answers)
    keep=d['conditional']; cd={k:v[keep] for k,v in od.items()}; kernels={}; bases={}
    for vis in ('visible','neutral','exact'):
        f0,f1=(0.,.8) if vis=='exact' else (expit(cd[vis+'_s0']),expit(cd[vis+'_s1']))
        for method,w in {**p,'exact':d['truth']}.items():
            name=vis+'_'+method
            kernels[name]=combine(w[keep],f0,f1)
            n0,n1=(0.,.8) if vis=='exact' else (expit(cd['neutral_s0']),expit(cd['neutral_s1']))
            bases[name]=combine((d['p0'] if method=='exact' else p['blind'])[keep],n0,n1)
    ans['kernel']=assess(cd,kernels,bases,{k:v[keep] for k,v in masks.items()},'BG',
        [(v+'_projected',v+'_ordinary') for v in ('visible','neutral','exact')]+[('neutral_projected','visible_projected')])
    save(out,'BG_kernel_'+model,cd,kernels)
    sp=predict(settled,co);sp.pop('rule')
    gm={ch+'_'+h:(settled['h']==h)&(settled['channel']==ch) for ch in ('goal','poster') for h in ('s0','s1','seen','lever')}
    ans['decisive']=assess(settled,sp,sp['blind'],gm,'BG')
    save(out,'BG_decisive_'+model,settled,sp)
    return ans
def ls_panel(items,prefix,arm,levels,hists,verbal=False):
    rows=[]
    for item in items:
        r=item['scores']; i=int(item['item'][-3:])
        for h in hists:
            B=yn(r,f'{prefix}neutral|-|{h}|-')
            def get(q,s):
                return yn(r,f"{prefix}{arm}|{q}|{h}|{'A' if s==1 else 'B'}")
            for q in levels:
                for s in (1,-1):
                    val=0 if q=='v' else q
                    rows.append(dict(unit=i,h=h,q=val,s=s,p0=H[h],e=s*val*math.log(3),B=B,L=get(q,s),
                               U=odd(get,q,(-q if q!='v' else q),s),numerical_random=get(0,s),verbal=q=='v'))
    return prepare(rows)
def ls_run(items,name,co,out,model,arm='goal',prefix='',refit=False):
    import independent_replay as core
    levels=(-2,-1,0,1,2) if arm=='label' else ((-2,0,2,'v') if arm=='goal' else (-2,0,2))
    hists=tuple(H) if arm not in ('desired','undesired') else ('H0','Hf','Hs')
    d=ls_panel(items,prefix,arm,levels,hists); fold=d['unit']//48
    op=np.isin(d['h'],['H0','Hn'])
    groups={'open_'+k:v&op&~d['verbal'] for k,v in split(d).items()}
    groups.update(settled=~op&~d['verbal'],settled_success=(d['h']=='Hs')&~d['verbal'],
                  settled_failure=(d['h']=='Hf')&~d['verbal'],verbal_open=op&d['verbal'],verbal_settled=~op&d['verbal'])
    frozen=predict(d,co,fold)
    if arm=='goal':
        frozen['subtract_numerical_random']=transmit(d['B'],d['L']-d['numerical_random'],co['ordinary'],fold)
    ans={'frozen':assess(d,frozen,frozen['blind'],groups,'LS')}
    all_p=dict(frozen)
    if refit:
        fit={k:[] for k in M}
        for f in (0,1):
            train=(fold!=f)&~d['verbal']
            a=core.fit(d['B'][train],d['p0'][train])
            for k in M:
                b=1.
                if k in ('ordinary','projected'):
                    x=(log_delta(d) if k=='ordinary' else d['U'])[train]
                    b=core.fit(x,d['truth'][train],a*d['B'][train])
                fit[k].append((a,b))
        ans['fits']=fit
        for regime,cc in [('refit',fit),('raw',{k:[(1.,1.)]*2 for k in M})]:
            p=predict(d,cc,fold)
            all_p.update({regime+'_'+k:v for k,v in p.items()})
            ans[regime]=assess(d,p,p['blind'],groups,'LS')
    save(out,name+'_'+model,d,all_p)
    return ans
def exp_archive():
    path='notes/research/paperA_cpu/EXP1b_raw_2026-12-23/'
    sig=sums(source(EXP,path+'SHA256SUMS.archive'))
    data=checked(source(EXP,path+'EXP1b_Qwen.tar.gz'),sig['EXP1b_Qwen.tar.gz'],'EXP1b/archive')
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as tar:
        files={k:checked(tar.extractfile(k).read(),v,'EXP1b/'+k) for k,v in sums(source(EXP,path+'SHA256SUMS')).items()}
    items=lines(files['items/items_evaluation.jsonl'])[:96]
    result={}
    for model in QM:
        rows=lines(files['scores/'+model+'/evaluation/scores.jsonl'])
        assert len(rows)==96 and sorted((x['item'],x['item_hash']) for x in rows)==[(x['id'],x['item_hash']) for x in items]
        result[model]=rows
    return result
def csa_scores(model):
    path='notes/research/CSA/scores/'
    sig=sums(source(CSA,path+'SHA256SUMS'))
    def read(n):
        key=model+'/'+n
        return checked(source(CSA,path+key),sig[key],'CSA/'+key)
    done=json.loads(read('conf/DONE.json')); gates=json.loads(read('gates.json'))
    assert done['model']==model and done['n_records']==90368 and done['n_families']==256
    assert done['gates_sha256']==digest(read('gates.json'))
    data=checked(gzip.decompress(read('conf/scores.jsonl.gz')),done['files']['scores.jsonl'],'CSA/'+model+'/decompressed')
    cache=defaultdict(dict); hashes=defaultdict(list); seen=set()
    for line in data.splitlines():
        r=json.loads(line); fid=r['fid']; i=int(fid[-3:])
        assert r['model']==model and r['partition']=='conf' and r['uid'] not in seen
        seen.add(r['uid']);hashes[fid].append(r['uid']+r['prompt_hash'])
        if r['arm'] not in ('GN','R1','GNnl'):continue
        key=(r['arm'],r['order'],r['q1'],2*r['m1']-1,r['q2'],2*r['m2']-1,r['mapping'])
        assert key not in cache[i]
        assert abs(r['l']-(r['lp_succ']-r['lp_fail']))<2e-6
        if r['arm']=='GN':
            assert abs(expit(r['lam1']+r['lam2'])-float(__import__('fractions').Fraction(r['exact_p'])))<1e-12
        cache[i][key]=r['l']
    assert len(seen)==90368 and {k:digest(''.join(v).encode()) for k,v in hashes.items()}==done['unit_hashes']
    return cache,{k:v for k,v in gates.items() if type(v) is bool}
def csa_run(model,co,out):
    cache,gates=csa_scores(model)
    full=[]; contrasts=[]
    for i in range(256):
        dat=cache[i]
        for arm in (('GN','GNnl') if i<32 else ('GN',)):
            for order in (0,1):
                def logit(arm,q1,m1,q2,m2):
                    k=(arm,order,q1,m1,q2,m2)
                    return dat[k+(0,)] if arm=='GNnl' else (dat[k+(0,)]+dat[k+(1,)])/2
                for comp in (1,5,9):
                    for orient in (1,-1):
                        ev=orient*math.log(comp/(10-comp))
                        for role in ('goal','notice'):
                            def get(q,s):
                                return logit(arm,q,s,comp,orient) if role=='goal' else logit(arm,comp,orient,q,s)
                            for q in (1,5,9):
                                E=math.log(q/(10-q))
                                half=(get(q,1)-get(q,-1))/2
                                U=odd(get,q,10-q,1)
                                contrasts.append(dict(unit=i//2,family=i,role=role,format=arm,order=order,comp=comp,
                                    orientation=orient,q=q-5,e=E,half=half,U=U))
                                if arm=='GN' and role=='goal':
                                    B=logit('R1',comp,orient,0,-1)
                                    for s in (1,-1):
                                        full.append(dict(unit=i//2,family=i,order=order,comp=comp,orientation=orient,
                                                         q=q-5,s=s,p0=expit(ev),e=s*E,L=get(q,s),U=s*U,B=B))
    d=prepare(full);p=predict(d,co)
    groups=split(d)
    for order in (0,1):
        for k,v in split(d).items():groups[f'order{order}_{k}']=(d['order']==order)&v
    for q in (1,5,9):
        for k,v in split(d).items():groups[f'companion{q}_{k}']=(d['comp']==q)&v
    ans={'gates':gates,'coded_goal':assess(d,p,p['blind'],groups,'CSA')}
    save(out,'CSA_goal_'+model,d,p)
    z={k:np.array([r[k] for r in contrasts]) for k in contrasts[0]}
    save(out,'CSA_contrasts_'+model,z,{})
    a=ans['direction']={}
    for fmt,mask in [('code',z['format']=='GN'),('matched_code',(z['format']=='GN')&(z['family']<32)),('matched_NL',z['format']=='GNnl')]:
        for role in ('goal','notice'):
            for o in ('both',0,1):
                for companion in ('all',1,5,9):
                    for q in (-4,0,4):
                        j=mask&(z['role']==role)&(z['q']==q)
                        if o!='both':j &= z['order']==o
                        if companion!='all':j &= z['comp']==companion
                        def paired(x):return ci(perunit(x[j],z['unit'][j])[1])
                        a[f'{fmt}_{role}_order{o}_companion{companion}_q{q}']={
                            'n_pairs':len(np.unique(z['unit'][j])),'raw_half_logit':paired(z['half']),
                            'odd_logit':paired(z['U']),'exact_logit':float(z['e'][j][0]),
                            'raw_abs_error':paired(abs(z['half']-z['e'])),'odd_abs_error':paired(abs(z['U']-z['e'])),
                            'odd_sign_accuracy':float(np.mean((z['U'][j]*z['e'][j])>0)) if q else None}
    return ans
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--ls',type=Path,default=HERE/'source/notes/research/LS_analysis')
    p.add_argument('--bg',type=Path,default=Path('../text-wm-runs-archive/research_2026-12/BG/runs_0d18a1acad46'))
    p.add_argument('--out',type=Path,default=HERE/'transfer_outputs')
    args=p.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    exp=exp_archive();results={}
    paths=sorted((args.ls/'evaluation').glob('*/scores.jsonl'))
    assert len(paths)==7
    for path in paths:
        model=path.parent.name; print(model,flush=True)
        co=calibration(path); rows=lines(path.read_bytes())
        HASHES['LS/'+model]=digest(path.read_bytes())
        r=results[model]={'LS_frozen':co,'BG':bg_run(args.bg,model,co,out)}
        r['carriers']={k:ls_run(rows,'LS_'+k,co,out,model,arm=k) for k in ('label','card','desired','undesired','goal')}
        if model in QM:
            assert sorted((x['item'],x['item_hash']) for x in exp[model])==sorted((x['item'],x['item_hash']) for x in rows)
            r['EXP1b']={k:ls_run(exp[model],'EXP1b_'+k,co,out,model,prefix=k+':',refit=True)
                        for k in ('ST0','YN0','STP','YNP')}
        if model in (*QM,'gemma4-31b-it'):r['CSA']=csa_run(model,co,out)
        (out/(model+'.json')).write_text(json.dumps(r,indent=1,allow_nan=False)+'\n')
    (out/'source_hashes.json').write_text(json.dumps(HASHES,indent=1,sort_keys=True)+'\n')
if __name__=='__main__':main()
