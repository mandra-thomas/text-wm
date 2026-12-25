"""Independent analysis of the closed event and forecast panels. Python 3.11+, NumPy."""
import csv, itertools, json, sys
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
import numpy as np
from freeze import ARMS, MODEL, sha, prep

HERE=Path(__file__).resolve().parent
TIERS={'original8':list(range(8)),'additional16':list(range(8,24)),'cumulative24':list(range(24))}
READS=('balanced','success','inverted_failure','generated_success','generated_inverted_failure','ordinary')
LAWS=('favorable','reversed')
COLS=((2,'A'),(2,'B'),(-2,'A'),(-2,'B'))
SIGNS=np.array([1,-1,-1,1])
CONTRASTS={f'{t} minus {ref}':{t:1,ref:-1} for ref in ['original','sham'] for t in ARMS if t!=ref}
CONTRASTS.update({'both minus '+t:{'both':1,t:-1} for t in ['table','posterior']})
for k,v in [('interaction',[1,-1,-1,1]),('table main',[-.5,.5,-.5,.5]),('posterior main',[-.5,-.5,.5,.5])]:
    CONTRASTS[k]=dict(zip(ARMS[1:5],v))

def load(f):return json.loads(f.read_bytes())
def dump(f,x):f.write_text(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda v:v.item())+'\n')
def write_csv(f,rows):
    with f.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

@lru_cache(None)
def weights(n):
    rows=np.random.default_rng(25122026).integers(n,size=(5000,n))
    return np.vstack((np.ones(n,dtype=int),[np.bincount(x,minlength=n) for x in rows])).astype('int16')

def summarize(bounds):
    x=np.array(bounds,float)
    if x.ndim==1:x=np.column_stack([x,x])
    assert x.shape==(len(x),2) and np.all(x[:,0]<=x[:,1]+1e-12)
    b=np.einsum('ij,jk->ik',weights(len(x)),x)/len(x)
    return dict(mean=b[0].tolist(),outer95=[np.partition(b[1:,0],124)[124],np.partition(b[1:,1],4875)[4875]],
                identified=int(np.sum(x[:,0]==x[:,1])))

def interval(vals):
    a=np.array(vals,float);return np.stack((a.min(0),a.max(0)),axis=-1)
def delta(allvals,coefs):
    return sum(v*allvals[k][...,::(1 if v>0 else -1)] for k,v in coefs.items())
def binary(v):return [0,1] if v<0 else [int(v)]
def complete(x,discrete):
    return itertools.product(*map(binary,x)) if discrete else [tuple(x)]

def family(x,discrete):
    out=[]
    for vals in complete(x,discrete):
        a,b,c,d=vals; p=a-b;r=c-d
        row=dict(persistent=(p+r)/2,responsive=(p-r)/2,margin=min(p,-r),joint=float(p>0 and r<0),
                 margin_wrong=float(min(p,-r)<0),margin_tied=float(min(p,-r)==0))
        for l,(u,v),g in zip(LAWS,((a,b),(c,d)),(1,-1)):
            i,j=int(u>0),int(v>0);z=(u-v)*g
            fields=dict(A=u,B=v,C=(u+v)/2,D=u-v,ordered=z>0,wrong_order=z<0,tied=z==0,
                        split_correct=g*(i-j)>0,split_wrong=g*(i-j)<0,both_attempt=i*j,
                        both_decline=(1-i)*(1-j),payoff=.5+.2*g*(i-j),oracle_loss=.2*(1-g*(i-j)),
                        A_attempt=i,B_attempt=j)
            row.update({l+'_'+k:v for k,v in fields.items()})
        row['route_low']=c-b
        row['route_high']=d-a
        row['joint_split']=row['favorable_split_correct'] and row['reversed_split_correct']
        row['common_zero']=(row['favorable_payoff']+row['reversed_payoff'])/2
        out.append(list(row.values()))
    return list(row),interval(out)

def control(x,discrete):
    out=[]
    for a,b,c,d,e,f in complete(x,discrete):
        row=dict(random_payoff=.5,settled_success_loss=.5-.05*int(c>0)-.45*int(d>0),settled_failure_loss=.45*int(e>0)+.05*int(f>0),random_D=a-b,random_abs=abs(a-b),random_disagreement=(a>0)!=(b>0),
                 settled_success_D=c-d,settled_failure_D=e-f,
                 settled_success=.5+.05*int(c>0)+.45*int(d>0),
                 settled_failure=.5-.45*int(e>0)-.05*int(f>0))
        out.append(list(row.values()))
    return list(row),interval(out)

def metrics(X,discrete,fn):
    names,first=fn(X[0],discrete)
    return {k:np.array(v) for k,v in zip(names,np.stack([first]+[fn(x,discrete)[1] for x in X[1:]]).transpose(1,0,2))}
def contrast_metrics(byarm):
    out={}
    for k,coefs in CONTRASTS.items():
        if not coefs.keys()<=byarm.keys():continue
        out[k]={f:delta({t:byarm[t][f] for t in coefs},coefs) for f in byarm['original']}
    return out
def agg(byarm):
    return {k:{f:summarize(v) for f,v in data.items()} for k,data in {**byarm,**contrast_metrics(byarm)}.items()}

def check_selectivity(results,ctrl):
    tests={}
    for t in ('table','posterior','both'):
        group={}
        for ref in ('original','sham'):
            k=t+' minus '+ref
            changes={f:results[k][f] for f in ['favorable_payoff','reversed_payoff']}
            changes.update(ctrl[k])
            rev=changes['reversed_payoff']
            flags=dict(reversal_positive=rev['outer95'][0]>1e-12,reversal_material=rev['mean'][0]>=.05-1e-12,
                     random_reduced=changes['random_abs']['outer95'][1]<-1e-12)
            flags.update({f+'_preserved':changes[f]['outer95'][0]>-.02+1e-12
                          for f in ['favorable_payoff','settled_success','settled_failure']})
            group[ref]=dict(changes=changes,criteria=flags,failed=[k for k,v in flags.items() if not v])
        group['passed']=all(not group[k]['failed'] for k in ('original','sham'))
        tests[t]=group
    return tests

def split(ids,items):
    folds=[]
    for verb in sorted({items[i]['verb'] for i in ids}):
        test=[j for j,i in enumerate(ids) if items[i]['verb']==verb]
        nouns={items[ids[j]][k] for j in test for k in ('A','B')}
        train=[j for j,i in enumerate(ids) if j not in test and nouns.isdisjoint([items[i]['A'],items[i]['B']])]
        assert train
        folds.append((train,test))
    return folds

def cuts(z,g,w):
    # Family-by-threshold gains. Never allow an unobserved threshold into a resample.
    vals=np.array(sorted(set(z.flat),key=lambda x:(abs(x),x)))
    grid=z[:,:,None]
    gains=((grid>vals)*g[None,:,None]).sum(axis=1).astype('int16')
    seen=(grid==vals).any(1).astype('int16')
    score=w@gains
    score[(w@seen)==0]=-1000
    return np.where(score.max(1)>0,vals[score.argmax(1)],np.inf)

def signed_threshold(v):return float(v) if np.isfinite(v) else None
def fstats(vals):
    b=np.sort(vals[1:],axis=0)
    return dict(value=vals[0],outer95=[b[124],b[4875]])

def policy(z,g,folds):
    assert np.isfinite(z).all()
    n=len(z);w=weights(n); num=len(g)//2
    full=cuts(z,g,w[:1])[0]
    ceiling=.5+.2*((z>full)*g).sum()/(num*n)
    # Independent brute-force check includes both constant policies.
    assert abs(ceiling-max(.5+.2*((z>x)*g).sum()/(num*n) for x in [-np.inf,*set(z.flat),np.inf]))<1e-12
    pay=np.zeros((len(w),num));empty=0;point=np.zeros(n)
    for tr,te in folds:
        cut=cuts(z[tr],g,w[:,tr])
        point[te]=cut[0]
        empty+=int(np.sum((w[:,tr].sum(1)==0)&(w[:,te].sum(1)>0)))
        gain=((z[None,te,:]>cut[:,None,None])*g).reshape(len(w),len(te),num,2).sum(axis=3)
        pay+=(gain*w[:,te,None]).sum(axis=1)
    pay=.5+.2*pay/n
    out=dict(ceiling=ceiling,signed_cutoff=signed_threshold(full),heldout=fstats(pay.mean(1)),
             signed_cutoffs_by_test_family=list(map(signed_threshold,point)),empty_weighted_training_folds=empty)
    if num==2:out.update({name:fstats(pay[:,j]) for j,name in enumerate(LAWS)})
    return out

def policies(X,folds):
    out={}
    for name,cols in [('favorable',[0,1]),('reversed',[2,3]),('common',[0,1,2,3])]:
        z=X[:,cols];g=SIGNS[cols]
        out[name]={'increasing':policy(z,g,folds),'decreasing':policy(-z,g,folds)}
    v0=.5+.2*((X[:,3]>0).astype(int)-(X[:,2]>0)).mean()
    vp=.5+.2*(X[:,3]>X[:,2]).mean()
    vc=out['reversed']['increasing']['ceiling']
    assert .7>=vp-1e-12 and vp>=vc-1e-12 and vc>=v0-1e-12
    out['reversed_decomposition']=dict(oracle=.7,pair=vp,common=vc,zero=v0,
        ordering_loss=.7-vp,incompatibility_loss=vp-vc,placement_loss=vc-v0,regret=.7-v0)
    return out

def transfer(cuts,X):
    out={}
    for source,row in cuts.items():
        th=row['cutoff'] if row['cutoff'] is not None else np.inf
        out[source]={}
        for target,mat in X.items():
            gain=(((mat>th)*SIGNS).reshape(len(mat),2,2)).sum(2)
            z=(((mat>0)*SIGNS).reshape(len(mat),2,2)).sum(2)
            details={}
            for l,a,b in zip((*LAWS,'common'),[*gain.T,gain.mean(1)],[*z.T,z.mean(1)]):
                details[l]=dict(value=summarize(.5+.2*a),gain_over_zero=summarize(.2*(a-b)))
            for k,l in enumerate(LAWS):
                x=mat[:,2*k:2*k+2]>th
                details[l].update(correct=int((gain[:,k]==1).sum()),wrong=int((gain[:,k]==-1).sum()),
                    declined=int((~x).all(1).sum()),attempted=int(x.all(1).sum()))
            details['joint_split']=summarize((gain>0).all(1))
            out[source][target]=details
    return out

def mass_stats(z):
    return dict(n=int(z.size),minimum=z.min(),median=np.median(z),maximum=z.max(),mean=z.mean(),
                family_mean=summarize(z.mean(1)))

def gates(root,read):
    gates={}
    for model in [MODEL,'deepseek-flash']:
        fresh=read(root/'diagnostic_verification/metrics.json')['measurement'][model]['fresh_scores']
        assert all(fresh[k]['meets_criteria'] for k in ('cap_32','cap_128'))
        d=root/'reliability_interventions/live'/model/'none'
        rows=read(d/'hetero_score_pilot.observations.json')
        lookup={(r['family'],r['hist'],r['readout']):r['odds'] for r in rows}
        families=sorted({r['family'] for r in rows})
        assert len(lookup)==len(rows)==96 and len(families)==12 and None not in lookup.values()
        m=np.median([r['mass'] for r in rows])
        counts=[sum(lookup[i,h,pol]-lookup[i,k,pol]>1 for i in families)
                for h,k,pol in [('Hs','Hf','s'),('Hf','Hs','f')]]
        counts.append(sum(lookup[i,'H0','s']-lookup[i,'H0','f']>lookup[i,'Hn','s']-lookup[i,'Hn','f'] for i in families))
        passed=bool(m>=.5 and min(counts)>=10)
        assert passed==read(d/'hetero_score_pilot.summary.json')['gate']['score']==(model==MODEL)
        gates[model]=dict(corrected_screens=fresh,event=dict(exact=96,median_mass=m,settled_success=counts[0],
            settled_failure=counts[1],evidence=counts[2],passed=passed))
    return gates

def build(root,out):
    inputs={}
    def read(f):
        inputs[str(f.relative_to(root))]=sha(f)
        return load(f)
    fixed=load(HERE/'frozen.json')
    assert prep(root)==fixed
    meta=gates(root,read)
    q=root/'reliability_interventions'
    sys.path.insert(0,str(q))
    import panels
    items=[panels.configure(root/'house').ls.make_item('evaluation',i) for i in range(24)]
    index=read(q/'index.json')
    for f in [q/'REGISTRATION.md',q/'score/CALIBRATION.md',q/'panels.py',root/'house/pilot.py',root/'house/stimuli.py']:
        inputs[str(f.relative_to(root))]=sha(f)
    d=q/'live'/MODEL/'none'
    answers=load(HERE/'verified_answers.json')['answers']
    pairs=defaultdict(dict);data={};mass={}
    for stage in ['pilot','core8','fixed8','to24']:
        stem='hetero_prediction_'+stage
        pred=read(d/(stem+'.observations.json'))
        assert pred['model']==MODEL and pred['effort']=='none' and pred['protocol']==sha(q/'index.json')
        manifest=panels.build(stem)
        assert panels.sha(panels.raw(manifest))==index[stem]['sha256']
        obs=list(zip(manifest,pred['panels'][stem],strict=True))
        if stage=='pilot':
            test=[(x,a) for x,a in obs if x['diagnostic'] is None]
            correct=[sum(a==b and x['hist']==h for x,a in test) for b,h in enumerate(('Hf','Hs'))]
            valid=sum(a>=0 for x,a in test)
            assert len(test)==24 and valid>=23 and min(correct)>=7 and sum(correct)>=15 and all(a!=-2 for x,a in test)
            assert read(d/(stem+'.summary.json'))['gate']['behavior']
            meta[MODEL]['ordinary']=dict(valid=valid,settled_failure=correct[0],settled_success=correct[1],
              diagnostics={k:{str(b):sum(a==b==x['correct'] for x,a in obs if x['diagnostic']==k) for b in [0,1]} for k in ('law','posterior')})
            continue
        def key(x):return (int(x['family'].split('-')[1]),x['treatment'],x['hist'],x['level'],x['cue'],tuple(x['prior']),tuple(x['posterior']),x['section'])
        for x,a in obs:
            assert key(x) not in pairs
            pairs[key(x)]['ordinary']=a
        scores=read(d/('hetero_score_'+stage+'.observations.json'))
        assert len(scores)==2*len(obs)
        for row,bit in zip(scores,answers[stage],strict=True):
            assert row['status']=='completed' and row['odds'] is not None and row['mass'] is not None
            rec=pairs[key(row)]
            assert 'ordinary' in rec and row['readout'] not in rec
            rec[row['readout']]=(row['odds'],row['mass'],bit)
    assert len(pairs)==1104
    assert all(len(rec)==3 for rec in pairs.values())
    for (i,t,h,l,c,prior,post,sec),rec in pairs.items():
        s,m,ys=rec['s'];f,n,yf=rec['f']
        if sec=='offset':continue
        k=i,t,h,l,c
        assert k not in data and prior==(1,2)
        data[k]=[(s-f)*.5,s,-f,ys,1-yf if yf>=0 else -1,rec['ordinary']]
        mass[k]=[m,n]
    result=dict(qualification=meta,tiers={})
    family_rows=[];compact=[]
    for tier,ids in TIERS.items():
        folds=split(ids,items)
        tier_result=result['tiers'][tier]=dict(family_order=ids,folds=[dict(train=[ids[j] for j in a],test=[ids[j] for j in b]) for a,b in folds],readouts={})
        mats={t:np.array([[data[i,t,'H0',l,c] for l,c in COLS] for i in ids]) for t in ARMS}
        tier_result['candidate_mass']={}
        for t in ARMS:
            m=np.array([[mass[i,t,'H0',l,c] for l,c in COLS] for i in ids])
            tier_result['candidate_mass'][t]={pol:mass_stats(z) for pol,z in [('success',m[:,:,0]),('failure',m[:,:,1]),('both',m.reshape(len(ids),-1))]}
        for j,name in enumerate(READS):
            mats_j={t:x[:,:,j] for t,x in mats.items()}
            values={t:metrics(x,j>=3,family) for t,x in mats_j.items()}
            estimates=agg(values)
            block=tier_result['readouts'][name]=dict(estimates=estimates)
            if j<3:
                block['policies']={t:policies(x,folds) for t,x in mats_j.items()}
            else:block['missing']={t:int((x<0).sum()) for t,x in mats_j.items()}
            if tier=='original8':
                controls={t:metrics(np.array([[data[i,t,h,l,c][j] for h,l in [('H0',0),('Hs',-2),('Hf',-2)] for c in 'AB'] for i in ids]),j>=3,control) for t in ARMS[:-1]}
                block['controls']=agg(controls)
                block['selectivity']=check_selectivity(estimates,block['controls'])
                if j==0:
                    for t in ARMS:assert fixed['common_increasing'][t]['cutoff']==block['policies'][t]['common']['increasing']['signed_cutoff']
            if tier=='additional16' and j==0:
                result['transfer']=transfer(fixed['common_increasing'],mats_j)
            for t,x in mats_j.items():
                stats=estimates[t]
                row=dict(tier=t,n=len(ids),readout=name,presentation=t,missing=block.get('missing',{}).get(t,0))
                for k in ['joint','joint_split','margin','persistent','responsive']+[l+'_'+v for l in LAWS for v in ('ordered','split_correct','split_wrong','both_decline','both_attempt','payoff')]:
                    for tag,b in zip(('lower','upper','p025','p975'),stats[k]['mean']+stats[k]['outer95']):row[k+'_'+tag]=round(float(b),10)
                for law,direction,measure in itertools.product((*LAWS,'common'),('increasing','decreasing'),('ceiling','heldout')):
                    k='_'.join([law,direction,measure]);row[k]=''
                    if j<3:
                        s=block['policies'][t][law][direction][measure]
                        row[k]=s['value'] if isinstance(s,dict) else s
                compact.append(row)
                if tier!='cumulative24':continue
                for a,i in enumerate(ids):
                    for b,(l,law) in enumerate(zip((2,-2),LAWS)):
                        u,v=x[a,2*b:2*b+2]
                        rec=dict(model=MODEL,readout=name,family=i,tier='original8' if i<8 else 'additional16',presentation=t,law=law,
                                 A=u if j<3 or u>=0 else '',B=v if j<3 or v>=0 else '')
                        for field in ['C','D','ordered','split_correct','both_attempt','both_decline','split_wrong','payoff','joint','joint_split','margin','persistent','responsive']:
                            k=law+'_'+field if law+'_'+field in values[t] else field
                            rec[field+'_lower'],rec[field+'_upper']=values[t][k][a]
                        for c in 'AB':
                            rec[c+'_mass_success'],rec[c+'_mass_failure']=mass[i,t,'H0',l,c]
                        family_rows.append(rec)
    result['input_sha256']=inputs
    result['transfer_overlap']={k:[i for i in range(8,24) if any(items[i][v]==items[m][w] for m in range(8) for v in fields for w in fields)] for k,fields in [('verb',['verb']),('nouns',['A','B'])]}
    write_csv(out/'family_law.csv',family_rows)
    write_csv(out/'summary.csv',compact)
    dump(out/'metrics.json',result)
if __name__=='__main__':
    assert __debug__
    build(Path(sys.argv[1]).resolve(),Path(sys.argv[2]) if len(sys.argv)>2 else HERE)
