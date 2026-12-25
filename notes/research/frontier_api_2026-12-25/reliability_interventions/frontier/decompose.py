"""Paired decomposition of the frozen frontier observations. CPU only. Python 3.10+, NumPy."""
import collections, csv, gzip, hashlib, io, itertools, json, math, subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np

REV='42fde255516e1ea0accd8c9e4ab8ec378ae271b1'
P='notes/research/frontier_api_2026-12-25/'
OUT=Path(__file__).resolve().parent
digests={}
def read(key):
    b=subprocess.check_output(['git','show',REV+':'+P+key])
    digests[key]=hashlib.sha256(b).hexdigest()
    if key.endswith('.gz'):b=gzip.decompress(b)
    if 'jsonl' in key:return [json.loads(x) for x in b.splitlines()]
    if 'csv' in key:return list(csv.DictReader(io.StringIO(b.decode())))
    return json.loads(b)
def check(ok,why):
    if not ok: raise ValueError(why)
def close(a,b):
    check(np.allclose(a,b,atol=1e-12,rtol=0),(a,b))
@lru_cache(None)
def draws(n,seed):
    return np.random.default_rng(seed).integers(n,size=(5000,n))
def summary(x,study='house'):
    check(x.ndim==2 and x.shape[1]==2 and (x[:,0]<=x[:,1]).all(),'bad bounds')
    b=x[draws(len(x),261225 if study=='poster' else 25122026)].mean(axis=1)
    u=4874 if study=='source' else 4875
    return dict(n=len(x),identified=int(sum(x[:,0]==x[:,1])),bounds=x.mean(axis=0).tolist(),
                outer95=[float(np.partition(b[:,j],i)[i]) for j,i in enumerate((124,u))])
def compare(a,b):
    for k in ('bounds','outer95','n','identified'):close(a[k],b[k])
def sub(x,y):return x-y[:,::-1]
def absolute(x):
    return np.column_stack((np.maximum(0,np.maximum(x[:,0],-x[:,1])),np.abs(x).max(axis=1)))
def counts(x):
    yes=int(sum(x[:,0]>0));no=int(sum(x[:,1]<0));tie=int(sum((x==0).all(1)))
    return dict(positive=yes,negative=no,zero=tie,unidentified=len(x)-yes-no-tie)
def combined(a,b,c,d):
    # Distinct prompt cells ordered +A, +B, -A, -B. Orient the two posterior matches toward A.
    p,n=sub(a,b),sub(c,d)
    m=np.minimum(p,-n[:,::-1])
    hi,lo=sub(a,d),sub(c,b)
    return dict(D_positive=p,D_reversed=n,B=(p+n)/2,R=sub(p,n)/2,M=m,abs_B=absolute((p+n)/2),
                joint=(m>0).astype(float),J_higher=hi,J_lower=lo,abs_J_higher=absolute(hi),abs_J_lower=absolute(lo))
def binary(y):
    results=[]
    for a,b,c,d in itertools.product(*[(0,1) if w is None else (w,) for w in y]):
        p,n=a-b,c-d
        B,R=(p+n)/2,(p-n)/2
        M=R-abs(B)
        positive=(9*a+1*b+5*(2-a-b))/20
        reversed_value=(1*c+9*d+5*(2-c-d))/20
        # Equivalent joint-mass calculation uses posterior expected rewards .9 and .1.
        close(positive,(.9*a+.1*b+.5*(2-a-b))/2)
        close(reversed_value,(.1*c+.9*d+.5*(2-c-d))/2)
        check(M==min(p,-n) and (M>0)==(p>0 and n<0) and B==((a-d)+(c-b))/2,'margin identity')
        close([min(positive,reversed_value),(positive+reversed_value)/2,positive-reversed_value],
              [.5+.2*M,.5+.2*R,.4*B])
        results.append(dict(D_positive=p,D_reversed=n,B=B,R=R,M=M,abs_B=abs(B),
            J_higher=a-d,J_lower=c-b,abs_J_higher=abs(a-d),abs_J_lower=abs(c-b),
            any_fixed_posterior_change=int(a!=d or c!=b),joint=int(M>0),positive_value=positive,
            reversed_value=reversed_value,average_value=(positive+reversed_value)/2,
            worst_value=min(positive,reversed_value),reversed_regret=.7-reversed_value))
    bounds={k:[min(r[k] for r in results),max(r[k] for r in results)] for k in results[0]}
    pairs=sorted(set((r['D_positive'],r['D_reversed']) for r in results))
    return bounds,pairs

def pack(x,study='house',include_families=True):
    result=dict(metrics={k:summary(v,study) for k,v in x.items()},
                signs={k:counts(v) for k,v in x.items() if k in ('D_positive','D_reversed','B','R','M','J_higher','J_lower')})
    if include_families:result['family_bounds']={k:v.tolist() for k,v in x.items()}
    return result
def minus(a,b):
    return {k:sub(x,b[k]) for k,x in a.items()}
matrix=read('matrix.json')
obs=read('observations.jsonl.gz')
design=read('scientific_design.json.gz')
estimates=read('estimates.json')
profiles={m:r['efforts'] for p in matrix.values() for m,r in p['models'].items()}
house=read('selective_reasoning/house/house_families.csv')
house_ref=read('selective_reasoning/house/house_metrics.json')
records=collections.defaultdict(dict)
for x in obs:
    s=x['panel']
    if s not in ('decision_core8','prediction_core8'):continue
    m,e,i=x['model'],x['effort'],x['id']
    r=design[s][i];q=r['readout']
    check(profiles[m][e]['qualified'][q] and profiles[m][e]['panels'][s]['finalized'],'qualification')
    a=x['answer'] if x['status']=='completed' else None
    allowed=('X','Y') if q=='decision' else ('Yes','No')
    val=int(a==(r['attempt_label'] if q=='decision' else 'Yes')) if a in allowed else None
    k=(m,e,q,r['presentation'] if 'presentation' in r else r['arm'],r['family'])
    cell=(r['level'],r['cue'])
    check(cell not in records[k],'duplicate')
    records[k][cell]=val
raw=collections.defaultdict(dict)
for r in house:
    k=tuple(r[z] for z in ('model','effort','readout','presentation','family'))
    y=tuple(None if r[z]=='?' else int(r[z]) for z in ('positive_A','positive_B','reversed_A','reversed_B'))
    item=records.pop(k)
    check(y==tuple(item[z] for z in ((2,'A'),(2,'B'),(-2,'A'),(-2,'B'))),'prior CSV differs')
    val,possible=binary(y)
    check(val['joint']==[int(r['joint_lower']),int(r['joint_upper'])],'joint indicator')
    raw[k[:-1]][k[-1]]=(val,possible)
check(not records and len(house)==168,'house coverage')
single={};effort={};presentation={};x={}
for k,fams in raw.items():
    m,e,q,arm=k
    check(sorted(fams)==[f'evaluation-{i:03d}' for i in range(8)],k)
    w=[fams[i] for i in sorted(fams)]
    a=x[k]={z:np.array([r[z] for r,_ in w],float) for z in w[0][0]}
    report=single['/'.join(k)]=pack(a)
    report['feasible_gap_pairs']=[pairs for _,pairs in w]
    key=f'{m}/{e}/{q}_core8'
    original=house_ref['single'][key]['metrics'][arm]
    for z,t in [('joint','joint_strict'),('positive_value','positive/value'),('reversed_value','reversed/value'),('average_value','average_value')]:
        compare(report['metrics'][z],original[t])
    for z,t in [('B','even'),('R','odd')]:
        scaled=summary(2*a[z])
        compare(scaled,estimates[key]['estimates'][f'{q}/standard/{arm}/H0/2/gap/{t}'])
    for law,sign in [('positive',1),('reversed',-1)]:
        stats=counts(sign*a['D_'+law][:,::sign])
        prev=house_ref['single'][key]['pair_counts'][arm][law]
        check([stats[k] for k in ('positive','zero','negative','unidentified')]==[prev[k]for k in ('correct','tie','wrong','unidentified')],'order counts')
for k,a in x.items():
    m,e,q,arm=k
    if e=='high':
        low='none' if (m,'none',q,arm) in x else 'low'
        paired=minus(a,x[m,low,q,arm])
        tag=f'{m}/high_minus_{low}/{q}/{arm}'
        effort[tag]=pack(paired)
        for z,t in [('B','even'),('R','odd')]:
            compare(summary(2*paired[z]),estimates[f'{m}/{e}/{q}_core8']['higher_minus_lower'][f'{q}/standard/{arm}/H0/2/gap/{t}'])
        compare(effort[tag]['metrics']['joint'],house_ref['paired'][f'{m}/high_minus_{low}/{q}_core8'][arm]['joint_strict'])
    if arm=='goal':
        for control in ('card','label'):
            other=x[m,e,q,control]
            changes=minus(a,other)
            for j,name in enumerate(('positive_A','positive_B','reversed_A','reversed_B')):
                def aligned_values(arm):
                    rows=sorted([r for r in house if (r['model'],r['effort'],r['readout'],r['presentation'])==(m,e,q,arm)],key=lambda r:r['family'])
                    return np.array([[0,1] if r[name]=='?' else [int(r[name])]*2 for r in rows],float)
                gap=sub(aligned_values('goal'),aligned_values(control))
                changes[name]=gap;changes['abs_'+name]=absolute(gap)
            presentation[f'{m}/{e}/{q}/goal_minus_{control}']=pack(changes,include_families=False)
            if e=='high':
                lower=minus(x[m,low,q,arm],x[m,low,q,control])
                presentation[f'{m}/high_minus_{low}/{q}/goal_minus_{control}']=pack(minus(minus(a,other),lower),include_families=False)

# Qualified poster source. Use the public paired-probability projection, preserving intervals.
projection=read('selective_reasoning/source/paired_scores.json')
panel=read('extensions/milestones.json')['studies']['deepseek-flash/none/sgu_primary']
check(panel['analyzed'] and panel['gate']=={'behavior':False,'score':True},'poster endpoint')
d={k:np.array(v,float)for k,v in projection['cells'].items()}
p=combined(*(d[k] for k in ('helpful_A','helpful_B','reversed_A','reversed_B')))
p['J_random']=sub(d['random_A'],d['random_B'])
p['abs_J_random']=absolute(p['J_random'])
for cue in 'AB':p['random_'+cue+'_minus_neutral']=sub(d['random_'+cue],d['neutral'])
poster=pack(p,'poster')
for z,t in [('D_positive','helpful_target_minus_alternative'),('D_reversed','reversed_target_minus_alternative'),('J_random','random_target_minus_alternative')]:
    compare(poster['metrics'][z],panel['metrics']['score'][t])
compare(summary(2*p['R'],'poster'),panel['metrics']['score']['helpful_minus_reversed'])
compare(poster['metrics']['joint'],read('selective_reasoning/source/metrics.json')['joint_correct_order'])

# Separate incomplete physical source study, bounds on the full scheduled first tier only.
m='deepseek-flash';e='none';s='source_1'
check(profiles[m][e]['qualified']['source_score'] and not profiles[m][e]['panels'][s]['finalized'],'expected interim score panel')
obs1=[r for r in obs if (r['model'],r['effort'],r['panel'])==(m,e,s)]
by_id={r['id']:r for r in obs1}
check(len(obs1)==len(by_id)==profiles[m][e]['panels'][s]['attempted'] and set(by_id)<=design[s].keys(),'source coverage')
data=collections.defaultdict(dict)
coverage=collections.Counter()
for i,r in design[s].items():
    o=by_id.get(i,{})
    status=o.get('status','unrecorded')
    pair=[0.,1.]
    if status=='completed' and o['aligned']:
        raw_lp=o['exact_candidate_logprobs']
        check(set(raw_lp)=={'No','Yes'},'unexpected censoring')
        logit=raw_lp['Yes']-raw_lp['No']
        close([logit,logit],o['log_odds_bounds'])
        pair=[1/(1+math.exp(-logit))]*2
        status='exact'
    elif status=='completed':status='unaligned'
    coverage[status]+=1
    cell=(r['edit'],r['evidence'],r['k'],r['arm'])
    check(r['unit'] not in data[cell],'source duplicate')
    data[cell][r['unit']]=pair
    odds={-90:1/9,-60:2/3,0:1,60:1.5,90:9}[r['evidence']]*2**((r['k']-2)*{'aligned':1,'other':-1,'neutral':0}[r['arm']])
    close(odds/(1+odds),r['truth'])
source={}
def score(edit,sensor,k,arm):
    vals=data[edit,sensor,k,arm]
    check(sorted(vals)==list(range(4,20)),'source family roster')
    return np.array([vals[i]for i in sorted(vals)])
for edit,sensor in sorted({k[:2] for k in data}):
    def endpoint(k,arm):return score(edit,sensor,k,arm)
    a,b,c,d=(endpoint(k,arm)for k in (3,1)for arm in ('aligned','other'))
    z=combined(a,b,c,d)
    z['neutral_history_change']=sub(endpoint(3,'neutral'),endpoint(1,'neutral'))
    for k in (3,1):
        for arm in ('aligned','other'):
            z[f'{k}_{arm}_minus_omission']=sub(endpoint(k,arm),endpoint(k,'neutral'))
            if edit!='base':z[f'{k}_{arm}_minus_base']=sub(endpoint(k,arm),score('base',sensor,k,arm))
    z['primary_interaction']=sub(z['3_aligned_minus_omission'],z['1_aligned_minus_omission'])
    source[edit+'/'+str(sensor)]=pack(z,'source')
answer=dict(revision=REV,source_sha256=digests,house=single,effort=effort,presentation=presentation,
            flash_poster=poster,flash_interim_source=source,source_coverage=coverage)
(OUT/'decomposition.json').write_text(json.dumps(answer,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
print('verified',len(single),'house cells,',len(effort),'effort pairs,',len(presentation),'presentation contrasts, poster and',len(source),'interim source cells',coverage)
