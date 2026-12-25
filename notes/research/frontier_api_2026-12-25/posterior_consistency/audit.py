"""Offline audit of completed registered panels. Takes the private campaign directory as input.
Only aggregate measures and anonymous family identifiers appear in its output.
"""
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import hashlib
import json
import math
import statistics
import sys

import numpy as np

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(obj):
    raw=json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()

def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]

def candidate(tok,pro):
    raw=tok['bytes']
    require(isinstance(raw,list) and raw and all(type(x) is int and 0<=x<256 for x in raw),'token bytes')
    b=bytes(raw)
    if b!=tok['token'].encode():
        require(pro and tok['token'].lower()==''.join('\\x%02x'%a for a in b),'byte rendering')
        try:
            b.decode()
        except UnicodeDecodeError as err:
            require(err.start==0 and err.end==len(b) and err.reason=='unexpected end of data','incomplete sequence')
        else:
            raise ValueError('unexpected escape')
    lp=Decimal(str(tok['logprob']))
    require(lp.is_finite() and -9999<lp<=0,'log probability')
    return b,lp

def first(resp,pro):
    if resp['status'] not in ('completed','truncated'):return None
    if resp['status']=='truncated':
        require(resp['reason']=='length' and resp['usage']['completion_tokens']==32 and len(resp['logprobs'])==32,'cap')
    else:require(resp['reason']=='stop','stop')
    require(resp['usage']['completion_tokens_details']['reasoning_tokens']==0,'reasoning')
    pos=resp['logprobs'][0]; b,lp=candidate(pos,False)
    require(resp['text'].encode().startswith(b),'first bytes')
    with localcontext() as ctx:
        ctx.prec=50
        top=dict(candidate(t,pro) for t in pos['top_logprobs'])
        require(len(top)==len(pos['top_logprobs'])==20 and b in top and abs(lp-top[b])<=Decimal('.00001'),'top list')
        require(sum(x.exp() for x in top.values())<=Decimal('1.0001'),'total mass')
        if not {b'Yes',b'No'}<=top.keys():return None
        y,n=top[b'Yes'],top[b'No']
        return float(y-n),min(1.,float(y.exp()+n.exp()))

def validate_score(root,rows,obs,model,name):
    data=read_lines(root/'receipts'/model/'none'/(name+'.jsonl'));stats=Counter();fingerprints=set();error=0.
    for rec,r,ref in zip(data,rows,obs,strict=True):
        require({k:v for k,v in rec.items() if k not in ('result','request_key')}==r and ref['id']==r['id'],'input identity')
        a=rec['result'];status=a['status'];stats[status]+=1
        for k in ['family','hist','cue','level','readout']:
            require(r[k]==ref[k],'projection metadata')
        require(ref['status']==status and rec['request_key']==digest([model,'none',0,r['messages'],32,None]),'request identity')
        if status in ('completed','truncated'):
            settings=dict(logprobs=True,max_tokens=32,model=model,stream=False,thinking={'type':'disabled'},top_logprobs=20)
            require(a['settings']==settings and a['provider']=='deepseek' and a['model']==model and a['effort']=='none' and a['fingerprint'],'checkpoint/settings')
            require(a['request_sha256']==digest(dict(settings,messages=r['messages'])),'body')
            fingerprints.add(a['fingerprint'])
        # A missing/invalid position stays censored. Never fill a score from a token rank.
        try: v=first(a,model=='deepseek-v4-pro')
        except (ValueError,KeyError,IndexError,TypeError):v=None
        require((v is None)==(ref['odds'] is None) and (v is None)==(ref['mass'] is None),'censor mismatch')
        if v is None:stats['censored']+=1
        else:
            stats['exact']+=1
            error=max(error,abs(ref['odds']-v[0]),abs(ref['mass']-v[1]))
    require(len(fingerprints)==1 and error<1e-9,'precision or version')
    return dict(counts=stats,max_absolute_difference=error,fingerprint_sha256=hashlib.sha256(next(iter(fingerprints)).encode()).hexdigest())

def discrepancy(vals,binary):
    """Sharp range of the mean squared pairwise difference for values in [0,1]."""
    known=[v for v in vals if v is not None]; missing=len(vals)-len(known)
    def loss(vs):return statistics.mean((x-y)**2 for x,y in combinations(vs,2))
    extremes=[loss(known+[0.]*i+[1.]*(missing-i)) for i in range(missing+1)]
    minimum=min(extremes) if binary else loss(known+[statistics.mean(known) if known else .5]*missing)
    return minimum,max(extremes)

def digest_interval(groups):
    a=np.asarray(groups); rng=np.random.default_rng(25122026)
    draws=a[rng.integers(len(a),size=(5000,len(a)))].mean(axis=1)
    return dict(families=len(a),mean=a.mean(axis=0).tolist(),pointwise_outer95=[float(np.quantile(draws[:,0],.025)),float(np.quantile(draws[:,1],.975))])

def invariance(rows,obs,score):
    routes=defaultdict(dict)
    for i,r in enumerate(rows):
        if r['section']!='offset':continue
        q={-2:Fraction(1,10),2:Fraction(9,10)}[r['level']]
        if r['cue']=='B':q=1-q
        prior=Fraction(*r['prior'])
        p=prior*q/(prior*q+(1-prior)*(1-q))
        require(r['hist']=='H0' and p==Fraction(*r['posterior']),'posterior mismatch')
        g=(p,r['treatment'],r['family'],r['level'],r['cue'])
        require(r['readout'] not in routes[g],'duplicate readout')
        routes[g][r['readout']]=obs[i]['odds'] if score else (obs[i] if obs[i] in (0,1) else None)
    by=defaultdict(list)
    for (p,t,f,l,c),v in routes.items():
        if score:
            require(v.keys()=={'s','f'},'polarity')
            value=None
            if all(z is not None for z in v.values()):
                odds=(v['s']-v['f'])/2
                value=math.exp(min(0,odds))/(1+math.exp(-abs(odds)))
        else:
            require(len(v)==1,'response')
            value=next(iter(v.values()))
        by[p,t,f].append(value)
    result=defaultdict(dict)
    for (p,t,f),v in by.items():
        require(len(v)==4,'posterior routes')
        result[str(p)+'/'+t][f]=discrepancy(v,not score)
    out={k:dict(summary=digest_interval(list(v.values())),by_family=v) for k,v in result.items()}
    for p in ('1/4','1/2','3/4'):
        a=result[p+'/posterior'];b=result[p+'/sham'];require(a and a.keys()==b.keys(),'matched families')
        out[p+'/posterior_minus_sham']=digest_interval([[x[0]-b[f][1],x[1]-b[f][0]] for f,x in a.items()])
    return out

def binary_core(rows,bits,summary):
    out={}
    for treatment in {r['treatment'] for r in rows}:
        families=defaultdict(dict)
        for r,x in zip(rows,bits,strict=True):
            if r['treatment']==treatment:families[r['family']][r['level'],r['cue']]=x
        strict=[]; reversed_value=[]
        for g in families.values():
            require(len(g)==4,'four routes')
            choices=[(v,) if v in (0,1) else (0,1) for v in [g[2,'A'],g[2,'B'],g[-2,'A'],g[-2,'B']]]
            v=[(int(a>b and c<d),.5+.2*(d-c)) for a,b,c,d in product(*choices)]
            strict.append([min(z[0] for z in v),max(z[0] for z in v)])
            reversed_value.append([min(z[1] for z in v),max(z[1] for z in v)])
        out[treatment]={}
        for tag,values in [('strict',strict),('reversed_value',reversed_value)]:
            report=digest_interval(values)
            expected=summary['stages']['core8']['metrics'][treatment+'.'+tag]['bounds']
            require(np.allclose(report['mean'],expected,rtol=0,atol=1e-12),'release disagreement')
            out[treatment][tag]=report
    return out

def run(root):
    base=root/'hetero_extension';roster=json.loads((base/'roster.json').read_bytes())
    from readout_link import nouns,study
    links=defaultdict(dict);names={}
    out={}
    for j in roster['jobs']:
        m,e,name,stage,ch=(j[k] for k in ['model','effort','name','stage','channel'])
        if ch=='diagnostic' or stage not in ('pilot','core8','fixed8','to24'):continue
        prefix=base/'scientific'/m/e
        report=prefix/(name+'.summary.json')
        if not report.exists():continue
        source=base/'manifests'/(name+'.jsonl')
        require(hashlib.sha256(source.read_bytes()).hexdigest()==j['digest'],'roster hash')
        rows=read_lines(source);obs=json.loads((prefix/(name+'.observations.json')).read_bytes())
        x={};summary=json.loads(report.read_bytes())
        if ch=='score':x['raw_score_check']=validate_score(root,rows,obs,m,name)
        else:
            require(obs['model']==m and obs['effort']==e and obs['readout']==ch,'projection identity')
            require(summary['model']==m and summary['effort']==e,'summary identity')
            obs=obs['panels'][name]
            require(len(obs)==len(rows) and all(type(x) is int and x in (-3,-2,-1,0,1) for x in obs),'binary roster')
        if stage!='pilot':
            pilot=json.loads((prefix/(f'hetero_{ch}_pilot.summary.json')).read_bytes())
            require(pilot['gate']['score' if ch=='score' else 'behavior'],'ineligible series')
        if ch=='score' and stage in ('core8','to24'):
            import ordering
            x['paired_scores']=ordering.run(obs)
        if stage=='fixed8':x['equal_posterior']=invariance(rows,obs,ch=='score')
        if stage=='fixed8' and ch in ('decision','prediction'):
            for row in rows:
                pair=nouns(row)
                if pair is not None:
                    if row['family'] in names and names[row['family']]!=pair:raise ValueError('family nouns')
                    names[row['family']]=pair
            for cell,group in x['equal_posterior'].items():
                if 'by_family' in group:links[m+'/'+e+'/'+cell][ch]=group['by_family']
        if ch!='score' and stage=='core8':
            from core_routes import measures
            x['paired_core']=binary_core(rows,obs,summary)
            x['equal_posterior_core']=measures(rows,obs,digest_interval)
        if x:out['/'.join([m,e,name])]=x
    independent=study(links,names)
    if independent:out['matched_readouts']={'prediction_to_choice':independent}
    return out
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('audit.py CAMPAIGN_ROOT OUTPUT_JSON')
    from tempfile import NamedTemporaryFile
    result=run(Path(sys.argv[1]));dst=Path(sys.argv[2])
    with NamedTemporaryFile('w',dir=dst.parent,delete=False) as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    Path(f.name).replace(dst)
