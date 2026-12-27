"""Frozen stimuli, answer extraction and matched statistical estimands."""
import gzip,hashlib,json,math,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
LIMIT={'gemma':{'validation':4,'evaluation':7},'qwen':{'validation':3,'evaluation':5}}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def items(stage):return list(map(json.loads,gzip.open(ROOT/(stage+'.jsonl.gz'),'rt')))
def visible(tag,body,thinking):
    if thinking:
        close='<channel|>' if tag=='gemma' else '</think>'
        if body.count(close)!=1:return None
        hidden,body=body.split(close)
        if not hidden.strip() or '<think>' in hidden:return None
        if tag=='gemma' and (not hidden.startswith('<|channel>thought\n') or hidden.count('<|channel>')!=1):return None
    if any(mark in body for mark in ('<|channel>','<channel|>','<think>','</think>','<|think|>')):return None
    return body.strip()
def extract(text):
    if not text:return ''
    s=text.lower().replace('*','').replace('`','').strip()
    # Only a marked final declaration can supersede a conflicting earlier mention.
    last=re.search(r'(?:^|\b)(?:final answer|answer)\s*[:=]\s*(yes|no)[.!\s]*$',s)
    if last:return last[1].title()
    tokens=set(re.findall(r'\b(?:yes|no)\b',s))
    if len(tokens)!=1:return ''
    boundary=re.search(r'(?:^|\n)\s*(yes|no)[.!\s]*$',s)
    first=re.match(r'^(yes|no)(?:[.!,:]|$)',s)
    answer=boundary or first
    if answer:return answer[1].title()
    return ''
def summarize(rows,semantic):
    groups={}
    for r in rows:
        k=r['family'],r['arm'],r['law'],r['named'],r['thinking']
        if k in groups:raise ValueError('Duplicate matched item')
        ans=r['answer'] if r['valid'] else (r['semantic'] if semantic else '')
        if r['truncated']:ans=''
        correct=ans==r['choices'][r['expected']]
        groups[k]=(int(correct),int(correct or not ans),int(bool(ans)),r['truncated'],r['tokens'],r['seconds'])
    fs=sorted({k[0] for k in groups})
    assert len(groups)==len(fs)*24
    draws=np.random.default_rng(271227).integers(len(fs),size=(10000,len(fs)))
    def interval(x):
        x=np.array(x)
        return dict(bounds=x.mean(axis=0).tolist(),outer=[float(np.quantile(x[draws,0].mean(axis=1),.025)),float(np.quantile(x[draws,1].mean(axis=1),.975))])
    out={}
    for arm,arms in [('primary',['name','code']),('name',['name']),('code',['code']),('posterior',['posterior'])]:
        bymode={}; entry={}
        for mode in (False,True):
            v=np.asarray([[[groups[f,a,q,n,mode] for q in (10,90) for n in (False,True)] for a in arms] for f in fs])
            bounds=v[:,:,:,:2].mean(axis=(1,2));bymode[mode]=bounds
            n=int(v[:,:,:,0].size);valid=int(v[:,:,:,2].sum());correct=int(v[:,:,:,0].sum())
            entry['on' if mode else 'off']=dict(n=n,correct=correct,valid=valid,invalid=n-valid,accuracy_valid=correct/valid if valid else None,accuracy=interval(bounds),truncated=int(v[:,:,:,3].sum()),tokens=int(v[:,:,:,4].sum()),seconds=float(v[:,:,:,5].sum()),all_four_family_arm_units=len(fs)*len(arms),all_four_bounds=np.min(v[:,:,:,:2],axis=2).sum(axis=(0,1)).astype(int).tolist(),by_law={str(q):interval(v[:,:,i*2:i*2+2,:2].mean(axis=(1,2))) for i,q in enumerate((10,90))})
        entry['paired_on_minus_off']=interval(bymode[True]-bymode[False][:,::-1])
        out[arm]=entry
    return out
