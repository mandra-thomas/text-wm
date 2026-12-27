"""Replay the sealed card and instruction comparison. Export aggregate results only."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
from worker import ROOT, MODELS, digest, file_hash, read_rows

def load(p):
    return json.loads(p.read_bytes())

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def check_snapshot():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        require(h==file_hash(ROOT/name),'Snapshot checksum failure')

def read_results(tag,out,job):
    check_snapshot()
    cfg=load(out/'config.json')
    binding=digest(cfg)
    require(cfg['checkpoint']==list(MODELS[tag]) and cfg['model']==tag and cfg['snapshot']==file_hash(ROOT/'SHA256SUMS'),'Wrong checkpoint or snapshot')
    journal=out/'card.jsonl'
    proof=dict(rows=1536,manifest=file_hash(ROOT/'card.jsonl.gz'),sha256=file_hash(journal))
    require(load(out/'DONE.json')==dict(job=job,binding=binding,panels={'card':proof}),'Completion mismatch')
    require(load(out/'card.done.json')==dict(binding=binding,**proof),'Panel receipt mismatch')
    refs={r['id']:r['scores'][tag] for r in read_rows('baseline')}
    def verify_admission(j):
        gate=load(out/('smoke-'+j+'.json'))
        cap=load(out/('card-admission-'+j+'.json'))
        require(gate['binding']==cap['binding']==binding and gate['passed'] and cap['passed'],'Admission failed')
        require(len(gate['checks'])==12 and {r['id'] for r in gate['checks']}==set(refs),'Anchor coverage')
        for c in gate['checks']:
            ref=refs[c['id']]
            require(c['token_count_ok'] and c['token_hash']==ref['token_hash'] and c['candidate_ids']==ref['candidate_ids'],'Anchor identity')
            require(max(c['difference'],c['repeat_difference'],c['logprob_difference'],abs(c['observed']-ref['score']))<=.01,'Anchor drift')
        require(cap['forecast_seconds']<cap['remaining_seconds'] or cap['resume_from']==1536,'Capacity')
    checked=set()
    rows=read_rows('card')
    vals={}
    candidates=next(iter(refs.values()))['candidate_ids']
    with journal.open() as records:
        for row,line in zip(rows,records,strict=True):
            rec=json.loads(line)
            v=rec['value']
            require(v['job'].isdigit(),'Invalid journal job')
            if v['job'] not in checked:
                verify_admission(v['job'])
                checked.add(v['job'])
            require(rec['sha256']==digest(v) and v['binding']==binding and v['row_hash']==digest(row) and v['id']==row['id'],'Input or row mismatch')
            require(v['candidate_ids']==candidates and v['model']==tag and v['revision']==MODELS[tag][1],'Scorer mismatch')
            require(math.isfinite(v['score']) and round(round(v['logprobs'][0],6)-round(v['logprobs'][1],6),6)==v['score'],'Invalid score')
            vals[row['id']]=v['score']
    if job not in checked:
        verify_admission(job)
    return rows,vals

def compare(tag,rows,values,paired):
    require(len(rows)==len(values)==1536 and len(paired)==768,'Incomplete panel')
    families=sorted({r['family'] for r in rows})
    blocks={r['family']:r['block'] for r in rows}
    require(len(families)==32 and set(blocks.values())==set(range(8)),'Unexpected family or code blocks')
    index=np.asarray([[i for i,f in enumerate(families) if blocks[f]==b] for b in range(8)])
    require(index.shape==(8,4),'Unbalanced code blocks')
    draws=np.random.default_rng(271230).integers(8,size=(10000,8))
    def estimate(x):
        a=np.asarray(x,dtype=float)
        block_means=a[index].mean(axis=1)
        return {'mean':float(a.mean()),'block_interval':np.quantile(block_means[draws].mean(axis=1),[.025,.975]).tolist()}
    keys=('family','first','rule','cue','pol','block')
    def key(r):
        return tuple(r[k] for k in keys)
    panels={'instruction':{key(r):round(r['scores'][tag]*1e6) for r in paired.values()},'matched':{},'historical':{}}
    for row in rows:
        require(key(row)==key(paired[row['parent']]),'Instruction alignment')
        panels[row['variant']][key(row)]=round(values[row['id']]*1e6)
    groups={}; stats={}
    for arm,lookup in panels.items():
        require(len(lookup)==768,'Duplicate or missing factor cell')
        def gap(f,first,rule):
            def odds(c,p):
                return lookup[f,first,rule,c,p,blocks[f]]
            return odds('A','s')-odds('A','f')-odds('B','s')+odds('B','f')
        raw=np.array([[[gap(f,o,r) for r in (18,10,2)] for o in 'AB'] for f in families],dtype=np.int64)
        first,second=raw[:,0],raw[:,1]
        stats[arm]={}
        for order,x,scale in [('first',first,2e6),('second',second,2e6),('average',first+second,4e6)]:
            both=(x[:,0]>0)&(x[:,2]<0)
            groups[arm,order]=both
            stats[arm][order]=dict(joint=int(both.sum()),fraction=estimate(both),
                favorable_correct=int((x[:,0]>0).sum()),reversed_correct=int((x[:,2]<0).sum()),
                ties=[int(n) for n in (x==0).sum(axis=0)],gap_nats=[estimate(z/scale) for z in x.T])
        stats[arm]['positional_component_nats']=[estimate(z/4e6) for z in (first-second).T]
    def difference(x,y):
        a,b=groups[x],groups[y]
        return dict(left_only=int((a&~b).sum()),right_only=int((b&~a).sum()),both=int((a&b).sum()),neither=int((~a&~b).sum()),fraction_difference=estimate(a.astype(int)-b.astype(int)))
    comparisons={}
    for arm in ('historical','matched','instruction'):
        for fixed in ('first','second'):
            comparisons[arm+'_average_minus_'+fixed]=difference((arm,'average'),(arm,fixed))
    for left,right in [('matched','instruction'),('historical','instruction'),('matched','historical')]:
        comparisons[left+'_minus_'+right]=difference((left,'average'),(right,'average'))
    return dict(checkpoint=MODELS[tag],families=32,code_blocks=8,rule_order=['favorable','random','reversed'],results=stats,comparisons=comparisons)

def report(metrics):
    out=['# Wall-card order averaging on '+metrics['checkpoint'][0],'',
         'A family counts as correct when its target-linked cue scores higher under favorable assignment and lower under reversed assignment. Strict ties count as incorrect. Each count is out of 32 matched houses.','',
         '| Representation | Target code first | Target code second | Averaged | Favorable after averaging | Reversed after averaging |',
         '|---|---:|---:|---:|---:|---:|']
    for name,label in [('historical','Original wall-card wording'),('matched','Wall card with matched dictionary'),('instruction','Assigned pickup instruction')]:
        r=metrics['results'][name]
        out.append(f"| {label} | {r['first']['joint']} | {r['second']['joint']} | {r['average']['joint']} | {r['average']['favorable_correct']} | {r['average']['reversed_correct']} |")
    c=metrics['comparisons']['matched_minus_instruction']
    out.extend(['',f"After averaging, {c['left_only']} families passed only with the dictionary-matched wall card, {c['right_only']} only with the pickup instruction, {c['both']} with both and {c['neither']} with neither.",
        '', 'The first wall card reproduces the original count prose on fresh examples. The second preserves the instruction dictionary and occupied/empty wording. The cue wording, goal and assignment description also differ from the pickup instruction. Intervals in metrics.json resample eight whole code-pair blocks.'])
    return '\n'.join(out)+'\n'

def release(tag,out,job,dest):
    rows,values=read_results(tag,out,job)
    metrics=compare(tag,rows,values,load(ROOT/'paired.json'))
    files={'metrics.json':json.dumps(metrics,indent=2,sort_keys=True,allow_nan=False)+'\n','REPORT.md':report(metrics)}
    files['SHA256SUMS']=''.join(hashlib.sha256(s.encode()).hexdigest()+'  '+name+'\n' for name,s in sorted(files.items()))
    dest.mkdir(parents=True,exist_ok=True)
    for name,body in files.items():
        p=dest/name
        require(not p.exists() or p.read_text()==body,'Conflicting release')
        p.write_text(body)

if __name__=='__main__':
    tag,out,job,dest=sys.argv[1:]
    release(tag,Path(out),job,Path(dest))
