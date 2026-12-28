"""Verify all four wording and dictionary cells and replay the paired comparisons. Export aggregate results only."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
from itertools import product
HERE = Path(__file__).resolve().parent
if not (HERE/'worker.py').exists():
    sys.path.insert(0,str(HERE.parent/'snapshot'))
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
        require(len(gate['checks'])==len(refs)==24 and {r['id'] for r in gate['checks']}==set(refs),'Anchor coverage')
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

ARMS = ('original_without', 'original_with', 'revised_without', 'revised_with')
ORDERS = ('first','second','average')
CONTRASTS = {
    'dictionary_original': (-1, 1, 0, 0),
    'dictionary_revised': (0, 0, -1, 1),
    'wording_without': (-1, 0, 1, 0),
    'wording_with': (0, -1, 0, 1),
    'dictionary_by_wording': (1, -1, -1, 1),
}

def panel_data(tag,rows,scores,paired):
    require(len(rows)==len(scores)==len(paired)==1536,'Incomplete panel')
    require(set(scores)=={r['id'] for r in rows},'Unmatched new cells')
    keys=('family','first','rule','cue','pol')
    panels={a:{} for a in ARMS}
    blocks={}
    def add(r,score,new):
        require(type(r['dictionary']) is bool and r['wording'] in ('original','revised'),'Bad condition')
        require((r['wording']=='original')==r['dictionary'] if new else (r['wording']=='revised')==r['dictionary'],'Wrong provenance')
        arm=r['wording']+('_with' if r['dictionary'] else '_without')
        key=tuple(r[k] for k in keys)
        require(key not in panels[arm] and math.isfinite(score),'Duplicate or nonfinite cell')
        require(blocks.setdefault(key[0],r['block'])==r['block'],'Inconsistent code block')
        panels[arm][key]=round(1e6*score)
    for r in paired.values():
        add(r,r['scores'][tag],False)
    for r in rows:
        source=paired[r['source_id']]
        require(all(source[k]==r[k] for k in (*keys,'parent','block','wording')),'Conditions unpaired')
        add(r,scores[r['id']],True)
    expected=set(product(blocks,'AB',(18,10,2),'AB','sf'))
    require(len(blocks)==32 and all(set(p)==expected for p in panels.values()),'Factor grid differs')
    families=sorted(blocks)
    index=np.asarray([[i for i,f in enumerate(families) if blocks[f]==b] for b in range(8)])
    require(index.shape==(8,4),'Unbalanced code blocks')
    def gap(p,f,o,r):
        return p[f,o,r,'A','s']-p[f,o,r,'A','f']-p[f,o,r,'B','s']+p[f,o,r,'B','f']
    return index,{a:np.array([[[gap(p,f,o,r) for r in (18,10,2)] for o in 'AB'] for f in families],
                             dtype=np.int64) for a,p in panels.items()}

def components(gaps,scale):
    fav,null,rev=gaps.T
    return dict(favorable_gap=fav/scale,random_gap=null/scale,reversed_gap=rev/scale,
                favorable_minus_random=(fav-null)/scale,random_minus_reversed=(null-rev)/scale,
                asymmetry=(fav+rev-2*null)/scale,rule_response=(fav-rev)/scale,
                favorable_correct=(fav>0).astype(int),reversed_correct=(rev<0).astype(int),
                jointly_correct=((fav>0)&(rev<0)).astype(int),
                both_shifts_positive=((fav>null)&(null>rev)).astype(int))

def compare(tag,rows,values,paired):
    index,arms=panel_data(tag,rows,values,paired)
    draws=np.random.default_rng(281228).integers(8,size=(10000,8))
    def estimate(values):
        samples=np.asarray(values,dtype=float)[index].mean(axis=1)
        interval=np.quantile(samples[draws].mean(axis=1),[.025,.975])
        return dict(mean=float(samples.mean()),block_interval=interval.tolist())
    summaries={}
    observations={}
    for arm,raw in arms.items():
        first,second=raw[:,0],raw[:,1]
        item=summaries[arm]={}
        observations[arm]={}
        for order,x,scale in [('first',first,2e6),('second',second,2e6),('average',first+second,4e6)]:
            stats=components(x,scale)
            observations[arm][order]=stats
            item[order]={k:estimate(v) for k,v in stats.items()}
            item[order]['joint_count']=int(stats['jointly_correct'].sum())
            item[order]['ties']=(x==0).sum(axis=0).tolist()
            item[order]['target_preferred']=(x>0).sum(axis=0).tolist()
            item[order]['alternative_preferred']=(x<0).sum(axis=0).tolist()
        pos={r:v/4e6 for r,v in zip(('favorable','random','reversed'),(first-second).T)}
        observations[arm]['position']=pos
        item['position']={k:estimate(v) for k,v in pos.items()}
    effects={}
    for label,weights in CONTRASTS.items():
        entry=effects[label]={}
        for order in (*ORDERS,'position'):
            included=[(w,observations[a][order]) for a,w in zip(ARMS,weights) if w]
            entry[order]={metric:estimate(sum(w*data[metric] for w,data in included))
                          for metric in included[0][1]}
            if len(included)==2 and order!='position':
                minus,plus=(data['jointly_correct'].astype(bool) for _,data in sorted(included,key=lambda pair:pair[0]))
                entry[order]['joint_pairs']=dict(gained=int((plus&~minus).sum()),lost=int((minus&~plus).sum()),
                    both=int((minus&plus).sum()),neither=int((~minus&~plus).sum()))
    return dict(checkpoint=MODELS[tag],families=32,blocks=8,rule_order=['favorable','random','reversed'],
                paired_bootstrap=dict(seed=281228,draws=10000),cells=summaries,effects=effects)

def report(metrics):
    lines=['# Dictionary and wording effects on '+metrics['checkpoint'][0],'',
        'Each row covers the same 32 houses. Correct ordering requires a positive target-code advantage under favorable assignment and a negative advantage under reversal. Both fixed orders and the average use strict signs. Ties fail the ordering test.','',
        '| Wording | Object dictionary | Correct with target first | Correct with target second | Correct after averaging |',
        '|---|---|---:|---:|---:|']
    titles=['Original | Absent','Original | Present','Revised | Absent','Revised | Present']
    for a,name in zip(ARMS,titles):
        lines.append('| '+name+' | '+' | '.join(str(metrics['cells'][a][o]['joint_count']) for o in ORDERS)+' |')
    lines+=['','## Target-code advantage after averaging listing orders','',
        'The random assignment carries no evidence about occupancy. Its gap measures residual preference for the target-linked code. The two shifts measure how the gap moves away from that reference in each informative direction. Asymmetry is the favorable shift minus the reversal shift. Values are means in nats.','',
        '| Wording | Dictionary | Favorable | Random | Reversed | Favorable minus random | Random minus reversed | Asymmetry |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    keys=['favorable_gap','random_gap','reversed_gap','favorable_minus_random','random_minus_reversed','asymmetry']
    for a,name in zip(ARMS,titles):
        stats=metrics['cells'][a]['average']
        lines.append('| '+name+' | '+' | '.join(f"{stats[k]['mean']:.3f}" for k in keys)+' |')
    lines+=['','## Paired effects after averaging','',
        'Dictionary effects compare presence with absence. Wording effects compare revised with original. The interaction subtracts the original-wording dictionary effect from the revised-wording dictionary effect. Intervals are pointwise 95% paired bootstrap intervals over the eight code-pair blocks.','',
        '| Contrast | Joint ordering change, percentage points | Change in random gap, nats | Change in asymmetry, nats |',
        '|---|---:|---:|---:|']
    labels=['Add dictionary, original wording','Add dictionary, revised wording','Revise wording, no dictionary','Revise wording, dictionary present','Interaction']
    for k,label in zip(CONTRASTS,labels):
        row=metrics['effects'][k]['average']
        def fmt(field,factor=1):
            m=row[field]
            lo,hi=m['block_interval']
            return f"{factor*m['mean']:.3f} [{factor*lo:.3f}, {factor*hi:.3f}]"
        lines.append(f"| {label} | {fmt('jointly_correct',100)} | {fmt('random_gap')} | {fmt('asymmetry')} |")
    lines+=['','The original wording without a dictionary and the revised wording with a dictionary were previously observed. The other two combinations were newly scored on the same houses. Dictionary insertion adds object names, a mapping and prompt length. The wording change combines the occupied-state description, formatting and the sentence about box labels. Effects apply to these specific manipulations and code pairs. This is a follow-up chosen after seeing the earlier two cells.']
    return '\n'.join(lines)+'\n'

def release(tag,out,job,dest):
    rows,values=read_results(tag,out,job)
    metrics=compare(tag,rows,values,load(ROOT/'paired.json'))
    files={'metrics.json':json.dumps(metrics,indent=2,sort_keys=True,allow_nan=False)+'\n','REPORT.md':report(metrics)}
    files['SHA256SUMS']=''.join(hashlib.sha256(s.encode()).hexdigest()+'  '+n+'\n' for n,s in sorted(files.items()))
    dest.mkdir(parents=True,exist_ok=True)
    for name,body in files.items():
        p=dest/name
        require(not p.exists() or p.read_text()==body,'Conflicting release')
        p.write_text(body)

if __name__=='__main__':
    tag,out,job,dest=sys.argv[1:]
    release(tag,Path(out),job,Path(dest))
