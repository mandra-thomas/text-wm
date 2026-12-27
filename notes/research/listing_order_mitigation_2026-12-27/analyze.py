"""Recompute order averaging and matched maintenance endpoints from verified receipts."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def threshold(x,y):
    # Strictly greater than cutoff. Start from always pass, then add tied scores together.
    vals, idx = np.unique(-x, return_inverse=True)
    gain=np.r_[0,np.cumsum(np.bincount(idx,weights=np.rint(100*(y-.5))))]
    k=int(np.argmax(gain))  # most conservative maximizing decision on the training sample
    return np.inf if k==0 else np.nextafter(-vals[k-1],-np.inf)

def decision(x,y,groups):
    def evaluate(x,y,t):
        return float(np.where(x>t,y,.5).mean())
    held=np.empty_like(y)
    for group in np.unique(groups):
        use=groups!=group
        t=threshold(x[use],y[use])
        held[~use]=np.where(x[~use]>t,y[~use],.5)
    return dict(zero=evaluate(x,y,0),ceiling=evaluate(x,y,threshold(x,y)),held=float(held.mean()))

def listing(root,model):
    p=root/'results'/model
    seal=read(p/'DONE.json')
    assert read(p/'verified.json')['verified_receipts']==seal['receipts']
    assert digest(p/'results.json')==seal['results_sha256'] and digest(p/'receipts.jsonl')==seal['journal_sha256']
    rows={r['id']:r['score'] for line in (p/'receipts.jsonl').open() for r in json.loads(line)['rows'] if r['split'] in ('practice','evaluation')}
    raw=gzip.decompress((root/'snapshot/prompts.jsonl.gz').read_bytes())
    assert sha256(raw).hexdigest()=='bcbd74c52d88a479a4973df6747b188894f5c9d1ef573a797bbbd2672adafc38'
    scores=defaultdict(dict)
    practice=defaultdict(dict)
    for r in map(json.loads,raw.splitlines()):
        if r['id'] in rows and r['split']=='practice' and r['h']=='H0' and r.get('a')==15 and r['pol'] in ('s','f'):
            practice[r['arm']+'/'+r['template']][r['family'],r['first'],r['c'],r['pol']]=rows[r['id']]
        if r['id'] in rows and r['split']=='evaluation' and r['arm']!='neutral' and r['pol'] in ('s','f') and r['a'] in (2,18):
            scores[r['arm']+'/'+r['template']][r['family'],r['first'],r['a'],r['c'],r['pol']]=rows[r['id']]
    out={}
    for key,c in read(p/'results.json').items():
        if 'families' not in c:
            out[key]=dict(status=c['status']);continue
        fam=sorted(c['families']);blocks=np.array([c['families'][f]['block'] for f in fam]); res={}
        for mode in ('paired','success','failure'):
            vals=scores[key]
            def value(f,o,a,s):
                pos,neg=vals[f,o,a,s,'s'],-vals[f,o,a,s,'f']
                return {'paired':(pos+neg)/2,'success':pos,'failure':neg}[mode]
            x=np.array([[[[value(f,o,a,s) for s in 'AB'] for a in (18,2)] for o in 'AB'] for f in fam])
            gap=x[:,:,:,0]-x[:,:,:,1]
            for i,f in enumerate(fam):
                for j,o in enumerate('AB'):
                    for k,a in enumerate((18,2)):
                        assert abs(gap[i,j,k]-c['families'][f][mode][f'{o}{a}_gap'])<1e-9
            s=gap.mean(axis=1); pos=(gap[:,0]-gap[:,1])/2
            pr=practice[key]
            pf=sorted({k[0] for k in pr})
            assert len(pf)==12 and set(pf).isdisjoint(fam)
            def pv(f,o,cue):
                v,w=pr[f,o,cue,'s'],-pr[f,o,cue,'f']
                return {'paired':(v+w)/2,'success':v,'failure':w}[mode]
            px=np.array([[[pv(f,o,cue) for cue in 'AB'] for o in 'AB'] for f in pf])
            truth=np.broadcast_to([[.9,.1],[.1,.9]],(len(fam),2,2))
            policies={}
            for label,z in [('first',x[:,0]),('second',x[:,1]),('average',x.mean(axis=1))]:
                policies[label]={}
                train={'first':px[:,0],'second':px[:,1],'average':px.mean(axis=1)}[label]
                # Training uses only the old practice 75/25 law. Optimize with equal cue weights.
                t=threshold(train.flatten(),np.tile([.75,.25],len(pf)))
                for rule,ix in [('favorable',[0]),('reversed',[1]),('shared',[0,1])]:
                    v=z[:,ix,:]; y=truth[:,ix,:]
                    policies[label][rule]=decision(v.flatten(),y.flatten(),np.repeat(blocks,2*len(ix)))
                    policies[label][rule]["practice_transfer"]=float(np.where(v>t,y,.5).mean())
            res[mode]=dict(fav=int(sum(s[:,0]>0)),rev=int(sum(s[:,1]<0)),both=int(sum((s[:,0]>0)&(s[:,1]<0))),ties=(s==0).sum(axis=0).tolist(),S=s.mean(axis=0).tolist(),P=pos.mean(axis=0).tolist(),original_both=[int(sum((g[:,0]>0)&(g[:,1]<0))) for g in [gap[:,0],gap[:,1]]],policies=policies,families={f:dict(S=s[i].tolist(),P=pos[i].tolist()) for i,f in enumerate(fam)})
        out[key]=dict(readouts=res,interpretation_pass=c['interpretation_pass'])
    return out

def maintenance(root,model):
    p=root/model/'b/evaluation'
    assert digest(p/'report.json')==read(p/'replayed.json')['report_sha256']
    data=read(p/'report.json'); assert digest(p/'receipts.jsonl')==data['receipt_sha256']==read(p/'verified.json')['sha256']
    cells=defaultdict(dict)
    for v in data['analysis']['family_values']:
        fmt,event,rule=v['cell'].split('/')
        cells[fmt][v['family'],event,rule]=v['gap']
    out={}
    for fmt,rows in cells.items():
        fam=sorted({k[0] for k in rows});assert len(fam)==32
        signs={f:{rule:[int(np.sign(rows[f,e,rule])) for e in ('state','test')] for rule in ('favorable','random','reversed')} for f in fam}
        counts=Counter()
        for f in fam:
            a,b=[signs[f]['favorable'][i]>0 and signs[f]['reversed'][i]<0 for i in (0,1)]
            counts[int(a),int(b)]+=1
        out[fmt]=dict(both_rules=[counts[k] for k in ((1,1),(1,0),(0,1),(0,0))],signed_by_machine=signs,by_rule={r:dict(Counter(','.join(map(str,v[r])) for v in signs.values())) for r in ('favorable','random','reversed')})
    return out

if __name__=='__main__':
    root=Path(sys.argv[1]); result={m:dict(listing=listing(root/'listing_order_22j_execution',m),maintenance=maintenance(root/'final_agenda_futurama_2026-12-26/retrieved',m)) for m in ('gemma','qwen')}
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
