"""Replay singleton padding measurements against archived study inputs."""
from collections import defaultdict, Counter
from pathlib import Path
from itertools import combinations
from statistics import median, mean
import csv, gzip, json, hashlib, sys, subprocess

tag='gemma4-31b-it'
out=Path(__file__).resolve().parent
inputs=json.loads(Path(sys.argv[1]).read_bytes())
studies=inputs["studies"]
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
def load(f):return json.loads(f.read_bytes())
def verify(folder):
    data={}
    path=folder/'receipts.jsonl'
    for line in path.read_bytes().splitlines():
        entry=json.loads(line)
        d=entry['d']
        assert entry['sha']==sha(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode())
        assert d['id'] not in data
        data[d['id']]=d
    if (folder/'DONE.json').exists():
        end=load(folder/'DONE.json')
        if 'sha256' in end: assert end['sha256']==sha(path.read_bytes())
    return data
def manifest(src):
    f=src/'manifest.jsonl.gz'
    if f.exists():
        with gzip.open(f) as stream:
            for line in stream:yield json.loads(line)
    else:
        script="from panel import panel; import json; print(json.dumps([r for r in panel() if r['split']=='technical']))"
        yield from json.loads(subprocess.check_output([sys.executable,'-B','-c',script],cwd=src))

def sign(v):return int(v>0)-int(v<0)
def measurement(row,x,y):
    return dict(row,single=x,padded=y,delta=y-x,abs_delta=abs(y-x),margin=abs(x),
                strict_reversal=x*y<0,sign_change=sign(x)!=sign(y),tie_change=(x==0)!=(y==0))
def summarize(rows):
    if not rows:return {'n':0}
    return dict(n=len(rows),median_abs=median(x['abs_delta'] for x in rows),max_abs=max(x['abs_delta'] for x in rows),
                mean_shift=mean(x['delta'] for x in rows),min_margin=min(x['margin'] for x in rows),
                sign_changes=sum(x['sign_change'] for x in rows),strict_reversals=sum(x['strict_reversal'] for x in rows),
                tie_changes=sum(x['tie_change'] for x in rows))
def export(name,rows):
    with (out/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

all_gaps=[];scores=[];interactions=[];exposure=[];summary={}
def analyze(name,src,folder):
    identity=load(folder/'identity.json')
    assert identity['seal']==sha((src/'FREEZE.sha256').read_bytes())
    for l in (src/'FREEZE.sha256').read_text().splitlines():
        digest,relative=l.split('  ')
        assert sha((src/relative).read_bytes())==digest,relative
    obs=verify(folder)
    if name=='symmetric':
        copy=verify(Path(inputs["symmetric_second_site"]))
        assert set(obs)==set(copy)
        assert all(obs[k][v]==copy[k][v] for k in obs for v in ['s','pad','repeat'])
    technical=load(folder/'technical.json')
    gate=load(folder/'gates.json') if name=='cards' else {}
    pairs=defaultdict(dict)
    local=[];unscored=0;technical_ids=set();held=defaultdict(dict)
    for r in manifest(src):
        if r['split']=='evaluation' and name=='cards' and r['arm'] in ('code','name') and r['h']=='H0' and (r['a'],r['b']) in [(18,2),(10,10),(2,18)] and gate[r['arm']+'/'+r['template']]['pass']:
            key=(r['arm'],r['template'],r['family'],r['a'])
            held[key][r['c'],r['pol']]=obs[r['id']]['s']
        if r['split']!='technical': continue
        technical_ids.add(r['id'])
        d=obs[r['id']]
        if 's' not in d:
            assert r['track']=='reply'
            unscored+=1
            continue
        assert d['repeat']==d['s']==d['logits'][0]-d['logits'][1]
        family=r['family'];track=r.get('track','action');template=r.get('template','original')
        arm=r.get('arm',r.get('t','base'));history=r.get('h','H0')
        rate=r.get('l',r.get('a',r.get('rate','')))
        cue=r.get('c',r.get('cue'))
        if name=='symmetric':cue='AB'[cue]
        key=(family,track,template,arm,history,rate)
        cols=dict(study=name,family=family,track=track,description=template,arm=arm,history=history,rate=rate)
        local.append(measurement(dict(cols,pol=r['pol'],cue=cue,id=r['id']),d['s'],d['pad']))
        if name=='history' or cue=='-':continue
        assert (cue,r['pol']) not in pairs[key]
        pairs[key][cue,r['pol']]=d
    assert technical_ids=={k for k,d in obs.items() if 'pad' in d or 's' not in d}
    assert max(x['abs_delta'] for x in local)==technical['pad_max']
    assert sum(x['sign_change'] and abs(x['single'])>.5 for x in local)==technical['flips']
    scores.extend(local)
    gaps=[]
    for (family,track,template,arm,history,rate),cells in pairs.items():
        cols=dict(study=name,family=family,track=track,description=template,arm=arm,history=history,rate=rate)
        if track in ('display','law'):
            assert set(cells)=={('A','s'),('B','s')}
            dx=[cells['A','s'][f]-cells['B','s'][f] for f in ('s','pad')]
            gaps.append(measurement(dict(cols,readout='comprehension'),*dx))
            continue
        assert len(cells)==4
        success=[cells['A','s'][f]-cells['B','s'][f] for f in ('s','pad')]
        failure=[cells['B','f'][f]-cells['A','f'][f] for f in ('s','pad')]
        for label,values in [('success',success),('inverted_failure',failure),('paired',[(a+b)/2 for a,b in zip(success,failure)])]:
            gaps.append(measurement(dict(cols,readout=label),*values))
    all_gaps.extend(gaps)
    paired=[g for g in gaps if g['readout']=='paired']
    comparisons=[]
    dims=['track','description','arm','history','rate']
    for left,right in combinations(paired,2):
        if left['family']!=right['family']:continue
        changes=[k for k in dims if left[k]!=right[k]]
        if len(changes)!=1:continue
        k=changes[0]
        common={c:left[c] if c!=k else '' for c in dims}
        cmp=dict(study=name,family=left['family'],dimension=k,first=left[k],second=right[k],**common)
        comparisons.append(measurement(cmp,left['single']-right['single'],left['padded']-right['padded']))
    interactions.extend(comparisons)
    result=dict(frozen_technical=technical,receipt_sha256=sha((folder/'receipts.jsonl').read_bytes()),n_unscored=unscored,
                n_technical=len(technical_ids),n_technical_families=len({r['family'] for r in local}),
                raw=summarize(local),by_readout={q:summarize([g for g in gaps if g['readout']==q]) for q in ('success','inverted_failure','paired','comprehension')},paired_by_history={h:summarize([g for g in paired if g['history']==h]) for h in sorted(set(g['history'] for g in paired))},
                single_factor_pairwise_differences={k:summarize([g for g in comparisons if g['dimension']==k]) for k in dims})
    if name=='cards':
        stress=max(g['abs_delta'] for g in paired)
        groups=defaultdict(list)
        for (arm,template,family,rate),cells in sorted(held.items()):
            gap=(cells['A','s']-cells['A','f']-cells['B','s']+cells['B','f'])/2
            groups[arm,template,rate].append(gap)
        for (arm,template,rate),ds in sorted(groups.items()):
            assert len(ds)==32
            exposure.append(dict(arm=arm,description=template,rate=rate,n=len(ds),minimum_absolute=min(map(abs,ds)),mean=mean(ds),mean_absolute=mean(map(abs,ds)),ties=ds.count(0),within_technical_max=sum(abs(d)<=stress for d in ds),stress_nats=stress,interpretation_pass=gate[arm+'/'+template]['interpretation_pass']))
    return result
for n,(source,receipts) in studies.items():
    summary[n]=analyze(n,Path(source),Path(receipts))
    print(n,summary[n]['by_readout']['paired'],summary[n]['paired_by_history'])
export('contrasts.csv',all_gaps)
export('measurements.csv',scores)
export('differences.csv',interactions)
export('exposure.csv',exposure)
(out/'audit.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
