"""Recompute matched behavioral responses to cue, law and history on completed eight-family panels."""
import argparse
from collections import defaultdict
from itertools import product
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

@lru_cache(None)
def resamples(n):
    return np.random.default_rng(25122026).integers(0,n,(5000,n))

def describe(rows):
    x=np.array([rows[f] for f in sorted(rows)])
    if len(x)!=8:raise ValueError('Incomplete family roster')
    bounds=x.mean(axis=0)
    boot=np.sort(x[resamples(len(x))].mean(axis=1),axis=0)
    return dict(n=len(x),identified=int(sum(x[:,0]==x[:,1])),bounds=bounds.tolist(),outer95=[boot[124,0],boot[4875,1]])

def difference(a,b):return a[0]-b[1],a[1]-b[0]
def delta(a,b):
    if set(a)!=set(b):raise ValueError('Family pairing changed')
    return {f:difference(a[f],b[f]) for f in a}

def run(folder):
    read=lambda f:json.loads((folder/f).read_bytes())
    matrix=read('matrix.json')
    design=json.loads(gzip.decompress((folder/'scientific_design.json.gz').read_bytes()))
    cells=defaultdict(dict);seen=defaultdict(set)
    covered={(m,e,s) for provider in matrix.values() for m,model in provider["models"].items() for e,r in model["efforts"].items() for s,p in r["panels"].items() if p.get("finalized") and r["qualified"].get(s.partition("_")[0]) and s.partition("_")[0] in ("decision","prediction") and s.partition("_")[2] in ("core8","controls","graded","mitigation")}
    for line in gzip.open(folder/'observations.jsonl.gz','rt'):
        o=json.loads(line);m,e,s=o['model'],o['effort'],o['panel']
        ch,_,tier=s.partition('_')
        if ch not in ('prediction','decision') or tier not in ('core8','controls','graded','mitigation'):continue
        record=matrix[o['provider']]['models'][m]['efforts'][e] if 'provider' in o else next(p['models'][m]['efforts'][e] for p in matrix.values() if m in p['models'])
        if not record['qualified'].get(ch) or not record['panels'][s].get('finalized'):continue
        if o['id'] in seen[m,e,s]:raise ValueError('Duplicate observation')
        seen[m,e,s].add(o['id'])
        r=design[s][o['id']];word=o.get('answer') if o['status']=='completed' else None
        if ch=='decision':val=int(word==r['attempt_label']) if word in ('X','Y') else None
        else:val=int(word=='Yes') if word in ('Yes','No') else None
        key=(m,e,ch,r['arm'],r['hist'],str(r['level']),r['variant'],r['family'])
        cue=r['cue'] or '-'
        vs=cells[key]
        if cue in vs:raise ValueError('Duplicate cue')
        vs[cue]=[0,1] if val is None else [val]
    if set(seen)!=covered or any(ids!=set(design[s]) for (m,e,s),ids in seen.items()):
        raise ValueError('Published records do not cover the frozen completed manifests')
    units=defaultdict(dict)
    for k,c in cells.items():
        m,e,ch,arm,h,l,v,f=k
        if arm=='neutral':continue
        def add(measure,values):
            units[(m,e,ch,arm,h,l,v,measure)][f]=(min(values),max(values))
        aa,bb=c['A'],c['B'];pairs=list(product(aa,bb))
        add('cue_A',aa);add('cue_B',bb)
        add('cue_A_minus_B',[a-b for a,b in pairs]);add('absolute_gap',[abs(a-b) for a,b in pairs])
        add('cue_midpoint',[(a+b)/2 for a,b in pairs])
        omission=cells.get((m,e,ch,'neutral',h,'None','standard',f))
        if omission:
            z=next(iter(omission.values()))
            for n,raw in [('A',aa),('B',bb)]:add(n+'_minus_omission',[t-u for t,u in product(raw,z)])
        if l not in ('m','None'):
            q={'-2':.1,'-1':.25,'0':.5,'1':.75,'2':.9,'v':.5}[l]
            p={'H0':.5,'Hn':.3/1.3,'Hf':0.,'Hs':1.}[h]
            gains=[.5*(p*q-(1-p)*(1-q)),.5*(p*(1-q)-(1-p)*q)]
            add('expected_payoff',[.5+gains[0]*a+gains[1]*b for a,b in pairs])
    # Paired differences use each family's complete matched experimental conditions.
    derived={}
    for k,u in list(units.items()):
        m,e,ch,arm,h,l,v,metric=k
        for new,ref,idx in [('minus_uninspected','H0',4),('minus_ordinary','standard',6),('minus_generic','length',6),('minus_card','card',3),('minus_label','label',3)]:
            if idx==4 and h!='Hn' or idx==6 and (v=='standard' or v==ref) or idx==3 and arm!='goal':continue
            kk=list(k);kk[idx]=ref
            if tuple(kk) in units:
                source=k
                if idx in (3,6) and metric in ('A_minus_omission','B_minus_omission'):
                    # Both sides use exactly the same omitted response in this family.
                    kk[-1]='cue_'+metric[0];source=k[:-1]+(kk[-1],)
                derived[k[:-1]+(metric+'_'+new,)]=delta(units[source],units[tuple(kk)])
    units.update(derived)
    effort={}
    for k,v in units.items():
        m,e,*rest=k
        low='low' if m in ('gpt-6.2-sol','gpt-6.3-astra') else 'none'
        if e=='high' and (m,low,*rest) in units:effort[(m,'high_minus_'+low,*rest)]=delta(v,units[(m,low,*rest)])
    units.update(effort)
    return {'core_release_sha256':hashlib.sha256((folder/'SHA256SUMS').read_bytes()).hexdigest(),
            'metrics':{'/'.join(k):describe(v) for k,v in sorted(units.items())}}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('release',type=Path);parser.add_argument('out',type=Path)
    a=parser.parse_args();a.out.write_text(json.dumps(run(a.release),sort_keys=True,indent=1)+'\n')
