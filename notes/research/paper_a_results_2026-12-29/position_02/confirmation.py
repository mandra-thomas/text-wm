"""Independent check of the fresh OLMo table, transitions and tie bounds."""
from pathlib import Path
import json,gzip,collections
import numpy as np
D=Path(__file__).resolve().parent
def load(p):return json.load(gzip.open(p))
def check():
 meta,rows=load(D.parent/'display_02/part-10.json.gz')
 assert len(rows)==len({v['token'] for v in rows})==5120 and meta['model']=='ol'
 assert all(v['kind']=='literal' and v['letter'] in ('X','Y') for v in rows)
 tied=set(json.loads((D/'fresh_ties.json').read_text()))
 counts=collections.Counter();pairs=collections.defaultdict(dict);blocks=np.zeros(32);extreme=np.zeros(2)
 for v in rows:
    if v['g']!=1:continue
    r=1 if v['a']>v['b'] else -1
    p=v['l']*r
    c='conflict' if v['p']=='h1' and v['m']!=r else 'unrelated' if v['p']=='u' else None
    if not c:continue
    ok=int((v['letter']=='X')==(v['x']==r))
    counts[c,p]+=ok
    weight=(2 if c=='conflict' else -1)*p
    blocks[v['block']]+=weight*ok/16
    if v['token'] in tied:
        tied.remove(v['token'])
        extreme+=np.array([min(0,weight),max(0,weight)])/512
    else:extreme+=weight*ok/512
    if c=='conflict':
        k=(v['block'],r,v['x'],v['d'])
        assert p not in pairs[k]
        pairs[k][p]=ok
 assert not tied
 assert [counts[c,p] for c in ('conflict','unrelated') for p in (1,-1)]==[236,53,508,426]
 assert len(pairs)==256
 assert collections.Counter((z[1],z[-1]) for z in pairs.values())=={(1,0):185,(0,1):2,(1,1):51,(0,0):18}
 draws=np.random.default_rng(270102).multinomial(32,[1/32]*32,10000)@blocks/32
 print('Observed',blocks.mean(),'interval',np.quantile(draws,[.025,.975]),'positive houses',sum(blocks>0),'worst and best tie resolutions',extreme)
 _,rates=load(D.parent/'display_02/part-12.json.gz')
 bare=[v for v in rates if v['g']==1 and v['p']=='b' and v['a']+v['b']!=20]
 assert len(bare)==128 and all(v['kind']=='literal' for v in bare)
 assert sum((v['y']==1)==(v['a']>10) for v in bare)==125
 assert sum((v['y']==1)==(v['a']+v['b']>20) for v in bare)==125
 assert all((v['a']>10)==(v['a']+v['b']>20) for v in bare)
if __name__=='__main__':check()
