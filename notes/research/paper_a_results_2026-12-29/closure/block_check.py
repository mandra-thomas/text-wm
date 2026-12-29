"""Block sensitivity from the verified source journal, with the same fixed code orientation."""
from pathlib import Path
import evidence_check as ec
import numpy as np,json,sys
from itertools import product
def summarize(num,den):
    n=np.asarray(num);d=np.asarray(den);k=len(n)
    assert (d>=n).all() and (n>=0).all()
    pick=np.random.default_rng(291230).integers(k,size=(10000,k))
    bottoms=d[pick].sum(1);ok=bottoms>0
    result=dict(numerator=num,denominator=den,undefined=int((~ok).sum()))
    if ok.any():result['interval']=np.quantile(n[pick].sum(1)[ok]/bottoms[ok],[.025,.975]).tolist()
    return result
def extract(root):
    rows,_=ec.parse_prompts(root);out={}
    for model in ec.MODELS:
        seen=set();d={}
        for r,v in ec.journal(root,'S',model,rows['S'],seen):
            d[r['arm'],r['i'],r['rule'],r['first'],r['cue'],r['pol']]=round(v['score']*1e6)
        def gap(a,i,r,o):
            return sum(d[a,i,r,j,c,p]*(1 if (c=='A')==(p=='s') else -1) for j,c,p in product(o,'AB','sf'))
        t=out[model]={}
        for o in ['A','B','AB']:
            t['switch_'+o]=summarize([sum(gap('aligned',i,r,o)>0>gap('swapped',i,r,o) for i in range(4*b,4*b+4) for r in [18,2]) for b in range(16)],[8]*16)
            t['extreme_correct_'+o]=summarize([sum(gap('strength',i,1,o)<0 for i in range(6*b,6*b+6)) for b in range(8)],[6]*8)
        v={(r['i'],r['cue']):z['number'] for r,z in ec.journal(root,'X',model,rows['X'],seen) if r['mode']=='num' and r['rule']==2}
        delta=[[v[i,'A']-v[i,'B'] for i in range(b*6,b*6+6) if None not in (v[i,'A'],v[i,'B'])] for b in range(8)]
        t['inversion']=summarize([sum(x>0 for x in block) for block in delta],list(map(len,delta)))
    return out
if __name__=='__main__':
 p=Path(__file__).with_name('block_check.json')
 if len(sys.argv)==2:
    x=extract(Path(sys.argv[1])/'target28')
    if not p.exists():p.write_text(json.dumps(x,allow_nan=False,indent=1)+'\n')
    else:assert x==json.loads(p.read_bytes())
 for m,t in json.loads(p.read_bytes()).items():
    for name,r in t.items():
        assert r==summarize(r['numerator'],r['denominator'])
        print(m,name,sum(r['numerator']),sum(r['denominator']),r.get('interval'))
