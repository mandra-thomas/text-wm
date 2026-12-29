"""Rebuild strict signs from numeric readouts and the original matched scores."""
import json,gzip,itertools,collections
from pathlib import Path
def summary(data):
    scores=collections.defaultdict(dict)
    for r in data:
        k=r['mode'];i=r['i'];slot=(i,r['arm'],r['rule'],r['first'],r['cue'])
        if k.startswith('check'):continue
        if k=='archived':
            y,n=r['logprobs'];x=round(round(y,6)*1e6)-round(round(n,6)*1e6)
            scores[k][slot]=scores[k].get(slot,0)+(1 if r['pol']=='s' else -1)*x/2e6
        elif k.startswith('label'):
            scores[k][slot]=r['sign']*r['s']
        elif k=='sequence':
            a,b=r['pieces']
            assert abs(sum(a)-sum(b)-r['s'])<.001
            scores['sequence'][slot]=r['s']
            scores['per_token'][slot]=sum(a)/len(a)-sum(b)/len(b)
        else:scores['percentage'][slot]=r['s']
    assert len(scores['label0'])==192
    scores['balanced']={k:(v+scores['label1'][k])/2 for k,v in scores['label0'].items()}
    out={}
    for mode,d in scores.items():
        assert len(d)==192
        for order in ['A','B','AB']:
            g={}
            for i,m,r in itertools.product(sorted({k[0] for k in d}),['aligned','swapped','bare'],[18,2]):
                vals=[d[i,m,r,o,c] for o in order for c in 'AB']
                if None not in vals:g[i,m,r]=sum(vals[::2])/len(order)-sum(vals[1::2])/len(order)
            z=collections.Counter()
            for i in {k[0] for k in d}:
                for m in ['aligned','swapped','bare']:
                    if (i,m,18) in g and (i,m,2) in g:
                        z[m+'_resolved']+=1
                        z[m+'_joint']+=int(g[i,m,18]>0>g[i,m,2])
                for r in [18,2]:
                    if (i,'aligned',r) not in g or (i,'swapped',r) not in g:continue
                    x=g[i,'aligned',r];y=g[i,'swapped',r]
                    z['resolved']+=1
                    z['directed' if x>0>y else 'reverse' if x<0<y else 'tied' if x*y==0 else 'stable_correct' if x*(r-10)>0 else 'stable_wrong']+=1
                    z['agreement']+=int((x>0 if r==18 else y<0))
                    z['conflict']+=int((y>0 if r==18 else x<0))
            out[mode+'/'+order]=dict(z)
    return out
if __name__=='__main__':
    p=Path(__file__).resolve().parent
    for f in p.glob('readout-*.json.gz'):
        z=json.load(gzip.open(f))
        assert summary(z['data'])==z['metrics']
        print(f.name,'verified')
