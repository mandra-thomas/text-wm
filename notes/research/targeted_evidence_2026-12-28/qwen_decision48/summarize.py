"""Compute the secondary evidence from the corresponding published numerical files."""
from pathlib import Path
import json,sys
from collections import Counter
from fractions import Fraction as F
from statistics import mean
from exchange import run
from calibrate import stats

def result(data):
    if 'cards' in data:
        x=run(data['cards'])
        # Recheck average-of-four actions in integer units before any reporting.
        cells={(i,r,c,a,o,p):s for a,i,r,o,c,p,s,l in data['cards']['rows'] if a in ('aligned','swapped')}
        assert len(cells)==3072
        joint=0;pay=[]
        for i in range(64):
            signs=[]
            for r in (18,2):
                vals=[]
                for c in 'AB':
                    s=sum(cells[i,r,c,a,o,p]*(1 if p=='s' else -1) for a in ['aligned','swapped'] for o in 'AB' for p in 'sf')
                    pay.append(F(r if c=='A' else 20-r,20) if s>0 else F(1,2));vals.append(s)
                signs.append((vals[0]-vals[1])*(r-10)>0)
            joint+=all(signs)
        assert joint==64*x['exchange']['joint']['mean'] and abs(float(mean(pay))-x['exchange']['payoff']['mean'])<1e-10
        return x
    b=data['binary']['rows'];f=data['forecasts']['rows']
    scores={(v['i'],v['rule'],v['cue'],v['mode'],v['pol']):v['score'] for v in b}
    choices={(v['i'],v['rule'],v['cue'],v['mode']):v['value'] for v in f}
    assert len(scores)==1152 and len(choices)==576
    out={}
    for mode in ('off','on'):
        for r in (18,2):
            def gap(i,c):
                a,b=[scores[i,r,c,mode,p] for p in 'sf']
                return None if None in (a,b) else F(str(a))-F(str(b))
            for kind in ('num','choice'):
                tab=Counter();delta=[];accurate=[]
                for i in range(48):
                    a,b=[gap(i,c) for c in 'AB']
                    sign='unresolved' if None in (a,b) else 'tie' if a==b else 'correct' if (a-b)*(r-10)>0 else 'inverted'
                    values=[choices[i,r,c,kind] for c in 'AB']
                    q=[r/20,(20-r)/20]
                    valid=[v is not None for v in values]
                    ok=[v is not None and (v>.5)==(p>.5) for v,p in zip(values,q)]
                    outcome='correct' if all(ok) else 'incorrect' if any(x and not y for x,y in zip(valid,ok)) else 'unresolved'
                    tab[sign+'/'+outcome]+=1
                    def policy(vs,cut):return mean(p if v is not None and v>cut else .5 for p,v in zip(q,vs))
                    delta.append(policy(values,.5)-policy([a,b],0))
                    accurate.append(int(all(ok)))
                out[mode+'_'+str(r)+'_'+kind]=dict(cross_tab=dict(tab),both_choices_correct=stats(accurate,6),reward_minus_score=stats(delta,6))
    return out
if __name__=='__main__':
    print(json.dumps(result(json.loads(Path(sys.argv[1]).read_text())),indent=2,sort_keys=True))
