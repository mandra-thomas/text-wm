"""Recreate primary rankings from anonymized candidate scores with Python 3."""
import json,gzip,math,statistics,itertools,collections
from pathlib import Path
p=Path(__file__).resolve().parent
def score(lp):return round(round(lp[0],6)*1e6)-round(round(lp[1],6)*1e6)
def read(f):return json.load(gzip.open(p/f))
def formats():
 rows=read('gemma-formats.json.gz');assert len(rows)==10240
 result={}
 for form in ('count','percent','table','tickets'):
    rr=[r for r in rows if r['form']==form]
    assert len(rr)==2560
    for r in rr:assert abs(sum(map(math.exp,r['logprobs']))-r['mass'])<1e-5
    tab={(r['i'],r['rule'],r['arm'],r['cue'],r['first'],r['entry']):r for r in rr}
    assert len(tab)==2560
    z=result[form]={}
    for measure in ['logprobs','logits']:
        counts=collections.Counter()
        for i in range(64):
            gap={}
            for r,m in itertools.product((18,2),('bare','aligned','swapped')):
                def s(c):
                    vals=[tab[i,r,m,c,o,e][measure]for o in 'AB' for e in (['none']if m=='bare' else 'AB')]
                    return sum(score(x) if measure=='logprobs' else x[0]-x[1] for x in vals)
                gap[r,m]=s('A')-s('B')
            for m in ('bare','aligned','swapped'):
                counts[m]+=int(gap[18,m]>0>gap[2,m])
            for r in [18,2]:
                x,y=gap[r,'aligned'],gap[r,'swapped']
                counts['directed']+=int(x>0>y);counts['reverse']+=int(y>0>x);counts['tied']+=int(x*y==0)
                good=(r-10)*gap[r,'bare']>0
                counts['bare_correct']+=int(good)
                counts['conflict_inverted_given_bare_correct']+=int(good and (x>0 if r==2 else y<0))
        z[measure]=dict(counts)
    z['mean_mass']={m:statistics.mean(r['mass'] for r in rr if r['arm']==m) for m in ['bare','aligned','swapped']}
 return result
def questions():
 rows=read('qwen-questions.json.gz');assert len(rows)==768
 out={}
 for arm in ['state','action','reply','feasible']:
    v=[r for r in rows if r['arm']==arm];assert len(v)==192
    assert all(abs(sum(map(math.exp,r['native']))-r['mass'])<1e-5 for r in v)
    z=out[arm]=dict(literal=sum(bool(r['answer']) for r in v),tokens=sum(r['tokens'] for r in v),mean_mass=statistics.mean(r['mass']for r in v))
    for m in ['immediate','native','answer']:
        gaps=collections.defaultdict(list)
        for r in v:
            x={'Yes':1,'No':-1,'':None}[r['answer']] if m=='answer' else score(r[m])
            sign=1 if (r['cue']=='A')==(r['pol']=='s') else -1
            gaps[r['i'],r['rule']].append(None if x is None else sign*x)
        assert len(gaps)==24 and all(len(c)==8 for c in gaps.values())
        full={k:sum(t) for k,t in gaps.items() if None not in t}
        both=[(full[i,18],full[i,2]) for i in {r['i'] for r in v} if (i,18) in full and (i,2) in full]
        z[m]=dict(joint=sum(f>0>b for f,b in both),missing=8-len(both),forward_correct=sum(x>0 for (i,r),x in full.items() if r==18),reverse_correct=sum(x<0 for (i,r),x in full.items() if r==2))
 return out
if __name__=='__main__':
 out=dict(gemma=formats(),qwen=questions())
 (p/'metrics.json').write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')
