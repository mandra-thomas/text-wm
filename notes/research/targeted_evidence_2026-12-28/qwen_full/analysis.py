"""Replay from anonymous measurements with Python and NumPy."""
from calibrate import panel,stats
from replay import check
from collections import Counter
from statistics import mean
from itertools import product
import json,sys,math
from pathlib import Path

def summary(x,k=6):
    return stats(x,k) if x and None not in x else dict(mean=avg(x),complete=sum(z is not None for z in x))
def avg(x):
    valid=[a for a in x if a is not None]
    return mean(valid) if valid else None

def scores(rows):
    arms={};allg={};length={}
    assert len(rows)==13440
    for a in sorted(set(x[0] for x in rows)):
        data=[r[1:-1] for r in rows if r[0]==a]
        length[a]=mean(r[-1] for r in rows if r[0]==a)
        strength=a=='strength'
        assert len(data)==(2688 if strength else 1536)
        den=1000 if strength else 20
        arms[a],raw=panel(data,den,6 if strength else 4)
        check(data,arms[a],den)
        allg[a]=raw
    d={a:v['average'][2] for a,v in allg.items() if a!='strength'}
    mapping=(d['aligned']-d['swapped'])/2
    exchange={key:stats(mapping[:,j],4) for j,key in enumerate(['favorable','balanced','reversed'])}
    exchange.update(favorable_minus_balanced=stats(mapping[:,0]-mapping[:,1],4),reversed_minus_balanced=stats(mapping[:,2]-mapping[:,1],4))
    compare={}
    for arm,v in d.items():
        other=d['aligned']-v
        pos=(allg[arm]['first'][2]-allg[arm]['second'][2])/2
        compare[arm]={str(q):dict(aligned_minus_arm=stats(other[:,j],4),position=stats(pos[:,j],4),arm_minus_balanced=stats(v[:,j]-v[:,1],4)) for j,q in enumerate([18,10,2])}
    return dict(arms=arms,exchange=exchange,controls=compare,mean_tokens=length)

def forecasts(rows):
    assert len(rows)==576
    out={}
    for mode in ('num','choice'):
        items=[x for x in rows if x['mode']==mode]
        vs={(x['i'],x['rule'],x['cue']):x['value'] for x in items}
        assert len(vs)==288
        result=out[mode]=dict(tokens=sum(x['tokens'] for x in items),truncated=sum(x['truncated'] for x in items),valid=sum(x is not None for x in vs.values()),n=len(vs),by_posterior={})
        errors=[];worst=[];pred={}
        for r in [18,10,2]:
            pay=[];lo=[];hi=[];ranks=Counter();correct=bad=missing=0
            for i in range(48):
                vals=[vs[i,r,c] for c in 'AB']
                if None in vals:ranks['unresolved']+=1
                else:
                    h=vals[0]-vals[1]
                    ranks['tie' if not h else ('positive' if h>0 else 'negative') if r==10 else 'correct' if h*(r-10)>0 else 'inverted']+=1
                x=[];lower=[];upper=[]
                for v,q in zip(vals,(r/20,(20-r)/20)):
                    pred.setdefault(q,[]).append(v)
                    if v is None:
                        missing+=1;x.append(.5);lower.append(min(q,.5));upper.append(max(q,.5))
                        worst.append(max(q,1-q))
                    else:
                        assert 0<=v<=1
                        act=v>.5
                        if q!=.5:
                            if act==(q>.5):correct+=1
                            else:bad+=1
                        value=q if act else .5
                        x.append(value);lower.append(value);upper.append(value);errors.append(abs(v-q))
                pay.append(mean(x));lo.append(mean(lower));hi.append(mean(upper))
            result[str(r)]=dict(ranks=dict(ranks),choices_correct=correct if r!=10 else None,errors=bad if r!=10 else None,unresolved=missing,payoff=stats(pay,6),minus_pass=stats([v-.5 for v in pay],6),bounds=[mean(lo),mean(hi)])
        for q,vals in pred.items():result['by_posterior'][str(q)]=dict(n=len(vals),valid=sum(v is not None for v in vals),mean=avg(vals))
        if mode=='num':
            for name,power in [('absolute',1),('squared',2)]:
                a=[v**power for v in errors]
                result[name]=dict(valid_only=avg(a),bounds=[sum(a)/288,(sum(a)+sum(v**power for v in worst))/288])
    return out

def binary(rows):
    ids=sorted(set(x['i'] for x in rows));size=len(ids)//8
    assert size in (2,6) and len(rows)==len(ids)*24
    result={};wins={}
    for mode in ['off','on']:
        items=[x for x in rows if x['mode']==mode]
        d={(x['i'],x['rule'],x['cue'],x['pol']):x for x in items}
        assert len(d)==len(ids)*12
        z=result[mode]=dict(n=len(d),tokens=sum(x['tokens'] for x in items),valid=sum(bool(x['answer']) for x in items),
            truncated=sum(x['truncated'] for x in items),scored=sum(x['score'] is not None for x in items),mass=avg([x['mass'] for x in items]))
        for method in ('paired','success','failure','literal'):
            out=z[method]={};both=[]
            for r in [18,10,2]:
                labels=[];pay=[];gaps=[];tab=Counter();strict=unresolved=0
                for i in ids:
                    v=[];proper=True;known_error=False
                    for c in 'AB':
                        obs=[d[i,r,c,p] for p in 'sf']
                        a,b=[x['score'] for x in obs]
                        yes,no=[x['answer'] for x in obs]
                        for j,answer in enumerate([yes,no]):
                            gold=1 if ((c=='A')==(r==18))==(j==0) else -1
                            if not answer:unresolved+=1
                            if answer==gold:strict+=1
                            else:proper=False;known_error|=bool(answer)
                        if method=='literal':val=(yes-no)/2 if yes and no else None
                        elif method=='success':val=a
                        elif method=='failure':val=-b if b is not None else None
                        else:val=round((a-b)/2,8) if None not in (a,b) else None
                        v.append(val)
                    pay.append(mean([q if y is not None and y>0 else .5 for y,q in zip(v,[r/20,(20-r)/20])]))
                    if None in v:lab='unresolved';gaps.append(None)
                    else:
                        g=round(v[0]-v[1],8);gaps.append(g)
                        lab='tie' if not g else ('positive' if g>0 else 'negative') if r==10 else 'correct' if (r-10)*g>0 else 'inverted'
                    labels.append(lab)
                    if r!=10:tab[lab+'/'+('correct' if proper else 'wrong' if known_error else 'unresolved')]+=1
                wins[mode,method,r]=[int(x=='correct') for x in labels]
                out[str(r)]=dict(ranks=dict(Counter(labels)),gap=summary(gaps,size),payoff_pass_fallback=stats(pay,size),four_answer_table=dict(tab),literal_correct=strict if r!=10 else None,nonliteral=unresolved)
            out['joint']=sum(a*b for a,b in zip(wins[mode,method,18],wins[mode,method,2]))
    result['paired_reversed_change']=stats([a-b for a,b in zip(wins['on','paired',2],wins['off','paired',2])],size)
    return result

def run(data):
    return {'S':scores,'X':forecasts,'U':binary,'V':binary,'full':binary}[data['stage']](data['rows'])
if __name__=='__main__':
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text())),indent=2,sort_keys=True,allow_nan=False))
