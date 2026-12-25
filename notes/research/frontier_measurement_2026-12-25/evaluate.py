"""How much of a binary action score survives when only the modal token is returned?"""
import argparse
import csv
import itertools
import json
import math
from decimal import Decimal
from pathlib import Path
import subprocess

SOURCE = '53ed938770a03bed451658777fa12f51c3a43f18'
ROOT = 'notes/research/LS_analysis/evaluation/'
MODELS = ('gemma4-31b-it', 'qwen3.8-27b', 'qwen3.5-9b', 'qwen3-8b', 'llama3.1-8b',
          'mistral-7b-v0.3', 'olmo2-7b-instruct')
ARMS = ('goal', 'card', 'label')
LEVELS = (-2, 0, 2)


def score_bounds(logps, yes, no, epsilon=0.):
    """Bounds for two prespecified *distinct token IDs* in an unconditional top-k."""
    if yes == no or not logps or epsilon < 0 or not all(math.isfinite(x) and x<=epsilon for x in logps.values()):
        raise ValueError('invalid top-k or candidate tokens')
    lo = {token:lp-epsilon for token,lp in logps.items()}
    hi = {token:min(0,lp+epsilon) for token,lp in logps.items()}
    occupied = math.fsum(math.exp(x) for x in lo.values())
    if occupied>1+1e-12:
        raise ValueError('reported probabilities exceed one')
    # Round in the conservative direction if cancellation is at machine precision.
    residual = max(0, 1-occupied+4*math.ulp(1.))
    missing_hi = min(min(hi.values()), math.log(residual) if residual else -math.inf)
    lower = lo.get(yes,-math.inf)-hi.get(no,missing_hi)
    upper = hi.get(yes,missing_hi)-lo.get(no,-math.inf)
    if yes in logps and no not in logps:
        lower=max(0.,lower)
    if no in logps and yes not in logps:
        upper=min(0.,upper)
    return lower, upper


def tests():
    candidates=('Yes','No')
    for probs in ((.4,.3,.2,.1),(.7,.1,.1,.1),(.15,.15,.4,.3)):
        for perm in itertools.permutations((*candidates,' Yes','Y')):
            p=dict(zip(perm,probs))
            ranks=sorted(p,key=lambda k:-p[k])
            ref=math.log(p['Yes']/p['No'])
            prev=(-math.inf,math.inf)
            for k in range(1,5):
                top={s:math.log(p[s]) for s in ranks[:k]}
                a,b=score_bounds(top,*candidates)
                assert a<=ref+1e-12 and ref-1e-12<=b
                assert a>=prev[0]-1e-12 and b<=prev[1]+1e-12
                prev=(a,b)
            assert abs(prev[1]-prev[0])<1e-12


def gitfile(repo,path):
    return subprocess.check_output(['git','-C',str(repo),'show',f'{SOURCE}:{ROOT}{path}'])


def aggregate(pairs,level):
    correct=resolved_order=resolved_attempts=correct_lo=correct_hi=exact_zero=0
    gains={-2:(-.2,.2),0:(0.,0.),2:(.2,-.2)}[level]
    value_lo=value_hi=value=0.
    for l,r in pairs:
        ordered=(r,l) if level<0 else (l,r)
        fav,unfav=ordered
        correct+=(fav[2]>unfav[2])
        correct_lo+=fav[0]>unfav[1]
        correct_hi+=fav[1]>unfav[0]
        resolved_order+=(fav[0]>unfav[1] or fav[1]<=unfav[0])
        for (low,high,truth),w in zip((l,r),gains):
            forced,possible=int(low>0),int(high>0)
            exact_zero+=truth==0
            actual=int(truth>0)
            assert forced<=actual<=possible
            resolved_attempts+=forced==possible
            lowpay,highpay=sorted((w*forced,w*possible))
            value_lo+=lowpay
            value_hi+=highpay
            value+=w*actual
    n=len(pairs)
    return dict(families=n,score_decisions=2*n,identified_decisions=resolved_attempts,
                exact_zero_scores=exact_zero,correct_pairs=int(correct) if level else None,
                certified_correct=correct_lo if level else None,possibly_correct=correct_hi if level else None,
                identified_strict_order=resolved_order if level else None,reference_value=.5+value/n,
                lower_value=.5+value_lo/n,upper_value=.5+value_hi/n)


def evaluate(repo):
    tests()
    results=[]
    for model in MODELS:
        yes,no=json.loads(gitfile(repo,model+'/tokenization_gate.json'))['candidates']
        records=[json.loads(s,parse_float=Decimal) for s in gitfile(repo,model+'/scores.jsonl').splitlines()]
        assert len(records)==len({r['item'] for r in records})==96
        for arm,level in itertools.product(ARMS, LEVELS):
            pairs=[]
            for rec in records:
                scores=[]
                for cue in 'AB':
                    qs=[]
                    for q in 'sf':
                        row=rec['scores'][f'{arm}|{level}|H0|{cue}|{q}']
                        lower,upper=score_bounds({row['top']:float(row['lp_top'])},yes,no,5.001e-7)
                        full=row['lp_yes']-row['lp_no']
                        # Use the recorded decimal reference; boundary at a native tie may move
                        # by at most one micro-nat upon independent serialization.
                        assert lower-1.01e-6<=float(full)<=upper+1.01e-6
                        qs.append((lower,upper,full))
                    s,f=qs
                    scores.append(((s[0]-f[1])/2,(s[1]-f[0])/2,(s[2]-f[2])/2))
                pairs.append(scores)
            results.append(dict(model=model,presentation=arm,level=level,**aggregate(pairs,level)))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    rows=evaluate(args.repo)
    with args.out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
