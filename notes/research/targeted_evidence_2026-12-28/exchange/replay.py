"""Check joint outcomes and policy rewards by independent house loop."""
import json,sys
from fractions import Fraction as F
from pathlib import Path
from statistics import mean
def check(rows,d,denom=20):
    s={tuple(r[:-1]):r[-1] for r in rows}
    h=denom//2
    for method in ['success','first','second','average','subtract','combined']:
        wins=[];pay=[];ranks=[]
        for i in sorted({k[0] for k in s}):
            ok=[]
            for law in (9*denom//10,denom//10):
                scores=[]
                for cue in 'AB':
                    z=0
                    for o in ('AB' if method in ('combined','average') else 'B' if method=='second' else 'A'):
                        for pol in ('s' if method=='success' else 'sf'):
                            v=s[i,law,o,cue,pol]
                            if method in ('subtract','combined'):v-=s[i,h,o,cue,pol]
                            z+=v if pol=='s' else -v
                    scores.append(z)
                    pay.append(F(law if cue=='A' else denom-law,denom) if z>0 else F(1,2))
                ok.append((scores[0]-scores[1])*(law-h)>0)
            wins.append(all(ok))
        assert sum(wins)==d[method]['joint']
        assert abs(float(mean(pay))-d[method]['strong_payoff']['mean'])<1e-12
if __name__=='__main__':
    data,metrics=[json.loads(Path(f).read_text()) for f in sys.argv[1:]]
    for k in data:check(data[k],metrics[k])
    print('Verified all six reward and joint-ranking comparisons per checkpoint')
