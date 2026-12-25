"""Aggregate-only exploratory classifier replay. Python 3.10+, NumPy."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def require(ok,msg):
    if not ok:raise ValueError(msg)
def check_controls(control):
    passed=[]
    for m,s in control.items():
        n=s['n']
        enough=n>=80 and min(s['n_label_success'],s['n_label_failure'])>=20
        ok=s['agree']*100>=95*n and s['reversals']*100<=n
        verdict=('pass' if ok else 'fail') if enough else 'not assessable'
        require(verdict==s['verdict'],m)
        if verdict=='pass':passed.append(m)
    total={k:sum(c[k]for c in control.values())for k in ('n','agree','historical_agree','reversals')}
    require(total==dict(n=378,agree=344,historical_agree=302,reversals=0) and passed==['gemma4-31b-it'],'audit controls')
    return dict(total=total,models=control)
def compare(rows,arms):
    x=np.asarray(rows,dtype=np.int64)
    n=len(x)
    require(x.shape==(n,1+2*len(arms)) and np.all(x>=0) and np.all(x[:,0]>0),'count schema')
    require(np.all(x[:,1::2]+x[:,2::2]<=x[:,:1]),'excess responses')
    w=np.random.default_rng(20261225).multinomial(n,[1/n]*n,10000)
    totals=np.vstack([x.sum(axis=0),w@x])
    den=totals[:,0]
    out=dict(games=n,draw_pairs=int(den[0]),arms={},contrasts={})
    rates={}
    for j,a in enumerate(arms):
        yes,unknown=totals[:,2*j+1:2*j+3].T
        rates[a]=(yes/den,(yes+unknown)/den)
        out['arms'][a]=dict(success=int(yes[0]),unresolved=int(unknown[0]))
    for i,a in enumerate(arms):
        for b in arms[i+1:]:
            alo,ahi=rates[a];blo,bhi=rates[b]
            d=alo-blo;lower=alo-bhi;upper=ahi-blo
            out['contrasts'][a+'_minus_'+b]=dict(
                estimate=float(d[0]),bounds=[float(lower[0]),float(upper[0])],
                nominal95=np.quantile(d[1:],[.025,.975]).tolist(),
                outer95=[float(np.quantile(lower[1:],.025)),float(np.quantile(upper[1:],.975))])
    return out
def main():
    projection=json.loads((ROOT/'counts.json').read_text())
    out=dict(scope=projection['scope'],model=projection['model'],seed=20261225,draws=10000,
             control=check_controls(projection['control']))
    for k,n in [('greedy',548),('sampled',552),('greedy_with_neutral',138)]:
        arms=['aligned','swapped']+(['absent'] if k.endswith('neutral') else [])
        out[k]=compare(projection[k],arms)
        require(out[k]['draw_pairs']==n,'denominator')
    (ROOT/'metrics.json').write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')
    return out
if __name__=='__main__':main()
