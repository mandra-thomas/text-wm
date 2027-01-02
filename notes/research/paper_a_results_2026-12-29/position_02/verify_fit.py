"""Independent BFGS check and full-cohort forecasts from the original coded inventory."""
from pathlib import Path
import math,json,gzip,csv,collections
from scipy.optimize import minimize
from scipy.special import expit
import numpy as np
d=Path(__file__).resolve().parent;V=d.parent
t=json.load(gzip.open(V/'cross_family_02/part-13.json.gz'))[1]
y=np.array([z['y']==1 for z in t],float)
X=np.array([[1,z['r'],z['l'],z['x'],z['m'],z['d'],z['l']*int(z['m']*z['r']==-1)] for z in t],float)
idx=np.array([z['h']//4 for z in t])
assert X.shape==(1280,7) and set(idx)==set(range(16))
for n,method in [(6,'by_display'),(7,'by_display_explicit')]:
 p=np.zeros(len(t))
 for h in range(16):
    x=X[idx!=h,:n];u=y[idx!=h]
    def f(b):
        z=x@b
        return (np.logaddexp(0,z)-u*z).sum()+.5*(b[1:]@b[1:]),x.T@(expit(z)-u)+np.r_[0,b[1:]]
    r=minimize(f,np.zeros(n),jac=True,method='BFGS',tol=1e-7)
    assert np.linalg.norm(r.jac)<1e-4
    p[idx==h]=expit(X[idx==h,:n]@r.x)
 metrics=next(z for z in csv.DictReader((d/'prediction_scores.csv').open()) if (z['study'],z['model'],z['display'],z['method'],z['subset'])==('archive','ol','code',method,'all'))
 ll=-np.log(np.where(y==1,p,1-p)).mean()
 means=[]
 for typ in ['conflict','unrelated']:
    for first in [True,False]:
        values=[v if z['r']==1 else 1-v for v,z in zip(p,t) if ((typ=='conflict' and z['m']*z['r']==-1) or (typ=='unrelated' and z['p']=='q2u')) and (z['r']==z['l'])==first]
        means.append(np.mean(values))
 i=means[0]-means[1]-means[2]+means[3]
 assert abs(ll-float(metrics['log_loss']))<1e-6 and abs(i-float(metrics['predicted_I']))<1e-6
 print(method,'independent CV',ll,i)
# Every planned fresh house has the same balanced feature inventory. Evaluate
# the full-sample predictions once per feature cell without using test labels.
f=collections.defaultdict(list)
for z in csv.DictReader((d/'predictions.csv').open()):
    a,b,l,m,order,g=(int(z[k]) for k in ['a','b','l','m','d','g'])
    if {a,b}!={2,18} or not order:continue
    direction=1 if a>b else -1
    if direction==m:continue
    for name in ['by_display','by_display_explicit','without_conflict']:
        q=float(z[name]);f[z['model'],g,name,'conflict' if m else 'unrelated',direction==l].append(q if direction==1 else 1-q)
with (d/'forecasts_by_position.csv').open('w') as stream:
    w=csv.writer(stream,lineterminator='\n')
    w.writerow(['model','grouping','fit','conflict_first','conflict_second','unrelated_first','unrelated_second','interaction'])
    for model,g,name in sorted({k[:3] for k in f}):
        a,b,c,e=[np.mean(f[model,g,name,typ,j]) for typ in ['conflict','unrelated'] for j in (True,False)]
        cols=[a,b,c,e,a-b-c+e] if name!='without_conflict' else [a,b,None,None,None]
        w.writerow([model,['state','code'][g],name]+[round(v,10) if v is not None else '' for v in cols])
