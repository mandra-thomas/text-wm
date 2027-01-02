"""Fit on the original 16 houses only. No confirmation outcomes are read."""
from pathlib import Path
import csv, gzip, json, math, itertools
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parent
def load(p):return json.load(gzip.open(p))
def save(path,rows):
 with path.open('w',newline='') as out:
    writer=csv.DictWriter(out,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
def adapt(v,g):
 p=v['p'][2:]
 return dict(block=v['h']//4,g=g,p=p,m=v['m'] if p=='h1' else (1 if v['perm']==0 else -1) if p=='u' else 0,
             a=18 if v['r']==1 else 2,b=2 if v['r']==1 else 18,x=v['x'],l=v['l'],d=v['d'],y=v['y'],kind=v['kind'],w=-1,s=0,token=v.get('token',''))
def archive(base):
 for j,k in [(13,0),(12,1),(14,5),(15,4)]:
    meta,v=load(base/f'strict_replication_01/part-{k:02d}.json.gz')
    if k==5:v.extend(r for r in load(base/'overnight_01/wording/observations.json.gz') if r['f']=='table' and r['p'].startswith('q2'))
    head,u=load(base/f'cross_family_02/part-{j:02d}.json.gz')
    assert meta['model']==head['model'] and meta['question']=='q2'
    key=lambda r:tuple(r.get(t) for t in 'h p r l x m d perm'.split())
    assert len(v)==len(u)==len(set(map(key,v)) & set(map(key,u)))==1280
    yield head['model'],[adapt(r,0) for r in v]+[adapt(r,1) for r in u]
def direction(v):return 1 if v['a']>v['b'] else -1
def condition(v):
 return {'b':'bare','f':'filler','u':'unrelated'}.get(v['p'],'agreement' if v['m']==direction(v) else 'conflict')
def features(v):
 return (v['g'],v['a'],v['b'],v['l'],v['x'],v['m'] if v['p']=='h1' else 0,v['d'])
def design(k):
 g,a,b,l,x,m,d=k
 e=math.log(a*(20-b)/(b*(20-a)))/(2*math.log(9))
 return (1.,e,l,x,m,d,l*int(m*e<0))
def sigmoid(z):return np.exp(-np.logaddexp(0.,-z))
def ridge(X,y):
 assert np.linalg.matrix_rank(X)==X.shape[1] and y.min()==0 and y.max()==1
 b=np.zeros(X.shape[1]);pen=np.eye(len(b));pen[0,0]=0
 for _ in range(80):
    p=sigmoid(X@b)
    gradient=X.T@(p-y)+pen@b
    if max(abs(gradient))<1e-8:break
    hessian=(X.T*(p*(1-p)))@X+pen
    b-=np.linalg.solve(hessian,gradient)
 assert max(abs(gradient))<1e-8
 return b
specs={'direction':2,'position':4,'additive':6,'explicit':7,'by_display':6,'by_display_explicit':7,'without_conflict':6}
def train(rows):
 out={}
 for g in (-1,0,1):
    for name,n in specs.items():
        if (g==-1)!=(name in ['direction','position','additive','explicit']):continue
        z=[v for v in rows if v['y'] is not None and (g==-1 or v['g']==g) and (name!='without_conflict' or condition(v)!='conflict')]
        X=np.array([design(features(v))[:n] for v in z])
        out[name,g]=ridge(X,np.array([v['y']==1 for v in z],float))
 return out
def predict(fits,k):
 out={};z=design(k)
 for (name,g),beta in fits.items():
    if g in (-1,k[0]):out[name]=float(sigmoid(np.dot(z[:len(beta)],beta)))
    elif name=='by_display':out['opposite_display']=float(sigmoid(np.dot(z[:len(beta)],beta)))
 return out
def possible():
 rates=sorted(set((a,b) for u,v in [(18,2),(18,16),(16,13),(12,8)] for a,b in [(u,v),(v,u),(20-u,20-v),(20-v,20-u)]))
 for g,(a,b),l,x in itertools.product((0,1),rates,(-1,1),(-1,1)):
    for m,d in [(0,0),*itertools.product((-1,0,1),(-1,1))]:
        yield g,a,b,l,x,m,d
def freeze(folder):
 coeff=[];forecasts=[];cv=[]
 for model,rows in archive(folder.parent):
    for fold in [-1,*range(16)]:
        fit=train([v for v in rows if v['block']!=fold])
        for (name,g),b in fit.items():
            coeff.append(dict(model=model,held_out=fold,method=name,display=g,**dict(zip(['intercept','evidence','listing','letter','meaning','entry','listing_conflict'],np.round(b,10)))))
        for k in possible():
            if fold>=0 and set(k[1:3])!={2,18}:continue
            p=predict(fit,k)
            (forecasts if fold==-1 else cv).append(dict(model=model,fold=fold,**dict(zip('g a b l x m d'.split(),k)),**{q:round(p[q],12) for q in sorted(p)}))
 save(folder/'coefficients.csv',coeff)
 save(folder/'predictions.csv',forecasts)
 save(folder/'held_out.csv',cv)
if __name__=='__main__':freeze(ROOT)
