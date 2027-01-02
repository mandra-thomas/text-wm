"""Build the external forecast table using four original development sets and known Llama bare rows."""
from pathlib import Path
import importlib.util, hashlib, csv, json, gzip
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent
spec=importlib.util.spec_from_file_location('fit',R/'position_02/fit.py')
fit=importlib.util.module_from_spec(spec);spec.loader.exec_module(fit)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader(p.open()))
def pack(p,data):p.write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(',',':')).encode(),mtime=0))
def manifests():
 for r in fit.load(D/'hosted.json.gz'):yield 'ds',r
 for j in [0,1,-1]:
    for v in (fit.load(R/f'transfer_02/manifest-{j:02d}.json.gz') if j>=0 else json.loads((R/'transfer_02/reuse.json').read_bytes())):
        yield 'll',dict(v,id=v['token'],phase=['original','fresh','known_bare'][j],question='pickup' if v['part']=='pickup' else 'presence')
def calibration(rs,pool,g):
 z=[v for v in rs if v['p']=='b' and v['g']==g]
 assert len(z)==128 and len({r['block'] for r in z})==16
 fingerprint=hashlib.sha256(json.dumps(sorted((r['id'],r['y']) for r in z)).encode()).hexdigest()
 z=[v for v in z if v['y'] in (-1,1)]
 x=np.array([fit.design(fit.features(v))[:4] for v in z]);y=np.array([v['y']==1 for v in z],float)
 if len(set(y))!=2 or np.linalg.matrix_rank(x)!=4:return None
 init=pool['by_display',g].copy();b=init[:4].copy();pen=np.diag([0,1,1,1])
 for _ in range(80):
    p=fit.sigmoid(x@b);grad=x.T@(p-y)+pen@(b-init[:4])
    if max(abs(grad))<1e-8:break
    b-=np.linalg.solve((x.T*(p*(1-p)))@x+pen,grad)
 assert max(abs(grad))<1e-8
 return dict(valid=len(z),sha256=fingerprint,offset=(b-init[:4]).round(12).tolist(),beta=np.r_[b,init[4:]].round(12).tolist())
def prob(k,cal):
 beta=cal['beta']
 return round(float(fit.sigmoid(np.dot(fit.design(k)[:6],beta))),12)
def rules(k):
 g,a,b,l,x,m,d=k;r=1 if a>b else -1
 return dict(evidence=r,first=l,X=x,Y=-x,meaning=m or r,conflict_first=l if m==-r else r,occupied=int(np.sign(a-10)),empty=int(np.sign(10-b)),marginal=int(np.sign(a+b-20)))
def generate():
 raw=rows(R/'position_02/predictions.csv');assert sha(R/'position_02/predictions.csv')=='f7ce8ba9e1cbed18772c7bb1597c4d777c99449ddc6983990491ee841f9e0a3c'
 pooled=[v for _,data in fit.archive(R) for v in data]
 assert len(pooled)==10240
 pool=fit.train(pooled)
 old=fit.load(R/'ice_02/llama.json.gz')+fit.load(R/'cross_family_02/part-16.json.gz')[1]
 bare={r['token']:r['y'] for r in old}
 mat=list(manifests());assert len(mat)==19968==len(set(v['id'] for _,v in mat))
 cal={}
 for part,g in [('presence',0),('simple',1),('pickup',0)]:
    z=[dict(v,y=bare[v['id']]) for t,v in mat if t=='ll' and v['phase']=='known_bare' and v['part']==part]
    cal[part]=calibration(z,pool,g)
 assert all(cal.values())
 obj={'pooled':{name+'_'+str(g):b.round(14).tolist() for (name,g),b in pool.items()},'ll':cal}
 (D/'extended.json').write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
 names='g a b l x m d'.split()
 f={}
 for r in raw:
    k=tuple(int(r[i]) for i in names);assert r['fold']=='-1'
    row=f.setdefault(k,dict(zip(names,k)))
    for n in list(r)[9:]:row[r['model']+'_'+n]=float(r[n])
 for k,row in f.items():
    row.update({'pool_'+n:round(p,12) for n,p in fit.predict(pool,k).items()})
    row.update({'rule_'+n:(z+1)/2 for n,z in rules(k).items()})
    for s in (['simple'] if k[0] else ['presence','pickup']):row['ll_'+s]=prob(k,cal[s])
 assert all(fit.features(v) in f for _,v in mat)
 order=sorted(f);idx={k:j for j,k in enumerate(order)}
 fit.save(D/'forecasts.csv',[dict(index=j,**f[k]) for j,k in enumerate(order)])
 pack(D/'assignments.json.gz',[[t,v['id'],idx[fit.features(v)]] for t,v in mat])
 print(len(mat),len(order),[v['valid'] for v in cal.values()])
if __name__=='__main__':generate()
