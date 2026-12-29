"""Retrospective paired whole-house sensitivity analysis. Python 3, NumPy and SciPy."""
from pathlib import Path
import sys, gzip, json
from itertools import combinations
import numpy as np
from scipy.stats import t
here=Path(__file__).resolve().parent
labels=['explore_presence','retrieve_presence','explore_pickup','retrieve_pickup']
orders=['AA','AB','BA','BB']
def load(root,m):
    rows,v=json.load(gzip.open(root/'factorial'/m/'scores.json.gz'))
    assert len(rows)==len(v)==12288 and set(v)=={r['id'] for r in rows}
    grid={}
    for r in rows:
        a=v[r['id']]
        y,n=a['logprobs']
        assert abs(np.exp(y)+np.exp(n)-a['mass'])<1e-5
        key=(r['i'],r['first']+r['entry'],(r['question']=='action')*2+(r['goal']=='retrieve'),r['mapping'],r['rule'],r['cue'],r['pol'])
        assert key not in grid
        grid[key]=round(round(y,6)*1e6)-round(round(n,6)*1e6)
    def gap(i,p,c,m,r):
        def pair(k):return grid[i,p,c,m,r,k,'s']-grid[i,p,c,m,r,k,'f']
        return pair('A')-pair('B')
    return np.array([gap(i,p,c,b,r) for i in range(32) for p in orders for c in range(4) for b in [0,1] for r in [18,10,2]]).reshape(32,4,4,2,3)
def diff(x):return x[...,3]-x[...,2]-x[...,1]+x[...,0]
def components(d):
    f,z,r=d.transpose(3,0,1,2)
    rank=((f>0)&(r<0)).mean(2)
    k=((f+r)[:,:,0]-(f+r)[:,:,1])/8e6
    random=(z[:,:,0]-z[:,:,1])/4e6
    o=(f-r)/4e6
    assert np.array_equal(rank,((f-r)>abs(f+r)).mean(2))
    return k,o,random,rank
def fieller(x,y):
    # Invert a two-sided paired t test for the numerator minus ratio times denominator.
    a,b=x.mean(),y.mean()
    V=np.cov(x,y)*t.ppf(.975,len(x)-1)**2/len(x)
    A,B,C=b*b-V[1,1],2*(V[0,1]-a*b),a*a-V[0,0]
    if A<=0:return dict(type='unbounded',coefficients=[A,B,C])
    return dict(type='bounded',interval=sorted(np.roots([A,B,C]).tolist()))
def analysis(d,ix,ix0):
    k,om,z,j=components(d)
    o=om.mean(2)
    def samples(x,ids=ix):return x[ids].mean(1)
    def interval(x,b=None):
        if b is None:b=samples(x)
        assert np.isfinite(b).all()
        return [float(x.mean()),*np.quantile(b,[.025,.975]).tolist()]
    def indices(v,w):
        return v/w,v/(abs(v)+abs(w))
    a,b=k.mean(0),o.mean(0)
    ak,bo=samples(k),samples(o)
    assert np.all(bo!=0), 'Undefined ratio draws require an explicit unbounded report'
    r,u=indices(a,b)
    br,bu=indices(ak,bo)
    cells={}
    for c,name in enumerate(labels):
        den=bo[:,c]
        cells[name]=dict(K=interval(k[:,c]),O=interval(o[:,c]),ratio=interval(r[c],br[:,c]),bounded=interval(u[c],bu[:,c]),
            fieller=fieller(k[:,c],o[:,c]),denominator_quantiles=np.quantile(den,[0,.01,.025,.25,.5,.75,.975,.99,1]).tolist(),
            denominator_nonpositive=int((den<=0).sum()),near_zero={str(t):int((abs(den)<=t).sum()) for t in [.01,.025,.05,.1,.25,.5,1.]},
            house_O_range=[float(o[:,c].min()),float(o[:,c].max())],house_nonpositive=int(sum(o[:,c]<=0)),
            strict=int(sum(j[:,c])*2),joint=interval(j[:,c]),random=interval(z[:,c]),
            O_aligned=interval(om[:,c,0]),O_exchanged=interval(om[:,c,1]))
    change={}
    for q,i in [('presence',0),('pickup',2)]:
        change[q]={m:interval(x[:,i+1]-x[:,i]) for m,x in [('aligned',om[...,0]),('exchanged',om[...,1]),('mean',o),('K',k)]}
    effects={n:interval(x) for n,x in dict(informative=diff(k),random=diff(z),extra=diff(k-z),loss=-diff(j),O=diff(o),O_mapping=diff((om[...,0]-om[...,1])/2)).items()}
    effects.update(ratio=interval(diff(r),diff(br)),bounded=interval(diff(u),diff(bu)),original_loss=interval(-diff(j),ix0@(-diff(j))/len(j)))
    sensitivity={}
    for n in [1,2]:
        drop=list(combinations(range(len(k)),n))
        keep=np.array([np.delete(np.arange(len(k)),x) for x in drop])
        dr,du=indices(samples(k,keep),samples(o,keep))
        sensitivity[str(n)]={key:dict(min=float(v.min()),max=float(v.max()),drop_min=drop[v.argmin()],drop_max=drop[v.argmax()]) for key,v in dict(ratio=diff(dr),bounded=diff(du),loss=-diff(samples(j,keep)),raw=diff(samples(k,keep))).items()}
    return dict(cells=cells,change=change,effects=effects,leave_out=sensitivity)
def main(root):
    out={}
    ids=np.random.default_rng(291229).integers(32,size=(20000,32))
    old=np.random.default_rng(291227).multinomial(32,np.ones(32)/32,size=10000)
    for m in ['gemma','qwen']:
        d=load(root,m)
        out[m]={p:analysis(x,ids,old) for p,x in zip(['ensemble']+orders,[d.mean(1)]+list(d.transpose(1,0,2,3,4)))}
        # Independent positive scale changes should not alter the ratios or strict outcomes.
        k,o,z,j=components(d.mean(1))
        k2,o2,z2,j2=components(d.mean(1)*np.array([1,3,13,2])[None,:,None,None])
        assert np.array_equal(j,j2) and np.allclose(k.mean(0)/o.mean((0,2)),k2.mean(0)/o2.mean((0,2)))
        print(m,out[m]['ensemble']['effects'])
        print([round(x['effects']['ratio'][0],4) for x in out[m].values()])
    return out
if __name__=='__main__':
    result=main(Path(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1]!="--check" else here.parent)
    file=here/'scale.json'
    if '--check' in sys.argv:
        def check(a,b):
            if isinstance(a,dict):
                assert set(a)==set(b)
                for k in a:check(a[k],b[k])
            elif isinstance(a,str):assert a==b
            else:np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
        check(result,json.loads(file.read_text()))
    else:file.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
