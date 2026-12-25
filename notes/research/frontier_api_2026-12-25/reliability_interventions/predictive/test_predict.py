"""Unit and integration checks. These use synthetic data and the released output tables."""
import csv, gzip, json
import numpy as np
from scipy.special import logit
import predict as p


def check_synthetic():
    rng=np.random.default_rng(3724)
    # Oracle and uninformative rules, repeat all cases to include exact tie sensitivity.
    for hist in ['H0','Hn']:
        prior=0 if hist=='H0' else np.log(.3)
        z=logit(np.array([[.25,.75],[.5,.5],[.75,.25]]))+prior
        mild=np.tile(np.rint(z*2e6).astype(np.int64),(p.N,1,1))
        f,r=p.make_features(mild,np.ones((p.N,4)),hist)
        np.testing.assert_allclose(r['affine'],r['oracle'],atol=2e-6)
        np.testing.assert_allclose(r['affine'][:,1],0,atol=1e-14)
        np.testing.assert_allclose(r['invariant'][:,-1],0,atol=1e-14)
        # Sum expected losses over states and cues by enumeration, independent of p.target.
        cases=rng.integers(-1,2,(p.N,2,2))
        outcomes=p.target(cases,hist)
        for i,scores in enumerate(cases):
            r0=.5 if hist=='H0' else 3/13
            loss=0.
            for c in (0,1):
                mass_present=r0*[.1,.9][c]
                mass_absent=(1-r0)*[.9,.1][c]
                decline=.5*(mass_present+mass_absent)
                actual=mass_present if scores[0,c]>0 else decline
                loss+=max(mass_present,decline)-actual
            np.testing.assert_allclose(outcomes[i,1],loss,atol=1e-14)
            p.require(outcomes[i,0]==(scores[1,0]>scores[1,1] and scores[0,0]<scores[0,1]),'strict rank')
        # Equal gaps with a common shift induce different decisions.
        a=np.array([[[-1.,1.],[1.,-1.]],[[3.,5.],[5.,3.]]])
        o=p.target(a,hist)
        p.require(o[0,4]==o[1,4] and o[0,1]!=o[1,1],'threshold dependence')
    # Weighted versus replicated rows and held-out target poisoning, all learned methods.
    x=rng.normal(size=(p.N,10))
    tr,te=np.arange(70),np.arange(70,p.N)
    y=rng.normal(size=(p.N,9))
    w=rng.integers(0,4,size=(1,p.N))
    out=p.wfit(x,x,y,tr,te,w)
    np.testing.assert_allclose(out[0],p.ridge(x,y,np.repeat(tr,w[0,tr]),te),atol=1e-12)
    np.testing.assert_allclose(out,p.wfit(x,x,y,tr,te,w,True),atol=1e-12)
    weak=rng.integers(-10**7,10**7,(p.N,3,2))
    f,r=p.make_features(weak,x[:,:4],'H0')
    state=(f,r,y.copy())
    groups=[(tr,te),(te,tr)]
    orig,err=p.forecast(state,state,groups,False)
    state[2][te]=1e5
    changed,err=p.forecast(state,state,groups,False)
    for k in orig:
        np.testing.assert_allclose(orig[k][te],changed[k][te],atol=1e-12)


def check_tables():
    check=json.loads((p.ROOT/'checks.json').read_text())
    p.require(check['prior_values']==24192 and check['rotation_max_abs']<1e-10,'prior or rotation')
    keys=('model','training','evaluation','target')
    with (p.ROOT/'loss.csv').open() as f:
        losses={tuple(r[k] for k in keys):r for r in csv.DictReader(f)}
    p.require(len(losses)==7*16*9,'grid')
    count=0
    with gzip.open(p.ROOT/'predictions.csv.gz','rt') as f:
        csvrows=csv.DictReader(f)
        names=csvrows.fieldnames[6:]
        for key,row in losses.items():
            rows=[next(csvrows) for _ in range(p.N)]
            p.require(all(tuple(r[k] for k in keys)==key and int(r['family'])==i
                          for i,r in enumerate(rows)),'coverage')
            y=np.array([float(r['observed']) for r in rows])
            pred=np.array([[float(r[k]) for k in names] for r in rows])
            np.testing.assert_allclose(((y[:,None]-pred)**2).mean(axis=0),
                                       [float(row[k]) for k in names],atol=1e-8,rtol=1e-9)
            count+=len(rows)
        p.require(next(csvrows,None) is None and count==check['predictions'],'ledger size')
    with (p.ROOT/'refitted.csv').open() as f:
        for r in csv.DictReader(f):
            row=losses[tuple(r[k] for k in keys)]
            np.testing.assert_allclose(float(r['delta']),
                                       float(row[r['method']])-float(row[r['reference']]),atol=1e-12)
    print('Verified',count,'family outcomes and',len(names),'predictions per outcome')


if __name__=='__main__':
    check_synthetic()
    check_tables()
