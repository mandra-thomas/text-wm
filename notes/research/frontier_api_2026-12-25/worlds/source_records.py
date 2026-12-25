import numpy as np

def records(family,n,ks):
    rng=np.random.default_rng(63200+family*31+n);out=[]
    for source,k in enumerate(ks):
        # Balanced verified states; agreement placement varied independently.
        states=np.array(([0,1]*(n//2))+([family%2] if n%2 else []));rng.shuffle(states)
        matches=np.array([1]*k+[0]*(n-k));rng.shuffle(matches)
        for state,match in zip(states,matches):
            out.append(dict(source=source,state=int(state),g=int(state if match else 1-state)))
    rng.shuffle(out)
    if family in (0,1) and ks[0]!=ks[1]:
        high=int(ks[1]>ks[0]);first_source=high if family==0 else 1-high;last_source=1-first_source
        first=next(i for i,r in enumerate(out) if r['source']==first_source);begin=out.pop(first)
        last=next(i for i,r in enumerate(out) if r['source']==last_source);end=out.pop(last)
        out=[begin,*out,end]
    return out

def labels(f):
    # Opaque random labels carry neither family ordinal nor reliability orientation.
    rng=np.random.default_rng(918354+f)
    names=[f'{int(x):012x}' for x in rng.integers(0,2**48,size=4)]
    return ['Source-'+x for x in names[:2]],['object-'+x for x in names[2:]]
