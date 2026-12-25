"""Python 3.10+ with NumPy. Run python reproduce.py from any directory."""
from pathlib import Path
import csv
import numpy as np

def main():
    with Path(__file__).with_name('paired.csv').open() as f:
        rows=list(csv.DictReader(f))
    cells=[(mode,str(d)) for mode in ('explicit','history_only') for d in (2,3,4)]
    if [(r['display'],r['depth']) for r in rows] != [c for c in cells for _ in range(10)]:
        raise ValueError('expected ten games in each of six ordered cells')
    data=np.array([[int(r[k]) for k in ('native','prerequisite','minimum','native_success','prerequisite_success')] for r in rows])
    if not (np.all(data[:,1]==data[:,2]) and np.all(data[:,0]>data[:,1]) and np.all(data[:,3:]==1)):
        raise ValueError('paired control integrity check failed')
    x=np.column_stack((data[:,:3],data[:,0]-data[:,1]))
    rng=np.random.default_rng(24122473)
    idx=rng.integers(0,10,size=(20000,6,10))+10*np.arange(6)[None,:,None]
    boot=x[idx].mean(axis=2).mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    if not np.array_equal(x.sum(axis=0),[1016,343,343,673]):
        raise ValueError('unexpected totals')
    np.testing.assert_allclose(lo*60,[974,337,337,637])
    np.testing.assert_allclose(hi*60,[1058,349,349,709])
    for name,mean,l,h in zip(['native','prerequisite','minimum','saved'],x.mean(axis=0),lo,hi):
        print(f'{name:13s} {mean:.6f} [{l:.6f}, {h:.6f}]')
    print('Success counts',data[:,3:].sum(axis=0).tolist(),'of',len(data))

if __name__=='__main__':
    main()
