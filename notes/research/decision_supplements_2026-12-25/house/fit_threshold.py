"""Supplement after independent lock. Fit one threshold per model and payoff on seven verb groups and test on the eighth."""
import csv,sys,gzip,json
from pathlib import Path
import numpy as np
O=Path(sys.argv[1])
def get(name):
    with (O/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def put(name,rows):
    with (O/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
verbs=np.array(json.loads(gzip.decompress((Path(__file__).parent/'inputs.json.gz').read_bytes()))['verb'])
laws=get('laws')
cells=get('cells')
raw=get('paired_scores')
rows=[];folds=[]
for tag in dict.fromkeys(x['model'] for x in cells):
    X=[]
    for law in laws:
        block=[x for x in raw if (x['model'],x['history'],x['level'])==(tag,law['history'],law['level'])]
        assert len(block)==96 and all(int(x['item'][-3:])==i for i,x in enumerate(block))
        X.append([[float(x['L_A']),float(x['L_B'])] for x in block])
    X=np.array(X)
    for b in (.25,.5,.75):
        coeff=np.array([[float(i['r_'+c])-b*float(i['w_'+c]) for c in ('A','B')] for i in laws])
        coeff[np.abs(coeff)<1e-14]=0
        weights=np.broadcast_to(coeff[:,None,:],X.shape)
        d=np.full(X.shape,-1,dtype=int)
        for v in sorted(set(verbs)):
            train=verbs!=v
            z=X[:,train,:].ravel()
            g=weights[:,train,:].ravel()/(len(laws)*int(train.sum()))
            scores,idx=np.unique(z,return_inverse=True)
            gains=np.bincount(idx.ravel(),weights=g)
            U=b+np.r_[gains[::-1].cumsum()[::-1],0.]
            # Two constant policies generalize as constants. Choose largest threshold on a training tie.
            thresholds=np.r_[-np.inf,scores[:-1],np.inf]
            threshold=thresholds[np.flatnonzero(U>=U.max()-1e-12)[-1]]
            assert abs(b+np.sum((z>threshold)*g)-U.max())<1e-12
            d[:,~train,:]=X[:,~train,:]>threshold
            folds.append(dict(model=tag,payoff=b,held_verb=v,n_test=int((~train).sum()),threshold=threshold,train_utility=U.max()))
        assert np.isin(d,[0,1]).all()
        for i,law in enumerate(laws):
            t=next(x for x in cells if (x['model'],x['history'],x['level'],float(x['payoff']))==(tag,law['history'],law['level'],b))
            test=b+(d[i]*coeff[i]).sum(1)
            assert max(test)<=float(t['oracle'])+1e-12
            rows.append(dict(model=tag,history=law['history'],level=law['level'],payoff=b,status=t['status'],
                             attempts_A=d[i,:,0].sum(),attempts_B=d[i,:,1].sum(),both_decline=np.all(d[i]==0,axis=1).sum(),
                             held_out_value=test.mean(),gain_blind=test.mean()-float(t['blind']),
                             gain_sign=test.mean()-float(t['follow_sign']),gain_oracle=test.mean()-float(t['oracle']),
                             gain_fixed=test.mean()-float(t['utility'])))
put('fitted_thresholds',folds)
put('held_out_threshold',rows)
