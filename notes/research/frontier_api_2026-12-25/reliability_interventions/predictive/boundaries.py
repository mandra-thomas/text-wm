"""Post hoc checks of threshold identities and the calibration of an extrapolated margin."""
import argparse
import numpy as np
from scipy.stats import rankdata
import predict as p


def calibrated_scores(proxy,y,folds,w):
    # Linear calibration of a continuous margin to the frequency of correct joint ordering.
    result=np.zeros((len(w),len(proxy)))
    for tr,te in folds:
        weights=w[:,tr]/w[:,tr].sum(axis=1,keepdims=True)
        mx=weights@proxy[tr]
        my=weights@y[tr]
        xc=proxy[tr]-mx[:,None]
        norm=(weights*xc**2).sum(axis=1)
        cov=(weights*xc*(y[tr]-my[:,None])).sum(axis=1)
        slope=np.divide(cov,norm,out=np.zeros(len(w)),where=norm>1e-16)
        result[:,te]=np.clip(my[:,None]+slope[:,None]*(proxy[te]-mx[:,None]),0,1)
    return result


def main(repo):
    gates,data,neutral,meta,_,_=p.inputs(repo)
    states=p.build(data,neutral)
    results=[]
    calibrations=[]
    w=np.vstack([np.ones(p.N,int),np.random.default_rng(p.SEED).multinomial(
        p.N,np.full(p.N,1/p.N),size=500)])
    for model,state in states.items():
        for (arm,h),(f,rule,y) in state.items():
            # Use exact stored integer units for strict and non-strict binary choices.
            x=data[model,arm,h,-2]
            z=data[model,arm,h,2]
            gap=x[:,0]-x[:,1]
            twice_c=x.sum(axis=1)
            attainable=(twice_c>gap)&(twice_c<=-gap)
            np.testing.assert_array_equal(attainable,np.isclose(y[:,1],0))
            ideal=(z[:,0]>0)&(z[:,1]<=0)
            if h=='H0':
                np.testing.assert_allclose(.4*y[ideal,8],y[ideal,1],atol=1e-13)
            if h=='H0' and gates[model]:
                p.require(ideal.all(),'focal coincidence')
            success=y[:,0]>0
            proxy=rule['affine'][:,4]
            # A raw linear contrast, with no absolute-value operation.
            raw=.5*f['gap'][:,2]-1.5*f['gap'][:,0]
            bneg=int((f['components'][:,0]<0).sum())
            alias=int((y[:,4]==-y[:,2]).sum())
            if gates[model]:
                p.require(bneg==0 and alias==p.N,'unexpected focal sign')
                np.testing.assert_allclose(raw,proxy,atol=1e-12)
            k=int(success.sum())
            auc='' if k in (0,p.N) else (rankdata(proxy)[success].sum()-k*(k+1)/2)/(k*(p.N-k))
            base=dict(model=model,arm=arm,history=h,all_controls=gates[model])
            results.append(dict(**base,n=p.N,correct=k,predicted=int((proxy>0).sum()),
                                true_positive=int(((proxy>0)&success).sum()),auc_margin=auc,
                                mean_margin=y[:,4].mean(),mean_proxy=proxy.mean(),
                                weak_negative_B=bneg,margin_equals_neg_reverse=alias,
                                max_raw_proxy_difference=np.max(abs(raw-proxy)),
                                favorable_optimal=int(ideal.sum()),
                                optimal_reverse=int(attainable.sum()),
                                correct_and_optimal=int((success&attainable).sum()),
                                correct_both_declined=int((success&(x<=0).all(axis=1)).sum()),
                                correct_both_attempted=int((success&(x>0).all(axis=1)).sum())))
            if not gates[model] or k in (0,p.N): continue
            split=list(p.folds(meta,arm))
            cal=calibrated_scores(proxy,y[:,0],split,w)
            alt=calibrated_scores(raw,y[:,0],split,w)
            np.testing.assert_allclose(alt,cal,atol=1e-12)
            pred,_=p.forecast((f,rule,y),(f,rule,y),split,False)
            np.testing.assert_allclose(cal[0],pred['calibrated'][:,0],atol=1e-12)
            cal_loss=(w*(cal-y[:,0])**2).sum(axis=1)/p.N
            for key in ('mean','gaps','margin_feature','raw_quadratic','affine'):
                if key=='affine':
                    loss=w@(((proxy>0)-y[:,0])**2)/p.N
                else:
                    design=p.designs(f)[key]
                    loss=np.zeros(len(w))
                    for tr,te in split:
                        est=np.clip(p.wfit(design,design,y[:,:1],tr,te,w)[:,:,0],0,1)
                        loss+=(w[:,te]*(est-y[te,0])**2).sum(axis=1)/p.N
                np.testing.assert_allclose(loss[0],np.mean((pred[key][:,0]-y[:,0])**2),atol=1e-12)
                delta=cal_loss-loss
                lo,hi=np.quantile(delta[1:],[.025,.975])
                calibrations.append(dict(**base,comparison=key,calibrated=cal_loss[0],
                                         comparator=loss[0],delta=delta[0],low=lo,high=hi))
    p.write('boundaries.csv',results)
    p.write('calibration.csv',calibrations)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',default='.')
    main(parser.parse_args().repo)
