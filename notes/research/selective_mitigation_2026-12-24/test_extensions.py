import numpy as np
from scipy.special import expit
import extensions as e

def fixture():
    item,h,q,s=np.meshgrid(np.arange(96),np.array(['H0','Hn','Hf','Hs']),np.arange(-2,3),np.array([1,-1]),indexing='ij')
    d={k:v.ravel() for k,v in dict(item=item,h=h,q=q,s=s).items()}
    d['B']=np.select([d['h']=='H0',d['h']=='Hn',d['h']=='Hf'],[0,np.log(.3),-30],default=30)
    d['p0']=np.select([d['h']=='H0',d['h']=='Hn',d['h']=='Hf'],[.5,.3/1.3,0],default=1)
    d['e']=d['s']*d['q']*np.log(3)
    d['truth']=d['p0']*np.exp(d['e'])/(1-d['p0']+d['p0']*np.exp(d['e']))
    d['projected']=d['e']; d['rule']=d['e']; d['ordinary']=d['e']; d['blind']=np.zeros(len(q.ravel())); d['L']=d['B']+d['e']
    return d

def test_projection_controls_have_known_values():
    d=fixture()
    assert np.max(abs(e.feature(d,'reliability_pair')-d['e']))<1e-12
    assert np.max(abs(e.feature(d,'naming_pair')-d['e']))<1e-12
    assert np.max(abs(e.feature(d,'equal_query')))<1e-12

def test_train_mean_ignores_test_outlier():
    d=fixture(); tr=e.subset(d,d['item']<48); te=e.subset(d,d['item']>=48)
    te['projected'][:]=900
    assert np.max(abs(e.mean_feature(tr,te,'projected')-te['e']))<1e-12

def test_lookup_and_bayes_rule_known_truth():
    d=fixture(); p,n,c=e.crossfit(d,'lookup')
    assert np.max(abs(p-d['truth']))<1e-12
    p,n,c=e.crossfit(d,'rule')
    assert np.max(abs(p-d['truth']))<1e-6

def test_regret_uses_named_truth_and_strict_action_threshold():
    d=fixture(); p=d['truth']; n=d['p0']; m=e.metrics(d,p,n)
    assert m['all']['mse']==0
    assert m['all']['regret_0.65']==0
    assert m['all']['legitimate_update_error']==0

def test_aligned_shuffle_keeps_constant_update():
    d=fixture(); p,_,_=e.crossfit(d,'projected'); q,_,_=e.crossfit(d,'shuffle')
    assert np.max(abs(p-q))<1e-12
