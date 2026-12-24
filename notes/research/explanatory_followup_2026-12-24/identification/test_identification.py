import numpy as np
from scipy.special import expit
from identification import examples

def test_aggregation_is_not_within_item_reversal():
    x=examples()['aggregation'];r=np.array(x['task_by_item_responses'])
    assert np.prod(r.mean(axis=1))<0
    assert np.all(r[0]*r[1]>0)

def test_equivalent_posterior_interaction_without_task_specific_weights():
    x=examples()['equivalent_posterior']
    assert x['normative_sum']==[1.,1.]
    assert abs(x['objective_minus_neutral'])>.1

def test_common_monotone_mapping_cannot_reverse_same_item_update():
    baseline=np.linspace(-10,10,101); shifts=[-3.,0.,3.]
    for update in [-2.,-.1,.1,2.]:
        for shift in shifts:
            d=expit(baseline+shift+update)-expit(baseline+shift)
            assert np.all(np.sign(d)==np.sign(update))

def test_sensitivity_interaction_does_not_imply_reversal():
    x=examples()['nonlinear_sensitivity'];r=np.array(x['task_responses'])
    assert np.max(np.abs(x['interaction']))>.5
    assert np.array_equal(np.sign(r[0]),np.sign(r[1]))
