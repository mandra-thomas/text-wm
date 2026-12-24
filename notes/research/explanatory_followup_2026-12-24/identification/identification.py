"""Exact numerical counterexamples for interpretation, not fitted model findings."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit

def examples():
    baseline=np.array([0.,-4.]); shared_update=np.array([1.,-1.])
    responses=np.array([expit(baseline+c+shared_update)-expit(baseline+c) for c in [0.,4.]])
    # Same normative posterior b+e=1, but common internal encoding x=2b+e.
    equivalent=np.array([[0.,1.],[1.,0.]])
    internal=2*equivalent[:,0]+equivalent[:,1]
    contrasts=np.array([np.tanh(internal+c)[0]-np.tanh(internal+c)[1] for c in [0.,2.]])
    e=np.array([-2.,-1.,0.,1.,2.]); by_task=np.array([np.tanh(e+c) for c in [0.,1.5]])
    increments=by_task-by_task[:,[2]]
    return {'kind':'programmed counterexamples; no language model results',
        'aggregation':{'task_by_item_responses':responses.tolist(),'task_means':responses.mean(axis=1).tolist(),'within_item_opposite_sign':(responses[0]*responses[1]<0).tolist(),
        'explanation':'A common strictly increasing readout and task shift can reverse the average when shared item updates have mixed signs. It never reverses these individual updates.'},
        'equivalent_posterior':{'prior_evidence_pairs':equivalent.tolist(),'normative_sum':equivalent.sum(axis=1).tolist(),'common_internal_encoding':internal.tolist(),'task_contrasts':contrasts.tolist(),'objective_minus_neutral':float(contrasts[1]-contrasts[0]),
        'explanation':'The prior is encoded differently from evidence, identically under both tasks. Nonlinear readout plus a task shift changes the equivalence contrast without task-specific evidence weighting.'},
        'nonlinear_sensitivity':{'evidence':e.tolist(),'task_responses':increments.tolist(),'interaction':(increments[1]-increments[0]).tolist(),
        'explanation':'Different response magnitudes alone do not reject a shifted common monotone readout.'}}

if __name__=='__main__':
    p=Path(__file__).with_name('counterexamples.json');p.write_text(json.dumps(examples(),indent=2,allow_nan=False)+'\n');print(p)
