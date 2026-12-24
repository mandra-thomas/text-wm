import copy
import numpy as np
import pytest
import matched_prediction as m

def fixture(kind='quadratic'):
    u=np.log(m.Q/(1-m.Q))/np.log(9.)
    if kind=='oracle':d=np.tile(2*np.log(m.Q/(1-m.Q)),(2,1));c=np.full(2,2*np.log(4.))
    else:d=np.array([2+3*u+1.5*u*u,-1+5*u+1.5*u*u]);c=np.array([1.2,2.4])
    grid=np.empty((32,2,5,3,3,16));sign=[1,-1,0]
    for role in range(2):
        for k in range(5):
            for ci in range(3):
                for fi in range(3):grid[:,role,k,ci,fi,:]=.5*d[role,k]*sign[fi]+.5*c[role]*sign[ci]
    return m.split(grid,[f'f{i}' for i in range(32)],{'kind':'programmed','model':'no model'})

def test_exact_native_shape_and_isolated_identity():
    t,e=fixture('oracle');f=m.forecast(t)
    for part in ('isolated','conflict'):
        np.testing.assert_allclose(np.asarray(e[part]),np.broadcast_to(f['predictions']['ideal'][part],np.asarray(e[part]).shape),atol=1e-14)
    assert np.asarray(t['D']).shape==(16,2,3,16)
    assert np.asarray(t['C']).shape==(16,2,3,16)

def test_common_curvature_separate_slopes_recovers_control():
    t,e=fixture();f=m.forecast(t);v=m.losses(f['predictions'],e,np.arange(16))
    assert all(v['role_common_curve'][k]['mae']<1e-14 for k in v['role_common_curve'])
    assert v['shared_curve']['isolated']['mae']>.1
    assert v['role_line']['isolated']['mae']>.1
    assert v['common_intercept_role_line']['isolated']['mae']>v['role_line']['isolated']['mae']

def test_no_target_in_forecast_and_exact_lock():
    t,e=fixture();f=m.forecast(t);bad=copy.deepcopy(t);bad['evaluation']=e
    with pytest.raises(ValueError,match='training-only'):m.forecast(bad)
    with pytest.raises(ValueError,match='lock'):m.evaluate(t,f,e,'0'*64,m.digest(e),20)
    bad=copy.deepcopy(e);bad['ids'][0]=t['ids'][0]
    with pytest.raises(ValueError,match='split'):m.evaluate(t,f,bad,m.digest(f),m.digest(bad),20)
    bad=copy.deepcopy(f);bad['predictions']['naming']['isolated'][0][0][0]+=1
    with pytest.raises(ValueError,match='changed'):m.evaluate(t,bad,e,m.digest(bad),m.digest(e),20)

def test_bootstrap_refits_and_references():
    t,e=fixture();d=np.asarray(t['D']);d[0]+=1;t['D']=d.tolist();f=m.forecast(t)
    v=m.evaluate(t,f,e,m.digest(f),m.digest(e),40)
    interval=v['results']['role_common_curve']['isolated']['mae_interval']
    assert interval[1]>interval[0]
    bad=copy.deepcopy(e);bad['conflict_references'][0][0][0][0][0]+=1
    with pytest.raises(ValueError,match='reference'):m.evaluate(t,f,bad,m.digest(f),m.digest(bad),20)

def test_read_only_files_and_no_invalid_arrays(tmp_path):
    p=tmp_path/'out';m.write(p,{'x':1})
    with pytest.raises(FileExistsError):m.write(p,{'x':2})
    p.write_text('{"x":1,"x":2}')
    with pytest.raises(ValueError,match='duplicate'):m.read(p)
    t,e=fixture();t['D'][0][0][0][0]=float('nan')
    with pytest.raises(ValueError,match='invalid'):m.forecast(t)


def test_bound_evaluation_and_level_order_reporting():
    t,e=fixture();f=m.forecast(t);sha=m.digest(e)
    changed=copy.deepcopy(e);changed['isolated'][0][0][0][0]+=1000
    with pytest.raises(ValueError,match='evaluation binding'):m.evaluate(t,f,changed,m.digest(f),sha,20)
    changed=copy.deepcopy(e);changed['ids'][0]='fabricated'
    with pytest.raises(ValueError,match='evaluation binding'):m.evaluate(t,f,changed,m.digest(f),sha,20)
    detail=m.detail(f['predictions'],e)['role_common_curve']
    assert np.asarray(detail['isolated']['mae']).shape==(2,2,16)
    assert np.asarray(detail['conflict']['reference_component_mean']).shape==(2,4,3,16)
    err=np.arange(2*2*16).reshape(2,2,16)
    o=m.order_changes(err)
    assert np.all(np.asarray(o['rule_1_minus_0_by_role_level_style_display_code'])==4)
    assert np.all(np.asarray(o['display_1_minus_0_by_role_level_style_rule_code'])==2)


def test_no_evaluation_diagnostics_in_forecast():
    train,evaluation=fixture();before=m.forecast(train)
    evaluation['native_interpretation_boundary']={'withheld_interpretations':['secret_target_diagnostic'],'dissociation_screen':'secret_scientific_outcome'}
    assert m.forecast(train)==before
    assert 'secret_' not in m.canonical(before)
    out=m.evaluate(train,before,evaluation,m.digest(before),m.digest(evaluation),20)
    assert out['native_interpretation_boundary']==evaluation['native_interpretation_boundary']
