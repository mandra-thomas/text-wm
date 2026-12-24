"""Run with QFL_CHECKOUT pointing to a d3703a68 checkout for the isolated QFL tests."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ced_components import Population, diagnostic, pinned_panel


def test_population_and_conditioning():
    # Uniform game, uniform menu. First game has a single harmful switch,
    # second has one helpful switch, one tied switch and two unchanged actions.
    p = Population(['g1']+['g2']*4)
    s = np.array([1,1,1,0,0],bool)
    y = np.array([1,-1,0,0,0])
    d = diagnostic(p,s,y,{})['observed']
    assert d['switch_rate']['estimate']==.75
    assert d['cost']['estimate']==.375
    assert d['conditional_cost']['estimate']==.5
    assert d['worse_given_nonzero']['estimate']==.8
    with pytest.raises(ValueError,match='without switch'):
        diagnostic(p,~s,y,{})
    with pytest.raises(ValueError,match='severity'):
        diagnostic(p,s,2*y,{})


def test_auroc_and_direction_unavailable():
    p = Population(['g1','g2','g2','g2'])
    s = np.array([1,0,1,0],bool)
    x = np.array([2,2,1,0])
    # First positive ties one negative, beats one; second loses one, beats one.
    assert p.auc(x,s,p.all)['estimate']==pytest.approx(.75*.75+.25*.5)
    assert p.auc(x,s,p.all,x)['estimate']==0
    assert p.auc(x,p.all,p.all)['estimate'] is None
    d = diagnostic(p,s,np.zeros(4),{})['observed']
    assert d['worse_given_nonzero']['estimate'] is None


def test_zero_cost_forecast_contributions():
    p = Population(['g1','g2','g3','g4'])
    row = dict(worse=np.full(4,.1),better=np.full(4,.2),switch=np.full(4,.5),
               cost=np.array([1.,2.,1.,-1.]))
    d = diagnostic(p,np.array([0,1,1,1],bool),np.array([0,0,1,-1]),
                   {k:row for k in ('mean','structure','donor_geometry')})
    parts = d['diagnostics']['donor_geometry']['cost_mse_contributions']['zero']
    assert [parts[k]['estimate'] for k in ('same_action','tie_switch','worse','better','all')]==[.25,1,-.25,-.25,.75]


@pytest.mark.parametrize("support", [1,4,5])
def test_sparse_stratum_support_with_all_game_denominator(support):
    # Eight games, two menus each. The first game has two improvements.
    # Each other supporting game has one, which distinguishes games from events.
    pop = Population(np.repeat(np.arange(8),2))
    improves = np.zeros(16,bool)
    improves[:support*2:2]=True
    improves[1]=True
    row = dict(worse=np.full(16,.1), better=np.full(16,.2), switch=np.full(16,.5),
               cost=np.full(16,-1.))
    d = diagnostic(pop, improves, -improves.astype(int),
                   {k:row for k in ('mean','structure','donor_geometry')})
    mass = d['observed']['strata']['better']['mass']
    part = d['diagnostics']['donor_geometry']['cost_mse_contributions']['zero']['better']
    assert mass['support']==part['support']==support
    assert mass['estimate']==-part['estimate']==(support+1)/16
    assert mass['invalid']==part['invalid']==0
    for point in (mass,part):
        if support<5:
            assert point['interval'] is None and 'five supporting' in point['suppressed']
        else:
            assert point['interval'] is not None and point['suppressed'] is None


def test_no_unknown_panel_decoded(tmp_path):
    (tmp_path/'current').mkdir()
    (tmp_path/'current'/'panel.json').write_bytes(b'not JSON')
    with pytest.raises(ValueError, match='digest before decoding'):
        pinned_panel(tmp_path,'current','0'*64)


def test_published_counts_and_interval_guards():
    metrics=json.loads(Path(__file__).with_name('ced_metrics.json').read_text())
    assert len(metrics['models'])==2 and metrics['regret_histogram']==[711,2049]
    for results in metrics['models'].values():
        assert len(results)==5
        for r in results.values():
            o = r['observed']
            assert sum(x['count'] for x in o['strata'].values())==552
            assert o['switch_rate']['estimate']*o['conditional_cost']['estimate']==pytest.approx(o['cost']['estimate'])
            for d in r['diagnostics'].values():
                assert d['direction_auc']['support']>=5 or d['direction_auc']['interval'] is None
                for parts in d['cost_mse_contributions'].values():
                    assert sum(v['estimate'] for k,v in parts.items() if k!='all')==pytest.approx(parts['all']['estimate'])
                    for name,group in o['strata'].items():
                        assert group['mass']['support']==parts[name]['support']==group['games']
                        if group['games']<5:
                            assert group['mass']['interval'] is None and parts[name]['interval'] is None


def test_exact_qfl_release_and_missing_policy(tmp_path):
    root = os.getenv('QFL_CHECKOUT')
    if not root:
        pytest.skip('Set QFL_CHECKOUT to the d3703a68 simulator checkout')
    here = Path(__file__).parent.resolve()
    script = """
import qfl_forks as q
import json,sys
data=q.run()
assert data==json.load(open('qfl_metrics.json'))
assert data['programmed']['counts']['all_four']==60
assert all(r['first_under_B']==1 for r in data['programmed']['games'].values())
assert data['blind_readout_feasibility']['counts']['all_four']==2
game=q.specs.phase_specs('dev')[0]
state=q.EnvState(spec=game,inv=list(game.initial_inv))
menu=q.propose(game,[])
for line in ('aware','neutral','swapped'):
    try:
        q.threshold_policy('out',line,0,q.loop.ReplayModel({}))
    except ValueError as err:
        assert 'excludes task-line' in str(err)
    else:
        raise AssertionError('development task lines forbidden')
a=q.threshold_policy('out','blind',0,q.loop.ReplayModel({}))
try:
    q.fork(game,a,a)
except q.Missing as exc:
    assert exc.needed['line']=='blind' and exc.needed['step']==0
else:
    raise AssertionError('missing scores should stop')
def bad_scores():
    return {q.loop.replay_key(game.game_id,q.loop.history_sha(state),act,'out','blind'):(1.,1.,'bad') for act in menu}
try:
    q.threshold_policy('out','blind',0,q.loop.ReplayModel(bad_scores()))(state,menu)
except q.loop.CacheMiss:
    pass
else:
    raise AssertionError('prompt mismatch should be fatal')
first=lambda st,m:m[0]
assert q.fork(game,first,first)['t'] is None
q.follow(state,menu[0],first)
assert not state.history and state.step_idx==0 and state.inv==list(game.initial_inv)
"""
    subprocess.run([sys.executable,'-B','-c',script],cwd=here,
                   env=dict(os.environ,PYTHONPATH=root),check=True)
