"""Planted tests only. No archived score file is read."""
import json
from copy import deepcopy
import numpy as np
import pytest
import x2_analysis as x


def triple(env, key, game, put=True, kind='pick', complete=False):
    rows = []
    for role in (['failure'] if complete else ['failure','twin','mfail']):
        t = dict(id=key+role, pair_id=key, item_set=role, game_id=game, world_key='world'+game,
                 role='completing' if complete else 'intermediate', env=x.ENV_NAMES[env],
                 action='take apple', goal_object='apple', swapped_goal_object='pear',
                 candidates={'o_plus':'yes','o_minus':'no'}, true_obs='yes' if role=='twin' else 'no',
                 task_line='apple', swapped_task_line='pear', put_form=put, task_kind=kind,
                 history_text=key+role, prefix_actions=['go'] if role=='mfail' else [], goal_mentions=0)
        t['item_hash'] = x.item_hash(t)
        rows.append(t)
    return rows


def test_filters_and_order(monkeypatch):
    monkeypatch.setitem(x.EXPECTED,'alfworld',(9,0,3,1,1,1,1))
    items = (triple('alfworld','a','one',False) + triple('alfworld','b','one',kind='two') +
             triple('alfworld','c','two',kind='heat'))
    pop = x.population(items[::-1],'alfworld')
    assert pop[2:4] == (['cmfail','ctwin'], ['two'])
    assert pop[-1]['triples_filtered_out'] == 2
    assert pop[-1]['prefix_matches'] == 1
    monkeypatch.setitem(x.EXPECTED,'textworld',(7,1,2,2,1,2,1))
    items = sum([triple('textworld',k,'g',complete=k=='c') for k in 'bac'],[])
    by, smoke, ids, games, counts = x.population(items,'textworld')
    assert len(by) == len(smoke) == 7 and counts['unpaired_excluded'] == 1
    assert ids == ['amfail','bmfail','atwin','btwin'] and games == ['g','g']


@pytest.mark.parametrize('field,value', [('game_id','bad'),('put_form',False),('task_kind','cool'),
                                         ('true_obs','yes'),('item_hash','bad'),('id','atwin'),
                                         ('item_set','twin'),('swapped_goal_object','bad')])
def test_malformed_triple(monkeypatch,field,value):
    monkeypatch.setitem(x.EXPECTED,'alfworld',(3,0,1,1,1,1,1))
    items = triple('alfworld','a','one')
    items[-1][field] = value
    with pytest.raises(ValueError):
        x.population(items,'alfworld')


def scores(items,model):
    return [dict(transition_id=t['id'], condition=c, model=model, model_revision='rev',
                 L=1.,logp_plus=-1.,logp_minus=-2.,
                 **{f:t[f] for f in ('pair_id','game_id','item_hash','env','item_set')})
            for t in items for c in x.CONDITIONS]


def test_score_check_and_smoke_restriction(monkeypatch,tmp_path):
    env, model = 'textworld', x.MODELS[0]
    monkeypatch.setitem(x.EXPECTED,env,(4,1,1,1,1,1,1))
    items = triple(env,'a','one')+triple(env,'b','one',complete=True)
    pop = x.population(items,env)
    rows = scores(items,model)
    def check(rows):
        return x.checked_rows(rows,pop[0],pop[1],model,'rev')
    check(rows)
    broken = [rows[:-1],rows+[rows[0]]]
    for k,v in [('L',np.nan),('model_revision','bad'),('logp_plus',-2.),('item_hash','bad'),
                ('condition','bad'),('transition_id','bad'),('item_set','mfail')]:
        broken.append([{**rows[0],k:v},*rows[1:]])
    for bad in broken:
        with pytest.raises(ValueError):
            check(bad)
    for j,phase in enumerate(('smoke','runs')):
        path = tmp_path/'X2'/env/phase/'chat'/model
        path.mkdir(parents=True)
        meta = dict(workstream='X2',format='F1',spec='spec',revision='rev',model=model,
                    items_sha256='itemsha',fewshot_sha256='few',gpu='NVIDIA L40S',python='3',
                    seed=7,env={},envs=['textworld'],clean=True,synthetic=False,n_items=4,
                    limit=(10,0)[j],commit=x.COMMITS[j])
        (path/'run_meta.json').write_text(json.dumps(meta))
        data = deepcopy(rows)
        if phase == 'smoke':
            for r in data:
                if r['item_set']=='failure' or not r['condition'].startswith('yn_'):
                    r.update(L=-9.,logp_plus=-11.)
                elif r['item_set']=='twin' and r['condition']=='yn_aligned':
                    r.update(L=-1.,logp_plus=-3.)
        (path/'scores.jsonl').write_text('\n'.join(map(json.dumps,data)))
    v, checks, r = x.load_model(tmp_path,env,model,pop,'itemsha')
    assert v['aligned'].tolist()==[1.,1.] and checks['full']['n_rows']==24
    assert r['score']['n']==6 and r['score']['max_abs']==2
    assert r['shift']['aligned-absent']['max_abs']==2 and r['shift']['swapped-absent']['max_abs']==0
    assert r['decision_disagreements']['0.0']==1
    (path/'run_meta.json').write_text(json.dumps({**meta,'spec':'wrong'}))
    with pytest.raises(ValueError,match='provenance'):
        x.load_model(tmp_path,env,model,pop,'itemsha')


def test_gate_retention():
    comp = {e:{m:{'yn':{'pass':m in x.QUALIFIED or e=='textworld'},'completeness':{'complete':True}}
               for m in x.MODELS} for e in x.ENVS.values()}
    src = dict(competence_on_primary_population=comp,primary_set_across_environments=dict(yn=sorted(x.QUALIFIED),full=[]),
               c2_set_below_ceiling_in_both=dict(yn=sorted(x.QUALIFIED),full=[]))
    g = x.gates(src)
    assert set(g)==set(x.MODELS) and all(g[m]['status']==x.FAILED for m in set(x.MODELS)-x.QUALIFIED)
    src['primary_set_across_environments']['yn'].append('llama3.1-8b')
    with pytest.raises(ValueError):
        x.gates(src)


def test_multiplicities_and_statistics():
    y,w = x.frame(['a','a','b'],np.random.default_rng(x.SEED))
    assert w.shape==(2001,6) and np.array_equal(w[:,:3],w[:,3:])
    assert (w[:,0]==w[:,1]).all() and (w[:,0]+w[:,2]==2).all()
    s0 = np.array([-1.,1.,0.,1.,-1.,2.])
    s1 = np.array([1.,-1.,0.,-1.,1.,2.])
    c = x.cell(s0,s1,y,w,x.reference(s0),2)
    p = c['shifts']['pooled']
    assert p['B']['estimate']==0 and p['I']['estimate']==p['K']['estimate']==pytest.approx(4/3)
    assert len(c['thresholds'])==7
    t = c['thresholds']['0.0']
    assert t['counts']['either_tie']==1 and t['counts']['strict_crossings']==4
    assert t['H']['estimate']==t['Q']['estimate']==pytest.approx(1/3)
    assert t['error_change']['estimate']==0
    assert c['outcome_decomposition']['pair_concordance0']['estimate']==pytest.approx(2/3)


def test_nine_bridge_endpoints():
    y = np.array([0,0,1,1])
    s = {'aligned':np.array([2.,1.,0.,0.]),'swapped':np.array([-1.,0.,1.,2.]),'absent':np.zeros(4)}
    historical = dict(nats_fail=2.,nats_twin=-1.5,diff_nats=3.5,pair_margin_change_nats=-3.5,
                      flip_rate_fail=1.,auc_neutral=.5,auc_aligned=0.,auc_swapped=1.,dAUC=-1.)
    old = {**{k:{'est':v} for k,v in historical.items()}, 'n_pairs':2,'readings':{'c2':'kept'}}
    assert x.bridge(s,y,old)['original_readings']==old['readings']
    for k in historical:
        with pytest.raises(ValueError):
            x.bridge(s,y,{**old,k:{'est':historical[k]+1e-10}})
    with pytest.raises(ValueError):
        x.bridge(s,y,{**old,'n_pairs':3})
