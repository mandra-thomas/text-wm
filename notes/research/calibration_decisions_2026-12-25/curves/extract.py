"""Optional source audit. Only reads the main D3 archive and prior CPU runner."""
import argparse, json, sys
from pathlib import Path
from collections import Counter
p=argparse.ArgumentParser()
p.add_argument('crafting',type=Path,help='Archived crafting audit directory')
p.add_argument('runs',type=Path,help='Parent of dscl_depdag')
a=p.parse_args()
sys.path.insert(0,str(a.crafting.resolve()))
from audit import archive
from core import MODELS, SPEC, start, menu, req, read, cutoffs, CAL, sha, PIN, key, cl
from dataclasses import asdict
prompts=['aware','blind','neutral','swapped']
assert key([asdict(s) for s in SPEC])=='0b3b5d3fa6b6afd8452bf3fe434e623099c98d6feefd4d117dd494ef3a97a193'
panel=[]
for sp in SPEC:
    st=start(sp)
    cands=menu(st)
    assert cands[0]=='craft '+sp.goal_item and len(set(cands))==len(cands)>1
    feasible=[];regret=[]
    for candidate in cands:
        nxt=st.copy()
        ok,_=nxt.step(candidate)
        feasible.append(ok)
        regret.append(1+nxt.cost_to_go()-st.cost_to_go())
    assert not feasible[0] and any(feasible)
    assert regret==[int(not v) for v in feasible]
    panel.append(dict(game=sp.game_id,depth=sp.depth,obs=sp.obs_mode,actions=cands,feasible=feasible,regret=regret))
assert len(set(row['game'] for row in panel))==180
assert list(Counter((r['depth'],r['obs']) for r in panel).values())==[30]*6
models={}
for model in MODELS:
    games,files,_,manifest=archive(a.runs,model)
    assert manifest=='1a41b8b01658180a56f3a450c4f8bd5150982bee514010cdac0eefd6fedac9bd'
    ref=read(a.crafting/'results'/model/'replay.json')
    assert len(ref)==len(panel)
    scores={p:[] for p in prompts}
    tau=cutoffs(model)
    for row,prior in zip(panel,ref):
        assert row['game']==prior['game']
        for name,tag in zip(prompts,'ABNS'):
            rec=games[row['game']][name]
            t=rec['trace'][0]
            assert rec['depth']==row['depth'] and rec['obs_mode']==row['obs']
            assert t['t']==0 and t['cands']==row['actions'] and t['feas']==row['feasible']
            v=t['scores']['L']
            assert len(v)==len(t['cands']) and all(cl.round_grid(x)==x for x in v)
            assert t['scores']['tau']==tau[name] and t['scores']['acc']==[s>tau[name] for s in v]
            assert t['scores']['L']==games[row['game']][name+'_argmax']['trace'][0]['scores']['L']
            scores[name].append(v)
            if name=='swapped': continue
            for cut,arm in zip(('aware','blind','neutral'),'ABN'):
                passing=[s>tau[cut] for s in v]
                picked=next((k for k,val in enumerate(passing) if val),0)
                old=prior['openings'][tag+'_'+arm]
                assert old['fail']==int(not t['feas'][picked]) and old['default']==int(not any(passing))
                assert old['ties']==v.count(tau[cut])
                for f,k in [(True,'feas_acc'),(False,'infeas_acc')]:
                    assert old[k]==sum(hit and ok==f for hit,ok in zip(passing,t['feas']))
    models[model]=dict(revision=cl.ROSTER[model].revision,cutoffs=tau,scores=scores,hashes=files)
    print(model, len(games),sum(len(x) for x in scores['aware']),len(files))
data=dict(panel=panel,models=models,archive_sha256=manifest,calibration_sha256=PIN,seed=20261218)
Path('openings.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
