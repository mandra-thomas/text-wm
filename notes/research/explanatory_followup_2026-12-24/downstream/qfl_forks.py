"""First-divergence CPU forks on the released QFL development games only."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess

from wf.research.qfl import specs, loop
from wf.research.ds_pa.closed_loop_depdag import BUDGETS, topdown_chain_candidates as propose
from wf.research.ds_pa.dep_env import EnvState

COMMIT = 'd3703a681cdc5ad2318e7688e35b54713ac9ee8f'
ROOT = Path(loop.__file__).resolve().parents[3]
PUBLIC = 'notes/research/paperA_cpu/QFL_development_analysis_2026-12-24/'
MODEL = 'qwen3.5-9b'
RUNDIR = PUBLIC+'runs/qfl_dev/'+MODEL+'/'
SOURCES = ('wf/research/qfl/loop.py', 'wf/research/qfl/specs.py', 'wf/research/ds/models.py',
           'wf/research/ds_pa/closed_loop_depdag.py', 'wf/research/ds_pa/dep_env.py',
           'wf/research/ds_pa/outcome_prompt.py')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def release():
    hashes = {}
    def get(name):
        blob = subprocess.check_output(['git','-C',str(ROOT),'show',COMMIT+':'+name])
        hashes[name] = hashlib.sha256(blob).hexdigest()
        return blob
    for path in SOURCES:
        require((ROOT/path).read_bytes() == get(path), 'wrong simulator checkout')
    meta = json.loads(get(RUNDIR+'run_meta.json'))
    require(meta['arms'] == ['none','oracle','out_blind','yn_blind'] and
            meta['model'] == MODEL and meta['seed'] == specs.SEED_DEV and
            meta['phase'] == 'dev' and meta['prefix_cache_enabled'] is False, 'not released development')
    files = {'out':PUBLIC+'runs/calib/'+MODEL+'/qfl_thresholds_outcome.json',
             'yn':'data/ds_pa/dscl_calib_v1.json'}
    tau = {}
    for ro,path in files.items():
        tau[ro] = json.loads(get(path))['models'][MODEL]
        require(hashes[path] == meta['thresholds'][loop.READOUT_NAME[ro]]['sha256'], 'threshold drift')
    eps, scores = ([json.loads(line) for line in get(RUNDIR+name+'_shard0.jsonl').splitlines()]
                   for name in ('episodes','scores'))
    require(len(eps)==240 and len(scores)==2973 and
            all(r['phase']=='dev' and r['seed']==specs.SEED_DEV and r['model']==MODEL
                for r in eps+scores) and all(r['line']=='blind' for r in scores), 'release shape')
    models = loop.ReplayModel.from_cache_rows(scores, MODEL,'dev',specs.SEED_DEV)
    require(sum(len(m.table) for m in models.values()) == len(scores), 'duplicate query key')
    orig = {(r['game_id'],r['arm']):r for r in eps}
    require(len(orig)==len(eps), 'duplicate episode')
    games = specs.phase_specs('dev')
    for game in games:
        ctx = {k:orig[game.game_id,'none'][k] for k in
               ('phase','seed','model','run_id','device','host','slurm_job_id')}
        regenerated = loop.run_episode_qfl(game,models,tau,[loop.ARMS_BY_NAME[a] for a in meta['arms']],
                                           cross_score=False,context=ctx)
        for row in regenerated:
            require(row == orig[game.game_id,row['arm']], 'failed native trace replay')
    return games, orig, models, tau, dict(commit=COMMIT, run_commit=meta['commit'], sha256=hashes)


class Missing(Exception):
    """First unresolved full menu. No decision has been made at this state."""
    def __init__(self, state, ro, line, candidates):
        self.needed = dict(history_sha256=loop.history_sha(state), readout=ro, line=line,
                           step=state.step_idx, n=len(candidates))
        super().__init__(self.needed)


def threshold_policy(ro, line, tau, scorer):
    """Strict finite-score replay of QFL A1. Only the pinned loader verifies provenance."""
    require(ro in loop.READOUTS and line in loop.LINES and math.isfinite(tau), 'bad policy')
    require(type(scorer) is loop.ReplayModel, 'cache-only replay')
    require(line == 'blind', 'QFL development excludes task-line scoring')
    loop.assert_prefix_cache_off(scorer)
    def choose(state, candidates):
        if len(candidates)==1:
            return candidates[0]
        history = loop.history_sha(state)
        messages = [loop.build_messages(state, act, ro, line) for act in candidates]
        meta = [dict(action=act, game_id=state.spec.game_id, history_sha=history,
                     readout=ro, line=line, cond=line) for act in candidates]
        try:
            result = scorer.score_group(messages,meta)
        except loop.CacheMiss as exc:
            if 'prompt_sha mismatch' in str(exc):
                raise
            raise Missing(state, ro, line, candidates) from exc
        require(len(result)==len(candidates), 'truncated menu')
        values = [float(row['L_raw']) for row in result]
        require(all(map(math.isfinite,values)), 'invalid score')
        return next((a for a,v in zip(candidates,values,strict=True) if loop.round_grid(v)>tau), candidates[0])
    return choose


def advance(state, choice):
    menu = propose(state.spec,state.history)
    require(choice in menu, 'not in proposer menu')
    return state.step(choice)[0]


def active(state):
    return not state.done and state.step_idx<BUDGETS[state.spec.depth]


def follow(state, first, policy):
    st = state.copy()
    start = st.step_idx
    advance(st,first)
    while active(st):
        menu = propose(st.spec, st.history)
        if not menu:
            break
        try:
            act = policy(st, menu)
        except Missing as exc:
            return dict(missing=exc.needed)
        advance(st, act)
    return dict(cost=st.step_idx-start, won=bool(st.won),
                actions=[a for a,o in st.history[start:]])


def fork(game, policy_a, policy_b):
    """First letter denotes forced choice, second letter denotes continuation."""
    st = EnvState(spec=game,inv=list(game.initial_inv))
    while active(st):
        menu = propose(game,st.history)
        if not menu:
            break
        a,b = policy_a(st,menu),policy_b(st,menu)
        if a==b:
            advance(st,a)
            continue
        result = dict(t=st.step_idx, prefix=[a0 for a0,o in st.history], a=a,b=b,
                      a_works=st.is_feasible(a),b_works=st.is_feasible(b))
        for i,act in [('A',a),('B',b)]:
            for j,policy in [('A',policy_a),('B',policy_b)]:
                result[i+j] = follow(st,act,policy)
        for k,left,right in [('first_under_B','AB','BB'),('first_under_A','AA','BA'),
                             ('diagonal','AA','BB'),('later_after_A','AA','AB'),
                             ('later_after_B','BA','BB')]:
            if all('cost' in result[q] for q in (left,right)):
                result[k] = result[left]['cost']-result[right]['cost']
        if 'first_under_A' in result and 'first_under_B' in result:
            result['interaction'] = result['first_under_A']-result['first_under_B']
            require(result['diagonal']==result['first_under_B']+result['later_after_A']
                    ==result['first_under_A']+result['later_after_B'], 'fork algebra')
        return result
    return dict(t=None, diagonal=0, prefix=[a for a,o in st.history])


def summarize(games, orig, arms, policies):
    rows, counts = {}, Counter()
    for game in games:
        gid = game.game_id
        row = rows[gid] = fork(game,*policies)
        aa,bb = (orig[gid,arm] for arm in arms)
        require(row['diagonal']==aa['steps_used']-bb['steps_used'], 'diagonal cost')
        for diag,ref in [('AA',aa),('BB',bb)]:
            suffix = [] if row['t'] is None else row[diag]['actions']
            require(row['prefix']+suffix == [s['action'] for s in ref['trace']], 'diagonal trace')
        if row['t'] is None:
            counts['no_divergence']+=1
            continue
        counts['divergent']+=1
        counts['later_than_initial']+=int(row['t']>0)
        counts['all_four']+=int('interaction' in row)
        for k in ('AB','BA'):
            if 'missing' in row[k]:
                counts[k+'_blocked']+=1
                counts[k+'_first_missing_candidates']+=row[k]['missing']['n']
            else:
                counts[k+'_complete']+=1
    return dict(arms=arms,counts=dict(counts),games=rows)


def run():
    games,orig,models,tau,inputs = release()
    budgets = Counter(BUDGETS[g.depth] for g in games)
    work = {}
    for ro in ('out','yn'):
        traces = [orig[g.game_id,ro+'_blind']['trace'] for g in games]
        sizes = [[len(step['cands']) for step in trace if len(step['cands'])>1] for trace in traces]
        require(all(sizes), 'game without a multi-action decision')
        n = sum(map(sum,sizes))
        require(n==len(models[ro].table),'incomplete query coverage')
        work[ro] = dict(initial_menu_prompts=sum(s[0] for s in sizes),
                        maximum_prefix_prompts=n, maximum_prefix_menus=sum(map(len,sizes)),
                        n_blind_steps=sum(map(len,traces)))
    choose = lambda ro: threshold_policy(ro,'blind',tau[ro]['blind']['tau_fpr10'],models[ro])
    blind = summarize(games,orig,['out_blind','yn_blind'],[choose('out'),choose('yn')])
    first = lambda st,menu: menu[0]
    oracle = lambda st,menu: next((a for a in menu if st.is_feasible(a)),menu[0])
    programmed = summarize(games,orig,['none','oracle'],[first,oracle])
    require(programmed['counts']['all_four']==programmed['counts']['divergent'], 'programmed forks missing')
    return dict(inputs=inputs,n_games=len(games),budgets={str(k):v for k,v in budgets.items()},validated_episode_records=len(orig),
                hypothetical_prefix_counts_only_no_development_scoring=work,blind_readout_feasibility=blind,programmed=programmed)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n')
