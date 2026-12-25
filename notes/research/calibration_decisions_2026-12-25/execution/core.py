"""Exact-history replay and physical bounds. The D3 sources are byte copies."""
from pathlib import Path
import hashlib, json, math, sys
from collections import Counter
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'d3'))
from wf.research.ds_pa import closed_loop_depdag as cl
from wf.research.ds import models
from wf.research.ds_pa import dep_env
for module in (cl, models, dep_env):
    if HERE/'d3' not in Path(module.__file__).resolve().parents:
        raise RuntimeError('import drift')
SPEC = cl.build_specs(30, 20261218)
LETTERS = {'A':'aware','B':'blind','N':'neutral','S':'swapped'}
MODEL = 'qwen3.5-9b'
MODELS = [MODEL, 'qwen3-8b','mistral-7b-v0.3','gemma4-31b-it']
CALIB = HERE/'d3/data/ds_pa/dscl_calib_v1.json'
PIN = '88aa641ad58b5ed780b86932b6de9fa01ad80202ffff063822c913e8be61a4b5'
PLAN = 'd6eae17529df3aa7162ef3721d7720a6bb33c7ebeb69833ead553bdbf415b531'
def req(x,reason):
    if not x: raise ValueError(reason)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def key(msg): return hashlib.sha256(encode(msg)).hexdigest()
def write(p,x): p.write_bytes(encode(x)+b'\n')
def read(p): return json.loads(p.read_bytes())
def lines(p): return [json.loads(s) for s in p.read_bytes().splitlines()]
def start(sp): return cl.EnvState(spec=sp,inv=list(sp.initial_inv))
def menu(st): return cl.topdown_chain_candidates(st.spec,st.history)
req(sha(CALIB)==PIN and sha(HERE/'PROTOCOL.md')==PLAN,'bad calibration or plan')
CAL = read(CALIB)
req(CAL['dscl_seed']==20261218 and CAL['source_seed']==20261217 and CAL['n_calib_states']==1432,'calibration population')
def cutoffs(model): return {c:v['tau_fpr10'] for c,v in CAL['models'][model].items()}

def source(rows,sp):
    """Reconstruct exact visible messages and reject inconsistent duplicated answers."""
    table={}
    for cond,r in rows.items():
        st=start(sp)
        for t in r['trace']:
            actions = menu(st)
            req(actions==t['cands'] and st.step_idx==t['t'],'candidate or time drift')
            scores=t['scores']
            if scores:
                parts = ({cond.removesuffix('_argmax'):scores['L']} if 'L' in scores else
                         {'aware':scores['La'],'blind':scores['Lb']})
                for prompt,vals in parts.items():
                    req(len(vals)==len(actions)>1, 'singleton scored or missing candidate')
                    for a,v in zip(actions,vals):
                        req(math.isfinite(v) and cl.round_grid(v)==v,'grid')
                        k=key(st.messages_for(a,prompt))
                        req(table.setdefault(k,v)==v,'score conflict')
            req(st.step(t['action'])[0]==t['ok'],'transition drift')
    return table

class Replay:
    mock=False
    def __init__(self,table): self.table=table
    def score_group(self,msgs,meta=None):
        req(meta is None,'oracle metadata')
        return [dict(L_raw=self.table[key(m)]) for m in msgs]

def check_original(rows,sp,tau):
    table=source(rows,sp)
    fresh=cl.run_episode_all_conditions(sp, Replay(table),tau,cl.CONDITIONS,log_trace=True)
    for r in fresh:
        old=rows[r['cond']]
        req(r==old, (sp.game_id,r['cond'],[k for k in r.keys()|old.keys() if r.get(k)!=old.get(k)]))
    return table

def physical(st,memo):
    """Only for unscored physical extrema. No menu scores are obtained from this memo."""
    if st.done:return (0,0,0,0)
    done,failed=set(),set()
    for a,o in st.history:
        if o=='Nothing happens.': failed.add(a)
        else: done.add(a);failed.clear()
    ident=(tuple(sorted(st.inv)),frozenset(done),frozenset(failed))
    if ident in memo:return memo[ident]
    actions=menu(st)
    req(actions,'no available action')
    kids=[]
    for a in actions:
        nxt=st.copy();nxt.step(a);kids.append(physical(nxt,memo))
    q=len(actions) if len(actions)>1 else 0
    result=(1+min(x[0] for x in kids),1+max(x[1] for x in kids),
            q+min(x[2] for x in kids),q+max(x[3] for x in kids))
    memo[ident]=result
    return result

def prefix(sp,cell,tau,table,memo,best=False):
    st=start(sp)
    p=LETTERS[cell[0]]
    cutoff=tau[LETTERS[cell[1]]]
    seen=0
    while not st.done:
        acts=menu(st);idx=0
        if len(acts)>1:
            keys=[key(st.messages_for(a,p)) for a in acts]
            if any(k not in table for k in keys):
                lo,hi,qlo,qhi=physical(st,memo)
                req(st.step_idx+hi<=cl.BUDGETS[sp.depth],'exceeds cap')
                return dict(lo=st.step_idx+lo,hi=st.step_idx+hi,steps=st.step_idx,complete=False,
                            seen=seen,missing_now=sum(k not in table for k in keys),remaining_max=qhi)
            scores=[table[k] for k in keys];seen+=len(keys)
            idx=next((i for i,x in enumerate(scores) if x>cutoff),
                     max(range(len(acts)),key=scores.__getitem__) if best else 0)
        st.step(acts[idx])
    return dict(lo=st.step_idx,hi=st.step_idx,steps=st.step_idx,complete=True,seen=seen,
                missing_now=0,remaining_max=0)

def rollout(sp,cell,tau,scorer):
    p=LETTERS[cell[0]]
    return cl.run_episode_all_conditions(sp,scorer,{p:tau[LETTERS[cell[1]]]},[p],log_trace=True)[0]

def summarize(row):
    tr=row['trace'];n=len(tr)
    r=Counter(steps=row['steps_used'] if row['won'] else row['budget'],win=int(row['won']),
              missed=row['n_useful_rejected'],fail=row['n_fails'],n=1,excess=row['excess_steps'],
              infeas=row['n_infeas_tot'],feas=row['n_feas_tot'],
              infeas_acc=row['n_infeas_acc'],feas_acc=row['n_feas_acc'])
    req(n==row['steps_used'] and (row['won'] or n==row['budget']),'bad endpoint')
    for i,t in enumerate(tr):
        singleton=len(t['cands'])==1
        route='bypass' if singleton else 'default' if t['fb'] else 'passed'
        r[route]+=1
        if not singleton:
            r['scored']+=1
            r['ties']+=t['scores']['L'].count(t['scores']['tau'])
        if not t['ok']:
            r['failed_'+route]+=1
            if i+1<n:
                r['followed']+=1;r['recovered']+=tr[i+1]['ok']
                later=next((j-i for j in range(i+1,n) if tr[j]['ok']),None)
                if later is not None:r['progress']+=1;r['lag']+=later
    req(r['default']==row['n_all_rejected_fallback'] and r['fail']==sum(r['failed_'+k] for k in ('bypass','default','passed')),'route')
    return r
