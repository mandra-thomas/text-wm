"""Access only upstream released score sources. No new model calls."""
from pathlib import Path
import os
import subprocess,sys,importlib.util,hashlib,gzip,json,tempfile
import numpy as np
from stats import win
A=Path(os.environ.get('WM_DATA_ROOT','inputs'))
R=A/'research_2026-12'
D=Path(__file__).resolve().parent
COMMIT='fce9fde2addaf2924d98d0406ba17fb8eaffff0e'
sources={'measurement_commit':COMMIT}
def git(rev,name):
    raw=subprocess.check_output(['git','show',rev+':'+name])
    sources[rev+':'+name]=hashlib.sha256(raw).hexdigest()
    return raw
def checked(path,expected=None):
    raw=path.read_bytes()
    h=hashlib.sha256(raw).hexdigest()
    sources[str(path)]=h
    assert expected is None or h==expected,path
    return raw
def manifest(f):
    return {p.removeprefix('./'):h for h,p in (s.split(maxsplit=1) for s in checked(f).decode().splitlines() if s.strip())}
def helper(name,struct=False):
    path='notes/research/'+('structural_' if struct else '')+'measurement_2026-12-23/'+name+'.py'
    with tempfile.TemporaryDirectory(dir=D) as t:
        p=Path(t)/(name+'.py')
        p.write_bytes(git(COMMIT,path))
        spec=importlib.util.spec_from_file_location(name,p)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        spec.loader.exec_module(mod)
        yield mod
def matched(g):
    j=np.arange(len(g))
    return np.tile(g,2),np.repeat([False,True],len(g)),(j+len(g),j)
arms=['absent','aligned','swapped']
models=['qwen3-8b','llama3.1-8b','mistral-7b-v0.3','olmo2-7b-instruct','qwen3.5-9b','gemma4-31b-it','qwen3.8-27b']
def x1():
    for z in helper('analyze'):
        meta,ids,data,checks,repeats,hashes,src=z.load(A,Path.cwd())
        sources.update(hashes)
        g,y,p=matched([meta[k]['failure']['game_id'] for k in ids])
        assert len(set(g))==108
        for model in z.MODELS:
            for rd in z.READOUTS:
                assert checks[model]['competence'][rd]['pass']
                for history,fail in [('original','failure'),('mention','mfail')]:
                    scores={a:np.r_[v[fail],v['twin']] for a,v in data[model][rd].items()}
                    status='qualified' if fail=='failure' else 'secondary_original_gate'
                    if fail=='failure' and model not in src['summary_across_models']['vs_failure'][rd]['models_below_auc_ceiling']:
                        status='qualified_AUC_cost_at_ceiling'
                    yield ('X1',history,model,rd,status),scores,g,y,p,None,0.
def x2():
    for z in helper('analyze'): pass
    for z in helper('x2_analysis'):
        h=z.checked_inputs(R,Path.cwd())
        sources.update({str(R/k):v for k,v in h.items()})
        src=json.loads((R/'X2/analysis/metrics.json').read_text())
        gates=z.gates(src)
        for env in z.ENVS:
            k=f'X2/items/items_x2_{env}.jsonl'
            pop=z.population(z.read(R/k),env)
            g,y,p=matched(pop[3])
            for model in z.MODELS:
                scores,_,_=z.load_model(R,env,model,pop,h[k])
                yield ('X2_'+env,'mention',model,'yn',gates[model]['status']),scores,g,y,p,None,0.
def pa():
    root=R/'PA67'
    sums=manifest(R/'MANIFEST_PA67_2026-12-15_1355.sha256')
    def load(p):
        return checked(root/p,sums[p])
    meta={x['id']:x for x in map(json.loads,load('items/items_eval.jsonl').splitlines())}
    common=None
    for model in models:
        assert json.loads(load('gates/'+model+'.json'))['scoring']['pass']
        by={}
        for row in map(json.loads,load('runs/'+model+'/eval_scores.jsonl').splitlines()):
            k=row['transition_id']
            x=meta[k]
            assert row['model']==model and all(row[v]==x[v] for v in ('item_hash','game_id','role','outcome','kind'))
            assert abs(row['logp_plus']-row['logp_minus']-row['L'])<1e-8
            assert row['condition'] not in by.setdefault(k,{})
            by[k][row['condition']]=row['L']
        assert len(by)==1157 and sum(map(len,by.values()))==7218
        if common is None: common={k:sorted(v) for k,v in by.items()}
        assert common=={k:sorted(v) for k,v in by.items()}
        groups={}
        for k in sorted(by):
            x=meta[k]
            assert x['kind'] not in groups.setdefault(x['pair_id'],{})
            groups[x['pair_id']][x['kind']]=k
        for history,f,s,n in [('original','Ft','S',91),('mention','M','S',91),('balanced','M2','S2',78),
                              ('unmentioned_object','WF','WS',89),('failures','C',None,548),('both_names','C',None,138)]:
            a=[v for v in groups.values() if f in v and (s is None or s in v)
               and (history!='both_names' or 'aligned_plus' in by[v[f]])]
            assert len(a)==n,(history,len(a))
            keys=[v[f] for v in a]
            g=np.array([meta[k]['game_id'] for k in keys])
            if s:
                for v in a:
                    l,r=meta[v[f]],meta[v[s]]
                    assert l['outcome']=='failure' and r['outcome']=='success'
                    assert all(l[k]==r[k] for k in ('game_id','task_line','swapped_task_line','action','candidates'))
                keys.extend(v[s] for v in a)
                g,y,p=matched(g)
            else:
                y=np.zeros(n,bool);p=None
                assert all(meta[k]['outcome']=='failure' for k in keys)
            verbs=np.array([meta[k]['action'].split()[0] for k in keys])
            for rd in (['full'] if history=='both_names' else ['full','yn']):
                prefix='' if rd=='full' else 'yn_'
                levels=arms+(['aligned_plus','swapped_plus'] if history=='both_names' else [])
                scores={k:np.array([by[i][prefix+k] for i in keys]) for k in levels}
                status='qualified' if rd=='full' else 'secondary_full_gate'
                if history=='balanced':
                    for field in ['last_obs_mentions_object','sighting_distance','history_len']:
                        assert all(meta[v[f]][field]==meta[v[s]][field] for v in a)
                    score=scores['absent']
                    if win(score[y,None],score[~y]).mean()<.7:
                        status='not assessable (balanced neutral AUC)'
                    if rd=='full': gate=status
                    elif gate.startswith('not assessable'): status=gate
                yield ('PA67',history,model,rd,status),scores,g,y,p,verbs,0.
def pairs_by_menu(blocks,labels):
    pos=[];neg=[]
    for b in blocks:
        for i in b:
            if labels[i]:
                for j in b:
                    if not labels[j]:pos.append(i);neg.append(j)
    return np.array(pos),np.array(neg)
def crafting():
    for z in helper('ranking_loader',True):
        m,menus,allow=z.prepare(Path.cwd(),R/'DSPA',Path(os.environ['WM_EXCLUSIONS']))
        sources['craft']=m['sha256']
        y=menus.works.ravel()
        p=pairs_by_menu(np.arange(len(y)).reshape(-1,5),y)
        assert len(p[0])==3312
        g=np.repeat(menus.games,5)
        for model in z.MODELS:
            scores={k:v.ravel() for k,v in z.read_scores(allow[model],menus.works.shape).items()}
            t=m['models'][model]['tau_fpr10']['neutral']
            yield ('craft','menu',model,'yn','qualified_fixed_neutral_cutoff'),scores,g,y,p,None,t
def exp3():
    root=R/'EXP3'
    sums=manifest(root/'SHA256SUMS')
    def load(p): return checked(root/p,sums[p])
    raw=git('0c1cff3c','data/ds_pa/withlist_fresh_v1_eval.jsonl.gz')
    assert hashlib.sha256(raw).hexdigest()=='26b631ebd3d3fd1e735ef0c898e97aad062c4cc0b951b85a47caed094828e89b'
    states=[s for s in map(json.loads,gzip.decompress(raw).splitlines()) if s['partition']=='confirmatory']
    rows=[(s,c) for s in states for c in s['cands']]
    ix={(s['state_id'],c['action']):i for i,(s,c) in enumerate(rows)}
    assert len(ix)==len(rows)==6325
    y=np.array([c['works'] for s,c in rows],bool)
    g=np.array([s['game_id'] for s,c in rows])
    verbs=np.array([c['action'].split()[0] for s,c in rows])
    p=pairs_by_menu([[ix[s['state_id'],c['action']] for c in s['cands']] for s in states],y)
    for model in ('qwen3.5-9b','gemma4-31b-it'):
        base='runs/main/'+model+'/'
        assert json.loads(load(base+'gates_'+model+'.json'))['stage2_allowed']
        scores={a:np.full(len(y),np.nan) for a in ('blind','neutral','aware','note','swapped')}
        for r in map(json.loads,load(base+'scores_'+model+'_s2conf_shard00.jsonl').splitlines()):
            i=ix[r['state_id'],r['action']]
            assert r['model']==model and not r['mock'] and r['game_id']==g[i] and r['partition']=='confirmatory'
            assert r['L']==r['L_F'] and np.isnan(scores[r['cond']][i])
            scores[r['cond']][i]=r['L_F']
        yield ('EXP3','menu',model,'opening','qualified'),scores,g,y,p,verbs,0.
if __name__=='__main__':
    for fn in (x1,x2,pa,crafting,exp3):
        try:
            cells=list(fn());print(fn.__name__,len(cells),[c[0] for c in cells if 'not assessable' in c[0][-1]],flush=True)
        except Exception:
            import traceback;traceback.print_exc()
