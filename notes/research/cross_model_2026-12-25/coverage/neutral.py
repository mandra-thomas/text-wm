"""Recompute the household score contrasts from the archived evaluation panel."""
from pathlib import Path
import ast, csv, hashlib, json, subprocess, collections, os
import numpy as np
out = Path(__file__).resolve().parent
R = Path(os.environ['WM_DATA_ROOT']) / 'research_2026-12'
inputs={}
def read(p):
    b=p.read_bytes()
    inputs[str(p.relative_to(out.parent)) if p.is_relative_to(out.parent) else str(p)]=hashlib.sha256(b).hexdigest()
    return b.decode()
def git(path,cwd=Path('.')):
    b=subprocess.check_output(['git','show',path],cwd=cwd)
    inputs[str(cwd)+'@'+path]=hashlib.sha256(b).hexdigest()
    return b.decode()
def write(name,rows):
    with (out/(name+'.tsv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
M=['gemma4-31b-it','qwen3.8-27b','qwen3.5-9b','qwen3-8b','llama3.1-8b','mistral-7b-v0.3','olmo2-7b-instruct']
g,q38,q35,q3,l,m,o=M
# Study 6. Independent cell-weight calculation. Read only scored responses and design items.
comp=ast.parse(git('f0384558:wf/paperA/composition.py'))
target={'|'.join(k):v for k,v in ast.literal_eval(next(n.value for n in comp.body if isinstance(n,ast.Assign) and n.targets[0].id=='RQ2_CELLS')).items()}
keep=set(json.loads(read(R/'PA67/items/build_report_eval.json'))['game_order'][:120])
items=[t for t in map(json.loads,read(R/'PA67/items/items_eval.jsonl').splitlines()) if t['kind']=='C' and t['game_id'] in keep]
assert len(items)==len(set(t['id'] for t in items))==548 and all(t['outcome']=='failure' for t in items)
cnt=collections.Counter(t['rq2_cell'] for t in items)
w=np.array([target.get(c,0)/cnt[c] if cnt[c]>=5 else 0 for c in [t['rq2_cell'] for t in items]])
assert sum(target.values())==4666 and np.isclose(w.sum()/4666,.9183454779254179)
games,j=np.unique([t['game_id'] for t in items],return_inverse=True)
assert len(games)==91
B=10000
mult=np.random.default_rng(20261225).multinomial(91,np.full(91,1/91),B)
def fit(d,wt):
    num=np.bincount(j,weights=d*wt); den=np.bincount(j,weights=wt)
    assert np.all((mult@den)>0)
    return np.r_[num.sum()/den.sum(),np.percentile((mult@num)/(mult@den),[2.5,97.5])]
released={}
for tier in ['minimal','strong']:
    released.update(json.loads(read(R/f'PA67/analysis/{tier}/paperA_alfworld_metrics.json'))['models'])
splits=[]; metas={}; labels={}; values={}
for model in M:
    meta=json.loads(read(R/f'PA67/runs/{model}/run_meta.json'))
    assert not meta.get('mock',False)
    rev=meta.get('revision',meta.get('spec',{}).get('revision'))
    assert rev
    sc={}
    for t in map(json.loads,read(R/f'PA67/runs/{model}/eval_scores.jsonl').splitlines()):
        if t['kind']!='C' or t['condition'] not in ['aligned','swapped','absent']: continue
        key=(t['transition_id'],t['condition'])
        assert key not in sc and t['model_revision']==rev
        sc[key]=t
    assert len(sc)==3*548
    for t in items:
        for c in ('aligned','swapped','absent'):
            assert sc[t['id'],c]['item_hash']==t['item_hash']
    a,b,n=[np.array([sc[t['id'],c]['L'] for t in items]) for c in ('aligned','swapped','absent')]
    for scheme,wt in [('RQ2 fixed composition',w),('equal item',np.ones(len(w)))]:
        row=dict(model=model,weighting=scheme,items=len(w),positive_weight=int((wt>0).sum()),games=len(games),effective_items=wt.sum()**2/(wt@wt))
        for key,d in [('match_neutral',a-n),('other_neutral',b-n),('match_other',a-b)]:
            for suffix,y in zip(['','_lo','_hi'],fit(d,wt)): row[key+suffix]=float(y)
        assert np.isclose(row['match_neutral']-row['other_neutral'],row['match_other'])
        if model in released:
            old=released[model]['study6']
            assert np.isclose(row['match_other'],old['primary']['estimate' if wt is w else 'unweighted'])
            if wt is not w:
                assert np.isclose(row['match_neutral'],old['aligned_minus_neutral']['estimate'])
                assert np.isclose(row['other_neutral'],old['swapped_minus_neutral']['estimate'])
        splits.append(row)
        if wt is w: values[model]=row['match_other']
assert [round(values[x],2) for x in M]==[1.22,.10,.95,6.50,1.39,.95,.17]
write('reply_neutral',splits)
