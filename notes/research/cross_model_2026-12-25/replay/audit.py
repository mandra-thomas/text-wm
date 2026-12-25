import argparse, collections, dataclasses, time
from core import *
import numpy as np
def archive(base,model):
    root = base/'dscl_depdag'
    manifest=root/'SHA256SUMS.txt'
    entries=[s.split('  ') for s in manifest.read_text().splitlines()]
    req(len(entries)==len(dict((v,h) for h,v in entries)), 'duplicate source')
    checked={v:h for h,v in entries if v.startswith('./'+model+'/')}
    req(checked and all(sha(root/v)==h for v,h in checked.items()),'source hash')
    d=root/model
    n=len(list(d.glob('meta_shard*.json')))
    req(set('./'+model+'/'+p.name for p in d.iterdir())==set(checked),'unmanifested shard')
    games=collections.defaultdict(dict)
    bench=[]
    for i in range(n):
        suffix=f'shard{i:02d}'
        m=read(d/f'meta_{suffix}.json')
        expected=dict(model=model,spec=cl.ROSTER[model].record(),calib_sha256=PIN,
                      seed=20261218,n_per_cell=30,shard=f'{i}/{n}',conds=cl.CONDITIONS,
                      budgets={str(k):v for k,v in cl.BUDGETS.items()},taus=cutoffs(model),
                      prefix_cache_enabled=False,mock=False)
        req(all(m[k]==v for k,v in expected.items()),('meta',model,[k for k,v in expected.items() if m[k]!=v]))
        sequence=[s.game_id for s in SPEC[i::n]]
        req((d/f'COMPLETE_{suffix}').read_text().strip()==f'{model} {i}/{n} {len(sequence)}','marker')
        done=lines(d/f'done_{suffix}.jsonl')
        req([r['game_id'] for r in done]==sequence,'roster')
        for r in lines(d/f'episodes_{suffix}.jsonl'):
            req(r['game_id'] in sequence and r['cond'] not in games[r['game_id']],'duplicate or misplaced row')
            games[r['game_id']][r['cond']]=r
        elapsed=done[-1]['ts']-done[0]['ts']
        queries=sum(r['n_q_new'] for g in sequence[1:] for r in games[g].values())
        bench.append(dict(shard=i,elapsed=elapsed,queries=queries,seconds_per_query=elapsed/queries))
    req(len(games)==180 and all(set(rows)==set(cl.CONDITIONS) for rows in games.values()),'incomplete')
    return games,checked,bench,sha(manifest)

def sweep(rows,tau,model):
    points={k:tau[LETTERS[k]] for k in 'BAN'}
    points.update({k+'20':CAL['models'][model][LETTERS[k]]['tau_fpr20'] for k in 'BA'})
    out={}
    for p in 'BAN':
        t=rows[LETTERS[p]]['trace'][0]
        scores=t['scores']['L']
        req(t['cands']==rows['blind']['trace'][0]['cands'] and len(scores)>1,'opening drift')
        for tag,cut in points.items():
            acc=[v>cut for v in scores]
            j=next((i for i,b in enumerate(acc) if b),0)
            f=t['feas']
            out[p+'_'+tag]=dict(fail=int(not f[j]),default=int(not any(acc)),covered=int(any(acc)),
               infeas=f.count(False),feas=f.count(True),ties=scores.count(cut),
               infeas_acc=sum(x and not y for x,y in zip(acc,f)),feas_acc=sum(x and y for x,y in zip(acc,f)))
    return out

def run(base,out,model):
    games,files,bench,manifest=archive(base,model)
    tau=cutoffs(model)
    data=[];cache=[]
    for sp in SPEC:
        g=sp.game_id; rows=games[g]
        table=check_original(rows,sp,tau)
        memo={}
        lo,hi,_,_=physical(start(sp),memo)
        req(lo==rows['oracle']['steps_used']==rows['none']['opt_steps'] and hi==rows['none']['steps_used']<=rows['none']['budget'],'bounds')
        cells={p+p:summarize(rows[LETTERS[p]]) for p in 'BAN'}
        for p in 'BAN':
            r=rollout(sp,p+p,tau,Replay(table))
            req(r['trace']==rows[LETTERS[p]]['trace'],'diagonal')
        partial={p:prefix(sp,p,tau,table,memo) for p in ('AB','BA')}
        partial.update({p+p+'_fallback':prefix(sp,p+p,tau,table,memo,True) for p in 'AB'})
        data.append(dict(game=g,obs=sp.obs_mode,depth=sp.depth,cells=cells,partial=partial,
          controls={name:rows[name]['steps_used'] for name in ['none','oracle','blind_argmax','aware_argmax','neutral_argmax']},
          openings=sweep(rows,tau,model)))
        cache.append(dict(game=g,table=table))
    path=out/model;path.mkdir(parents=True,exist_ok=True)
    write(path/'source.json',dict(model=model,files=files,archive_manifest=manifest,panel=key([dataclasses.asdict(sp) for sp in SPEC]),
               revision=cl.ROSTER[model].revision,cutoffs=tau,benchmark=bench,calibration=PIN,original_protocol_digest=PLAN))
    write(path/'replay.json',data)
    if model==MODEL:
        write(path/'cache.json',cache)
        write(path/'diagonals.json',[{p+p:games[s.game_id][LETTERS[p]] for p in 'BAN'} for s in SPEC])
    print(model,'fully replayed',len(data)*13,'closed episodes', {p:sum(x['partial'][p]['complete'] for x in data) for p in partial},flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args=parser.parse_args()
    for model in MODELS: run(args.runs,args.out,model)
