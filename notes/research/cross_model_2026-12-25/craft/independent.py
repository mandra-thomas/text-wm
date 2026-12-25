"""Opening accounting independent of replay helpers. Optionally compare the saved archive."""
import json,glob,subprocess,sys
from pathlib import Path
import os
from collections import defaultdict,Counter
root=Path(os.environ['WM_DATA_ROOT'])/'research_2026-12/DSPA/runs/dscl_depdag'
released=json.loads(subprocess.check_output(['git','show','a240f399:notes/research/DS/dscl_depdag/metrics.json']))['models']
check=json.loads((Path(__file__).resolve().parent/'results.json').read_text()) if '--check' in sys.argv else None
for model,old in released.items():
    records=defaultdict(dict)
    for path in (root/model).glob('episodes_shard*.jsonl'):
        with path.open() as f:
            for line in f:
                row=json.loads(line)
                for label,code in [('aware','A'),('blind','B'),('neutral','N'),('swapped','S')]:
                    if row['cond']==label: records[row['game_id']][code]=row
    assert len(records)==180
    print(model,'episode means',[(k,old['conditions'][k]['steps_mean']) for k in ('aware','blind','neutral','aware_argmax','blind_argmax','neutral_argmax')])
    print('repair effect, CE and n',[(k,v['vs_aware']['mean'],v['vs_aware']['ci95'],v['n_intervened']) for k,v in old['selective_correction'].items()])
    for pair in ('AB','AN','NB','SN','SB'):
        totals=Counter()
        for game,rows in records.items():
            target,base=[rows[name] for name in pair]
            u,v=target['trace'][0],base['trace'][0]
            assert u['cands']==v['cands'] and u['feas']==v['feas']
            d=int(v['ok'])-int(u['ok'])
            path=('F' if v['fb'] else 'P')+('F' if u['fb'] else 'P')
            totals[path+'_delta']+=d;totals['harm']+=max(d,0);totals['benefit']+=min(d,0)
            totals['ref_fallback']+=v['fb'];totals['target_fallback']+=u['fb']
            totals['feas_new_reject']+=sum(y and not x and b for x,y,b in zip(u['scores']['acc'],v['scores']['acc'],u['feas']))
            totals['infeas_new_pass']+=sum(x and not y and not b for x,y,b in zip(u['scores']['acc'],v['scores']['acc'],u['feas']))
            totals['delta']+=d
            for t,b in zip(target['trace'],base['trace']):
                if t['action']!=b['action']:
                    totals['first']+=int(b['ok'])-int(t['ok']);break
            totals['spent']+=target['steps_used']-base['steps_used']
            totals['worse']+=target['steps_used']>base['steps_used'];totals['better']+=target['steps_used']<base['steps_used']
        if check:
            for k,num in totals.items():
                panel='_episode' if k in ('spent','first','worse','better') else '_open'
                actual=check[model][pair+panel]['totals'][k]
                assert actual==num,(model,pair,k,num,actual)
        if pair in ('AB','AN'):print(pair,dict(totals))
