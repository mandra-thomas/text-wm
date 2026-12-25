"""Secondary failure-only roster. Keep distinct templates and the published checkpoint count separate."""
import json
import numpy as np
from inputs import A, manifest, checked, arms
from run import run
def failures():
    old=manifest(A/'SHA256SUMS.txt')
    wave=manifest(A/'MANIFEST_fix20-51_2026-11-25.sha256')
    mirror=manifest(A/'ice_scratch_mirror.MANIFEST_2026-12-04.sha256')
    meta={}
    for i in range(3):
        k=f'text-wm-fix12/runs/rq12_transitions_s{i}/transitions.jsonl'
        for x in map(json.loads,checked(A/k,old[k]).splitlines()):
            meta[x['id']]=(x['game_id'],x['action_type'],x['context_determined'],x['true_obs']==(x['candidates'] or {}).get('o_minus'))
    assert len(meta)==12987
    orig=['qwen3-4b','qwen3-8b','qwen3-14b']
    rescore=['qwen3-32b','llama3.1-8b','mistral-7b-v0.3','gemma2-9b-it']
    recent=['ministral3-8b-it','qwen3.5-9b','qwen3.5-9b-plain','qwen3.5-9b-base-plain','gemma4-e4b-it','qwen3.8-27b','gemma4-31b-it']
    common=None
    for model in orig+['llama3.2-3b']+rescore+recent:
        if model in orig:
            base,h,root='text-wm-fix18/runs/size_score_',old,A
        elif model=='llama3.2-3b':
            base,h,root='text-wm-fix21/runs/family_score_',wave,A
        else:
            base='text-wm-fix'+('53' if model.startswith('gemma4') else '52')+'/runs/family_'+('rescore_' if model in rescore else 'score_')
            h,root=mirror,A/'ice_scratch_mirror'
        files=sorted((root/(base+model)).glob('shard_*/scoring.jsonl'))
        assert len(files) in [1,2],model
        by={};hashes={};tags=set()
        for file in files:
            for row in map(json.loads,checked(file,h[str(file.relative_to(root))]).splitlines()):
                k=row['transition_id']
                if row.get('condition') not in ('swapped','absent','aligned','yn_swapped','yn_absent','yn_aligned'):continue
                if 'L' not in row:continue
                tags.add(row['model'])
                assert k in meta and meta[k][0]==row['game_id']
                assert row['condition'] not in by.setdefault(k,{})
                assert abs(row['L']-(row['logp_plus']-row['logp_minus']))<1e-7
                assert hashes.setdefault(k,row['item_hash'])==row['item_hash']
                by[k][row['condition']]=row['L']
        assert len(tags)==1 and model in list(tags)[0],(model,tags)
        ids=sorted(k for k in by if 'swapped' in by[k])
        assert len(ids)==4666 and len(by)==4958,(model,len(ids),len(by))
        assert all(meta[k][2] and meta[k][3] and len(by[k])==6 for k in ids)
        if common is None:common={k:hashes[k] for k in ids}
        assert common=={k:hashes[k] for k in ids},model
        g=np.array([meta[k][0] for k in ids])
        verbs=np.array([meta[k][1] for k in ids])
        assert len(set(g))==125
        for rd,prefix in [('full',''),('yn','yn_')]:
            scores={a:np.array([by[k][prefix+a] for k in ids]) for a in arms}
            status='qualified' if model!='qwen3.5-9b-plain' else 'additional_template'
            yield ('RQ2','failures',model,rd,status),scores,g,np.zeros(len(ids),bool),None,verbs,0.
        print(model,flush=True)
if __name__=='__main__':
    assert __debug__
    run([failures],'failure_')
