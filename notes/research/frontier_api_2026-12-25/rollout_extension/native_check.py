"""Offline check of the three recorded Qwen3.5-9B native calibrated paths on all 180 games."""
import csv
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import game

REV='30174c3e4c7107b8745f556dd94f7dd009608bc8'
PATH='notes/research/calibration_decisions_2026-12-25/orders/'
MODEL='qwen3.5-9b'


def read(path):
    return subprocess.check_output(['git','show',REV+':'+path])


def conservative_threshold(rows):
    """Calibration for one model and condition. Missing scores disqualify the entire original readout."""
    if len(rows)!=7160 or any(s is None or not math.isfinite(s) or s*64!=round(s*64) for truth,s in rows):
        raise ValueError('incomplete original calibration')
    neg=sorted(s for truth,s in rows if not truth)
    if len(neg)!=3606:
        raise ValueError('calibration labels')
    return neg[len(neg)-1-len(neg)//10]


def native():
    historical=read('wf/research/ds_pa/dep_env.py')
    if game.sha(historical)!='d09c6fe6b4c48b291d670ae2cbee226d68117e06ced379df3fc62888e0c1177c':
        raise ValueError('archived simulator drift')
    amended=historical.replace(b'    assert depth in (2, 3, 4), f"depth must be 2, 3, or 4; got {depth}"',
                                b'    if depth not in (2, 3, 4):\n        raise ValueError("depth must be 2, 3, or 4")')
    if amended!=(game.WORLD/'dep_env.py').read_bytes():
        raise ValueError('simulator changed')
    original=read('wf/research/ds_pa/closed_loop_depdag.py').decode()
    proposer=original[original.index('def topdown_chain_candidates'):original.index('def _check_leakage')].strip()
    if not (game.WORLD/'proposer.py').read_text().strip().endswith(proposer):
        raise ValueError('proposer changed')
    data=json.loads(read(PATH+'cache.json'))
    references=json.loads(read(PATH+'diagonals.json'))
    old=list(csv.DictReader(read('notes/research/decision_verification_2026-12-25/prior/executed/episodes.csv').decode().splitlines()))
    calibration=json.loads(read('data/ds_pa/dscl_calib_v1.json'))
    thresholds={arm:info['tau_fpr10'] for arm,info in calibration['models'][MODEL].items()}
    summary={}
    for arm,key,prior in [('blind','BB','omit'),('aware','AA','shown'),('neutral','NN','neutral')]:
        steps=prompts=lookups=0
        for spec,table,ref,obs in zip(game.specifications('full'),data,references,old,strict=True):
            if spec.game_id!=table['game'] or ref[key]['game_id']!=spec.game_id:
                raise ValueError('game alignment')
            st=game.fresh(spec)
            trace=ref[key]['trace']
            for event in trace:
                acts=game.menu(st)
                if acts!=event['cands']:
                    raise ValueError('proposal order')
                i=0
                if len(acts)>1:
                    scores=event['scores']['L']
                    for action,v in zip(acts,scores,strict=True):
                        k=game.sha(game.encoded(st.messages_for(action,arm)))
                        if k in table['table']:
                            if table['table'][k]!=v:
                                raise ValueError('score mismatch')
                            lookups+=1
                        prompts+=1
                    if any(not math.isfinite(s) or s*64!=round(s*64) for s in scores):
                        raise ValueError('off-grid score')
                    accept=[s>thresholds[arm] for s in scores]
                    i=accept.index(True) if any(accept) else 0
                    if event['fb']!= (not any(accept)) or event['scores']['tau']!=thresholds[arm]:
                        raise ValueError('cutoff drift')
                if i!=event['chosen_idx'] or game.execute(st,acts,i)!=event['ok']:
                    raise ValueError('native transition')
            if not st.won or st.step_idx!=int(obs[prior]) or int(obs['none'])!=game.baseline(spec,'first') or int(obs['oracle'])!=game.baseline(spec,'oracle'):
                raise ValueError('archived outcome')
            steps+=st.step_idx
        summary[arm]=dict(episodes=len(old),steps=steps,proposal_scores=prompts,exact_prompt_cache_matches=lookups,cutoff=thresholds[arm])
    calibration_n=sum(1 for _ in gzip.decompress(read('data/ds_pa/depdag_v1.jsonl.gz')).splitlines())
    return dict(source=REV,model=MODEL,prior_rows=calibration_n,observed=summary,
                archived_calibration=calibration['n_calib_states'],calibration_prompts_per_line=7160,
                hosted_calibrated_cutoff=None)


if __name__=='__main__':
    print(json.dumps(native(),sort_keys=True,indent=2))
