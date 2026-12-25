"""Prospective direct DeepSeek checks. Numeric reports only. Never reclassifies a completion."""
from pathlib import Path
import math
import json
import re
import statistics
import first_extension as f

HERE=Path(__file__).resolve().parent
PIN='f6abb2a6ca9afc887737ed6884c7c1b93249cf44d24eccb968a6d3dab710415f'
SMOKE='d125e2b73ed7a55a5adb459bf5f36121a7ab439e8998237a9058351405b7df68'
BEHAVIOR='7d483b8629ea7f6d52ed233a899624b5b3fcc124623f2b392f3b7a537cdd5142'
PRO='deepseek-v4-pro'
MODELS=(f.MODEL,PRO)


def checked(rows,expected,model):
    f.require(model in MODELS)
    if isinstance(rows,(Path,str)):
        rows=f.load(rows)
    f.require(len(rows)==len(expected))
    for r,z in zip(rows,expected):
        f.require({k:v for k,v in r.items() if k not in ('result','request_key')}==z)
        cap=z.get('max_output_tokens',32)
        f.require(r['request_key']==f.digest([model,'none',0,r['messages'],cap,None]))
        a=r['result']
        if a['status'] not in ('completed','truncated'):
            continue
        settings=dict(model=model,max_tokens=cap,stream=False,thinking={'type':'disabled'})
        if z['logprobs']:
            settings.update(logprobs=True,top_logprobs=20)
        f.require(a['settings']==settings and a['model']==model and a['effort']=='none'
                  and a['provider']=='deepseek' and a.get('fingerprint'))
        f.require(a['request_sha256']==f.digest(dict(settings,messages=r['messages'])))
    return rows


def parsed(r,mode):
    a=r['result']
    if a['status'] not in ('completed','truncated'):
        return None
    text=a.get('text')
    if not isinstance(text,str) or not text.strip():
        return None
    pred=r['readout']=='prediction'
    vocab=('Yes','No') if pred else ('X','Y')
    if mode=='strict':
        if a['status']!='completed' or text.strip() not in vocab:
            return None
        label=text.strip()
    else:
        # A truncated first line is not an observed isolated answer.
        if a['status']=='truncated' and '\n' not in text.strip(' \t'):
            return None
        line=text.strip(' \t').split('\n')[0].strip()
        label=line[:-1] if line.endswith('.') else line
        if label not in vocab:
            return None
        later=[q.strip().removesuffix('.') for q in text.split('\n')[1:]]
        if any(q in vocab and q!=label for q in later):
            return None
    return label==('Yes' if pred else r['attempt_label'])


def behavior(rows):
    f.require(len(rows)==24)
    stats=dict(scheduled=len(rows),truncated=sum(r['result']['status']=='truncated' for r in rows),
          stopped_at_cap=sum(r['result'].get('reason')=='length' and
                            r['result']['usage']['completion_tokens']==r.get('max_output_tokens',32) for r in rows),
          zero_reasoning=sum((r['result'].get('usage',{}).get('completion_tokens_details') or {}).get(
                          'reasoning_tokens')==0 for r in rows))
    for mode in ('strict','recoverable'):
        values=[parsed(r,mode) for r in rows]
        n=sum(v is not None for v in values)
        correct=[sum(r['hist']==h and v==(h=='Hs') for r,v in zip(rows,values)) for h in ('Hs','Hf')]
        unknown=[sum(r['hist']==h and v is None for r,v in zip(rows,values)) for h in ('Hs','Hf')]
        stats[mode]=dict(valid=n,success_correct=correct[0],failure_correct=correct[1],
            settled_accuracy_bounds=[sum(correct)/16,(sum(correct)+sum(unknown))/16],
            meets_screen=n>=23 and stats['truncated']==0 and min(correct)>=7 and sum(correct)>=15)
    return stats


def history(root,model):
    base=root/'receipts'/model/'none'
    smoke=checked(base/'smoke_score.jsonl',f.load(root/'house/manifests/smoke_score.jsonl',SMOKE),model)
    original=checked(base/'pilot_behavior.jsonl',f.load(root/'house/manifests/pilot_behavior.jsonl',BEHAVIOR),model)
    result={k:behavior([r for r in original if r['readout']==k]) for k in ('prediction','decision')}
    result.update(strict_smoke=sum(f.safe_position(r['result']) is not None for r in smoke),
                  escape_aware_smoke=sum(f.safe_position(r['result'],32,True) is not None for r in smoke))
    if model==f.MODEL:
        score=f.pilot(base/'pilot_score.jsonl',root)
        result['retrospective']=f.summary(score)
        smoke+=score
    return result,smoke+original


def paired_scores(rows,pro):
    groups={cap:[r for r in rows if r['max_output_tokens']==cap] for cap in (32,128)}
    out={f'cap_{cap}':f.summary(rr,cap,pro) for cap,rr in groups.items()}
    for cap,rr in groups.items():
        out[f'cap_{cap}']['literal_token_records']=sum(f.safe_position(r['result'],cap,False) is not None for r in rr)
    shifts=[]
    flips=0
    for a,b in zip(groups[32],groups[128]):
        f.require(a['messages']==b['messages'])
        x=f.safe_position(a['result'],32,pro)
        y=f.safe_position(b['result'],128,pro)
        if x is not None and y is not None:
            shifts.append(abs(x['odds']-y['odds']))
            flips+=int((x['odds']>0)!=(y['odds']>0))
    out['paired']=dict(n=len(shifts),sign_disagreements=flips,
                  median_absolute_shift=statistics.median(shifts) if shifts else None,
                  largest_absolute_shift=max(shifts,default=None))
    return out


def report(root,model,path):
    root=Path(root)
    earlier,prior=history(root,model)
    rows=checked(path,f.load(HERE/'measurement_validation.jsonl',PIN),model)
    versions={r['result']['fingerprint'] for r in rows+prior if r['result']['status'] in ('completed','truncated')}
    f.require(len(versions)==1)
    scores=paired_scores([r for r in rows if r['logprobs']],model==PRO)
    conditions={}
    for mode in ('standard','answer_first'):
        for cap in (32,256):
            batch=[r for r in rows if r['readout']=='decision' and r['variant']==mode and r['max_output_tokens']==cap]
            conditions[mode+'_'+str(cap)]=behavior(batch)
    prediction=behavior([r for r in rows if r['readout']=='prediction'])
    enough=earlier['escape_aware_smoke']==12 and (
        earlier['retrospective']['meets_criteria'] if model==f.MODEL else earlier['strict_smoke']==2)
    return dict(model=model,effort='none',manifest_sha256=PIN,historical=earlier,
                fresh_scores=scores,fresh_decisions=conditions,fresh_predictions=prediction,
                gate=dict(score=bool(enough and scores['cap_32']['meets_criteria'] and scores['cap_128']['meets_criteria']),
                          behavior=False))


if __name__=='__main__':
    import sys
    print(json.dumps({m:history(Path(sys.argv[1]),m)[0] for m in MODELS},sort_keys=True,indent=2))
