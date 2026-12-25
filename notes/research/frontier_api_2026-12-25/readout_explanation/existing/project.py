"""Project qualified, complete registered house releases into response-level public codes."""
import csv
import difflib
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import sys

FIELDS = ['model','effort','panel','family','section','history','treatment','cue','law','prior','p','rubric','result','pure_task_swap']
COVER = ['model','effort','panel','instrument','population','eligible','scheduled','state']
def load(path):
    return json.loads(path.read_bytes())
def read_lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]
def write(path, fields, rows):
    with path.open('w') as f:
        tab=csv.writer(f,lineterminator='\n');tab.writerow(fields);tab.writerows(rows)
def task_only(a,b):
    if a[:-1]!=b[:-1] or a[-1]['role']!=b[-1]['role']:return False
    changes=[s for s in difflib.ndiff(a[-1]['content'].splitlines(),b[-1]['content'].splitlines()) if s.startswith(('- ','+ '))]
    return len(changes)==2 and all(s[2:].startswith('Your task is to: ') for s in changes)
def project(root, dest):
    base=root/'hetero_extension';plan=load(base/'roster.json');seal=load(base/'registration.json')
    if hashlib.sha256((base/'roster.json').read_bytes()).hexdigest()!=seal['roster_sha256']:raise ValueError('roster')
    sys.path.insert(0,str(root/'posterior_consistency'))
    import audit
    projection=[];coverage=[]
    for j in plan['jobs']:
        m,e,ch,stage,name=(j[k] for k in ('model','effort','channel','stage','name'))
        prefix=base/'scientific'/m/e;summary=prefix/(name+'.summary.json'); raw=prefix/(name+'.observations.json')
        pilot=prefix/(f'hetero_{ch}_pilot.summary.json')
        eligible=load(pilot).get('gate',{}).get('score' if ch=='score' else 'behavior') if pilot.exists() else None
        coverage.append([m,e,name,ch,stage,eligible,j['scheduled'],'complete' if summary.exists() else ('closed' if eligible is False else 'pending')])
        if stage not in ('core8','to24','fixed8') or not raw.exists() or not summary.exists():continue
        if eligible is not True:raise ValueError('admission')
        path=base/'manifests'/(name+'.jsonl')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==j['digest']
        rows=read_lines(path);obs=load(raw)
        assert len(rows)==j['scheduled']
        by_key={(a['family'],a['section'],a['hist'],a['treatment'],a['cue'],a['level'],tuple(a['prior']),a['readout']):a for a in rows}
        assert len(by_key)==len(rows)
        if ch=='score':
            audit.validate_score(root,rows,obs,m,name)
            recs=read_lines(root/'receipts'/m/e/(name+'.jsonl'))
        else:
            assert obs['model']==m and obs['effort']==e and obs['readout']==ch
            obs=obs['panels'][name];assert len(obs)==len(rows)
        for i,(a,v) in enumerate(zip(rows,obs,strict=True)):
            key=(a['family'],a['section'],a['hist'],a['treatment'],'B' if a['cue']=='A' else 'A',a['level'],tuple(a['prior']),a['readout'])
            pair=by_key.get(key);pure=int(pair is not None and task_only(a['messages'],pair['messages']) and pair['posterior']==a['posterior'])
            item=[m,e,name,a['family'],a['section'],a['hist'],a['treatment'],a['cue'],a['level'],str(Fraction(*a['prior'])),str(Fraction(*a['posterior']))]
            if ch!='score':
                projection.append(item+[ch,v if v in [0,1] else 'missing:'+str(v),pure]);continue
            suff=a['readout'];result=recs[i]['result']
            whole=result.get('text','').strip()
            answer=int(whole=='Yes') if result['status']=='completed' and whole in ('Yes','No') else 'missing:'+('malformed' if result['status']=='completed' else result['status'])
            projection.append(item+['odds_'+suff,v['odds'] if v['odds'] is not None else 'missing:odds',pure])
            projection.append(item+['text_'+suff,answer,pure])
    write(dest/'coded.csv',FIELDS,projection);write(dest/'coverage.csv',COVER,coverage)
if __name__=='__main__':project(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
