"""Blind every response, lock both judgments, then join item metadata."""
import random,secrets
from collections import Counter
from pathlib import Path
import measure,register,reader
def review(folder,rows,binary):
    ids=folder/'keys.json'
    if not ids.exists():register.publish_once(ids,[secrets.token_hex(12) for r in rows])
    keys=measure.read(ids);assert len(set(keys))==len(rows)==384
    labels=[]
    for judge in (1,2):
        order=list(range(len(rows)));random.Random(271248+judge).shuffle(order)
        merged={}
        for j in range(0,len(order),32):
            part=order[j:j+32];path=folder/f'locked-{judge}-{j}.json'
            if not path.exists():
                start=path.with_suffix('.started')
                if start.exists():raise RuntimeError('Interrupted rater: inspect attempt before any replacement')
                register.publish_once(start,dict(reader=judge,batch=j))
                items=[dict(id=keys[i],text=(rows[i]['visible'] or '') if not rows[i]['truncated'] else '') for i in part]
                reg=reader.rate(binary,items,(measure.ROOT/'BLIND.md').read_text());register.publish_once(path,reg)
            res=measure.read(path);assert set(res)=={keys[i] for i in part}
            merged.update(res)
        labels.append([merged[k] for k in keys])
    return adjudicate(rows,labels)
def adjudicate(rows,labels):
    strict={};aug={};consensus={};count=Counter()
    known=[i for i,r in enumerate(rows) if r['valid']]
    controls=random.Random(271250).sample(known,min(32,len(known)))
    good=[sum(j[i]==rows[i]['answer'] for i in controls) for j in labels]
    for i,r in enumerate(rows):
        a,b=[x[i] for x in labels];ok=not r['truncated'] and bool(r['visible'])
        x=a if ok and a==b and a in ('Yes','No') else ''
        rid=r['id'];strict[rid]=r['answer'] if r['valid'] and not r['truncated'] else ''
        consensus[rid]=x;aug[rid]=strict[rid] or x
        for group,eligible in [('all',ok),('noncanonical',ok and not r['valid'])]:
            if eligible:
                count[group+'_n']+=1;count[group+'_exact']+=int(a==b);count[group+'_both_binary']+=int(a in ('Yes','No') and b in ('Yes','No'));count[group+'_opposite']+=int({a,b}=={'Yes','No'})
        count['truncated']+=int(r['truncated']);count['missing_final_completed']+=int(not r['truncated'] and not r['visible'])
    return dict(qualified=len(controls)==32 and min(good)>=31,controls=len(controls),reader_control_correct=good,agreement=dict(count),strict=measure.score(rows,strict),adjudicated=measure.score(rows,aug),consensus_only=measure.score(rows,consensus))
