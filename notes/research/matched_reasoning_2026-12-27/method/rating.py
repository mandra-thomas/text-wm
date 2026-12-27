"""Blind, independently label and qualify validation rows before opening evaluation."""
from collections import Counter
import hashlib,json,random,secrets,sys
from pathlib import Path
from scipy.stats import binomtest
import core,register
def verdict(rows,labels,controls):
    tally=Counter()
    for index,r in enumerate(rows):
        a,b=[reader[index] for reader in labels]
        usable=not r['truncated'] and bool(r.get('visible'))
        if r['valid']:assert r['answer'] in ('Yes','No')
        malformed=usable and not r['valid']
        tally['malformed_safe']+=int(malformed)
        binary=lambda label:label if label in ('Yes','No') else ''
        match=(a==b and binary(a)==r['semantic'])
        tally['blind_missing_or_truncated']+=int(not usable)
        tally['all_match']+=int(match if usable else r['semantic']=='')
        if not malformed:continue
        tally['exact']+=int(a==b);tally['actionable_agree']+=int(bool(binary(a))==bool(binary(b)))
        tally['reader_opposite']+=int(bool(binary(a) and binary(b) and a!=b))
        tally['extract_match']+=int(match)
        tally['extract_opposite']+=int(any(binary(x) and r['semantic'] and binary(x)!=r['semantic'] for x in (a,b)))
    n=tally['malformed_safe']
    ctrl=[sum(reader[i]==rows[i]['answer'] for i in controls) for reader in labels]
    passed=(len(controls)==32 and min(ctrl)>=31 and n>=10 and tally['exact']>=.9*n and tally['actionable_agree']>=.95*n and tally['reader_opposite']==0 and tally['extract_match']>=.95*n and tally['extract_opposite']==0 and tally['all_match']>=.95*len(rows))
    return dict(passed=bool(passed),counts=dict(tally),total=len(rows),control_counts=ctrl,controls=len(controls),extract_exact_interval=list(binomtest(tally['extract_match'],n).proportion_ci()) if n else None)
def grade(folder,rows,binary):
    from reader import rate
    ids=folder/'opaque-ids.json'
    if not ids.exists():register.publish_once(ids,[secrets.token_hex(10) for r in rows])
    keys=core.read(ids);assert len(set(keys))==len(rows)==192
    controls=random.Random(271228).sample([i for i,r in enumerate(rows) if r['valid']],min(32,sum(r['valid'] for r in rows)))
    labels=[]
    for reader in (1,2):
        order=list(range(len(rows)));random.Random(271229+reader).shuffle(order)
        merged={}
        for j in range(0,len(order),32):
            group=order[j:j+32]
            path=folder/f'locked-{reader}-{j}.json'
            if not path.exists():
                start=path.with_suffix('.attempt')
                if start.exists():raise RuntimeError('Prior blind attempt unfinished; manual review required')
                register.publish_once(start,{'reader':reader,'batch':j})
                inputs=[dict(id=keys[i],text=rows[i].get('visible') or '') for i in group]
                result=rate(binary,inputs,(core.ROOT/'BLIND_INSTRUCTIONS.md').read_text())
                register.publish_once(path,result)
            values=core.read(path);assert set(values)=={keys[i] for i in group}
            merged.update(values)
        labels.append([merged[key] for key in keys])
    return verdict(rows,labels,controls)
