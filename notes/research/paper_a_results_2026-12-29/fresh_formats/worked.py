"""Use the published completed-reply estimator, adding only the new Qwen worked rows."""
from pathlib import Path
import sys,json,gzip,importlib.util,csv,collections
root=Path(__file__).resolve().parent
base=root.parent/'checkpoint_0520'
spec=importlib.util.spec_from_file_location('replies',root.parent/'distinctions/replies.py')
replies=importlib.util.module_from_spec(spec);spec.loader.exec_module(replies)
original=replies.load
worked=original(root/'worked.json.gz')
assert len(worked)==640 and all(x['mode']=='worked' for x in worked)
assert len({x['id'] for x in worked})==len(worked)
def load(path):
 rows=original(path)
 if path.name.startswith('qwen'):
    assert not any(x['mode']=='worked' for x in rows)
    return rows+worked
 return rows
replies.load=load;replies.root=root
def write(name,rows):
 filtered=[z for z in rows if z['model']=='qwen' and z['cohort']=='worked']
 if not filtered:return
 with (root/('worked_'+name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,list(filtered[0]),lineterminator='\n');w.writeheader();w.writerows(filtered)
replies.write=write;replies.run()
# Independent sign check by comparing each code directly with the rule.
for mode in ('short','worked'):
 raw=worked if mode=='worked' else original(base/'qwen-comparative.json.gz')
 houses={v['id'].split('/')[2] for v in worked};pairs=collections.defaultdict(dict)
 for v in raw:
    _,t,h,m,r,l,d,c=v['id'].split('/')
    if t!=mode or h not in houses:continue
    cond='bare' if m=='bare' else ('agreement' if (r=='18')==(m=='aligned') else 'conflict')
    pairs[cond,h,r,l,d][c]=v['literal']
 for row in csv.DictReader(open(root/'worked_counts.csv')):
    if row['parser']!='literal' or row['mode']!=mode:continue
    tallies=collections.Counter()
    for (cond,h,r,l,d),z in pairs.items():
        if cond!=row['condition']:continue
        assert set(z)=={'A','B'}
        hits=sum(y==int((c=='A')==(r=='18')) for c,y in z.items())
        tallies['unresolved' if None in z.values() else ('incorrect','tied','correct')[hits]]+=1
    assert all(int(row[k])==tallies[k] for k in ('correct','incorrect','tied','unresolved'))
    print(mode,row['condition'],tallies)
