"""Descriptive length bridge and paired native costs. No hidden or free text."""
from pathlib import Path
import gzip,sys,json,csv,collections
p=Path(__file__).resolve().parent
def gz(f):return json.load(gzip.open(f))
def write(n,z):
 with (p/n).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(z[0]),lineterminator='\n');w.writeheader();w.writerows(z)
out=[]
for m in ['gemma','qwen']:
 v=gz(p/(m+'-cost.json.gz'))['reviewed48']
 t={(i,r,c):(n,strict,review) for i,r,on,c,n,sec,tr,strict,review in v if not on}
 assert len(t)==192
 for i,r,c,length,label,truncated in json.loads((p/(m+'-bridge.json')).read_text()):
    n,strict,review=t[i,r,c]
    out.append(dict(model=m,house=i,rule=r,target=c,comparative_tokens=n,comparative_literal=strict is not None,comparative_review_correct=review,event_tokens=length,event_truncated=truncated,event_literal=bool(label),event_literal_correct=(label==1)==((r==90)==c) if label else None))
assert len(out)==len({(r['model'],r['house'],r['rule'],r['target']) for r in out})==128
write('wording.csv',out)
def costs(f):
 d=collections.defaultdict(list)
 for x in gz(f):
    if not x['native']:continue
    i,law,m,g,q,o,e,c,pol=x['id'].split('/')
    for h in [i,'all']:
        for goal,question in [(g,q),('all','all')]:d[h,goal,question].append(x)
 out=[]
 for (i,g,q),v in sorted(d.items()):
    paired=[r for r in v if 'lp' in r['native']]
    out.append(dict(house=i,goal=g,question=q,saved=len(v),paired=len(paired),literal=sum(bool(x['native']['answer']) for x in v),truncated=sum(x['native']['truncated'] for x in v),all_native_tokens=sum(x['native']['generated'] for x in v),all_native_seconds=sum(x['native']['seconds'] for x in v),paired_native_tokens=sum(x['native']['generated'] for x in paired),paired_native_seconds=sum(x['native']['seconds'] for x in paired),paired_immediate_seconds=sum(x['immediate']['seconds'] for x in paired)))
 return out
write('qwen_matched_cost.csv',costs(p.parent/'sensitivity/qwen.json.gz'))
if len(sys.argv)>1:write('gemma_matched_cost.csv',costs(Path(sys.argv[1])))
