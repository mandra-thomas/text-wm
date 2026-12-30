"""Compare the same retrieval goal when assigned to the focal player or another player."""
import json,gzip,statistics,itertools,math
from pathlib import Path
root=Path(__file__).resolve().parent
items,prior=json.load(gzip.open(root.parents[1]/'factorial/qwen/scores.json.gz'))
other=json.load(gzip.open(root/'qwen-role.json.gz'))
assert len(other)==1536 and other.keys()<=prior.keys()
houses=sorted({r['i'] for r in items if r['id'] in other})
assert houses==[0,5,10,15,16,21,26,31]
def gap(source,i,q,n):
    total=0
    for m,o,e,t,p in itertools.product([0,1],'AB','AB','AB','sf'):
        row=source[f'{i}/{n}/{m}/retrieve/{q}/{o}/{e}/{t}/{p}']
        y,b=row['logprobs']
        if 'mass' in row:
            assert abs(math.exp(y)+math.exp(b)-row['mass'])<1e-5
        total+=(-1)**(m+(t=='B')+(p=='f'))*(round(round(y,6)*1e6)-round(round(b,6)*1e6))
    return total/16e6
result={}
for q in ['state','action']:
    z={}
    for i in houses:
        x={}
        for k,s in [('self',prior),('other',other)]:
            f,n,r=[gap(s,i,q,t) for t in [18,10,2]]
            x[k]=dict(favorable=f,random=n,reversed=r,midpoint=(f+r)/2,direction=(f-r)/2)
        x['difference']={k:x['self'][k]-x['other'][k] for k in x['self']}
        z[i]=x
    result[q]=z
def summary(x):
    return dict(mean=statistics.mean(x),positive=sum(v>0 for v in x),
                leave_one_out=[statistics.mean(x[:j]+x[j+1:]) for j in range(len(x))])
result['summary']={q:summary([result[q][i]['difference']['midpoint'] for i in houses]) for q in ['state','action']}
result['summary']['interaction']=summary([result['action'][i]['difference']['midpoint']-result['state'][i]['difference']['midpoint'] for i in houses])
(root/'role.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
