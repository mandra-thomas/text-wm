"""Fixed prompt replication, independent of any answer values. Python 3.10+, standard library."""
import hashlib,itertools,json,sys
from fractions import Fraction as F
from pathlib import Path
from collections import Counter

SOURCE='7d160ca10e2a87d2a8fd8a3d8baaf85ad739032cce0e671bfe19e4191426206b'
STEM='hetero_prediction_fixed8'
NAME='repeat_prediction_12'
ROSTER={'deepseek':('deepseek-v4-pro','none'),'openai':('gpt-6.3-astra','low')}
ARMS=('sham','posterior')
LEVELS=(25,50,75)
def require(ok,reason):
    if not ok:raise ValueError(reason)
def digest(b):return hashlib.sha256(b).hexdigest()
def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def serialize(rows):return ''.join(canonical(z)+'\n' for z in rows).encode()
def design():
    for i,p,cues in [(0,25,'AB'),(1,50,'AB'),(3,75,'BA')]:
        for arm in ARMS:
            for level,cue in zip((-2,2),cues):yield i,p,arm,level,cue
def select(b):
    require(digest(b)==SOURCE,'unchanged predecessor')
    roots=list(map(json.loads,b.splitlines()));by={}
    require(len(roots)==528,'source count')
    for j,r in enumerate(roots):
        if r['section']!='offset':continue
        key=(int(r['unit'].split('-')[-1]),100*F(*r['posterior']),r['treatment'],r['level'],r['cue'])
        require(key not in by and not r.get('draw',0) and r.get('temperature') is None and not r['logprobs'] and r['readout']=='prediction','source settings')
        by[key]=(j,r)
    require(len(by)==288,'source support')
    chosen=[by[x] for x in design()]
    for (i,p,arm,l,cue),(j,r) in zip(design(),chosen):
        prior=F(*r['prior']);u=F(5+2*l,10) if cue=='A' else F(5-2*l,10)
        require(r['hist']=='H0' and prior*u/(prior*u+(1-prior)*(1-u))==F(p,100),'posterior')
        other=by[(i,p,'repeat',l,cue)][1]
        require(other['messages']!=r['messages'],'amended control already identical')
    draws=[dict(r,draw=1) for j,r in chosen]
    require(len(set(canonical(r['messages']) for r in draws))==12,'duplicate prompt')
    return chosen,draws
def generate(parent,dest):
    rows,draws=select(Path(parent).read_bytes());d=Path(dest)
    blob=serialize(draws)
    (d/'manifest.jsonl').write_bytes(blob)
    index=dict(n=len(draws),sha256=digest(blob),parent_sha256=SOURCE,parent_positions=[i for i,r in rows],
               cells=[dict(family=i,p=p,arm=t,law=l,cue=q) for i,p,t,l,q in design()])
    (d/'index.json').write_text(json.dumps(index,sort_keys=True,indent=2)+'\n')
def completions(x):
    require(type(x) is int and x in (0,1,-1,-2,-3),'unknown answer code')
    return (0,1) if x<0 else (x,)
def scores(x,y,X,Y):
    # Lowercase denotes the original draw. Reversed route precedes favorable.
    s=(abs(x-X)+abs(y-Y))/2
    c=(abs(x-Y)+abs(y-X))/2
    return dict(same_prompt=s,cross_prompt=c,excess=c-s,
                original_route=abs(x-y),replicate_route=abs(X-Y),
                signed_favorable_minus_reversed=((y-x)+(Y-X))/2)
def cell(xs):
    require(len(xs)==4,'incomplete route pair')
    states=[scores(*v) for v in itertools.product(*map(completions,xs))]
    return {k:[min(s[k] for s in states),max(s[k] for s in states)] for k in states[0]}
def difference(a,b):return {k:[a[k][0]-b[k][1],a[k][1]-b[k][0]] for k in a}
def mean(rows):return {k:[sum(r[k][j] for r in rows)/len(rows) for j in (0,1)] for k in rows[0]}
def coverage(v):return {label:v.count(x) for x,label in [(0,'no'),(1,'yes'),(-1,'malformed'),(-2,'truncated'),(-3,'invalid')]}
def analyze(z):
    require(set(z)=={'model','effort','draw0','draw1'} and (z['model'],z['effort']) in ROSTER.values(),'identity')
    a,b=z['draw0'],z['draw1']
    require(all(type(v) is list and len(v)==12 for v in [a,b]),'complete roster required')
    require(all(completions(x) for x in a+b),'invalid')
    out=dict(model=z['model'],effort=z['effort'],coverage=[coverage(a),coverage(b)],levels=[])
    for i,p in enumerate(LEVELS):
        item=dict(p=p)
        for j,t in enumerate(ARMS):
            k=4*i+2*j;item[t]=cell(a[k:k+2]+b[k:k+2])
        item['supply_minus_sham']=difference(item['posterior'],item['sham'])
        out['levels'].append(item)
    out['average']={k:mean([r[k] for r in out['levels']]) for k in (*ARMS,'supply_minus_sham')}
    return out
if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--build':generate(*sys.argv[2:])
    else:
        for name in sys.argv[1:]:print(canonical(analyze(json.loads(Path(name).read_bytes()))))
