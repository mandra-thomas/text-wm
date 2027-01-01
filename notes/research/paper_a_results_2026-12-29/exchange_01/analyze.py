"""Reconstruct exchange rates, retention and sampled-block intervals from released choices."""
import csv,gzip,json,hashlib,itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
base=root/'open_31'
new=root/'overnight_01'
sources={}
def load(d):
    p=d/'observations.json.gz'
    sources[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.load(gzip.open(p))
models={v['folder']:v for v in csv.DictReader((base/'models.csv').open())}
signs=(-1,1)
stats=defaultdict(lambda:defaultdict(lambda:[0,0]))
def record(sample,model,b,sub,cond,name,value,keep=True):
    z=stats[sample,model,sub,cond,name][b]
    if keep:
        z[0]+=int(value)
        z[1]+=1
def analyze(model,fresh=False):
    sample='fresh32' if fresh else 'original16'
    data=load(new/'fresh' if fresh else base/model)
    if not fresh:
        control=base/'controls' if model=='gemma' else new/('control-'+model)
        data+=load(control)
        links=json.loads((control/'links.json').read_text())
    q0=fresh or model=='gemma'
    keys={}
    for z in data:
        if z['p'] not in ('q1b','q1f','q1h1','q1u','q0b','q0h0'):continue
        assert (z['y'] in signs)==(z['kind']=='literal')
        k=(z['h'],z['f'],z['l'],z['x'],z['r'],z['d'],z['p'],z['m'] if z['p']!='q1u' else 1-2*z['perm'])
        assert k not in keys
        keys[k]=z
    settings=sorted({k[:4] for k in keys})
    assert len(settings)==(256 if fresh else 128)
    for s in settings:
        def get(panel,r,d=0,m=0):return keys[s+(r,d,panel,m)]
        b=get('q1b',1)['b'] if fresh else s[0]//4
        def passed(panel):return all(get(panel,r)['y']==r for r in signs)
        ok=passed('q1b')
        subsets=['all']+(['explicit_pass'] if ok else [])
        if q0 and ok and passed('q0b'):subsets+=['common_pass']
        def add(cond,name,v,keep=True):
            for sub in subsets:record(sample,model,b,sub,cond,name,v,keep)
        add('bare','strict',ok)
        if not fresh:add('filler','strict',passed('q1f'))
        for d in signs:
            def pair(panel,r):return [get(panel,r,d,m) for m in signs]
            def exchange(pair):
                y,z=[r['y'] for r in pair]
                return (None not in (y,z),None not in (y,z) and y!=z,(y,z)==signs)
            for r in signs:
                t=pair('q1h1',r)
                v,c,directed=exchange(t)
                def describe(cond,valid,change,direction=None):
                    add(cond,'unresolved',not valid)
                    add(cond,'change_all',change)
                    add(cond,'change_valid',change,valid)
                    if direction is not None:
                        add(cond,'directed_all',direction)
                        add(cond,'directed_valid',direction,valid)
                describe('relevant',v,c,directed)
                add('relevant','agreement',get('q1h1',r,d,r)['y']==r)
                add('relevant','conflict',get('q1h1',r,d,-r)['y']==r)
                if q0:describe('original_question',*exchange(pair('q0h0',r)))
                if fresh:continue
                u=pair('q1u',r)
                w,e,_=exchange(u)
                describe('unrelated',w,e)
                fill=get('q1f',r)
                for a,z in zip(t,u):
                    assert links[a['id']]==fill['id'] and fill['length']==a['length']
                    add('filler','matched_tokens',True)
                    add('unrelated','matched_tokens',a['length']==z['length'])
                    add('unrelated','absolute_length_gap',abs(z['length']-a['length']))
                equal=all(a['length']==z['length'] for a,z in zip(t,u))
                add('paired','matched_exchanges',equal)
                for label,keep in [('paired',True),('equal_tokens',equal)]:
                    add(label,'unresolved_either',not(v and w),keep)
                    add(label,'change_difference_all',int(c)-int(e),keep)
                    add(label,'change_difference_valid',int(c)-int(e),keep and v and w)
                    for k,y in [('relevant',c),('unrelated',e),('directed',directed)]:
                        add(label,k+'_valid',y,keep and v and w)
                        add(label,k+'_all',y,keep)
            for m in signs:
                def strict(p):return all(get(p,r,d,m)['y']==r for r in signs)
                a=strict('q1h1')
                add('relevant','strict',a)
                if not fresh:
                    u=strict('q1u')
                    same=all(get('q1h1',r,d,m)['length']==get('q1u',r,d,m)['length'] for r in signs)
                    add('unrelated','strict',u)
                    add('paired','strict_loss',int(u)-int(a))
                    add('equal_tokens','strict_loss',int(u)-int(a),same)
for m in ['gemma','qwen','ol','ms']:analyze(m)
analyze('gemma',True)
fields='sample model subset condition estimand numerator denominator estimate lower95 upper95 blocks empty_draws checkpoint revision precision provenance'.split()
with (here/'estimates.csv').open('w') as f,(here/'blocks.csv').open('w') as g:
    out=csv.writer(f,lineterminator='\n').writerow
    block=csv.writer(g,lineterminator='\n').writerow
    out(fields);block(fields[:5]+['block','numerator','denominator'])
    for sample,n in [('original16',16),('fresh32',32)]:
        keys=sorted(k for k in stats if k[0]==sample)
        W=np.random.default_rng(291529).multinomial(n,[1/n]*n,10000)
        A=np.array([[stats[k][i] for i in range(n)] for k in keys])
        assert all(set(stats[k])==set(range(n)) for k in keys)
        U,V=(W@A[:,:,0].T,W@A[:,:,1].T)
        for j,k in enumerate(keys):
            m=models[k[1]]
            s,t=A[j].sum(axis=0)
            valid=V[:,j]>0
            ci=np.quantile(U[valid,j]/V[valid,j],[.025,.975]) if t else ['','']
            prov='overnight_01/fresh' if n==32 else 'open_31/'+k[1]+' + '+('open_31/controls' if k[1]=='gemma' else 'overnight_01/control-'+k[1])
            out([*k,s,t,s/t if t else '',*ci,(A[j,:,1]>0).sum(),(~valid).sum(),m['checkpoint'],m['revision'],m['precision'],prov])
            for i,x in enumerate(A[j]):block([*k,i,*x])
(here/'inputs.json').write_text(json.dumps(sources,sort_keys=True,indent=2)+'\n')
