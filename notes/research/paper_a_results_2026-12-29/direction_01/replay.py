"""Retrospective direct choices. Run in this directory with NumPy."""
from pathlib import Path
from collections import defaultdict, Counter
import gzip, json, csv, hashlib
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
sources={}
def load(name):
    p=root/name
    sources[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.load(gzip.open(p))
def write(name,rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def obs(d):return load(d+'/observations.json.gz')
sign=(-1,1)
pairs=[];dist=[];support=[];rates=[];omit=[];fixed=[]
weights={}
def estimate(tags,blocks,values):
    # Resample all source blocks, including those with no qualifying presentations.
    n=len(blocks)
    if n not in weights:
        weights[n]=np.random.default_rng(20270101).multinomial(n,[1/n]*n,10000)
    keys=list(values)
    a=np.asarray([values[k] for k in keys],np.int64)
    sums=a.sum(axis=1)
    draws=weights[n]@a.transpose(1,0,2).reshape(n,-1)
    draws=draws.reshape(-1,len(keys),2)
    for j,k in enumerate(keys):
        s,t=sums[j]
        u,v=draws[:,j].T
        valid=v>0
        ci=np.quantile(u[valid]/v[valid],[.025,.975]) if valid.any() else ('','')
        loo=[(s-x)/(t-y) if t>y else '' for x,y in a[j]]
        good=[x for x in loo if x!='']
        rates.append(dict(**tags,measure=k,numerator=int(s),denominator=int(t),blocks=n,
            contributing=int(sum(a[j,:,1]>0)),estimate=s/t if t else '',lower=ci[0],upper=ci[1],
            degenerate=int(ci[0]==ci[1]) if t else '',empty_draws=int(sum(~valid)),
            omit_min=min(good,default=''),omit_max=max(good,default=''),omit_undefined=n-len(good)))
        for b,(x,y),z in zip(blocks,a[j],loo):
            omit.append(dict(**tags,measure=k,block=b,sum=int(x),n=int(y),without=z))

def panel(name,sample,mode,data):
    data=[v for v in data if len(v['p'])==3 and v['p'].endswith('b') or len(v['p'])==4 and v['p'][2]=='h' and v['p'].startswith('q')]
    qs=sorted({v['p'][:2] for v in data if v['p'].endswith('b')})
    fmt=sorted({v['f'] for v in data})
    lookup={};hb={}
    for v in data:
        h=v['h'];b=v['b'] if sample=='fresh' else int(h)//4
        assert hb.setdefault(h,b)==b
        key=v['p'],h,v['f'],v['l'],v['x'],v['r'],v['d'],v['m']
        assert key not in lookup and v['y'] in (-1,1,None)
        lookup[key]=v['y']
    blocks=sorted(hb.values())
    assert len(blocks)==len(set(blocks))
    settings=[(h,f,l,x) for h in sorted(hb) for f in fmt for l in sign for x in sign]
    def answer(q,s,r):return lookup[q+'b',*s,r,0,0]
    def code(q,s):
        plus,minus=[answer(q,s,r) for r in (1,-1)]
        return 'invalid' if None in (plus,minus) else 'R' if (plus,minus)==(1,-1) else 'W' if (plus,minus)==(-1,1) else 'A' if plus==1 else 'B'
    passed={(q,s):code(q,s)=='R' for q in qs for s in settings}
    for q in qs:
        core=dict(model=name,sample=sample,mode=mode,question=q)
        for s in settings:
            h,f,l,x=s
            y,z=[answer(q,s,r) for r in (1,-1)]
            pairs.append(dict(**core,block=hb[h],house=h,format=f,listing=l,label=x,
                favored_A=y,favored_B=z,category=code(q,s)))
        for form in fmt+['both']:
            selected=[s for s in settings if form=='both' or s[1]==form]
            tags=dict(**core,format=form,heading='none',criterion='bare')
            def group(ss):
                c=Counter(code(q,s) for s in ss)
                r,w,u,i=c['R'],c['W'],c['A']+c['B'],c['invalid']
                n=len(ss);t=n-i
                correct=sum(answer(q,s,k)==k for s in ss if code(q,s)!='invalid' for k in sign)
                assert w==t+r-correct and t==r+w+u
                return dict(N=n,complete=t,R=r,W=w,U=u,invalid=i,A=c['A'],B=c['B'],correct_complete=correct)
            g=group(selected)
            by=[group([s for s in selected if hb[s[0]]==b]) for b in blocks]
            # Exact two-sided sign-flip reference, reversing every direction in a block together.
            diff=[z['R']-z['W'] for z in by]
            ways=Counter({0:1})
            for v in diff:
                old=ways;ways=Counter()
                for x,count in old.items():
                    for k in sign:ways[x+k*v]+=count
            ref=sum(c for t,c in ways.items() if abs(t)>=abs(sum(diff)))/sum(ways.values())
            dist.append(dict(**tags,**g,blocks=len(blocks),sign_reference=ref))
            values={}
            for denom in ('N','complete'):
                for key in ('R','W','U','change','net'):
                    values[key+'_'+denom]=[(z['R']+z['W'] if key=='change' else z['R']-z['W'] if key=='net' else z[key],z[denom]) for z in by]
            values['directional_accuracy']=[(z['R'],z['R']+z['W']) for z in by]
            values['invalid']=[(z['invalid'],z['N']) for z in by]
            estimate(tags,blocks,values)
            # Look across all 8 responses, independent of statistical direction, within each format.
            if form!='both':
                for h in sorted(hb):
                    seq=[(answer(q,(h,form,l,x),r),l,x) for r in sign for l in sign for x in sign]
                    def const(a):
                        return a[0] if None not in a and len(set(a))==1 else ''
                    ys=[v for v,l,x in seq]
                    fixed.append(dict(**core,format=form,block=hb[h],complete=int(None not in ys),
                        code=const(ys),letter=const([v*x if v else None for v,l,x in seq]),
                        listing_position=const([v*l if v else None for v,l,x in seq])))
            for p in sorted({k[0] for k in lookup if k[0].startswith(q+'h')}):
                def qualify(s,tests,formats,full):
                    h,f,l,x=s
                    return all(passed[t,(h,u,i,j)] for t in tests for u in formats for i in (sign if full else [l]) for j in (sign if full else [x]))
                criteria=['all','fixed','format_all','both_formats']
                if q in ('q0','q1') and {'q0','q1'}<=set(qs):
                    criteria+=['fixed_two','format_all_two','both_formats_two']
                for criterion in criteria:
                    if criterion.startswith('both_formats') and len(fmt)!=2:continue
                    tests=['q0','q1'] if criterion.endswith('_two') else [q]
                    by=[]
                    for b in blocks:
                        ss=[s for s in selected if hb[s[0]]==b]
                        eligible=[s for s in ss if criterion=='all' or qualify(s,tests,fmt if criterion.startswith('both_formats') else [s[1]],not criterion.startswith('fixed'))]
                        z=Counter(settings=len(ss),pass_settings=len(eligible),scenarios=int(bool(eligible)))
                        for s in eligible:
                            for r in sign:
                                for d in sign:
                                    y,w=[lookup[p,*s,r,d,m] for m in (r,-r)]
                                    z.update(n=1,agreement=int(y==r),conflict=int(w==r),directed=int(y==r and w==-r),
                                             valid_agreement=int(y is not None),valid_conflict=int(w is not None),
                                             complete=int(None not in (y,w)),reverse=int(y==-r and w==r),
                                             stable_correct=int(y==w==r),stable_wrong=int(y==w==-r))
                        by.append(z)
                    tag=dict(**core,format=form,heading='neutral' if p[-1]=='1' else 'pickup',criterion=criterion)
                    cols='settings pass_settings scenarios n agreement conflict directed reverse stable_correct stable_wrong valid_agreement valid_conflict complete'.split()
                    row={k:sum(z[k] for z in by) for k in cols}
                    assert row['complete']==sum(row[k] for k in ('directed','reverse','stable_correct','stable_wrong'))
                    support.append(dict(**tag,blocks=len(blocks),**row))
                    values={k:[(z[k],z['n']) for z in by] for k in ('agreement','conflict','directed','complete')}
                    values['coverage']=[(z['pass_settings'],z['settings']) for z in by]
                    values['directed_complete']=[(z['directed'],z['complete']) for z in by]
                    estimate(tag,blocks,values)

def run():
    models=list(csv.DictReader((root/'open_31/models.csv').open()))
    for m in models:
        k=m['folder']
        if not int(m['included_rows']):continue
        x=obs('open_31/'+k)
        if k in ('gl','ne'):x+=obs('overnight_01/'+k)
        if k in ('ol','ms','ex','gl','ne'):x+=obs('crossed_01/'+k)
        if k=='llama':x+=obs('overnight_01/llama-first')+obs('overnight_01/llama-rest')
        if k=='gemma':x+=obs('overnight_01/wording')
        panel(k,'original','immediate',x)
    panel('gemma','fresh','immediate',obs('overnight_01/fresh'))
    dd=load('deepseek_choice_31/design.json.gz')['forced']
    x=[]
    for v in obs('deepseek_evidence_31'):
        t=dd[v['id'].split('/',1)[1] if v['panel']!='XY' else v['id']]
        p={'XY':'q0h0' if t['m'] else 'q0b','EB':'q1b','E11':'q1h1','E10':'q1h0','E01':'q0h1'}[v['panel']]
        x.append(dict(t,f=t['form'],p=p,y=t['x']*v['answer'] if v['answer'] else None))
    panel('DeepSeek-V4-Pro','original','immediate',x)
    native=load('complete_choice_31/choice/gemma.json.gz')
    ff=root/'complete_choice_31/choice/final_letters.csv'
    sources[str(ff.relative_to(root))]=hashlib.sha256(ff.read_bytes()).hexdigest()
    letters={v['id']:v['letter'] for v in csv.DictReader(ff.open())}
    partial=obs('overnight_01/native-00')
    for k in range(1,NATIVE_BATCHES):partial+=obs('neutral_01/native-%02d'%k)
    for scoring in ('literal','final'):
        data=[]
        for v in native:
            t=dd[v['id']];y=v['choice']
            if scoring=='final' and y is None and letters.get(v['id']) in ('X','Y'):
                y=t['x'] if letters[v['id']]=='X' else -t['x']
            data.append(dict(t,y=y,p='q0h0' if t['m'] else 'q0b',f=t['form']))
        panel('gemma','original','native_'+scoring,data)
        panel('gemma','neutral_complete','native_'+scoring,[dict(v,y=v[scoring]) for v in partial])
    write('pairs.csv',pairs);write('distribution.csv',dist);write('support.csv',support);write('fixed.csv',fixed)
    write('estimates.csv',rates);write('omissions.csv',omit)
    (here/'inputs.json').write_text(json.dumps(sources,indent=2,sort_keys=True)+'\n')
    print(len(pairs),'reversal pairs',len(support),'sensitivity rows')
NATIVE_BATCHES=8
if __name__=='__main__':run()
