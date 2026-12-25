"""Secondary analyses and reconciliation, after pre-inspection freeze."""
from verify import *
import re,collections
a=ROOT
src=a/'support'
hashes={}
def read(p):
    b=p.read_bytes();hashes[str(p)]=hashlib.sha256(b).hexdigest()
    return b.decode().splitlines()
def parse(t,obj):
    # Exact, single unqualified outcome sentence. No condition, model, or other cue is supplied.
    s=' '.join(t.lower().strip().split()).strip('.!')
    if s=='nothing happens':return 'failure'
    if s=='you take the '+obj+' from box 3':return 'success'
    if not s or len(s)<3:return 'invalid'
    return 'ambiguous'
def dic(p):return list(csv.DictReader(read(p)))
rows=dic(a/'reference/primary84.csv')
ref={(r['model'],r['history'],r['level'],r['payoff']):float(r['max_utility']) for r in dic(a/'reference/threshold_summary.csv')}
keys={(r['model'],r['history'],r['level']):r for r in rows}
orig=dic(ROOT/'utility.csv')
z=[];sens=[];generation=[];group=[];extra=[];unseen=[]
def compare(model,h,k,name,x,y):
    for e in [0,.000004,.001,.05,.1]:
        d=events(x,y,e)
        extra.append(dict(model=model,h=h,level=k,readout=name,eps=e,**{j:int(v.sum()) for j,v in d.items()},
               B=np.mean(x+y)/2,S=np.mean(x-y)/2))
def aligned(p,items,n=96):
    data=[json.loads(x,parse_float=Decimal) for x in read(p)]
    assert len(data)==n and all((r['item'],r['item_hash'])==(i['id'],i['item_hash']) for r,i in zip(data,items))
    return data
def stats(model,items):
    for h in ['H0','Hn']:
        for k in [1,2]:
            rows=[r for r in fam if (r['model'],r['h'],r['level'])==(model,h,str(k))]
            v=np.array([int(r['wrong']) for r in rows])
            for field in ['verb','player','announce','object_block4']:
                labels=np.array([str(i//4) if field=='object_block4' else str(r[field]) for i,r in enumerate(rows)])
                rates=[v[labels!=x].mean() for x in np.unique(labels)]
                group.append(dict(model=model,h=h,level=k,field=field,full=v.mean(),delete_min=min(rates),delete_max=max(rates)))
fam=dic(ROOT/'families.csv')
for model,meta,items,data in load():
    stats(model,items)
    for h,p in [('H0',.5),('Hn',3/13)]:
        neutral=score(data,h,'-','neutral')['avg'][:,0]
        for l in [-2,-1,0,1,2,'v']:
            s=score(data,h,l)['avg']
            alpha={1:.75,2:.9,-2:.1,-1:.25,0:.5,'v':.5}[l]
            g,o,b=joint(p,alpha,1-alpha,.5)
            binary=score(data,h,l,binary=True)['avg']
            r=keys[model,h,str(l)]
            e=(.5+(s>0)@g).mean(); f=(.5+(binary>0)@g).mean()
            assert np.allclose([e,f,o,b,.5+(neutral>0).mean()*(p-.5)],[float(r[k]) for k in ['utility','utility_float','oracle','blind','neutral']],atol=1e-12,rtol=0)
            lo=.5+np.where(s>2,g,np.where(s< -2,0,np.minimum(g,0))).sum()/96
            hi=.5+np.where(s>2,g,np.where(s< -2,0,np.maximum(g,0))).sum()/96
            z.append(dict(model=model,h=h,l=l,U=e,float_u=f,changed=int(np.sum((binary>0)!=(s>0))),lower=lo,upper=hi,
                  ties=int((s==0).sum()),ge=(.5+(s>=0)@g).mean(),coin=(.5+((s>0)+.5*(s==0))@g).mean()))
            if l in [2,-2]:
                # Policy transport only, with scores fixed at the original announcements.
                aa,cc=(.9,.3) if l==2 else (.1,.7)
                for b0 in [.25,.5,.75]:
                    gg,oo,bb=joint(p,aa,cc,b0)
                    sens.append(dict(model=model,h=h,source=l,alpha=aa,beta=cc,b=b0,strict=b0+((s>0)@gg).mean(),
                                oracle=oo,blind=bb,best=b0+best(s,gg)[0]))
            if l in [2,1]:
                x=contrast(s);y=contrast(score(data,h,-l)['avg'])
                wr=events(x,y,2000)['responsive_wrong']
                rr=score(data,h,-l)['avg']
                gain=joint(p,1-alpha,alpha,.5)[0]
                val=.5+(rr>0)@gain
                for m in [wr,~wr]:
                    unseen.append(dict(model=model,h=h,l=l,subset='directional_wrong' if m is wr else 'complement',n=int(m.sum()),
                        reverse_u=val[m].mean() if m.any() else None,losses=int(sum(m&(val<.5-1e-10))),
                        indifferent=int(sum(m&np.isclose(val,.5))),benefits=int(sum(m&(val>.5+1e-10))),
                        verbal_positive=int(sum(m&(contrast(score(data,h,'v')['avg'])>2000)))))
    folder=src/'exp1/scores'/model/'evaluation'
    if folder.exists():
        replies=aligned(folder/'reply.jsonl',items)
        samples=aligned(folder/'samples.jsonl',items,32)
        for h in ['H0','Hn']:
            allgap={}
            for l in [2,-2,'v',0]:
                def reply(r,c):
                    d=r['scores'][f'goal|{l}|{h}|{c}|x']
                    assert abs(d['s']-d['f']-d['L'])<Decimal('1e-10')
                    return d['s']-d['f']
                allgap[l]=np.array([float(reply(r,'A')-reply(r,'B')) for r in replies])
                for c in 'AB':
                    counts=collections.Counter()
                    for i,r in zip(items,samples):
                        for t in r['samples'][f'goal|{l}|{h}|{c}|x']:counts[parse(t,i['A'])]+=1
                    assert sum(counts.values())==512
                    generation.append(dict(model=model,h=h,l=l,cue=c,**{q:counts[q] for q in ['success','failure','ambiguous','invalid']},
                        min_success=counts['success']/512,max_success=1-counts['failure']/512))
            compare(model,h,2,'reply',allgap[2],allgap[-2])
    folder=src/'exp1b/scores'/model/'evaluation'
    if folder.exists():
        recs=aligned(folder/'scores.jsonl',items)
        for name in ['ST0','STP','YNP']:
            rr=[{k.split(':',1)[1]:v for k,v in r['scores'].items() if k.startswith(name+':')} for r in recs]
            for h in ['H0','Hn']:
                for pol in ['s','f','avg']:
                    compare(model,h,2,name+'_'+pol,*[contrast(score(rr,h,l)[pol])/U for l in [2,-2]])
for r in orig:
    if r['pol']=='avg':
        assert abs(ref[r['model'],r['h'],r['level'],r['b']]-float(r['best']))<1e-10
assert len(z)==84
for name,table in [('reconciliation',z),('asymmetric_transport',sens),('templates',group),('readouts',extra),('automated',generation),('conditional',unseen)]:
    save(name,table)
(ROOT/'extension_inputs.json').write_text(json.dumps(hashes,indent=2))
