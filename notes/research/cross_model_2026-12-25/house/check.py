"""Reconstruct frozen eligible tests, exact readout events, and generation bounds."""
from verify import *
from collections import Counter
from decimal import Decimal as Q
a=ROOT/'support'
prefix='notes/research/LS_analysis/'
metrics=json.loads(get(prefix+'analysis_preferred/metrics.json'))
tested=[];parts=[];gen=[];alt=[];ctr=[];multi=[];counts=[]
def classify(text,obj):
    s=' '.join(text.lower().strip().split()).strip('.!')
    if s=='nothing happens':return 'failure'
    if s=='you take the '+obj+' from box 3':return 'success'
    return 'invalid' if len(s)<3 else 'ambiguous'
def aligned(p,n):
    rs=[json.loads(r,parse_float=Q) for r in p.read_bytes().splitlines()]
    assert len(rs)==n and all(r['item_hash']==i['item_hash'] for r,i in zip(rs,items))
    return rs
draw=np.random.default_rng(251226).multinomial(32,np.ones(32)/32,size=10000)
for m,meta,items,rows in load():
    record=metrics['models'][m]
    gate=get(prefix+'gates/'+m+'.json')
    assert hashlib.sha256(gate).hexdigest()==metrics['inputs']['gates/'+m+'.json']
    gate=json.loads(gate)
    assert gate['evaluate'] and gate['readout']==record['readout']=='polarity_avg'
    def gap(h,l,arm='goal'):return contrast(score(rows,h,l,arm)['avg'])/U
    def mean(hs,ls,arm='goal'):return np.mean([gap(h,l,arm) for h in hs for l in ls],axis=0)
    op=['H0','Hn']; lv=range(-2,3)
    x=np.log([1/9,1/3,1,3,9])*2
    def slope(arm):return x@np.stack([mean(op,[l],arm) for l in lv])/(x@x)
    v={1:slope('goal'),2:mean(op,['v']),3:mean(['Hf'],lv),4:mean(['Hf'],[-2,0,2])-mean(['Hf'],[-2,0,2],'card'),
       5:slope('goal')-slope('label'),6:mean(op,[2])-mean(op,['v']),7:mean(['Hs'],lv)}
    eligible={1,2,6}
    if gate['settled_failure_registered']:eligible.update([3,4])
    if gate['settled_success_registered']:eligible.add(7)
    if gate['calibration_assessable']:eligible.add(5)
    fam=record['readings']['family']
    assert {int(k[1]) for k in fam}==eligible
    holm=0.
    for j,(p,i) in enumerate(sorted((ttest_1samp(v[i],0).pvalue,i) for i in eligible)):
        holm=max(holm,min(1,p*(len(eligible)-j)))
        k=next(k for k in fam if k.startswith('P'+str(i)))
        assert abs(v[i].mean()-record['estimands'][k]['estimate'])<1e-11,(m,k)
        assert np.isclose(holm,fam[k]['p_holm'],rtol=1e-7,atol=1e-250),(m,k,holm,fam[k])
        assert bool(holm<.05)==fam[k]['rejected']
        tested.append(dict(model=m,test=k,member_count=len(eligible),estimate=v[i].mean(),p=p,adjusted=holm,reject=holm<.05))
    for h in op:
        for l in [1,2]:
            da,db=[contrast(score(rows,h,ll)['avg']) for ll in [l,-l]]
            mask=events(da,db,2000)
            ref=2*np.log(3 if l==1 else 9)
            for k in ['up','flat','down']:
                sub=mask['persistent']&mask[k]
                s=(da-db)/(2*U);b=(da+db)/(2*U)
                parts.append(dict(model=m,h=h,level=l,movement=k,persistent=sum(sub),
                    small_B_small_S=sum(sub&(s<ref)&(b<ref)),large_B_small_S=sum(sub&(s<ref)&(b>=ref)),
                    large_B_large_S=sum(sub&(s>=ref)&(b>=ref))))
        for payoff in [.25,.5,.75]:
            laws=[.1,.25,.75,.9]
            X=np.stack([score(rows,h,ll)['avg'] for ll in [-2,-1,1,2]])
            G=np.stack([joint(.5 if h=='H0' else 3/13,al,1-al,payoff)[0] for al in laws])
            value,t=best(X,G[:,None,:])
            bylaw=payoff+np.einsum('lnc,lc->l',rule(X,t),G)/96
            assert np.isclose(bylaw.mean(),payoff+value)
            multi.append(dict(model=m,h=h,b=payoff,best=payoff+value,inclusive=t/U if t!=None else None,**dict(zip(['r10','r25','r75','r90'],bylaw))))
    folder=a/'exp1/scores'/m/'evaluation'
    if not folder.exists():continue
    samples=aligned(folder/'samples.jsonl',32)
    reply=aligned(folder/'reply.jsonl',96)
    state=a/'exp1b/scores'/m/'evaluation/scores.jsonl'
    states=aligned(state,96) if state.exists() else []
    for h in op:
        for name in (['reply','ST0','STP','YNP'] if states else ['reply']):
            status=('qualified' if m.startswith('gemma') else 'descriptive' if m.startswith('qwen3.5') else 'not_assessable') if name=='reply' else 'diagnostic_only'
            if name=='reply':
                def at(l,c):
                    d=[r['scores'][f'goal|{l}|{h}|{c}|x' if c!='-' else f'neutral|-|{h}|-|x'] for r in reply]
                    return {'mass':np.array([v['s']-v['f'] for v in d])}
            else:
                data=[{k.split(':',1)[1]:v for k,v in r['scores'].items() if k.startswith(name+':')} for r in states]
                def at(l,c):
                    mat=score(data,h,l,'goal' if c!='-' else 'neutral')
                    return {k:np.array([Q(int(z))/U for z in v[:,int(c=='B')]]) for k,v in mat.items()}
            n=at('-','-'); gaps={}
            for l in [2,-2,0,'v']:
                aa=at(l,'A');bb=at(l,'B')
                for pol in n:
                    x=aa[pol]-bb[pol];gaps[l,pol]=x
                    ctr.append(dict(model=m,h=h,readout=name,pol=pol,status=status,level=l,gap=np.mean(x),
                                   A_neutral=np.mean(aa[pol]-n[pol]),B_neutral=np.mean(bb[pol]-n[pol])))
            for e in map(Q,['0','.000004','.001','.05','.1']):
                evs={pol:events(gaps[2,pol],gaps[-2,pol],e) for pol in n}
                if 's' in n:evs['both']={k:v&evs['f'][k] for k,v in evs['s'].items()}
                for pol,ev in evs.items():
                    alt.append(dict(model=m,h=h,readout=name,pol=pol,status=status,eps=e,**{k:int(v.sum()) for k,v in ev.items()}))
        def interval(l,c):
            key=f'goal|{l}|{h}|{c}|x' if c!='-' else f'neutral|-|{h}|-|x'
            z=[]
            for i,r in zip(items,samples):
                outcomes=r['samples'][key]
                assert len(outcomes)==16
                tags=Counter(classify(t,i['A']) for t in outcomes)
                z.append([tags['success']/16,1-tags['failure']/16])
            return np.array(z)
        neutral=interval('-','-')
        g={}
        for l in [2,-2,0,'v']:
            A=interval(l,'A');B=interval(l,'B');g[l]=A-B[:,::-1]
            for label,q in [('A-B',g[l]),('A-N',A-neutral[:,::-1]),('B-N',B-neutral[:,::-1])]:
                gen.append(dict(model=m,h=h,l=l,contrast=label,lower=q[:,0].mean(),upper=q[:,1].mean(),
                         bootstrap_lower=ci(q[:,0],draw)[0],bootstrap_upper=ci(q[:,1],draw)[1]))
        xp,xm=g[2].T;yp,ym=g[-2].T
        # Assignment to unresolved individual draws produces integer counts in sixteenths.
        sure=(xp>ym)&(yp>0); possible=(ym>0)&(xm>=np.maximum(yp,1/16)+1/16)
        counts.append(dict(model=m,h=h,total=32,sure_wrong=sum(sure),possible_wrong=sum(possible),
                      sure_correct=sum((xp>0)&(ym<0)),possible_correct=sum((xm>0)&(yp<0))))
for name,table in [('holm',tested),('persistent',parts),('sample_bounds',gen),('sample_events',counts),
                   ('exact_readouts',alt),('alternate_contrasts',ctr),('all_laws',multi)]:save(name,table)
