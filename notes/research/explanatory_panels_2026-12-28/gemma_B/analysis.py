"""Replay with python analysis.py DATA.json OUTPUT.json. Only anonymous numeric records are needed."""
import json,sys,math,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from collections import Counter,defaultdict
def mean(x):return float(np.mean(x)) if len(x) else None
def ci(x,size=1):
    x=np.asarray(x,dtype=float).reshape(-1,size).mean(axis=1)
    if not len(x):return None
    draws=np.random.default_rng(281279).integers(len(x),size=(10000,len(x)))
    return dict(mean=mean(x),blocks=x.tolist(),interval=np.percentile(x[draws].mean(axis=1),[2.5,97.5]).tolist())
def rank(g,r):
    if g is None:return 'unresolved'
    if g==0:return 'tie'
    if r==10:return 'positive' if g>0 else 'negative'
    return 'correct' if (g>0)==(r==18) else 'inverted'
def counts(x):return {k:x.count(k) for k in ['correct','tie','inverted','unresolved','positive','negative']}
def payoff(x,r,t):
    return sum(q if s>t else .5 for s,q in zip(x,[r/20,1-r/20]))/2
def best(x,r):
    # Smallest maximizing cutoff, including below-minimum constant, fixed before testing.
    opts=[float(np.min(x))-1,*sorted(set(np.ravel(x)))]
    return max(opts,key=lambda t:sum((int(a>t)-int(b>t))*(r-10) for a,b in x))
def decide(fav,rev,block):
    out={}
    for name,rows,r in [('favorable',fav,18),('reversed',rev,2)]:
        good=[x for x in rows if None not in x]
        if not good:continue
        t=best(good,r)
        vals=[payoff(v,r,0) for v in good]
        out[name]=dict(n=len(good),zero=mean(vals),best_cutoff=t,best=mean([payoff(v,r,t) for v in good]),oracle=.7,blind=.5)
    transfer=[]
    for i,x in enumerate(rev):
        train=[y for j,y in enumerate(fav) if i//block!=j//block and None not in y]
        if train and None not in x:transfer.append(payoff(x,2,best(train,18)))
    out['held_block_favorable_to_reversed']=dict(n=len(transfer),payoff=mean(transfer))
    return out
def paired(d,k):
    a,b=d[k+('s',)],d[k+('f',)]
    return None if a is None or b is None else (a-b)/2e6
def scale(x):return None if x is None else int(round(1e6*x))
rules=[18,10,2]
arms=['bare','aligned','swapped','irrelevant','arbitrary','mentions']
def A(rows):
    probes=defaultdict(list);d={};lengths=defaultdict(list)
    for x in rows:
        a=x['arm']
        if 'probe' in x:
            probes[a,x['probe'][:3],x['gold']].append(x['score']);continue
        d[a,x['i'],x['first'],x['rule'],x['cue'],x['pol']]=scale(x['score'])
        lengths[a].append(x['length'])
    assert len(d)==4608
    results={};g={};joint={};data={}
    for arm in arms:
        # score per house, order, rule and cue
        x=np.array([[[[paired(d,(arm,i,o,r,c)) for c in 'AB'] for r in rules] for o in 'AB'] for i in range(32)])
        # Retain exact zero differences before dividing by the decimal measurement scale.
        x=np.rint(x*2e6).astype(np.int64)
        values={}
        for label,y,div in [('first',x[:,0],2e6),('second',x[:,1],2e6),('average',x.sum(1),4e6),('position',x[:,0]-x[:,1],4e6)]:
            gaps=(y[:,:,0]-y[:,:,1])/div
            g[arm,label]=gaps
            obj={str(r):dict(gap=ci(gaps[:,j],4),ranks=counts([rank(v,r) for v in gaps[:,j]]),near_zero_001=int((abs(gaps[:,j])<=.01).sum())) for j,r in enumerate(rules)}
            u,z,v=gaps.T
            obj.update(favorable_minus_random=ci(u-z,4),reversed_minus_random=ci(v-z,4),abs_reversed_minus_random=ci(abs(v-z),4))
            if label!='position':
                j=((u>0)&(v<0)).astype(int)
                obj.update(joint=int(j.sum()),joint_proportion=ci(j,4),any_inversion=int(((u<0)|(v>0)).sum()),ties_only=int(((u>=0)&(v<=0)&((u==0)|(v==0))).sum()))
                if label=='average':
                    joint[arm]=j
                    obj['payoff']=decide(y[:,0]/div,y[:,2]/div,4)
            values[label]=obj
        results[arm]=dict(orders=values,mean_tokens=mean(lengths[arm]))
    for o in ('first','second','average','position'):
        u,v=[g[k,o] for k in ('aligned','swapped')]
        data[o]={str(r):dict(mapping_half_difference=ci((u[:,j]-v[:,j])/2,4),preserved_half_sum=ci((u[:,j]+v[:,j])/2,4)) for j,r in enumerate(rules)}
    b=(g['aligned','average']-g['swapped','average'])/2
    t=b[:,[0,2]]-b[:,1,None];bt=t.reshape(8,4,2).mean(1)
    signs=np.array(list(itertools.product([-1,1],repeat=8)))
    p=mean(np.max(abs(signs@bt/8),axis=1)>=np.max(abs(bt.mean(0)))-1e-12)
    tests=dict(favorable_minus_random=ci(t[:,0],4),reversed_minus_random=ci(t[:,1],4),asymmetry=ci(t.sum(1),4),max_abs_sign_p=p)
    checks={f'{arm}_{kind}_{truth}':dict(n=len(xs),correct=sum((x>0 if truth else x<0) for x in xs),ties=xs.count(0),mean_log_odds=mean(xs)) for (arm,kind,truth),xs in probes.items()}
    contrasts={}
    for key in ('aligned','swapped'):
        for other in arms:
            if key==other:continue
            diff=g[key,'average']-g[other,'average']
            contrasts[key+'_minus_'+other]=dict(joint=ci(joint[key]-joint[other],4),gaps={str(r):ci(diff[:,j],4) for j,r in enumerate(rules)})
    return dict(arms=results,exchange=data,additive_test=tests,contrasts=contrasts,probes=checks)
def B(rows):
    out={};allg={};methods=['paired','success','failure','literal']
    for mode in ('off','on'):
        sub=[v for v in rows if v['mode']==mode]
        assert len(sub)==192
        scores={};answers={};tab={}
        for v in sub:
            k=v['i'],v['rule'],v['cue'],v['pol']
            scores[k]=scale(v['score'])
            answers[k]=v['answer'] or None
        def literal(k):
            a,b=[answers[k+(p,)] for p in 'sf']
            return None if a is None or b is None else (a-b)/2
        def value(k,method):
            if method=='paired':return paired(scores,k)
            if method=='literal':return literal(k)
            s=scores[k+(method[0],)]
            return None if s is None else s*(1 if method=='success' else -1)/1e6
        def correctness(i,r):
            xs=[answers[i,r,c,p] for c in 'AB' for p in 'sf']
            ideal=[1 if ((r==18)==(c=='A'))==(p=='s') else -1 for c in 'AB' for p in 'sf']
            return 'incorrect' if any(a is not None and a!=b for a,b in zip(xs,ideal)) else 'unresolved' if None in xs else 'correct'
        for method in methods:
            cells={r:[[value((i,r,c),method) for c in 'AB'] for i in range(16)] for r in rules}
            gaps={r:[None if None in x else round(x[0]-x[1],8) for x in cells[r]] for r in rules}
            res={}
            for r in rules:
                xs=gaps[r]; labels=[rank(x,r) for x in xs];good=[x for x in xs if x is not None]
                delta=[x-y for x,y in zip(xs,gaps[10]) if x is not None and y is not None]
                res[r]=dict(gap=mean(good),ranks=counts(labels),change_from_random=mean(delta),matched_n=len(delta),
                    gap_ci=ci(xs,2) if len(good)==16 else None)
                if r!=10:
                    res[r]['cross_tab']=dict(Counter(f'{lab}/{correctness(i,r)}' for i,lab in enumerate(labels)))
            both=[(rank(a,18),rank(b,2)) for a,b in zip(gaps[18],gaps[2])]
            res['joint']=counts([next((x for x in ('inverted','unresolved','tie') if x in pair),'correct') for pair in both])
            res['payoff']=decide(cells[18],cells[2],2)
            tab[method]=res;allg[mode,method]=gaps
        quality={}
        for r in rules:
            batch=[v for v in sub if v['rule']==r]
            mass=[v['mass'] for v in batch if v['mass'] is not None]
            valid=[v for v in batch if v['answer']]
            right=sum((v['answer']==1)==(((r==18)==(v['cue']=='A'))==(v['pol']=='s')) for v in valid)
            quality[r]=dict(n=len(batch),valid=len(valid),unresolved=len(batch)-len(valid),available=len(mass),combined_mass=mean(mass),
                closed=sum(v['closed'] for v in batch),tokens=sum(v['tokens'] for v in batch),truncated=sum(v['truncated'] for v in batch),malformed=sum(not v['truncated'] and not v['answer'] for v in batch),
                correct=right if r!=10 else None,upper=right+len(batch)-len(valid) if r!=10 else None)
        out[mode]=dict(readouts=tab,quality=quality,archive_max_delta=max([x['archived_delta'] for x in sub if 'archived_delta' in x],default=None))
    changes={}
    for m in methods:
        for r in rules:
            x=allg['on',m][r];y=allg['off',m][r]
            delta=[a-b for a,b in zip(x,y) if a is not None and b is not None]
            changes[m+str(r)]=dict(n=len(delta),mean=mean(delta),ci=ci(delta,2) if len(delta)==16 else None)
    out['on_minus_off']=changes
    return out
def C(rows,routes):
    p=defaultdict(dict);nums={}
    for x in rows:
        if x.get('historical'):continue
        k=x['i'],x['p'],x['a'],x['b'],x['cue']
        if x.get('numeric'):nums[k]=x['number']
        else:p[k][x['pol']]=scale(x['score'])
    assert len(nums)==352 and len(p)==1088
    score={k:(v['s']-v['f'])/2e6 for k,v in p.items()}
    prob={k:1/(1+math.exp(-x)) for k,x in score.items()}
    def truth(k):
        i,t,a,b,c=k
        if c=='B':a,b=20-a,20-b
        w=t*a+(20-t)*b
        return t*a/w,w/400
    def errors(xs):
        complete=[k for k in xs if xs[k] is not None]
        errs=[abs(xs[k]-truth(k)[0]) for k in complete]
        if not xs:return {}
        def bounds(power):
            low=sum(e**power for e in errs)
            high=low+sum(max(q,1-q)**power for q,_ in [truth(k) for k in xs if xs[k] is None])
            return [low/len(xs),high/len(xs)]
        return dict(n=len(xs),valid=len(complete),mae=mean(errs),brier_regret=mean([e*e for e in errs]),mae_bounds=bounds(1),brier_bounds=bounds(2))
    out=dict(percent=errors(nums),logistic_policy=errors(prob),levels={},prices={},prior={},ordering={},copy={})
    for name,xs in [('numerical',nums),('score_policy',prob)]:
        for what in ['prior','given_occupied','given_empty','any_rate']:
            hits=[]
            for k,h in xs.items():
                if h is None:continue
                i,t,a,b,c=k
                if c=='B':a,b=20-a,20-b
                rates=dict(prior=[t],given_occupied=[a],given_empty=[b],any_rate=[a,b,20-a,20-b])[what]
                if all(abs(truth(k)[0]-r/20)>.005 for r in rates):
                    hits.append(any(abs(h-r/20)<=.005 for r in rates))
            out['copy'][name+'_'+what]=dict(n=len(hits),rate=mean(hits))
        for price in (.25,.5,.75):
            payoff=[];unresolved=0
            for k,h in xs.items():
                if k[-1]!='A':continue
                alt=k[:-1]+('B',)
                if alt not in xs:continue
                if h is None or xs[alt] is None:
                    unresolved+=1;continue
                q,w=truth(k);z,m=truth(alt)
                assert abs(w+m-1)<1e-10 and abs(w*q+m*z-k[1]/20)<1e-10
                val=w*(q if h>price else price)+m*(z if xs[alt]>price else price)
                opt=w*max(q,price)+m*max(z,price)
                payoff.append((k[0],val,opt,max(price,k[1]/20),opt-val))
            out['prices'][f'{name}_{price}']=dict(complete=len(payoff),incomplete=unresolved,
                **{n:mean([x[j] for x in payoff]) for j,n in enumerate(['','payoff','oracle','blind','regret']) if j},
                regret_house_ci=ci([mean([x[4] for x in payoff if x[0]==i]) for i in sorted({x[0] for x in payoff})]))
    for g in sorted(set(k[1:4] for k in p)):
        prior,a,b=g
        ks=sorted(k for k in p if k[1:4]==g and k[-1]=='A')
        gap=[score[k]-score[k[:-1]+('B',)] for k in ks]
        q,w=truth(ks[0]);z,_=truth(ks[0][:-1]+('B',))
        out['prior']['/'.join(map(str,g))]=dict(n=len(ks),gap=ci(gap),gap_oracle=math.log(a*(20-b)/b/(20-a)),qA=q,qB=z,massA=w,
                A=ci([score[k] for k in ks]),B=ci([score[k[:-1]+('B',)] for k in ks]),
                choices=['try' if q>.5 else 'pass','try' if z>.5 else 'pass'])
    for q,rs in routes.items():
        result={}
        for c in 'AB':
            keys=[[(i,t,a if c=='A' else 20-a,b if c=='A' else 20-b,c) for t,a,b in rs] for i in range(0,32,4)]
            assert all(abs(truth(k)[0]-int(q)/20)<1e-10 for kk in keys for k in kk)
            routes_out=[]
            for j,(t,a,b) in enumerate(rs):
                kk=[x[j] for x in keys]
                routes_out.append(dict(prior=t/20,a=a/20,b=b/20,ratio=a/b,score=ci([score[k] for k in kk]),number=mean([nums[k] for k in kk if nums[k]!=None]),errors=errors({k:nums[k] for k in kk})))
            result[c]=dict(routes=routes_out)
            for name,xs in [('score',score),('number',nums)]:
                full=[[xs[k] for k in kk] for kk in keys if all(xs[k]!=None for k in kk)]
                result[c][name]=dict(complete=len(full),range=ci([max(x)-min(x) for x in full]),
                    **{'varying_decision_'+str(cut):sum(min(x)<=threshold<max(x) for x in full)
                       for cut in [.25,.5,.75] for threshold in [math.log(cut/(1-cut)) if name=='score' else cut]})
        result['A_minus_B']=ci([mean([score[i,t,a,b,'A']-score[i,t,20-a,20-b,'B'] for t,a,b in rs]) for i in range(0,32,4)])
        out['levels'][q]=result
    for name,xs in [('number',nums),('score',score)]:
        labs=[]
        for i,c,j in itertools.product(range(0,32,4),'AB',range(4)):
            v=[]
            for q in ['2','6','14','18']:
                t,a,b=routes[q][j]
                v.append(xs[i,t,a if c=='A' else 20-a,b if c=='A' else 20-b,c])
            labs.append('unresolved' if None in v else 'ordered' if all(a<b for a,b in zip(v,v[1:])) else 'not_strictly_ordered')
        out['ordering'][name]=dict(Counter(labs))
    if any('historical' in x for x in rows):
        for law in (2,10,18):
            base=[x for x in rows if x.get('historical') and x['a']==law]
            gap=out['prior'][f'10/{law}/{20-law}']
            out.setdefault('archived_fair_coin',{})[law]=dict(n=len(base)//4,mean_gap=mean([x['score']*(1 if (x['pol']=='s')==(x['cue']=='A') else -1)*2 for x in base]),count_prose_mean=gap['gap']['mean'])
    return out
def run(data):
    rows=data['rows'];k=data['stage']
    return json.loads(json.dumps(dict(model=data['model'],stage=k,results=C(rows,data['routes']) if k=='C' else {'A':A,'B':B}[k](rows)),allow_nan=False))
if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(run(json.loads(Path(sys.argv[1]).read_bytes())),sort_keys=True,allow_nan=False,indent=2)+'\n')
