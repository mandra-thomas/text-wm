from metrics import *
def evaluate(rows):
    out=dict(quality=quality(rows));effects={};choices={};probes={};cross={}
    vals={};measures=defaultdict(list);pay=defaultdict(list);qa=defaultdict(list)
    for r in rows:
        i,arm,n,v,what=[r[x] for x in ['i','arm','n','rule','kind']]
        if r['source']=='natural':arm='sampled'
        if r['perm']:arm='shuffle'
        if not r['primary']:arm='second'
        if r['mode']=='score':
            j=r['cue']==r['target']
            k=(i,arm,n,v,what,j,r['pol'])
            assert k not in vals
            vals[k]=r
        elif what in ('decision','forecast'):
            a=r['answer'];m=r['cue']==r['target']
            x=None if a is None else a-50 if what=='forecast' else 1 if a==r['try_label'] else -1
            z=utility(x,r['p'])
            if what=='forecast':z['absolute_error']=None if a is None else abs(a-r['gold'])
            choices[i,arm,v,m,what]=z
        else:
            a=r['answer'];b=r['gold'];ok=a==b
            z=dict(missing=int(a is None),correct=int(ok))
            if r['mode']=='num':
                z['absolute_error']=None if a is None else abs(a-b)
                if what=='reliability':
                    ok=a is not None and ((a>50)-(a<50))==((b>50)-(b<50))
                    z.pop('correct');z['direction_correct']=int(ok)
            qa[what+'/'+v].append((i,z));qa[what+'/all'].append((i,z))
            probes[i,v,what]=int(ok)
    for (i,a,n,v,w,m,pol),r in vals.items():
        if pol!='s' or not m:continue
        def score(arm,n,v,match,mode):
            s,f=[vals[i,arm,n,v,w,match,z]['s'] for z in 'sf']
            return (s-f)/2 if mode=='paired' else s if mode=='s' else -f
        for mode in ('paired','s','f'):
            x,y=[score(a,n,v,j,mode) for j in (True,False)]
            z=contrast(x,y,{'F':1,'N':0,'R':-1}[v])
            if v!='N':
                z['zero_accuracy']=fmean([int((t>0)==(p>.5) and t!=0) for t,p in ((x,r['q']),(y,1-r['q']))])
                z['zero_ties']=fmean([x==0,y==0])
            if a!='second':
                for label,aa,nn in [('none','none',0),('balanced','shuffle' if a=='shuffle' else 'hist',n or 8),('explicit_fair','explicit',8)]:
                    for j,t,side in [(True,x,'match'),(False,y,'other')]:
                        z[side+'_minus_'+label]=t-score(aa,nn,'N',j,mode)
            effects[i,a,n,v,w,mode]=z
            name='/'.join(map(str,[a,n,v,w,mode]))
            measures[name].append((i,z))
            if a=='sampled':measures['sampled/8/all/'+w+'/'+mode].append((i,z))
            if mode=='paired' and w=='outcome':
                for j,t in ((True,x),(False,y)):
                    p=r['q'] if j else 1-r['q']
                    u=utility(t,p)
                    if n==8 and v!='N' and a in ('hist','count','rel','explicit'):choices[i,a,v,j,'score']=u
                    pay[f'{a}/{n}/{v}/score'].append((i,u))
                    if a=='sampled':pay['sampled/8/all/score'].append((i,u))
    joint=defaultdict(list);comparisons=defaultdict(list);misses=defaultdict(list)
    for (i,a,n,v,w,mode),x in effects.items():
        if v!='F' or a=='sampled':continue
        y=effects[i,a,n,'R',w,mode]
        ok=x['rank']*y['rank']
        name=f'{a}/{n}/{w}/{mode}'
        joint[name].append((i,dict(joint=ok,midpoint=(x['gap']+y['gap'])/2,half_response=(x['gap']-y['gap'])/2)))
        if not ok:misses[name].append(i)
        if mode!='paired':continue
        for b,ww in [('hist',w),(a,'state')]:
            if (a,w)==(b,ww):continue
            u,l=[effects[i,b,n,t,ww,mode] for t in 'FR']
            comparisons[f'{a}/{n}/{w}_minus_{b}/{ww}'].append((i,dict(joint=ok-u['rank']*l['rank'],favorable=x['gap']-u['gap'],reversed=y['gap']-l['gap'])))
    for k in ['matches','mismatches','type','direction','next','reliability','rank','type_and_direction']:
        for v in (['both'] if k=='rank' else ['F','R']):
            tab=Counter();bad=[]
            for i in range(16):
                good=probes[i,'F',k] if k=='rank' else probes[i,v,k] if k!='type_and_direction' else probes[i,v,'type']*probes[i,v,'direction']
                rank=math.prod(effects[i,'hist',8,t,'outcome','paired']['rank'] for t in ('FR' if v=='both' else v))
                tab[f'probe_{good}_outcome_{rank}']+=1
                if good and not rank:bad.append(i)
            cross[k+'/'+v]=dict(counts=tab,correct_probe_failed_rank=bad)
    for (i,a,v,m,k),z in choices.items():
        if k!='score':pay[f'{a}/8/{v}/{k}'].append((i,z))
        pay[f'{a}/8/both/{k}'].append((i,z))
        pay[f'{a}/8/{v}/{k}/'+('match' if m else 'other')].append((i,z))
        if k!='score':comparisons[f'{a}/8/{k}_minus_score'].append((i,dict(payoff=z['payoff']-choices[i,a,v,m,'score']['payoff'])))
        if a!='hist':comparisons[f'{a}/8/{k}_minus_hist'].append((i,dict(payoff=z['payoff']-choices[i,'hist',v,m,k]['payoff'])))
    for label,d in [('scores',measures),('joint',joint),('paired_changes',comparisons),('policy',pay),('probes',qa)]:
        out[label]={k:byfamily(g) for k,g in d.items()}
    out.update(cross=cross,failed_families=misses,blind=.5)
    return out
if __name__=='__main__':dump(evaluate(load('B',*sys.argv[1:])))
