"""Conditional trial values use simulator possession outcomes, never native task reward."""
from metrics import *
def evaluate(rows):
    out={'quality':quality(rows),'blind':.5,'privileged':.75}
    scores={};values={};by=defaultdict(list);pairs=defaultdict(list);pays=defaultdict(list);rank=defaultdict(list);cases=defaultdict(dict)
    for r in rows:
        i,v,o,m,k=[r[x] for x in ['i','rule','order','match','mode']]
        assert r['p']==(.5 if v=='N' else .9 if m==(v=='F') else .1)
        if k=='score':t=r['s'] if r['pol']=='s' else -r['s'];k=r['pol']
        else:
            a=r['answer'];t=None if a is None else 1 if a==(r['try_label'] if k=='choice' else 'Yes') else -1
        scores[i,v,o,m,k]=t
        if k=='s':
            f=next(x for x in rows if x['i']==i and x['rule']==v and x['order']==o and x['match']==m and x['mode']=='score' and x['pol']=='f')
            scores[i,v,o,m,'paired']=(t-f['s'])/2
    scenes=sorted({r['i'] for r in rows})
    modes=sorted({k[-1] for k in scores})
    for (i,v,o,m,k),t in scores.items():
        r=next(r for r in rows if r['i']==i and r['rule']==v and r['order']==o and r['match']==m)
        u=utility(t,r['p'],r['y']);values[i,v,o,m,k]=u
        if v!='N':u['strict_classification']=int(t is not None and t!=0 and (t>0)==(r['p']>.5))
        pays[k+'/'+v].append((i,u))
        if v!='N':pays[k+'/informative'].append((i,u))
        pays[k+'/'+v+('/match' if m else '/other')].append((i,u))
        if m:
            z=contrast(t,scores[i,v,o,False,k],dict(F=1,N=0,R=-1)[v])
            for match,l in [(True,'match'),(False,'other')]:
                b=scores[i,'N',o,match,k]
                z[l+'_minus_random']=None if b is None or z[l] is None else z[l]-b
            by[k+'/'+v].append((i,z))
            by[k+'/'+v+'/order'+str(o)].append((i,z))
            cases[str(i)][f'{k}/{v}/{o}']=z
    for i in scenes:
        for k in modes:
            def get(v,o):return cases[str(i)][f'{k}/{v}/{o}']
            oks=[]
            for o in (0,1):
                f,r=get('F',o),get('R',o)
                ok=f['rank']*r['rank'];oks.append(ok)
                x,y=f['gap'],r['gap']
                valid=x is not None and y is not None
                z=dict(joint=ok,midpoint=(x+y)/2 if valid else None,half_response=(x-y)/2 if valid else None)
                rank[k].append((i,z));rank[k+('/unseen' if i<4 else '/familiar')].append((i,z))
            rank[k+'/both_orders'].append((i,dict(joint=math.prod(oks))))
            for v in 'FNR':
                x,y=[get(v,o)['gap'] for o in (0,1)]
                if x is not None and y is not None:
                    pairs[k+'/'+v+'/order'].append((i,dict(gap_change=y-x,sign_flip=int(x*y<0))))
                for m in (True,False):
                    x,y=[scores[i,v,o,m,k] for o in (0,1)]
                    if x is not None and y is not None:
                        pairs[k+'/'+v+'/order'].append((i,dict(action_change=int((x>0)!=(y>0)))))
            if k!='paired' and 'paired' in modes:
                for v in 'FR':
                    for o in (0,1):
                        for m in (True,False):
                            a,b=[values[i,v,o,m,p] for p in (k,'paired')]
                            pairs[k+'_minus_paired'].append((i,dict(payoff=a['payoff']-b['payoff'])))
    for name,d in [('ranking',by),('joint',rank),('policy',pays),('contrasts',pairs)]:
        out[name]={k:byfamily(g) for k,g in d.items()}
    out['cases']=cases
    if 'paired' in modes:
        z=[fmean(x['joint'] for j,x in rank['paired'] if j==i) for i in scenes]
        sd=stdev(z)
        out['precision']=dict(scene_sd=sd,approx_scenes_for_10pp_halfwidth=math.ceil((1.96*sd/.10)**2),
            worst_case_10pp=97,halfwidth_100=1.96*sd/10,halfwidth_200=1.96*sd/math.sqrt(200),available_fresh=60)
    return out
def match(main,delib):
    x={r['id'].replace('C-','D-',1).replace('-short-','-deliberate-'):r for r in main if r['mode']=='short'}
    diffs=[]
    for r in delib:
        b=x[r['id']];assert b['messages']==r['messages'] and b['p']==r['p']
        if r['rule']=='N':continue
        def u(z):return utility(None if z['answer'] is None else int(z['answer']=='Yes')*2-1,z['p'])
        a,c=u(r),u(b)
        diffs.append((r['i'],{k:a[k]-c[k] for k in ['correct','payoff','unresolved']}))
    return byfamily(diffs)
if __name__=='__main__':
    stage=Path(sys.argv[2]).parent.name
    if len(sys.argv)>3:stage=sys.argv[3]
    assert stage in ('C','D')
    dump(evaluate(load(stage,*sys.argv[1:3])))
