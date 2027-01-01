"""All counts are per checkpoint. Four ordered presentations are averaged within each fixed setting."""
from collections import defaultdict,Counter
import numpy as np,itertools,csv,json,gzip
from pathlib import Path
signs=(-1,1)
class Stats:
 def __init__(self,blocks=16):
    self.n=blocks;self.data=defaultdict(lambda:np.zeros((blocks,2)))
 def add(self,b,f,sub,cond,metric,val,keep=True,w=1):
    for fmt in [f,'both'] if f!='probe' else [f]:
        a=self.data[fmt,sub,cond,metric]
        if keep:a[b]+=[float(val)*w,w]
 def export(self,d):
    d.mkdir(exist_ok=True,parents=True)
    weights=np.random.default_rng(291529).multinomial(self.n,[1/self.n]*self.n,10000)
    with (d/'estimates.csv').open('w') as f,(d/'blocks.csv').open('w') as g:
        out=csv.writer(f,lineterminator='\n').writerow;block=csv.writer(g,lineterminator='\n').writerow
        head=['format','subset','context','metric'];out(head+['sum','n','blocks','estimate','lower','upper','empty_draws']);block(head+['block','sum','n','without_block'])
        for k,a in sorted(self.data.items()):
            s,t=a.sum(axis=0);u,v=(weights@a).T;ok=v>0
            ci=np.quantile(u[ok]/v[ok],[.025,.975]) if t else ['','']
            out([*k,s,t,int((a[:,1]>0).sum()),s/t if t else '',*ci,int((~ok).sum())])
            for b,(x,y) in enumerate(a):block([*k,b,x,y,(s-x)/(t-y) if t>y else ''])

def lexical(rows):
 S=Stats();C=defaultdict(list);V={}
 for v in rows:
    if v['p']=='probe':
        C[v['h'],v['d'],v['x'],v['m'],v['semantic']].append(v['ok'])
        S.add(v['h']//4,'probe','all',v['semantic'],'recognition',v['ok'])
    else:V[v['h'],v['f'],v['l'],v['x'],v['r'],v['d'],v['m'],v['semantic']]=v
 assert len(V)==4352 and len(C)==384 and all(len(v)==2 for v in C.values())
 forms=['exact','synonym','description']
 for h,f,l,x,r,d in itertools.product(sorted({v['h'] for v in rows}),['table','tickets'],signs,signs,signs,signs):
    b=h//4
    def get(p,m):return V[h,f,l,x,r,d,m,p]
    def recognized(m):return all(all(C[h,d,x,m,p]) for p in forms)
    both=all(recognized(m) for m in signs)
    S.add(b,f,'all','common','both_mapping_coverage',both)
    if d==1:S.add(b,f,'all','bare','accuracy',V[h,f,l,x,r,0,0,'bare']['y']==r)
    for p in forms+['unrelated']:
        y,z=get(p,1)['y'],get(p,-1)['y']
        for sub,keep in [('all',True),('common',both)]:
            def add(name,v):S.add(b,f,sub,p,name,v,keep)
            add('exchange_changed',None not in (y,z) and y!=z);add('exchange_unresolved',None in (y,z))
            if p!='unrelated':
                directed=int(y==1 and z==-1);add('directed',directed)
                add('directed_minus_exact',directed-int(get('exact',1)['y']==1 and get('exact',-1)['y']==-1))
        for m in signs:
            z=get(p,m);ok=z['y']==r;key='accuracy' if p=='unrelated' else 'agreement' if m==r else 'conflict'
            for sub,keep in [('all',True),('common',recognized(m))]:
                S.add(b,f,sub,p,key,ok,keep)
                for kind in ('literal','truncated','unresolved','malformed'):S.add(b,f,sub,p,'reply_unresolved' if kind=='unresolved' else kind,z['kind']==kind,keep)
 return S
