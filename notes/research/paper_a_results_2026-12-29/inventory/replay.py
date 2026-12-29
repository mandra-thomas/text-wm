"""Run with the sibling counts/ directory, or pass its path as the first argument."""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
import csv,json,gzip,sys
import numpy as np
root=Path(__file__).resolve().parent
def load(p):return json.load(gzip.open(p))
def dump(name,z):(root/name).write_text(json.dumps(z,indent=1,sort_keys=True,allow_nan=False)+'\n')
def write(name,z):
 with (root/name).open('w') as f:
    w=csv.DictWriter(f,fieldnames=z[0].keys(),lineterminator='\n');w.writeheader();w.writerows(z)
def stat(x):
 x=np.asarray(x);lo,l,m,h,hi=np.percentile(x,[0,25,50,75,100])
 return dict(n=len(x),mean=float(x.mean()),min=lo,q1=l,median=m,q3=h,max=hi)
def category(a,b):
 if a==0 or b==0:return 'tied'
 return ('correct' if b<0 else 'fixedA') if a>0 else ('fixedB' if b<0 else 'inverted')
def measures(g):
 f,r,u,v=g
 m=f+r;n=u+v;o=f-r;p=u-v
 # Integers in units of one eighth of a micro-nat, including averaging.
 h=o-abs(m);j=p-abs(n);ens=o+p-abs(m+n)
 gain=ens-h-j
 assert h==2*min(f,-r) and j==2*min(u,-v) and ens==2*min(f+u,-r-v)
 assert abs(m)+abs(n)==max(abs(m+n),abs(m-n))
 assert gain==abs(m)+abs(n)-abs(m+n)==(2*min(abs(m),abs(n)) if m*n<0 else 0)
 scale=8e6
 z=dict(M1=m*2,M2=n*2,O1=o*2,O2=p*2,H1=h*2,H2=j*2,Mposition=m-n,Minvariant=m+n,Oposition=o-p,response=o+p,abs_position=abs(m-n),abs_invariant=abs(m+n),abs_Oposition=abs(o-p),abs_midpoint=abs(m)+abs(n),margin=h+j,ensemble=ens,gain=gain,excess_invariant=abs(m)+abs(n)-abs(m-n))
 return dict(**{k:x/scale for k,x in z.items()},correct1=int(h>0),correct2=int(j>0),correct_avg=int(ens>0),joint_rate=((h>0)+(j>0))/2,opposed=int(m*n<0),position_dominant=int(abs(m-n)>abs(m+n)),invariant_dominant=int(m*n>0),class1=category(f,r),class2=category(u,v),class_avg=category(f+u,r+v))
def panel(rows):
 d=defaultdict(dict)
 for st,m,i,b,arm,o,e,r,c,t,v,y,n,_ in rows:
    if st not in ['original','reference64'] or r not in 'FR' or arm not in ('bare','aligned','swapped'):continue
    assert b==i//4 and v==round(round(y,6)*1e6)-round(round(n,6)*1e6)
    g=d[m,arm,st];key=i,o,r,c,t;assert key not in g;g[key]=v
 assert len(d)==12
 houses=[];blocks=[];metrics={};diffs=[];omit=[];by={}
 for (m,a,s),g in sorted(d.items()):
    count=32 if s=='original' else 64
    assert len(g)==count*16
    xs=[]
    for i in range(count):
        def gap(o,r):
            def score(c):return g[i,o,r,c,'s']-g[i,o,r,c,'f']
            return score('A')-score('B')
        z=measures([gap(o,r) for o,r in product('AB','FR')])
        xs.append(z);houses.append(dict(model=m,arm=a,panel=s,i=i,block=i//4,**z))
    cols=[k for k in xs[0] if not k.startswith('class')]
    stats={k:stat([x[k] for x in xs]) for k in cols}
    for k in 'MOH':stats[k+'_listings']=stat([x[k+t] for x in xs for t in '12'])
    stats['abs_M_listings']=stat([abs(x['M'+t]) for x in xs for t in '12'])
    for k in ['class1','class2','class_avg','both_listings','pair']:
        values=[x[k] for x in xs] if k.startswith('class') else [x['class1']+'|'+x['class2'] for x in xs] if k=='pair' else [x['class'+j] for x in xs for j in '12']
        stats[k]=dict(Counter(values))
    stats['number_correct']=dict(Counter(str(x['correct1']+x['correct2']) for x in xs))
    name='/'.join([m,a,s]);metrics[name]=stats
    for b in range(count//4):
        chunk=xs[4*b:4*b+4]
        blocks.append(dict(model=m,arm=a,panel=s,block=b,**{k:sum(x[k] for x in chunk)/4 for k in cols}))
    by[m,a,s]=np.array([[x[k] for k in cols] for x in xs]).reshape(-1,4,len(cols)).mean(1)
 rng=np.random.default_rng(291229)
 w=[rng.multinomial(n,[1/n]*n,size=10000)/n for n in (8,16)]
 for m,a in product(['gemma','qwen'],['bare','aligned','swapped']):
    x,y=[by[m,a,s] for s in ('original','reference64')]
    delta=y.mean(0)-x.mean(0);ci=np.percentile(w[1]@y-w[0]@x,[2.5,97.5],axis=0)
    no=[]
    for s,b in enumerate([x,y]):
        for i in range(len(b)):
            z=np.delete(b,i,axis=0).mean(0);change=y.mean(0)-z if not s else z-x.mean(0);no.append(change)
            omit.append(dict(model=m,arm=a,omitted_panel=['original','reference64'][s],block=i,**dict(zip(cols,change))))
    for i,k in enumerate(cols):
        diffs.append(dict(model=m,arm=a,measure=k,original=x.mean(0)[i],fresh=y.mean(0)[i],difference=delta[i],low=ci[0,i],high=ci[1,i],loo_min=min(z[i] for z in no),loo_max=max(z[i] for z in no)))
 write('houses.csv',houses);write('blocks.csv',blocks);write('differences.csv',diffs);write('leave_one_out.csv',omit);dump('distribution.json',metrics)
def answers(rows):
 d={(m,i,o,n,c):v for m,mode,i,o,n,c,v in rows if mode=='deliberate' and n in 'FR'}
 out=[]
 for m,i,o in product(('gemma','qwen'),range(16),'AB'):
    raw=[d[m,i,o,n,c] for n,c in product('FR','AB')]
    def pair(a,b):
        if None in (a,b):return 'unresolved'
        if a==b:return 'constant'+a
        return 'A' if a=='Yes' else 'B'
    f,r=pair(*raw[:2]),pair(*raw[2:])
    out.append(dict(model=m,i=i,order=o,F_A=raw[0],F_B=raw[1],R_A=raw[2],R_B=raw[3],F=f,R=r,joint=int(f=='A' and r=='B'),inverted=int(f=='B')+int(r=='A')))
 write('native.csv',out)
if __name__=='__main__':
 path=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'counts'
 panel(load(path/'scores.json.gz'));answers(load(path/'answers.json.gz'))
