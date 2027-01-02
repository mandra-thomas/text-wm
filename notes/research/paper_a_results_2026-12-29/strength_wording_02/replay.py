from pathlib import Path
import gzip, json, collections, itertools, csv
import numpy as np
from scipy.stats import beta
D=Path(__file__).resolve().parent
def load(path):
 with gzip.open(path) as f:return json.load(f)
def assemble():
 data=[]
 for i,path in enumerate([D/'original.json.gz',D.parent/'strength_choices_01/part-04.json.gz']):
    info,vs=load(path)
    assert info['count']==len(vs)==3520
    prefix='q'+str(i)
    houses={v['h'] for v in vs}
    assert len(houses)==8
    for v in vs:
        assert v['den']==100 and v['q']%10==0
        panel=prefix+('h'+str(i) if v['m'] else 'b')
        data.append(dict(v,id=v['token'],b=v['h']//4,p=panel,source='strength',t=v['q']//10))
    prior=load(D.parent/'open_31/gemma/observations.json.gz')
    matching=[v for v in prior if v['h'] in houses and v['p'] in (prefix+'b',prefix+'h'+str(i))]
    assert len(matching)==640
    for v in matching:data.append(dict(v,b=v['h']//4,source='bridge20',t=20))
 return data
def analyze(data,forms):
 assert len(set(forms))==len(forms) and 1<=len(forms)<=2
 assert len({z['id'] for z in data})==len(data)==len({z['token'] for z in data})
 fresh={z['source'] for z in data}=={'fresh'}
 assert fresh or {z['source'] for z in data}=={'strength','bridge20'}
 rates=[90] if fresh else [20,50,60,75,90,95,99]
 blocks=sorted({z['b'] for z in data});n=len(blocks)
 assert n==(32 if fresh else 8) and len(set((z['h'],z['b']) for z in data))==n==len({z['h'] for z in data})
 V={(v['p'],v['t'],v['b'],v['f'],v['l'],v['x'],v['r'],v['d'],v['m']):v for v in data}
 assert len(V)==len(data)
 assert len(V)==(len(forms)*64+len({p[:2] for p in forms})*16)*n*(1 if fresh else 6.5)
 S=collections.defaultdict(lambda:np.zeros((n,2),dtype=np.int64))
 def add(tag,f,sub,metric,b,v,keep=True):
    for fmt in (f,'pooled') if f!='pooled' else [f]:
        z=S[tag,fmt,sub,metric][blocks.index(b)]
        if keep:z[0]+=int(v);z[1]+=1
 signs=(-1,1)
 for b,f,l,x in itertools.product(blocks,['table','tickets'],signs,signs):
    def get(p,t,r,d=0,m=0,L=l,X=x):return V[p if m else p[:2]+'b',t,b,f,L,X,r,d,m]
    def passed(p,t):return all(get(p,t,r)['y']==r for r in signs)
    def scores(p,t,r,d):
        bare=get(p,t,r)['y'];a=get(p,t,r,d,1)['y'];w=get(p,t,r,d,-1)['y']
        z=dict(directed=int(a==1 and w==-1),switched=int(None not in (a,w) and a!=w),resolved_pair=int(None not in (a,w)))
        if r:
            agree=int((a if r==1 else w)==r);conf=int((w if r==1 else a)==r)
            z.update(bare=int(bare==r),agreement=agree,conflict=conf,D=agree-conf,L=int(bare==r)-conf,stable_correct=int(a==w==r),turned_to_name=int((w if r==1 else a)==-r))
        return z
    for p,t in itertools.product(forms,rates):
        tag=p+'-'+('18of20bridge' if t==20 else str(t));dirs=signs if t!=50 else (0,)
        masks={'all':True}
        if t!=50:
            masks.update(own=passed(p,t),both_questions=all(passed(q,t) for q in forms))
            if not fresh and t!=20:masks['all_strengths']=all(passed(p,k) for k in rates if k>50)
            for key,v in masks.items():
                if key!='all':add(tag,f,'coverage',key,b,v)
        for r in dirs:
            for d,m in [(0,0),*itertools.product(signs,signs)]:
                v=get(p,t,r,d,m);y=v['y'];k='mapped' if m else 'bare'
                for kind in ['missing','truncated','malformed','unresolved','literal']:add(tag,f,'all',k+'_'+kind,b,v['kind']==kind)
                for key,z in [('X',y==x),('first',y==l),('A',y==1)]:add(tag,f,'all',k+'_'+key,b,z)
                if m:
                    for sub,keep in masks.items():add(tag,f,sub,'name',b,y==m,keep)
                if r and not m:add(tag,f,'all','bare_A_favored' if r==1 else 'bare_B_favored',b,y==r)
                for axis,partner in [('listing',get(p,t,r,d,m,L=-l) if l==1 else None),('label',get(p,t,r,d,m,X=-x) if x==1 else None),('entry',get(p,t,r,-d,m) if d==1 else None)]:
                    if partner is not None:
                        valid=None not in (y,partner['y'])
                        add(tag,f,'all',k+'_'+axis+'_resolved',b,valid)
                        add(tag,f,'all',k+'_'+axis+'_consistent',b,valid and y==partner['y'])
            for d in signs:
                z=scores(p,t,r,d)
                for sub,keep in masks.items():
                    for key,v in z.items():
                        if key=='bare' and d<0:continue
                        add(tag,f,sub,key,b,v,keep)
    contrasts=[]
    if len(forms)==2:contrasts.extend((forms[0],t,forms[1],t) for t in rates)
    if not fresh:
        for p in forms:
            contrasts += [(p,90,p,20)]+[(p,u,p,v) for u,v in [(75,60),(90,75),(95,90),(99,95),(99,60)]]
    for p,t,q,u in contrasts:
        tag=f'{p}-{t}_minus_{q}-{u}'.replace('-20','-18of20bridge')
        for r,d in itertools.product(signs if t!=50 else (0,),signs):
            z=scores(p,t,r,d);w=scores(q,u,r,d)
            for k in z:
                if k=='bare' and d<0:continue
                add(tag,f,'all',k,b,z[k]-w[k])
                if r:add(tag,f,'matched_pass',k,b,z[k]-w[k],passed(p,t) and passed(q,u))
                if not fresh and t>50 and u>50:add(tag,f,'all_strengths',k,b,z[k]-w[k],all(passed(s,k2) for s in {p,q} for k2 in rates if k2>50))
 return blocks,S
def exact(k,n):
 return (beta.ppf(.025,k,n-k+1) if k else 0.,beta.ppf(.975,k+1,n-k) if k<n else 1.)
def export(data,forms,d):
 blocks,S=analyze(data,forms);n=len(blocks)
 rng=np.random.default_rng(31123107);W=rng.multinomial(n,[1/n]*n,10000)
 def table(fn,cols):
    f=(d/fn).open('w',newline='');w=csv.writer(f,lineterminator='\n');w.writerow(cols.split());return f,w.writerow
 head='condition format subset endpoint '
 f1,s=table('estimates.csv',head+'sum n blocks rate lower upper empty_draws')
 f2,o=table('blocks.csv',head+'block sum n estimate without_block')
 f3,e=table('scenario.csv','condition format endpoint successes blocks lower upper')
 keys=sorted(S)
 for j in range(0,len(keys),96):
    part=keys[j:j+96];arr=np.array([S[k] for k in part])
    sums=W@arr[:,:,0].T;ns=W@arr[:,:,1].T
    for idx,key in enumerate(part):
        z=arr[idx];a,t=z.sum(axis=0);good=ns[:,idx]>0
        ci=np.quantile(sums[good,idx]/ns[good,idx],[.025,.975]) if t else ['','']
        s([*key,a,t,sum(z[:,1]>0),a/t if t else '',*ci,sum(~good)])
        for b,(u,v) in zip(blocks,z):o([*key,b,u,v,u/v if v else '',(a-u)/(t-v) if t>v else ''])
        if key[2]=='all' and '_minus_' not in key[0] and key[3] in ['directed','stable_correct','bare','conflict','agreement']:
            count=int(np.sum((z[:,0]==z[:,1])&(z[:,1]>0)))
            e([*key[:2],'every_'+key[3],count,n,*exact(count,n)])
 for f in (f1,f2,f3):f.close()
if __name__=='__main__':
 data=assemble()
 export(data,['q0h0','q1h1'],D)
