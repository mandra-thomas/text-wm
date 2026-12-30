"""Regenerate the behavioral diagnostics with Python and NumPy, offline."""
from pathlib import Path
import csv,json,gzip,itertools,sys,math
from collections import Counter,defaultdict
import numpy as np
root=Path(__file__).resolve().parent
dest=Path(sys.argv[1]) if len(sys.argv)>1 else root
dest.mkdir(exist_ok=True,parents=True)
def read(f):return json.load(gzip.open(f))
def sign(s):return None if s is None or s==0 else (1 if s>0 else -1)
def rate(x,n):return x/n if n else None
def features(a):
 x,r,m,l,d=(a[k] for k in 'xrmld')
 return dict(constant=1,x=x,r=r,m=m,xr=x*r,xm=x*m,rm=r*m,xrm=x*r*m,l=l,d=d,xl=x*l,xd=x*d,ml=m*l,md=m*d,rl=r*l,rd=r*d,ld=l*d,code=a['code'])
out=defaultdict(list)
def emit(file,meta,**kw):out[file].append(dict(meta,**kw))
for x,r,m in itertools.product((1,-1),repeat=3):
 emit('truth',{},x=x,r=r,m=m,correct=x*r,name=x*m,agreement=r*m)
obs=read(root/'observations.json.gz')+read(root/'hosted.json.gz')
houses=set(json.load(open(root.parent/'strict_baseline/sample.json'))['houses'])
if len(sys.argv)>2:obs+=read(Path(sys.argv[2]))
panels=defaultdict(list);lookup=defaultdict(set)
for a in obs:
 k=tuple(a[n] for n in ('sample','model','mode','precision','form'))
 panels[k].append(a)
 if k[2] in ('worked','native') and k[0]=='original':lookup[k[1],k[2]].add(a['h'])
for (sample,model,mode,precision,form),rs in list(panels.items()):
 if sample=='fresh' and mode=='short':panels['matched16',model,mode,precision,form]=[a for a in rs if a['h'] in houses]
 if sample=='original' and mode=='short' and form=='prose':
    for t in ('native','worked'):panels['paired_'+t,model,'short',precision,form]=[a for a in rs if a['h'] in lookup[model,t]]
 if sample=='event32':panels['paired_high',model,'short',precision,form]=[a for a in rs if a['h'] in {v['h'] for v in obs if v['sample']=='event8'}]
bases={}
for (s,model,mode,p,f),rs in panels.items():
 if mode!='short':continue
 for a in rs:
    if not a['m'] and a['r']:bases.setdefault((s,model,f,a['h'],a['l']),[]).append(a['y']==a['x']*a['r'])
good={k for k,v in bases.items() if len(v)==4 and all(v)}
W=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
def interval(meta,metric,values):
 a=np.zeros((16,2),int)
 for h,v in values:a[h//4]+=(int(v),1)
 num,n=a.sum(0);blocks=int(sum(a[:,1]>0));sample=W@a;ok=sample[:,1]>0
 lo,hi=np.quantile(sample[ok,0]/sample[ok,1],[.025,.975]) if blocks>1 else (None,None)
 emit('intervals',meta,metric=metric,n=n,blocks=blocks,estimate=rate(num,n),low=lo,high=hi,empty=int(sum(~ok)))
 for i,(x,y) in enumerate(a):emit('omissions',meta,metric=metric,omitted=i,estimate=rate(num-x,n-y),remaining=n-y)
def fit(rows):
 valid=[a for a in rows if a['v']!=None]
 return dict(n=len(rows),resolved=len(valid),yes=sum(a['v']==1 for a in valid),no=sum(a['v']==-1 for a in valid),unresolved=len(rows)-len(valid),**{k:sum(a['v']==a['ft'][k] for a in valid) for k in ('xr','xm','rm')})
def classify(v):
 return 'U' if None in v else ''.join('Y' if i==1 else 'N' for i in v)
def event(p,q):
 if 'U' in (p,q):return 'unknown'
 if p==q:return 'same'
 if (p,q)==('YN','NY'):return 'toward'
 if (p,q)==('NY','YN'):return 'away'
 return 'together' if {p,q}=={'YY','NN'} else 'one'
def comparisons(meta,rows,primary):
 groups=defaultdict(dict)
 for a in rows:
    k=tuple(a[n] for n in ('h','l','r','d'));q=a['m'],a['x'];assert q not in groups[k]
    groups[k][q]=a['v']
 tab=Counter();events=Counter();per=defaultdict(list);acc=Counter()
 for (h,l,r,d),z in groups.items():
    assert len(z)==4
    p,q=[classify([z[m,x] for x in (1,-1)]) for m in (1,-1)]
    ag,cf=(p,q) if r==1 else (q,p)
    tab['aligned',p,q]+=1;tab['agreement',ag,cf]+=1
    e=event(p,q);events[e]+=1;events['down']+=(ag,cf)==('YY','NN');events['up']+=(ag,cf)==('NN','YY')
    for x in (1,-1):
        u,v=z[1,x],z[-1,x]
        if None not in (u,v):
            events['individual']+=u!=v;events['single_valid']+=1;per['individual'].append((h,u!=v))
    for label,pair in [('agreement',ag),('conflict',cf)]:
        truth='YN' if r==1 else 'NY'
        acc[label+'_correct']+=pair==truth;acc[label+'_tie']+=pair in ('YY','NN');acc[label+'_wrong']+=pair==truth[::-1];acc[label+'_missing']+=pair=='U'
    if e!='unknown':
        for lab,b in [('joint_down',(ag,cf)==('YY','NN')),('strict_name',e=='toward'),('any_change',e!='same'),('one_change',e=='one'),('strict_reversal',e in ('toward','away'))]:per[lab].append((h,b))
    for lab,pair in [('conflict',cf),('agreement',ag)]:
        if pair!='U':per[lab+'_correct'].append((h,pair==truth))
 for direction,p,q in itertools.product(('aligned','agreement'),('YY','YN','NY','NN','U'),('YY','YN','NY','NN','U')):
    emit('matrices',meta,orientation=direction,before=p,after=q,n=tab[direction,p,q])
 emit('exchanges',meta,opportunities=len(groups),**{k:events[k] for k in ('together','down','up','toward','away','one','same','unknown','individual','single_valid')},individual_rate=rate(events['individual'],events['single_valid']),**{k:acc[k] for k in (a+'_'+b for a in ('agreement','conflict') for b in ('correct','tie','wrong','missing'))})
 if primary:
    for lab in ('individual','joint_down','strict_name','any_change','one_change','strict_reversal','conflict_correct','agreement_correct'):interval(meta,lab,per[lab])
def strata(rows):
 for k in ['h','block','l','d','r','x']:
    z=defaultdict(list)
    for a in rows:z[a['h']//4 if k=='block' else a[k]].append(a)
    for j,g in sorted(z.items()):yield k,j,g
joint=defaultdict(dict)
for key,rs in sorted(panels.items()):
 s,model,mode,p,f=key
 base=dict(sample=s,model=model,mode=mode,precision=p,form=f)
 if not rs:continue
 kinds=Counter(a['kind'] for a in rs);mass=[a['mass'] for a in rs if a['mass']!=None]
 emit('coverage',base,rows=len(rs),houses=len({a['h'] for a in rs}),blocks=len({a['h']//4 for a in rs}),literal=kinds['literal'],truncated=kinds['truncated'],explicit_only=kinds['explicit_only'],other=len(rs)-sum(kinds[k] for k in ('literal','truncated','explicit_only','score')),scored=len(mass),mean_mass=rate(sum(mass),len(mass)),statuses=json.dumps(kinds,sort_keys=True))
 for readout in (['threshold'] if mode=='score' else ['reply']+(['threshold'] if mass else [])):
    mapped=[];bare=[];random=[]
    for row in rs:
        a=dict(row,ft=features(row),v=row['y'] if readout=='reply' else sign(row['score']))
        (random if not a['r'] else mapped if a['m'] else bare).append(a)
    if random:
        for m in (-1,0,1):
            z=[a for a in random if a['m']==m];v=[a for a in z if a['v']!=None]
            emit('random',base,readout=readout,m=m,n=len(z),resolved=len(v),yes=sum(a['v']==1 for a in v),name=sum(a['v']==a['ft']['xm'] for a in v) if m else None)
    if not mapped:continue
    ref='paired_'+mode if mode in ('native','worked') and s=='original' else 'paired_high' if s=='event8' else s
    def passed(a,l):return (ref,model,f,a['h'],l) in good
    main=s in ('original','fresh','matched16') and model=='gemma' and f in ('table','tickets') and mode=='short' and readout=='reply'
    for subset in ['all','listing','both'] if mode!='score' and readout=='reply' else ['all']:
        rows=[a for a in mapped if subset=='all' or (passed(a,a['l']) and (subset=='listing' or passed(a,-a['l'])))]
        meta=dict(base,readout=readout,subset=subset)
        z=fit(rows);valid=[a for a in rows if a['v']!=None]
        emit('fits',meta,listings=len({(a['h'],a['l']) for a in rows}),houses=len({a['h'] for a in rows}),blocks=len({a['h']//4 for a in rows}),**z)
        primary=main and s!='matched16'
        comparisons(meta,rows,primary)
        for target,agree in itertools.product((1,-1),repeat=2):
            part=[a for a in rows if a['ft']['xm']==target and a['ft']['rm']==agree]
            emit('cells',meta,target=target,agreement=agree,**fit(part))
        for label,g in [('disagree',[a for a in rows if a['x']!=a['r']]),('agreement',[a for a in rows if a['r']==a['m']]),('conflict',[a for a in rows if a['r']!=a['m']])]:emit('conditions',meta,condition=label,**fit(g))
        counts=Counter((a['x'],a['r'],a['m']) for a in valid)
        balanced=len(counts)==8 and len(set(counts.values()))==1
        for label in features(mapped[0]):
            vals=[(a['h'],a['ft'][label]*a['v']) for a in valid if a['ft'][label]!=None]
            hits=sum(b==1 for h,b in vals)
            emit('contrasts',meta,term=label,balanced=balanced,n=len(vals),hits=hits,reversed=len(vals)-hits,contrast=rate(2*hits-len(vals),len(vals)))
            if primary and label in ('constant','x','r','m','xr','xm','rm','xrm','xl','xd','code'):interval(meta,label,[(h,v==1) for h,v in vals])
        if primary:
            delta=[(a['h'],int(a['ft']['rm']==a['v'])-int(a['ft']['xm']==a['v'])) for a in valid]
            interval(meta,'preferred_advantage',[(h,v if f=='table' else -v) for h,v in delta])
            if subset=='all':joint[s][f]={tuple(a[k] for k in 'hlrdmx'):v for a,(h,v) in zip(valid,delta)}
            interval(meta,'correct_on_disagreement',[(a['h'],a['v']==-1) for a in valid if a['x']!=a['r']])
        if primary or subset=='all':
            for by,value,g in strata(rows):emit('strata',meta,by=by,value=value,**fit(g))
    if bare:
        v=[a for a in bare if a['v']!=None]
        emit('bare',base,readout=readout,n=len(bare),resolved=len(v),correct=sum(a['v']==a['ft']['xr'] for a in v),first=sum(a['v']==a['ft']['xl'] for a in v),yes=sum(a['v']==1 for a in v))
for s,q in joint.items():
 u,v=q['table'],q['tickets'];assert u.keys()==v.keys() and len(u)==2048
 interval(dict(sample=s,model='gemma',mode='short',precision='fp32',form='interaction',readout='reply',subset='all'),'J',[(k[0],u[k]-v[k]) for k in u])
for name,values in out.items():
 with (dest/(name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,list(values[0]),lineterminator='\n');w.writeheader();w.writerows(values)
