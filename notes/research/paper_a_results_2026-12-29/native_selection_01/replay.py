"""Rebuild the native empirical, model and policy tables. Requires NumPy."""
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np, json, gzip, csv, math
root=Path(__file__).resolve().parent
def read(p):return json.loads((root/p).read_bytes())
def write(p,rows):
 with (root/p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def summarize(rows,output,**labels):
 floors=sorted(set(x[0] for x in rows));k=len(floors)
 if not k:return
 idx=np.array([floors.index(f) for f,x in rows])
 w=np.random.default_rng(20270101).multinomial(k,[1/k]*k,10000)
 for name in sorted(set().union(*(x for f,x in rows))):
  v=np.array([x.get(name,np.nan) for f,x in rows]);keep=np.isfinite(v)
  totals=np.bincount(idx[keep],v[keep],minlength=k);ns=np.bincount(idx[keep],minlength=k)
  n=w@ns;good=n>0;units=int((ns>0).sum())
  if not units:continue
  low,high=np.quantile((w[good]@totals)/n[good],[.025,.975]) if units>1 else ('','')
  output.append(dict(**labels,measure=name,n=int(ns.sum()),floors=units,estimate=totals.sum()/ns.sum(),lower=low,upper=high,empty_draws=int((~good).sum())))
def loss(p,y):return -y*math.log(p)-(1-y)*math.log1p(-p)
def br(p,y):return y*(1-p)**2+(1-y)*p*p
cells=read('cells.json');links=read('links.json');menu=read('menu.json');train=read('train.json')
emp=[];models=[];policy=[];fitted={};choices=[];counts=[]
for typ in sorted(set(c[0] for c in cells)):
 group=[i for i,c in enumerate(cells) if c[0]==typ];rows=[]
 for i in group:
  _,f,s,n0,y0,n1,y1=cells[i]
  def rates(v):return [v[4]/v[3],v[6]/v[5]]
  pool=[cells[j] for j in group if cells[j][1]!=f];same=[v for v in pool if v[2]==s]
  prior=(np.sum([rates(v) for v in pool],axis=0)+.5)/(len(pool)+1)
  q=(np.sum([rates(v) for v in same],axis=0)+8*prior)/(len(same)+8)
  fitted[i]=q
  alt,p=rates(cells[i]);base=(y0+y1)/(n0+n1)
  t=dict(indicated=p,marginal=base,alternative=alt,delta_marginal=p-base,delta_alternative=p-alt)
  for func,label in [(loss,'log_gain'),(br,'brier_gain')]:
   t[label]=sum(func(q.mean(),y)-func(x,y) for x,y in zip(q,[alt,p]))/2
  rows.append((f,t))
 summarize(rows,emp,family=typ)
 counts.append(dict(family=typ,**{s:sum(cells[i][j] for i in group) for j,s in enumerate(['n_alt','yes_alt','n_ind','yes_ind'],3)}))
write('empirical.csv',emp);write('counts.csv',counts)
def learned(f,kind,s,a):
 # Training games only, unique sites only, completely omit the evaluation floor.
 v=[x for x in train if x[0]!=f and x[1]==kind and x[3]==a]
 h=[x for x in v if x[2]==s]
 prior=(sum(x[5] for x in v)+.5)/(sum(x[4] for x in v)+1)
 return (sum(x[5] for x in h)+8*prior)/(sum(x[4] for x in h)+8)
def choose(x):return .5 if x==0 else float(x>0)
def score(v):
 return float(v['actual']-v['blind'])
for m in ['gemma','qwen']:
 panel=read('../external/'+m+'.json')
 follow=json.load(gzip.open(root.parent/'followup'/(m+'-external.json.gz')))
 for mode,z in [('immediate',panel),('matched_immediate',follow['immediate']),('native',follow['native'])]:
  ev={x['id']:x for x in z['events'] if x['group'].startswith('native/')};families=defaultdict(list)
  for key,v in ev.items():
   if key not in links:
    assert key.endswith('-other');continue
   i,a=links[key];typ,f=cells[i][:2]
   q=fitted[i];p=q[a];ref=q.mean()
   t={'available':v['paired_available']};y=v['y']
   if t['available']:
    diff=score(v);assert abs(diff-v['M'])<1e-7
    assert abs(math.log(p/(1-p))-math.log(ref/(1-ref))-v['E'])<1e-6
    t.update(shift=diff,positive=int(diff>0),zero=int(diff==0),empirical_shift=p-ref)
    if p!=ref:t['same_direction']=int(diff*(p-ref)>0)
    for ab in ['actual','blind']:
     u=(v[ab+'_pos']-v[ab+'_neg'])/2;assert abs(u-v[ab])<1e-7
     t[ab+'_accuracy']=choose(u*(2*y-1))
     t[ab+'_brier']=(1/(1+math.exp(-u))-y)**2
     t[ab+'_loss']=float(np.logaddexp(0,u)-y*u)
    t['accuracy_gain']=t['actual_accuracy']-t['blind_accuracy']
    for tag,met in [('log_gain','loss'),('brier_gain','brier')]:
     t[tag]=t['blind_'+met]-t['actual_'+met]
    assert abs(t['log_gain']-v['ll_gain'])<1e-6 and abs(t['brier_gain']-v['brier_gain'])<1e-6
    for word in ('alt','human0','human1','explicit'):
     if word in v:t[word+'_shift']=v[word]-v['blind']
   if mode=='native':
    for pol in ('pos','neg'):
     for ab in ('actual','blind'):
      field=ab+'_'+pol
      t[field+'_valid']=v.get(field+'_parsed',0)
      t[field+'_correct']=v.get(field+'_correct',0)
     if t['actual_'+pol+'_valid']*t['blind_'+pol+'_valid']:
      gain=t['actual_'+pol+'_correct']-t['blind_'+pol+'_correct']
      delta=gain*(2*y-1)
      t[pol+'_accuracy_gain']=gain;t[pol+'_yes_event_shift']=delta
      if p!=ref:t[pol+'_follows']=int(delta*(p-ref)>0);t[pol+'_opposes']=int(delta*(p-ref)<0)
   families[v['group'].split('/',1)[1]].append((f,t))
  for name,r in families.items():summarize(r,models,model=m,mode=mode,group=name)
  summaries=defaultdict(list)
  for x in z['search']:
   k=x['id'];f,kind,split,d,s,y,c0,c1=menu[k];v=ev[k];other=ev[k+'-other'];a=links[k][1]
   assert v['y']==(1-a)*y and other['y']==a*y
   pd=learned(f,kind,d,1);ps=learned(f,kind,s,0)
   pp={'empirical':choose(pd-ps),'avoid_destination':0.,'random':.5}
   for ab in ('actual','blind'):
    if ab in v and ab in other:pp[ab]=choose((v[ab]-other[ab])*(2*a-1))
    if mode=='native' and all(e.get(ab+'_pos_parsed') for e in (v,other)):
     yes=lambda e:int(e[ab+'_pos_correct']==e['y'])
     pp[ab+'_generated']=choose((yes(v)-yes(other))*(2*a-1))
   tmp={}
   for pol,p in pp.items():
    t=dict(destination_first=p,hit=(1-p)*y,visits=2-(1-p)*y,commands=p*c0+(1-p)*c1,success=y,excess_visits=p*y,miss_visits=2-(1-p)*y-y)
    for tag,val in t.items():
     if pol!='empirical' and tag!='miss_visits':assert x[pol+'_'+tag]==val
    tmp[pol]=t
    choices.append(dict(model=m,mode=mode,event=k,policy=pol,kind=kind,p_dest=pd,p_other=ps,**t))
   for pol in ('actual','actual_generated','avoid_destination','empirical'):
    ref='blind_generated' if pol.endswith('generated') else 'blind'
    if pol in tmp and ref in tmp:tmp[pol+'_minus_'+ref]={n:v-tmp[ref][n] for n,v in tmp[pol].items()}
   for pol,t in tmp.items():
    for part in ['all',kind,split]:summaries[part,pol].append((f,t))
  for (part,pol),r in summaries.items():summarize(r,policy,model=m,mode=mode,subset=part,policy=pol)
write('models.csv',models);write('policy.csv',policy);write('decisions.csv',choices)
print('Verified',len(links),'native event links,',len(menu),'search games and',len(cells),'matched strata.')
