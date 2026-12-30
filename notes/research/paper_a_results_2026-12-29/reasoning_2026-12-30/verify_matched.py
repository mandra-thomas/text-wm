import gzip, json, math, statistics as st
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from decimal import Decimal
w=Path(__file__).resolve().parent
src=w.parent
cells=['explore_presence','retrieve_presence','explore_pickup','retrieve_pickup']
def close(x,y):
 assert math.isclose(x,y,abs_tol=1e-9),(x,y)
def lp(v):
 a,b=v
 return int((Decimal(str(a)).quantize(Decimal('0.000001'))-Decimal(str(b)).quantize(Decimal('0.000001')))*1000000)
for model in ['gemma','qwen']:
 rows=json.load(gzip.open(w/(model+'.json.gz')))
 labels=json.load(open(w/(model+'-labels.json')))
 report=json.load(open(w/(model+'-balance.json')))
 manifest,old=json.load(gzip.open(src/'factorial'/(model+'/scores.json.gz')))
 idx={a['id']:a for a in manifest}
 houses={}; ng=Counter()
 for r in rows:
  key=r['id']; t=idx[key]; h=str(t['i']); p=t['first']+t['entry']
  assert houses.setdefault(h,p)==p
  assert r['immediate']['lp']==old[key]['logprobs']
  n=r['native']
  if n:
   assert (labels[key][1] if labels[key][0]=='literal' else '')==n['answer']
   if 'lp' in n:assert n['closed'] and 0<n['before_answer']<n['generated']
  for x in (r['immediate'],n):
   if x and 'lp' in x:
    close(sum(math.exp(v) for v in x['lp']),x['mass'])
    for v,b in zip(x['lp'],x['probabilities']): close(math.exp(v),b)
 assert len(houses)==8 and len(rows)==len(set(r['id'] for r in rows))==768
 print(model,houses)
 for mode in ('native','literal','expanded'):
  out=report['pooled'][mode]
  vals=defaultdict(list); units=[]
  for r in rows:
   key=r['id']; n=r['native']
   if not n:continue
   vote=n['answer'] if mode=='literal' else labels[key][1]
   if mode=='native' and 'lp' not in n or mode!='native' and not vote: continue
   t=idx[key]; c=t['goal']+'_'+('presence' if t['question']=='state' else 'pickup')
   sgn=(-1 if t['pol']=='f' else 1)*(-1 if t['cue']=='B' else 1)
   val=lp(n['lp']) if mode=='native' else (1000000 if vote=='Yes' else -1000000)
   vals[str(t['i']),c,int(t['mapping']),int(t['rule'])].append((sgn*lp(r['immediate']['lp']),sgn*val))
  for j,time in enumerate(['before','after']):
   x=out[time]
   gaps={k:sum(v[j] for v in a)/2e6 for k,a in vals.items() if len(a)==4}
   good={(h,c,m,r):v*(r-10)>0 for (h,c,m,r),v in gaps.items() if r!=10}
   joint={(h,c,m):min(gaps[h,c,m,18],-gaps[h,c,m,2])>0 for h,c,m,r in good if r==18 and (h,c,m,2) in good}
   units.append([good,joint])
   for tag,sub in [('joint',joint),('favorable',{k:v for k,v in good.items() if k[-1]==18}),('reversed',{k:v for k,v in good.items() if k[-1]==2}),('agree',{k:v for k,v in good.items() if (k[-2],k[-1]) in [(0,18),(1,2)]}),('conflict',{k:v for k,v in good.items() if (k[-2],k[-1]) in [(1,18),(0,2)]})]:
    assert (x[tag]['correct'],x[tag]['resolved'])==(sum(sub.values()),len(sub))
   sw=Counter()
   for h,c,m,r in good:
    if m or (h,c,1,r) not in gaps:continue
    a,b=[gaps[h,c,z,r] for z in [0,1]]
    sw['tie' if 0 in (a,b) else 'directed' if a>0>b else 'reverse' if a<0<b else 'stable_correct' if good[h,c,0,r] else 'stable_wrong']+=1
   assert sw==Counter({k:v for k,v in x['switches'].items() if k!='unresolved'})
   if mode=='native':
    comp={}
    for h,c,m in joint:
     f,b=[gaps[h,c,m,r] for r in (18,2)]
     displayed=x['mapping_cells']['/'.join([h,houses[h],c.split('_')[0],('state' if 'presence' in c else 'action'),str(m)])]
     for field,v in [('M',(f+b)/2),('O',(f-b)/2),('J',min(f,-b))]:close(v,displayed[field])
     if m or (h,c,1) not in joint:continue
     t,u=[gaps[h,c,1,r] for r in (18,2)]
     comp[h,c]=[(f+b-t-u)/4,(f+t-b-u)/4,(joint[h,c,0]+joint[h,c,1])/2]
    which='immediate' if j==0 else 'native'
    for drop,panel in [(None,report['panel']['common'])]+list(report['panel']['leave_one_out'].items()):
     hs=[h for h in houses if h!=drop and all((h,c) in comp for c in cells)]
     assert sorted([[h,houses[h]] for h in hs])==panel['houses']
     if not hs:continue
     summaries=[]
     for c in cells:
      k,o,a=map(st.mean,zip(*(comp[h,c] for h in hs)))
      data=dict(K=k,O=o,accuracy=a,R=k/o,B=k/(abs(k)+abs(o)))
      for field,v in data.items():close(v,panel[which]['cells'][c][field])
      summaries.append(data)
     it={k:sum(sign*s[k] for sign,s in zip([1,-1,-1,1],summaries)) for k in summaries[0]}
     for k,v in it.items(): close(v,panel[which]['interaction'][k])
     close(-100*it['accuracy'],panel[which]['interaction']['excess_loss_points'])
     print('interaction',which,drop,it)
   print(mode,time,'joint',sum(joint.values()),len(joint),'switch',dict(sw))
  for z,k in enumerate(['rule','joint']):
   a,b=units[0][z],units[1][z]
   assert a.keys()==b.keys()
   assert sum(b[i] and not a[i] for i in a)==out['change'][k].get('recovered',0)
   assert sum(a[i] and not b[i] for i in a)==out['change'][k].get('lost',0)
 raw=json.load(gzip.open(src/'sensitivity'/('readout-'+model+'.json.gz')))
 for mode,types in [('archived',['archived']),('balanced',['label0','label1']),('sequence',['sequence']),('percentage',['number'])]:
  v=defaultdict(list)
  for t in raw['data']:
   if t['mode'] not in types:continue
   if mode=='percentage': val=t['s']
   elif mode=='archived':val=lp(t['logprobs'])*(1 if t['pol']=='s' else -1)
   elif mode=='sequence':val=sum(t['pieces'][0])-sum(t['pieces'][1])
   else:val=t['sign']*(t['logprobs'][0]-t['logprobs'][1])
   if val!=None: v[t['i'],t['arm'],t['rule']].append(val*(1 if t['cue']=='A' else -1))
  g={k:sum(a) for k,a in v.items() if len(a)==(8 if mode in ('archived','balanced') else 4)}
  H={k[0] for k in v}; keys=[(h,r) for h,r in product(H,[2,18]) if all((h,m,r) in g for m in ['aligned','swapped'])]
  got=raw['metrics'][mode+'/AB']
  for m in ['bare','aligned','swapped']:
   assert sum(g.get((h,m,18),0)>0>g.get((h,m,2),0) for h in H)==got.get(m+'_joint',0)
  def summary(keys):
   return [len(keys),sum(g[h,'aligned',r]>0>g[h,'swapped',r] for h,r in keys),sum(g[h,'swapped' if r==18 else 'aligned',r]*(r-10)>0 for h,r in keys)]
  assert summary(keys)==[got.get(k,0) for k in ['resolved','directed','conflict']]
  print(mode,summary(keys))
  if mode=='percentage':
   complete=[h for h in H if sum(k[0]==h for k in g)==6]
   assert sorted(complete)==report['numeric']['full_houses']
   assert summary([k for k in keys if k[0] in complete])==[report['numeric']['complete'].get(k,0) for k in ['resolved','directed','conflict']]
print('OK')
