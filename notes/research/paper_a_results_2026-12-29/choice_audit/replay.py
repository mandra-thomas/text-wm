"""Audit direct choices and prose rankings using published numerical replies."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,gzip,json,itertools
import numpy as np
out=Path(__file__).resolve().parent
src=json.load(gzip.open(out.parent/'rule_controls/controls.json.gz'))
design=json.loads((out.parent/'behavioral_rules/design.json').read_text())
houses=design['houses']
assert len(houses)==16 and {i//4 for i in houses}==set(range(16))
direct={};prose=defaultdict(dict);sign=(-1,1)
for v in src:
 if v['variant'] not in ['forced','prose']:continue
 h,f,l,x,r,m,d,y=[v[k] for k in 'h form l x r m d y'.split()]
 assert v['kind']=='literal' and y in sign and l in sign and x in sign and r in sign
 assert (m==d==0) or (m in sign and d in sign)
 if v['variant']=='forced':
  key=f,h,l,x,r,m,d
  assert key not in direct and h in houses and f in ('table','tickets')
  direct[key]=y
 else:
  assert f=='prose' and x not in prose[h,l,r,m,d]
  prose[h,l,r,m,d][x]=y
assert len(direct)==1280 and len(prose)==1280
by=defaultdict(list);settings=[];pairs=[];exclusions=[];cellrows=[]
def add(f,scope,metric,h,value):by[f,scope,metric].append((h,int(value)))
for f in ('table','tickets'):
 passed={}
 for h,l,x in itertools.product(houses,sign,sign):
  correct=[direct[f,h,l,x,r,0,0]==r for r in sign]
  passed[h,l,x]=all(correct)
  add(f,'all','both_bare_rules',h,all(correct))
  for ok in correct:add(f,'all','individual_bare',h,ok)
 full={h for h in houses if all(passed[h,l,x] for l,x in itertools.product(sign,sign))}
 for h in houses:add(f,'all','all_presentations_bare',h,h in full)
 for (h,l,x),ok in passed.items():
  settings.append(dict(format=f,house=h,block=h//4,listing=l,label_X=x,bare_reverse=int(direct[f,h,l,x,-1,0,0]==-1),bare_favorable=int(direct[f,h,l,x,1,0,0]==1),both_rules=int(ok),every_presentation=int(h in full)))
  for r,d in itertools.product(sign,sign):
   a=direct[f,h,l,x,r,r,d];c=direct[f,h,l,x,r,-r,d]
   cellrows.append(dict(format=f,house=h,block=h//4,listing=l,label_X=x,rule=r,entry=d,pass_setting=int(ok),pass_house=int(h in full),agreement_correct=int(a==r),conflict_correct=int(c==r)))
   for scope,keep in [('all',True),('strict_setting',ok),('all_presentations',h in full)]:
    if not keep:continue
    for name,value in [('agreement_correct',a==r),('conflict_correct',c==r),('agreement_minus_conflict',int(a==r)-int(c==r)),('switch_to_referent',a==r and c==-r)]:
     add(f,scope,name,h,value)
 for scope,n in [('all',64),('strict_setting',sum(passed.values())),('all_presentations',4*len(full))]:
  exclusions.append(dict(format=f,scope=scope,settings=n,excluded_settings=64-n,eligible_houses=len({h for h,l,x in passed if scope=='all' or (scope=='strict_setting' and passed[h,l,x]) or (scope=='all_presentations' and h in full)}),agreement=4*n,conflict=4*n,excluded_mapped=8*(64-n),missing_replies=0))
for (h,l,r,m,d),obs in sorted(prose.items()):
 assert set(obs)==set(sign)
 state='tie' if obs[1]==obs[-1] else 'correct' if obs[1]==r else 'inverted'
 rel='bare' if m==0 else 'agreement' if r==m else 'conflict'
 for label in ('correct','tie','inverted'):add('prose',rel,label,h,state==label)
 pairs.append(dict(house=h,block=h//4,listing=l,rule=r,entry=d,mapping=m,relation=rel,answer_A=obs[1],answer_B=obs[-1],outcome=state))
 if r==m:
  def right(u):return int(u[1]==r and u[-1]==-r)
  add('prose','paired','agreement_minus_conflict',h,right(obs)-right(prose[h,l,r,-m,d]))
draws=np.random.default_rng(311226).multinomial(16,[1/16]*16,10000)
metrics=[];blocks=[];omissions=[]
for (form,scope,metric),values in sorted(by.items()):
 meta=dict(format=form,scope=scope,metric=metric);counts=np.zeros((16,2),dtype=np.int64)
 for h,v in values:counts[h//4]+=(v,1)
 z=draws@counts;ok=z[:,1]>0;num,n=counts.sum(0);k=sum(counts[:,1]>0)
 lo,hi=np.quantile(z[ok,0]/z[ok,1],[.025,.975]) if k>1 else (None,None)
 metrics.append(dict(**meta,numerator=num,denominator=n,houses=len({h for h,v in values}),blocks=k,estimate=num/n if n else None,low=lo,high=hi,empty_draws=int(sum(~ok))))
 for b,(u,v) in enumerate(counts):
  blocks.append(dict(**meta,block=b,numerator=u,denominator=v))
  omissions.append(dict(**meta,omitted=b,estimate=(num-u)/(n-v) if n>v else None))
def emit(name,rows):
 with (out/(name+'.csv')).open('w',newline='') as fp:
  writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
for name,rows in [('estimates',metrics),('blocks',blocks),('omissions',omissions),('settings',settings),('exclusions',exclusions),('comparisons',cellrows),('prose_pairs',pairs)]:emit(name,rows)
