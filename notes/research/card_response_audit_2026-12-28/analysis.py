"""Descriptive CPU audit. Arguments are the unpacked offline replay, the public
dictionary release directory and the private acquisition folder with the
registered analysis and verified score files. Only aggregate counts are saved.
"""
from pathlib import Path
import gzip,sys,json,math,statistics,hashlib,csv
p,cp,study=map(Path,sys.argv[1:])
d=json.load(gzip.open(p/'original/house/inputs.json.gz'))['scores']
result={};out=[]
for m,v in d.items():
 for law in (2,0,-2):
  rr=[v['evaluation'][f'goal|{law}|H0|{t}|{q}'] for t in 'AB' for q in 'sf']
  assert all(len(x)==96 for x in rr)
  masses=[];kept=correct=ties=both=kept_correct=0
  for row in zip(*rr,strict=True):
   mass=[math.exp(a)+math.exp(b) for a,b in row];masses.extend(mass)
   assert max(mass)<=1.00001
   a,b,c,e=[round(x*1e6)-round(y*1e6) for x,y in row]
   gap=a-b-c+e
   kept+=min(mass)>=.5
   if law:
    correct+=law*gap>0
    kept_correct+=law*gap>0 and min(mass)>=.5
    ties+=gap==0
  out.append([m,law,round(statistics.median(masses),6),sum(x<.5 for x in masses),kept,correct if law else '',kept_correct if law else '',ties if law else ''])
with (Path(__file__).parent/'mass.csv').open('w') as f:
 c=csv.writer(f,lineterminator='\n');c.writerow(['model','law','median','below_half_of_384','all_four_half_of_96','correct','correct_kept','ties']);c.writerows(out)
for tag in ['gemma','qwen']:
 folder=cp/(tag+'_cross')
 for l in (folder/'SHA256SUMS').read_text().splitlines():
  h,n=l.split(None,1);assert hashlib.sha256((folder/n).read_bytes()).hexdigest()==h
 mt=json.loads((folder/'metrics.json').read_bytes())
 assert mt['families']==32 and mt['blocks']==8
 for name,x in mt['cells'].items():
  y=x['average']
  print(tag,name,[x[k]['joint_count'] for k in ['first','second','average']],*[round(y[k]['mean'],4) for k in ('favorable_gap','random_gap','reversed_gap','favorable_minus_random','random_minus_reversed')])
 root=study/'retrieved'/('cross-'+tag)
 smoke=json.loads(next(root.glob('smoke-*.json')).read_text())
 assert smoke['passed'] and len(smoke['checks'])==24
 print('anchor maximum differences', [max(c[k] for c in smoke['checks']) for k in ['difference','logprob_difference','repeat_difference']])
sys.path.insert(0,str(study/'analysis'))
import analyze as a
for tag in ['gemma','qwen']:
 d=study/'retrieved'/('cross-'+tag);t=json.loads((d/'DONE.json').read_bytes())['job']
 rows,values=a.read_results(tag,d,t)
 paired=a.load(study/'snapshot/paired.json')
 m=a.compare(tag,rows,values,paired)
 assert json.loads(json.dumps(m))==a.load(cp/(tag+'_cross')/'metrics.json')
 idx,x=a.panel_data(tag,rows,values,paired)
 for wording in ['original','revised']:
  bare,added=[a.components(x[wording+'_'+s].sum(axis=1),4e6) for s in ('without','with')]
  lost=(bare['jointly_correct']>added['jointly_correct'])
  up=added['rule_response']>bare['rule_response']
  print(tag,wording,'response',bare['rule_response'].mean(),added['rule_response'].mean(),'up',up.sum(),'lost',lost.sum(),'up on lost',sum(up&lost),'abs shrank',sum(abs(added['random_minus_reversed'])<abs(bare['random_minus_reversed'])))
  result.setdefault(tag,{})[wording]=dict(joint_before=int(bare['jointly_correct'].sum()),joint_after=int(added['jointly_correct'].sum()),
   lost=int(lost.sum()),stronger=int(up.sum()),stronger_on_lost=int(sum(up&lost)),
   response_change=m['effects']['dictionary_'+wording]['average']['rule_response'],
   smaller_absolute_shift=int(sum(abs(added['random_minus_reversed'])<abs(bare['random_minus_reversed']))))
(Path(__file__).parent/'metrics.json').write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
