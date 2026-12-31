"""Recompute the goal, wording, unequal-frequency, precision and native reasoning analyses."""
from pathlib import Path
import json,gzip
import fac,lex,goals,supplement as aux

root=Path(__file__).resolve().parent
def read(name):
 rows,data=json.load(gzip.open(root/(name+'.json.gz')))
 assert len(rows)==len(data) and set(data)=={r['id'] for r in rows}
 for v in data.values():
  if 'decision' in v:v['answer']={1:'Yes',-1:'No',0:''}[v['decision']]
 return rows,data
def write(name,x):
 b=json.dumps(x,sort_keys=True,allow_nan=False).encode()
 (root/(name+'.json.gz')).write_bytes(gzip.compress(b,mtime=0))

for m in ['gemma','qwen']:
 r,d=read('reference-'+m)
 g,u=read('goals-'+m)
 assert len(r)==12288 and len(g)==20096 and not set(u)&set(d)
 write('goal-metrics-'+m,goals.regular(r+g,d|u))
 h,x=read('controls-'+m)
 write('ordinary-'+m,aux.ordinary([v for v in h if v['arm']=='ordinary'],x))
 skew=aux.skew([v for v in h if v['arm']=='unequal'],x)
 write('frequency-'+m,aux.controls(aux.vectorize(r,d)[2],skew))
 if m=='gemma':
  pr,v=read('precision-gemma')
  assert all(d[i]['input_hash']==z['input_hash'] for i,z in v.items())
  diffs=[abs(z['s']-d[i]['s']) for i,z in v.items()]
  out=dict(repeat_max=max(diffs),repeat_changed=sum(t!=0 for t in diffs),
           historical=aux.full(pr,{i:d[i] for i in v},'raw'),replay=aux.full(pr,v,'raw'),
           projected_n=sum('projected' in z for z in v.values()))
  assert out['projected_n']==len(v)
  out['head_audit']=aux.full(pr,v,'projected')
  out['candidate_max_difference']=max(abs(a-b) for z in v.values() for a,b in zip(z['projected'],z['logits']))
  write('precision-check',out)
  nr,nd=read('native-fac')
  target={t['id']:t for t in r}
  assert len(nr)==768 and all(dict(t,mode='score')==target[t['id']] for t in nr)
  write('matched-gemma',fac.matched(nr,nd,d))
  nr,nd=read('native-ref')
  for j,t in enumerate('UV'):
   rs=nr[192*j:192*(j+1)]
   data={r['id']:nd[r['id']] for r in rs}
   out=lex.analyze(rs,data,t)
   out['candidate_diagnostics']=lex.coverage(rs,data)
   write('readouts-'+t,out)
 print(m,'replayed')
