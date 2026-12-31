"""Tabulate primary comparisons from the detailed replay outputs."""
from pathlib import Path
import json,csv,gzip
root=Path(__file__).resolve().parent
def read(n):return json.load(gzip.open(root/(n+'.json.gz')))
with (root/'summary.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow(['model','study','condition','quantity','mean','interval','low','high'])
 def put(study,c,k,z,ci='ci95'):
  w.writerow([m,study,c,k,z['mean'],ci,*z[ci]])
 for m in ['gemma','qwen']:
  z=read('goal-metrics-'+m)
  for c in ['state','action','interaction']:
   put('goal direction',c,'half difference',z['pooled']['M/G/'+c],'family_ci')
  for k,v in read('ordinary-'+m)['by_form'].items():
   for c in ['midpoint','directional']:put('ordinary',k,c,v['pooled'][c])
  for c,v in read('frequency-'+m)['pooled'].items():
   put('frequency',c,'interaction',v['interaction'])
  if m=='gemma':
   z=read('matched-gemma')
   for c in ['immediate','native','native_minus_immediate']:
    put('reasoning',c,'interaction',z[c]['midpoint']['interaction'])
  for c,v in json.loads((root/'search'/m/'metrics.json').read_bytes()).items():
   if not c.endswith('/pooled'):continue
   for k,a in v['policies'].items():
    for name in ['correct','commands','possession']:put('search',c,k+'/'+name,a[name])
   put('search',c,'change in first-site accuracy',v['paired']['action.compare.corrected minus action.compare.raw']['correct'])
