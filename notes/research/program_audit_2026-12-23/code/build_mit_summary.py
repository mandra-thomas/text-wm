"""Extract human-readable tables from sealed MIT outputs without new estimands."""
import argparse,csv,gzip,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
for l in (a.input/'SHA256SUMS').read_text().splitlines():h,f=l.split('  ',1);assert hashlib.sha256((a.input/f).read_bytes()).hexdigest()==h
rows=[]
for f in sorted(a.input.glob('*.json.gz')):
 d=json.loads(gzip.decompress(f.read_bytes()))['result'];methods={m['method']:m for m in d['methods']};slots={(x['method'],x['group'],x['measure']):x for x in d['intervals']}
 for name,diag in d['diagnostics'].items():
  m=methods[name]
  for x in diag['movement']:
   o,t=x['ordinary'],x['treated'];r=dict(model=d['model'],platform=d['platform'],units=m['n'],method=name,group=x['group'],support=x['cells'],ordinary_signed=o['S'],treated_signed=t['S'],ordinary_content_magnitude=o['M'],treated_content_magnitude=t['M'],content_magnitude_change=t['M']-o['M'],ordinary_form_magnitude=o['R'],treated_form_magnitude=t['R'],form_magnitude_change=t['R']-o['R'],ordinary_form_cancellation=o['forms'],treated_form_cancellation=t['forms'],ordinary_response=m['response']['ordinary'],treated_response=m['response']['treated'],archive_shortlist=m['archive_shortlist'],flags=m['flags'])
   for label in ['x','y']:
    slot=slots.get((name,x['group'],label));r[label+'_primary']=slot['bands']['primary'] if slot else None
   rows.append(r)
a.output.mkdir(parents=True,exist_ok=True)
(a.output/'magnitude_summary.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
with (a.output/'magnitude_summary.tsv').open('w') as f:
 w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader()
 for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
lines=['# Complete eligible magnitude table','','All values are archive point estimates in nats. Content magnitude averages the two success-oriented question forms before taking absolute values. Form magnitude takes absolute values first. They coincide for TextWorld. These are paired task-side differences within each presentation, not presentation-specific neutral effects. House facts use only informative settled endpoints; deletion is a mechanical control. Nominal bands, sensitivity checks and method limitations are in the sealed outputs.','']
models=list(dict.fromkeys((r['platform'],r['model']) for r in rows))
labels={'removal':'Task deletion','fact':'Privileged facts','oracle_state':'Supplied state','own_state':'Generated state','relevance_note':'Relevance instruction','relevance_reasoning':'Generated reasoning'}
groups={'U':'Open, uninformative','F':'Failure','S':'Success'}
for platform,model in models:
 lines += [f'## {model}: '+('controlled house' if platform=='ls' else 'TextWorld'),'','| Presentation | Outcome group | Signed ordinary → treated | Content magnitude ordinary → treated | Form magnitude ordinary → treated |','|---|---|---:|---:|---:|']
 for r in rows:
  if (r['platform'],r['model'])!=(platform,model):continue
  def pair(k):return f"{r['ordinary_'+k]:.3f} → {r['treated_'+k]:.3f}"
  lines.append(f"| {labels[r['method']]} | {groups[r['group']]} | {pair('signed')} | {pair('content_magnitude')} | {pair('form_magnitude')} |")
 lines.append('')
(a.output/'magnitude_table.md').write_text('\n'.join(lines)+'\n')
print(f'Extracted {len(rows)} eligible group rows from 11 sealed model/platform outputs.')
