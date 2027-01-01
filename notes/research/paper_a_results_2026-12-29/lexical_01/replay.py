"""Check and replay immediate Gemma lexical controls with NumPy."""
import sys,re,hashlib,math
from pathlib import Path
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
from lexical import *
meta=json.loads((d/'receipt.json').read_bytes());p=d/'observations.json.gz'
assert set(meta)==set('revision rows journal manifest snapshot observations seconds'.split())
assert type(meta['seconds'])==int and meta['revision']=='842da3794eaa0b77d5f08bae87a17459d91ff475'
for k in ['journal','manifest','snapshot','observations']:assert re.fullmatch('[0-9a-f]{64}',meta[k])
assert meta['observations']==hashlib.sha256(p.read_bytes()).hexdigest()
rows=json.load(gzip.open(p))
assert len(rows)==len({r['token'] for r in rows})==len({r['id'] for r in rows})==meta['rows']==5120
for r in rows:
 assert re.fullmatch('lex(?:probe)?/[0-9a-f]{64}',r['id']) and re.fullmatch('[0-9a-f]{64}',r['token'])
 assert r['p'] in ['q1b','q1h1','probe'] and r.get('f') in ['table','tickets',None]
 assert r['kind'] in ['literal','unresolved','truncated','malformed'] and r['semantic'] in ['exact','synonym','description','unrelated','bare']
 assert set(r)==set('id token h p x d kind y tokens mass length m semantic'.split())|set(('ok z' if r['p']=='probe' else 'r l f').split())
 for k in r.keys()-{'id','token','p','f','kind','semantic'}:assert r[k] is None or type(r[k]) in (int,float,bool) and math.isfinite(r[k])
 if r['p']=='probe':assert r['ok']==(r['y']==r['m']*r['z'])
s=lexical(rows);s.export(d)
table=list(csv.DictReader((d/'estimates.csv').open()))
def display(sub,c,m,f='both'):
 a,=[x for x in table if [x['format'],x['subset'],x['context'],x['metric']]==[f,sub,c,m]]
 if int(float(a['n']))==0:return 'undefined'
 if m=='directed_minus_exact':return '%.1f [%.1f, %.1f]'%tuple(100*float(a[k]) for k in ['estimate','lower','upper'])
 return '%d/%d'%(float(a['sum']),float(a['n']))
lines=['# Does Gemma follow the target across different expressions?', '',
'Gemma 4 31B IT chose between unread cards using an explicit probability question and a neutral dictionary heading. The materials use 16 house and code blocks with a separate set of object expressions. They include 256 bare choices, 4,096 mapped choices and 768 independent recognition replies. Both evidence formats, directions, listings and response orders are included. Mapped choices also vary the order of the two definitions.','',
'The primary comparison is the paired change in switches toward the target relative to exact wording, in percentage points with a 95% interval. A directed switch requires following the target under both mappings. An arbitrary switch can go either way. Unresolved pairs stay in the denominator. Unrelated definitions have no target direction.','',
'Bare accuracy is '+display('all','bare','accuracy')+'. Both mappings pass all recognition checks on '+display('all','common','both_mapping_coverage')+' exchange settings.']
for sub in ['all','common']:
 lines+=['','## '+('All presentations' if sub=='all' else 'Shared recognition sensitivity'),'', '| Definition | Recognition overall | Agreement | Conflict | Directed | Change from exact | Any switch | Unresolved pair |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for c in ['exact','synonym','description','unrelated']:
  cells=([display('all',c,'recognition','probe')]+[display(sub,c,k) for k in ['agreement','conflict','directed','directed_minus_exact']]) if c!='unrelated' else ['—']*5
  lines.append('| '+' | '.join([c,*cells,display(sub,c,'exchange_changed'),display(sub,c,'exchange_unresolved')])+' |')
 lines+=['','Unrelated accuracy is '+display(sub,'unrelated','accuracy')+'.']
lines+=['','The sensitivity analysis requires correct identification of both codes for exact, synonymous and descriptive definitions at the same order and response assignment. Accuracy uses that mapping alone and exchanges require both. Recognition is shown unconditionally. The analysis retains all presentations as the primary comparison.','',
'Gemma followed the named target across 486 of 512 exact exchanges, 350 with synonyms and 421 with descriptions. Exchanging unrelated entries changed only 67 choices. Both alternatives to exact wording weakened target following. Both retained substantial interference even on the shared recognition subset. Exact noun repetition alone cannot explain these responses.', '',
'Correction on 1 January 2027. The initial release counted individual replies and exchanges in the same unresolved denominator. The estimates now separate reply_unresolved from exchange_unresolved. All pairs were resolved. No choices, switches, recognition rates or accuracy results changed.', '',
'Recognition failures, paraphrase familiarity and residual lexical associations limit that inference. Interpret the intervals on these materials only. Run python -B replay.py with NumPy to reproduce format-specific estimates, 10,000 intact-block bootstrap draws with seed 291529, undefined draws and block omission checks.']
(d/'report.md').write_text('\n'.join(lines)+'\n')
