"""Independent original vs corrected output check. Usage: python check_mit_correction.py ORIGINAL CORRECTED [PRESENTATION]"""
from pathlib import Path
import json,gzip,hashlib,sys
def hashb(b):return hashlib.sha256(b).hexdigest()
def hashf(p):return hashb(p.read_bytes())
def encode(d):return (json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
def verify(p):
 entries={l.split('  ')[1]:l.split('  ')[0] for l in (p/'SHA256SUMS').read_text().splitlines()}
 assert all(hashf(p/k)==h for k,h in entries.items())
 return entries
a,b=map(Path,sys.argv[1:3])
old,new=verify(a),verify(b);assert len(old)==len(new)==28 and set(old)==set(new)
assert {k for k in old if old[k]!=new[k]}=={'identity.json'}|{k for k in old if k.endswith('json.gz')}
ids=[json.loads((r/'identity.json').read_bytes()) for r in (a,b)]
assert ids[0]['code']['mit_stats.py']=='e98ce65daffe3883a0d2583a2dbe8d9f4f93f673b456d80ebe4718fecc673f15'
assert ids[1]['code']['mit_stats.py']=='27913bdd6b231bc1574c6afeebd58c0cb3babaeaa5f300fc5cd8576aab52ca7e'
for k,v in ids[1]['code'].items():assert hashf(b.parent/'code'/k)==v
fp=[hashb(encode(i)) for i in ids]
ids[0]['code']['mit_stats.py']=ids[1]['code']['mit_stats.py'];assert ids[0]==ids[1]
def fix(d):
 if isinstance(d,list):return sum(map(fix,d))
 if not isinstance(d,dict):return 0
 if 'consistency' in d and d['consistency']!=None and d['mean']<0:
  assert d['consistency']==-d['mean']/d['absolute']
  d['consistency']=-d['consistency'];return 1
 return sum(map(fix,d.values()))
count=0
for f in sorted(k for k in old if k.endswith('json.gz')):
 x,y=[json.load(gzip.open(d/f)) for d in (a,b)]
 for p,h in zip((x,y),fp):assert p['fingerprint']==h and p['checksum']==hashb(encode(p['result']))
 count+=fix(x['result']);assert encode(x['result'])==encode(y['result']),f
assert count==3463
print('PASS. Exact correction of 3,463 signed fields, unchanged primary data, other summaries, tables, README and sealed figures.')
if len(sys.argv)>3:
 p=Path(sys.argv[3]);v=verify(p);prov=json.loads((p/'provenance.json').read_bytes())
 assert hashf(b.parent/'code/render_mit_figures.py')==prov['code_sha256']
 assert {z['input'] for z in prov['sources']}=={f for f in new if f.endswith('json.gz')}
 for z in prov['sources']:assert new[z['input']]==z['input_sha256'] and v[z['output']]==z['output_sha256']
 print('PASS. All 11 presentation images match provenance and corrected source hashes.')
