"""Verify all response bindings, summarize mass and run the frozen endpoint analysis."""
from collections import Counter,defaultdict
from pathlib import Path
import csv, gzip, json, subprocess, sys, statistics
out=Path(__file__).resolve().parent
frozen=out.parent/'behavioral_rules'
rows=json.load(gzip.open(out/'controls.json.gz'))
bindings=list(map(json.loads,gzip.open(frozen/'bindings.jsonl.gz')))
design=json.loads((frozen/'design.json').read_text())
assert len(rows)==len({a['id'] for a in rows})==len(bindings)==design['prompts']==6784
assert Counter(a['variant'] for a in rows)==design['groups']
groups=defaultdict(list)
for a,b in zip(rows,bindings):
    assert a['id']==b['id'] and a['token']==b['input_hash']
    assert a['kind']=='literal' and a['y'] in (-1,1)
    assert a['tokens']>0 and a['seconds']>0
    if a['variant']=='forced':
        assert a['mass'] is None
    else:
        assert 0<a['mass']<=1.00001
    groups[a['variant'],a['form'],'defined' if a['m'] else 'bare'].append(a)
with (out/'coverage.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['variant','format','dictionary','houses','literal','scored_yes_no','mass_mean','mass_min','tokens','seconds'])
    for k,g in sorted(groups.items()):
        mass=[v['mass'] for v in g if v['mass'] is not None]
        w.writerow([*k,len({v['h'] for v in g}),len(g),len(mass),statistics.mean(mass) if mass else '',min(mass,default=''),sum(v['tokens'] for v in g),sum(v['seconds'] for v in g)])
subprocess.run([sys.executable,'-B',frozen/'controls.py',frozen/'observations.json.gz',out/'controls.json.gz',out],check=True)
