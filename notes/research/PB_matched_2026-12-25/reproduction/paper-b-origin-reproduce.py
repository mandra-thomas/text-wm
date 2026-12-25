"""Independent arithmetic for existing readings only. Run with project .venv/bin/python from the main checkout."""
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import subprocess
from scipy.stats import t

root = Path('../text-wm-runs-archive/research_2026-12')
probes = root / 'B2/probes/probes.jsonl'
assert hashlib.sha256(probes.read_bytes()).hexdigest() == '39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847'
ids = {}
for line in probes.open():
    row = json.loads(line)
    if row['set'] == 'bal' and row['b2_type'] in ('retry', 'carried', 'locked'):
        ids[row['probe_id']] = row['b2_type']
    if row['set'] == 'int' and not row['determined']:
        ids[row['probe_id']] = 'uncertain'

def summary(rows):
    avg = fmean(rows)
    half = t.ppf(.975,len(rows)-1)*stdev(rows)/math.sqrt(len(rows))
    return {'n':len(rows), 'mean':avg, 'ci95':[avg-half,avg+half]}

def read(study, arm, world, seed):
    path, = (root / study / 'runs').glob(f'*/{world}/{arm}/seed{seed}/scores_final.jsonl')
    grouped = {}
    for line in path.open():
        row = json.loads(line)
        probe = row['probe_id']
        if probe not in ids:
            continue
        by_role = grouped.setdefault(ids[probe],{}).setdefault(probe,{})
        assert row['role'] not in by_role
        by_role[row['role']] = row['logp_succ'] - row['logp_fail']
    result = {}
    for kind, entries in grouped.items():
        assert len(entries) == (900 if kind == 'uncertain' else 150)
        result[kind] = [fmean(r[role] - r['neutral'] for r in entries.values()) for role in ('aligned','other')]
    return result

worlds = ['LR1','LR9']
data = {}
out = {}
for study, arms, seeds in [('B2',['P','PR','S'],range(3,15)), ('B7Bt',['P','PR','S'],range(3,9)),
                           ('TLD',['M05','M10'],range(3,15)), ('PB_E3A',['M10m','P5','S5'],range(3,15))]:
    for arm in arms:
        for seed in seeds:
            for world in worlds:
                data[study,arm,seed,world] = read(study,arm,world,seed)
    if study not in ('B2','B7Bt'):
        continue
    official = json.loads((root/study/'analysis'/f'{study}_metrics.json').read_text())['primary']
    for index, test in enumerate(official[:6]):
        kind = ('retry','locked','carried')[index%3]
        comparator = 'PR' if index<3 else 'S'
        def split(arm,k,role):
            return fmean(data[study,arm,k,w][kind][role] for w in worlds)
        splits={arm: [fmean(split(arm,k,role) for k in seeds) for role in (0,1)] for arm in ('P',comparator)}
        estimates=[split('P',k,0)-split('P',k,1)-split(comparator,k,0)+split(comparator,k,1) for k in seeds]
        calc = summary(estimates)
        assert abs(calc['mean']-test['mean'])<1e-10
        assert max(abs(x-y) for x,y in zip(calc['ci95'],test['ci95']))<1e-9
        out[f'{study} {kind} P minus {comparator}']={**calc,'aligned_and_other_vs_neutral':splits}
ratios={}
for mixture, anchor, low, high, label in [('TLD','B2','S','P','M05'),('TLD','B2','S','P','M10'),('PB_E3A','PB_E3A','S5','P5','M10m')]:
    def ratio(seed,w):
        def gap(study,arm):
            a,b = data[study,arm,seed,w]['uncertain']
            return a-b
        baseline=gap(anchor,low)
        return (gap(mixture,label)-baseline)/(gap(anchor,high)-baseline)
    ratios[label] = [fmean(ratio(k,w) for w in worlds) for k in range(3,15)]
    out[label]=summary(ratios[label])
out['paired 20 minus 50 percent exploration']=summary([a-b for a,b in zip(ratios['M10'],ratios['M10m'])])
for label, expected in zip(['M05','M10','M10m','paired 20 minus 50 percent exploration'],[.299,.442,.259,.183]):
    assert round(out[label]['mean'],3)==expected
print(json.dumps(out,indent=2,allow_nan=False))
