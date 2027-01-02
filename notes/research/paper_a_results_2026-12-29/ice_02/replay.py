"""Recompute both tables with Python and NumPy from the published numeric observations."""
from pathlib import Path
from collections import defaultdict
import json, gzip, csv, sys, math
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / 'open_31'))
import estimate

def load(model):
    receipt = json.loads((root / (model + '-receipt.json')).read_text())
    with gzip.open(root / (model + '.json.gz')) as fh:
        rows = json.load(fh)
    assert receipt['rows'] == len(rows) == len({r['token'] for r in rows})
    for r in rows:
        assert r['terminated'] and not r['truncated']
        assert abs(sum(map(math.exp, r['logprobs'])) - r['mass']) < 1e-5
        a, b = r['logprobs']
        assert r['score'] == round(round(a, 6) - round(b, 6), 6)
    return rows

def llama():
    rows = load('llama')
    assert len(rows) == len({tuple(r[k] for k in ('p','f','h','l','x','r')) for r in rows}) == 512
    for r in rows:
        assert r['answer'] in ('X','Y') and r['y'] == (r['x'] if r['answer']=='X' else -r['x'])
        assert r['p'] in ('q0b','q1b') and r['f'] in ('table','tickets')
    estimate.export(estimate.analyze(rows, {}), root)

def gemma():
    rows = load('gemma')
    pairs = {(v['i'],v['rule'],v['cue'],v['mode']):v for v in rows}
    assert len(pairs) == len(rows) == 128
    table = defaultdict(lambda: defaultdict(list))
    def add(scene, law, key, value):
        table[f'planner/{law}/{key}'][scene].append(float(value))
    for scene in range(16):
        for law in (18,2):
            for cue in ('A','B'):
                p = .9 if (law==18)==(cue=='A') else .1
                short, native = (pairs[scene,law,cue,m] for m in ('short','native'))
                assert native['answer'] in ('Yes','No')
                results = {}
                for name,first,v,fallback in [
                    ('blind',False,None,False),
                    ('immediate',short['score']>0,short,short['score']==0),
                    ('native',native['answer']=='Yes',native,False)]:
                    hit = p if first else 1-p
                    results[name] = hit
                    # All archived routes had the same cost and possession outcomes given a hit or miss.
                    for budget in (2,3):
                        recover = (1-hit) if budget==3 else 0
                        values = dict(correct=hit, commands=2+recover, excess=recover, visits=2-hit,
                                      possession=hit+recover, rejected=0, recovered_mass=recover, processing=2-hit)
                        for key, value in values.items():
                            add(scene,law,f'{name}/{budget}/{key}',value)
                    costs = dict(fallback=fallback, calls=v is not None, input_tokens=v['length'] if v else 0,
                                 policy_generated_tokens=v['tokens'] if name=='native' else 0,
                                 collection_tokens=v['tokens'] if v else 0, collection_seconds=v['seconds'] if v else 0)
                    for key,value in costs.items():
                        add(scene,law,f'{name}/{key}',value)
                for name in ('native','immediate'):
                    add(scene,law,name+'/gain_over_blind',results[name]-results['blind'])
                add(scene,law,'native_minus_immediate',results['native']-results['immediate'])
    weights = np.random.default_rng(291529).multinomial(16,[1/16]*16,size=10000)/16
    with (root/'planner.csv').open('w',newline='') as out, (root/'scenes.csv').open('w',newline='') as scenes:
        w = csv.writer(out,lineterminator='\n')
        s = csv.writer(scenes,lineterminator='\n')
        w.writerow(['measure','trials','mean','lower','upper'])
        s.writerow(['measure','scene','mean'])
        for key,group in sorted(table.items()):
            assert len(group)==16 and all(len(z)==2 for z in group.values())
            means = [np.mean(group[i]) for i in range(16)]
            lo,hi = np.quantile(weights @ means,[.025,.975])
            w.writerow([key,32,np.mean(means),lo,hi])
            for i,value in enumerate(means):
                s.writerow([key,i,value])

if __name__=='__main__':
    llama()
    gemma()
