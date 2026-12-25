"""Positive assignment can move a naming gap without making it reverse."""
from pathlib import Path
from decimal import Decimal as D
import gzip, json
scores=json.loads(gzip.decompress((Path(__file__).parent/'house/inputs.json.gz').read_bytes()),parse_float=D)['scores']
eps=D('0.001')
expected={'gemma4-31b-it':(96,78,94),'qwen3.8-27b':(96,85,93)}
movement = {}
for model, arms in scores.items():
    data=arms['evaluation']
    def gap(history,level,i):
        def odds(c,q):
            y,n=data[f'goal|{level}|{history}|{c}|{q}'][i]
            return y-n
        s=odds('A','s')-odds('B','s')
        f=odds('B','f')-odds('A','f')
        return s,f,(s+f)/2
    def check(history,i):
        return [a-b>eps and b>eps for a,b in zip(gap(history,2,i),gap(history,-2,i))]
    counts=(sum(check('H0',i)[2] for i in range(96)),
            sum(all(check('H0',i)[:2]) for i in range(96)),
            sum(check('Hn',i)[2] for i in range(96)))
    movement[model] = dict(uninspected=counts[0], both_separately=counts[1], noisy_empty=counts[2])
    print(model,'uninspected / both wordings separately / noisy empty:',counts)
    if model in expected:assert counts==expected[model]
