"""Reproduce one checkpoint's listing-order estimates from anonymous gap data.

Run python replay.py CHECKPOINT.gaps.json CHECKPOINT.metrics.json with NumPy.
Each wording has eight code blocks of four houses, then five laws in RULES order,
then two listing orders (code A listed first, code A listed second). Each integer
is the paired score for A minus that for B in half-millionths of a nat. For each
cue the paired score is half the difference in Yes versus No log odds across
success and failure questions. The position estimate is half the first gap
minus half the second. All output estimates and intervals are in nats.

The two averages of laws and their extra paired contrasts are descriptive
supplements. Absolute values are taken after any within-house averaging.
"""
from pathlib import Path
import json
import sys
import numpy as np

RULES = ('favorable', 'balanced', 'reversed', 'high', 'low')
WORDINGS = ('original', 'revised')

def compute(data):
    if set(data) != set(WORDINGS):
        raise ValueError('Missing or unexpected wording')
    # Use identical block selections for every estimate. Each block contains
    # four houses and each draw includes all paired observations from a house.
    selections = np.random.default_rng(281228).integers(8, size=(10000, 8))
    def stats(units):
        # All calculations through block sums are exact in eighth-millionths.
        sums = units.sum(axis=1)
        points = sums / 32_000_000
        draws = sums[selections].sum(axis=1) / 256_000_000
        return dict(mean=float(sums.sum()/256_000_000), blocks=points.tolist(),
                    positive=int((units > 0).sum()), negative=int((units < 0).sum()),
                    zero=int((units == 0).sum()),
                    interval=np.percentile(draws, [2.5,97.5]).tolist())
    results = {}
    for wording in WORDINGS:
        gaps = np.asarray(data[wording])
        if (gaps.shape != (8,4,5,2) or gaps.dtype.kind != 'i'
                or gaps.min() < -10**12 or gaps.max() > 10**12):
            raise ValueError('Invalid gap panel')
        orders = {law:gaps[:,:,i,:].astype(np.int64)*4 for i,law in enumerate(RULES)}
        orders['informative'] = (orders['favorable'] + orders['reversed'])//2
        orders['unequal_null'] = (orders['high'] + orders['low'])//2
        effects, pos = {}, {}
        for law,pair in orders.items():
            first, second = pair[:,:,0], pair[:,:,1]
            pos[law] = (first-second)//2
            effects[law] = dict(first=stats(first),second=stats(second),
                                average=stats((first+second)//2),position=stats(pos[law]),
                                absolute_position=stats(abs(pos[law])))
        pairs = [(x,'balanced') for x in orders if x!='balanced']
        pairs += [(x,y) for x in ('favorable','reversed','informative')
                  for y in ('high','low','unequal_null')]
        pairs.append(('high','low'))
        contrasts = {x+'_minus_'+y:stats(pos[x]-pos[y]) for x,y in pairs}
        results[wording] = dict(rules=effects, position_contrasts=contrasts)
    return results

if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit(__doc__)
    result=compute(json.loads(Path(sys.argv[1]).read_bytes()))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
