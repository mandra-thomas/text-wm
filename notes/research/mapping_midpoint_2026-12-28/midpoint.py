"""Retrospective paired analysis of dictionary exchange. Python 3 and NumPy."""
from pathlib import Path
import json
import sys
import numpy as np

MODELS = ('gemma', 'qwen')
MAPPINGS = ('aligned', 'swapped')
SCALE = 8_000_000


def extract(source):
    """Read the two anonymous model files used for the exchange analysis."""
    out = {}
    for model in MODELS:
        path = source / (model + '.json')
        if not path.exists():
            path = source / (model + '_A') / 'data.json'
        d = {}
        for row in json.loads(path.read_bytes())['rows']:
            if 'probe' in row or row['arm'] not in MAPPINGS or row['rule'] == 10:
                continue
            k = tuple(row[n] for n in ('i', 'arm', 'rule', 'first', 'cue', 'pol'))
            assert k not in d
            d[k] = round(row['score'] * 1_000_000)
        assert len(d) == 32*2*2*2*2*2
        def gap(i, arm, rule):
            # Integer numerator. Divide by 4e6 for the gap averaged over listings.
            return sum((1 if c == 'A' else -1) * (1 if p == 's' else -1)
                       * d[i, arm, rule, order, c, p]
                       for order in 'AB' for c in 'AB' for p in 'sf')
        out[model] = [[gap(i, arm, rule) for arm in MAPPINGS for rule in (18, 2)]
                      for i in range(32)]
    return out


def summarize(raw):
    # Paired percentile intervals over the eight observed code pairs.
    draws = np.random.default_rng(281279).integers(8, size=(10000, 8))
    def stats(x):
        x = x / SCALE
        blocks = x.reshape(8, 4).mean(axis=1)
        def interval(y):
            return np.quantile(y[draws].mean(axis=1), [.025, .975]).tolist()
        return dict(mean=float(x.mean()), mean_interval=interval(blocks),
                    mean_absolute=float(abs(x).mean()),
                    absolute_mean_interval=interval(abs(x).reshape(8, 4).mean(axis=1)),
                    five_number=np.quantile(x, [0,.25,.5,.75,1]).tolist(),
                    absolute_five_number=np.quantile(abs(x), [0,.25,.5,.75,1]).tolist(),
                    positive=int(sum(x>0)), negative=int(sum(x<0)), tied=int(sum(x==0)))
    results = {}
    assert set(raw) == set(MODELS)
    for model, values in raw.items():
        a = np.asarray(values)
        assert a.shape == (32, 4) and a.dtype.kind == 'i'
        f, r, fs, rs = a.T
        midpoint = f+r
        response = f-r
        delta_m = midpoint - (fs+rs)
        delta_o = response - (fs-rs)
        # In these integer units, f-fs and r-rs are the two half-differences.
        assert np.array_equal(delta_m, (f-fs)+(r-rs))
        assert np.array_equal(delta_o, (f-fs)-(r-rs))
        margin = abs(delta_m) - abs(delta_o)
        assert np.array_equal(margin>0, ((f>fs)&(r>rs)) | ((f<fs)&(r<rs)))
        flips = ((f*fs<0).astype(int)+(r*rs<0).astype(int))
        means = {}
        for arm, x, y in [('aligned', f, r), ('swapped', fs, rs)]:
            means[arm] = dict(favorable=float(x.mean()*2/SCALE), reversed=float(y.mean()*2/SCALE),
                              midpoint=float((x+y).mean()/SCALE), response=float((x-y).mean()/SCALE),
                              joint=int(sum((x>0)&(y<0))))
        results[model] = dict(means=means, midpoint_change=stats(delta_m),
                              response_change=stats(delta_o), absolute_margin=stats(margin),
                              houses=int(len(a)), midpoint_larger=int(sum(margin>0)),
                              strict_rank_flips=int(flips.sum()), ties=int((a==0).sum()),
                              minimum_block_dominance=int((margin>0).reshape(8,4).sum(axis=1).min()),
                              house_changes=np.stack([delta_m, delta_o],axis=1).tolist())
    return results


if __name__ == '__main__':
    target = Path(sys.argv[1])
    data = (extract(Path(sys.argv[2])) if len(sys.argv) > 2 else
            json.loads(Path(__file__).with_name('gaps.json').read_bytes()))
    target.write_text(json.dumps(summarize(data), sort_keys=True, indent=2) + '\n')
