"""Compute single-contrast bootstrap quantiles by numerical convolution, without sampling."""
from fractions import Fraction
from math import lcm
from pathlib import Path
import json
import numpy as np


def pooled_quantiles(frequency):
    # Recover the small rational grid for integer menu losses averaged within game.
    values = [Fraction(x).limit_denominator(2520) for x,n in frequency]
    assert all(abs(float(y)-x)<1e-12 for y,(x,_) in zip(values,frequency))
    grid = lcm(*(v.denominator for v in values))
    lower = min(values)
    positions = [int((v-lower)*grid) for v in values]
    assert len(set(positions))==len(values)
    count = [n for _,n in frequency]
    games = sum(count)
    mass = np.bincount(positions,weights=count)/games
    # Pad past the largest possible sum so that the circular convolution never wraps.
    support = games*max(positions)+1
    size = 1 << (support-1).bit_length()
    pmf = np.fft.irfft(np.fft.rfft(mass,n=size)**games,n=size)
    assert abs(pmf.sum()-1)<1e-10 and pmf.min()>-1e-12
    assert np.abs(pmf[support:]).sum()<1e-10
    pmf = np.maximum(pmf[:support],0)
    pmf /= pmf.sum()
    means = float(lower)+np.arange(support)/(games*grid)
    expected = np.average([float(v) for v in values],weights=count)
    assert abs((means*pmf).sum()-expected)<1e-10
    indices = np.searchsorted(pmf.cumsum(),[.025,.975])
    return means[indices].tolist()


def main():
    np.testing.assert_allclose(pooled_quantiles([[-1,1],[1,1]]),[-1,1])
    np.testing.assert_allclose(pooled_quantiles([[.25,81]]),[.25,.25])
    data = json.loads(Path(__file__).with_name('results.json').read_text())
    keys = ['NA','NB','PA','PB','G_A','G_B','delta_N','delta_P','D','D_pass','D_reject']
    for model,entry in data['models'].items():
        print(model)
        for label,condition in entry['conditions'].items():
            for key in keys if label=='main' else ['D']:
                q = pooled_quantiles(condition['metrics'][key]['frequency'])
                print(label,key,*[round(x,7) for x in q])


if __name__=='__main__':
    main()
