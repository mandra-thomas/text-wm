"""SB-FMT and SB-X: how often the outcome gate (stated-condition AUC at least 0.70) passes by chance, before any score.
Normal scores with a given true AUC; 48 practice pairs per format, two formats whose item scores correlate 0.5; then 240
fresh pairs for the confirmation. Prints one JSON line per true AUC."""
import json
from statistics import NormalDist

import numpy as np

rng = np.random.default_rng(20261216)


def auc(s, f):
    f = np.sort(f)
    return (np.searchsorted(f, s, "left") + np.searchsorted(f, s, "right")).sum() / (2 * len(s) * len(f))


for a in (.45, .50, .55, .60, .65, .68, .70, .75, .80, .85):
    d = 2 ** .5 * NormalDist().inv_cdf(a)
    one = two = conf = 0
    n = 4000
    for _ in range(n):
        z = rng.normal(size=(2, 48))
        x = [.5 ** .5 * z + .5 ** .5 * rng.normal(size=(2, 48)) for _ in range(2)]
        p = [auc(v[0] + d, v[1]) >= .7 for v in x]
        c = auc(rng.normal(size=240) + d, rng.normal(size=240)) >= .7
        one += p[0]
        two += any(p)
        conf += any(p) and c
    print(json.dumps({"true_auc": a, "one_format_passes": one / n, "either_passes": two / n,
                      "either_passes_and_confirmed": conf / n}))
