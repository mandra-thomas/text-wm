"""Supplementary held-path test for linear shifts. Development only."""
import numpy as np
from .transfer import MAIN, LEVELS, linear, check, families, source_folds


def held_paths(x):
    """Never train on the two interior posterior paths, including other families."""
    check(x.shape == (48, 5, 5, 5, 3), 'complete source panel')
    y = x[..., :2] - x[..., 2:]
    p, k, g = (np.broadcast_to(a, y.shape) for a in
               np.meshgrid(LEVELS, LEVELS, [0, 1], indexing='ij'))
    withheld = ((p == -1) & (k == 2)) | ((p == 1) & (k == -2))
    out = {}
    folds = source_folds(families('dev'))
    for name in ('common', 'common_prior', MAIN):
        design = linear(g, p, k, name)
        estimates = []
        for fold in range(4):
            test = folds == fold
            train = (~test[:, None, None, None, None]) & ~withheld
            beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            err = design[test] @ beta - y[test]
            estimates.extend((err[withheld[test]].reshape(test.sum(), -1)**2).mean(1))
        out[name] = dict(shift_mse=np.mean(estimates), n=len(estimates))
    return out
