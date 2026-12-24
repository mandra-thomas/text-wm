"""Numerical forecasts. No record loader, evaluation outcomes or metadata apart from cluster IDs."""
from dataclasses import dataclass
from collections import Counter

import numpy as np

from .design import B, K

REGIMES = ("strict", "conditional")
RULES = ("zero", "exact", "belief", "kernel", "product", "gain", "direct", "combined", "ablation")
MATCH = ("other_belief", "other_kernel")


@dataclass(frozen=True)
class Probe:
    # Axes are family, arm, named line for belief and family, mode for kernel.
    belief: np.ndarray
    kernel: np.ndarray

    def take(self, indices):
        return Probe(self.belief[indices], self.kernel[indices])


@dataclass(frozen=True)
class Training:
    probe: Probe
    goal: np.ndarray  # family, positive mode, named line
    weight: np.ndarray

    def take(self, indices):
        return Training(self.probe.take(indices), self.goal[indices], self.weight[indices])


def weights(targets):
    n = Counter(targets)
    return np.asarray([1. / n[t] for t in targets], dtype=np.float64)


def solve(x, y):
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    reason = None
    if not len(s) or not s[0]:
        reason = "zero design"
    elif len(s) < x.shape[1] or s[-1] <= np.finfo(float).eps * max(x.shape) * s[0]:
        reason = "rank deficient"
    elif s[-1] <= 1.e-6 * s[0]:
        reason = "ill conditioned"
    return dict(singular=s.tolist(), reason=reason,
                beta=None if reason else (vh.T @ ((u.T @ y) / s)).tolist())


def fit(train, regime):
    if regime not in REGIMES:
        raise ValueError("unknown forecast regime")
    w, y = train.weight, train.goal
    b, f = train.probe.belief, train.probe.kernel
    n = len(w)
    if (y.shape != (n, 2, 2) or b.shape != (n, 2, 2) or f.shape != (n, 2)
            or not n or np.any(w <= 0) or not all(np.isfinite(x).all() for x in (w, y, b, f))):
        raise ValueError("invalid training view")
    mean_b = np.average(b, weights=w, axis=0)
    slope = np.average(f @ K[:2], weights=w) / (K[:2] @ K[:2])
    if regime == "strict":
        kernel = np.clip(slope * K[:2], -1., 1.)
        product = np.broadcast_to(kernel[:, None] * mean_b[0], y.shape)
    else:
        product = f[:, :, None] * b[:, 0, None, :]
    root = np.repeat(np.sqrt(w), 4)
    gain = product.ravel()[:, None]
    offsets = np.tile(np.eye(2), (n * 2, 1))
    fits = {name: solve(x * root[:, None], y.ravel() * root)
            for name, x in (("gain", gain), ("direct", offsets),
                            ("combined", np.column_stack((gain, offsets))))}
    return dict(regime=regime, mean_b=mean_b.tolist(), slope=float(slope), fits=fits)


def other_mean(values, targets):
    """Exclude all families of a focal target before averaging the other target means."""
    ix, bins = np.unique(targets, return_inverse=True)
    if len(ix) < 2:
        return None
    sums = np.zeros((len(ix), *values.shape[1:]))
    np.add.at(sums, bins, values)
    means = sums / np.bincount(bins).reshape((-1,) + (1,) * (values.ndim-1))
    return (means.sum(0) - means[bins]) / (len(means) - 1)


def predict(fit_record, n, arm, *, probes=None, targets=None):
    """Return family by mode by line predictions, reasons, and pre-clipping indicators."""
    strict = fit_record["regime"] == "strict"
    clipped = {}
    if strict:
        if probes is not None or targets is not None:
            raise ValueError("strict forecast takes no evaluation readings")
        b = np.broadcast_to(np.asarray(fit_record["mean_b"])[arm], (n, 2))
        raw = K * fit_record["slope"]
        clipped["strict_kernel"] = np.broadcast_to(np.abs(raw) > 1., (n, 5))
        f = np.broadcast_to(np.clip(raw, -1., 1.), (n, 5))
    else:
        if probes is None or probes.belief.shape != (n, 2, 2) or probes.kernel.shape != (n, 5):
            raise ValueError("invalid conditional forecast probes")
        b, f = probes.belief[:, arm], probes.kernel
    p = f[:, :, None] * b[:, None, :]
    out = dict(zero=np.zeros_like(p), exact=np.broadcast_to(K[:, None] * B[arm], p.shape),
               belief=K[None, :, None] * b[:, None, :], kernel=f[:, :, None] * B[arm], product=p)
    reasons = {}
    for name, item in fit_record["fits"].items():
        if item["reason"]:
            reasons[name] = item["reason"]
            if name == "combined":
                reasons["ablation"] = item["reason"]
            continue
        coef = np.asarray(item["beta"])
        if name == "combined":
            raw = coef[0] * p
            out["ablation"] = np.clip(raw, -1., 1.)
            clipped["ablation"] = np.abs(raw) > 1.
            raw = raw + coef[1:]
        elif name == "gain":
            raw = p * coef[0]
        else:
            raw = np.broadcast_to(coef, p.shape)
        clipped[name] = np.abs(raw) > 1.
        out[name] = np.clip(raw, -1., 1.)
    if not strict and arm == 0 and targets is not None:
        if len(targets) != n:
            raise ValueError("misaligned target identifiers")
        alt_b, alt_f = other_mean(b, targets), other_mean(f, targets)
        if alt_b is None:
            reasons.update(dict.fromkeys(MATCH, "no other target"))
        else:
            out["other_belief"] = f[:, :, None] * alt_b[:, None, :]
            out["other_kernel"] = alt_f[:, :, None] * b[:, None, :]
    for rule, vals in out.items():
        if vals.shape != (n, 5, 2) or not np.isfinite(vals).all():
            raise ValueError(f"invalid numerical table for {rule}")
    return out, reasons, clipped
