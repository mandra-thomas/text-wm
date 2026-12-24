# Extracted from project sources. See upstream.json for revisions and scope.
"""BG ridge calibration with an explicit convergence check."""
import math
import numpy as np

def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -700, 700)))


def platt(L: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """(a, b) minimising the log loss of sigmoid(a + b L) against p, b >= 0, with a small ridge on the standardised
    coefficients so that separable data have a finite fit. Newton steps with backtracking (convex)."""
    L, p = np.asarray(L, float).ravel(), np.asarray(p, float).ravel()
    w = np.ones_like(L) if w is None else np.asarray(w, float).ravel()
    w = w / w.sum()
    m, s = float((w * L).sum()), float(np.sqrt((w * (L - (w * L).sum()) ** 2).sum()))
    if s < 1e-9:
        pm = float(np.clip((w * p).sum(), 1e-6, 1 - 1e-6))
        return math.log(pm / (1 - pm)), 0.0
    X = np.stack([np.ones_like(L), (L - m) / s], 1)
    lam = 1e-3

    def loss(t):
        z = X @ t
        return float((w * (np.logaddexp(0, z) - p * z)).sum() + lam * t @ t / 2)
    t = np.zeros(2)
    for _ in range(100):
        q = sig(X @ t)
        g = X.T @ (w * (q - p)) + lam * t
        H = (X * (w * q * (1 - q))[:, None]).T @ X + lam * np.eye(2)
        d = np.linalg.solve(H, g)
        step, f0 = 1.0, loss(t)
        while loss(t - step * d) > f0 and step > 1e-8:
            step /= 2
        t = t - step * d
        if np.abs(step * d).max() < 1e-9:
            break
    if not np.all(np.isfinite(t)) or np.max(np.abs(X.T @ (w * (sig(X @ t) - p)) + lam * t)) > 1e-7:
        raise ValueError("unconverged calibration fit")
    if t[1] < 0:            # responds in the wrong direction: no usable map
        pm = float(np.clip((w * p).sum(), 1e-6, 1 - 1e-6))
        return math.log(pm / (1 - pm)), 0.0
    b = t[1] / s
    return float(t[0] - b * m), float(b)
