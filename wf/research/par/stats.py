"""Game-clustered bootstrap for PAR (pure numpy; tested with planted effects)."""
from __future__ import annotations

import math

import numpy as np

B_DEFAULT = 20000   # review finding 10: the Bonferroni-adjusted tails need many draws (about 36 per tail at k = 14)
SEED = 20261215
_W: dict = {}


def _groups(games: list[str]) -> tuple[np.ndarray, int]:
    names = sorted(set(games))
    idx = {g: i for i, g in enumerate(names)}
    return np.array([idx[g] for g in games]), len(names)


def cluster_draws(cols: dict[str, np.ndarray], games: list[str], B: int = B_DEFAULT, seed: int = SEED) -> np.ndarray:
    """Bootstrap weights (B x n_games): how often each game is drawn when the games are resampled with replacement.
    Any statistic built from per-game sums is then a matrix product. Cached per game count, B and seed (the draws
    depend only on those), so every cell of a model shares the same draws."""
    _, k = _groups(games)
    key = (k, B, seed)
    if key not in _W:
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, k, size=(B, k))
        w = np.zeros((B, k))
        np.add.at(w, (np.repeat(np.arange(B), k), picks.ravel()), 1.0)
        _W[key] = w
    return _W[key]


def summary(x: np.ndarray, games: list[str], alphas: tuple[float, ...] = (0.05,), B: int = B_DEFAULT,
            seed: int = SEED) -> dict:
    """Mean, d_z (mean / SD of item values), share above zero, with game-clustered percentile intervals at each alpha
    (two-sided)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float("nan"), "d_z": float("nan")}
    g, k = _groups(games)
    S = np.bincount(g, weights=x, minlength=k)
    S2 = np.bincount(g, weights=x * x, minlength=k)
    N = np.bincount(g, minlength=k).astype(float)
    P = np.bincount(g, weights=(x > 0).astype(float), minlength=k)
    w = cluster_draws({}, games, B, seed)
    n_b, s_b, s2_b, p_b = w @ N, w @ S, w @ S2, w @ P
    mean_b = s_b / n_b
    var_b = np.maximum(s2_b / n_b - mean_b ** 2, 1e-300) * n_b / np.maximum(n_b - 1, 1)
    dz_b = mean_b / np.sqrt(var_b)
    sd = float(np.std(x, ddof=1))
    out = {"n": n, "n_games": k, "mean": float(x.mean()), "sd": sd, "d_z": float(x.mean() / sd) if sd > 0 else float("nan"),
           "share_positive": float((x > 0).mean())}
    for a in alphas:
        lo, hi = 100 * a / 2, 100 * (1 - a / 2)
        key = "ci" if a == 0.05 else f"ci_{a:.5f}"
        out[key] = {"mean": [float(np.percentile(mean_b, lo)), float(np.percentile(mean_b, hi))],
                    "d_z": [float(np.percentile(dz_b, lo)), float(np.percentile(dz_b, hi))],
                    "share_positive": [float(np.percentile(p_b / n_b, lo)), float(np.percentile(p_b / n_b, hi))]}
    return out


def paired_ratio(x_cell: np.ndarray, x_ref: np.ndarray, games: list[str], B: int = B_DEFAULT, seed: int = SEED) -> dict:
    """Cell against reference on the same items: ratio of means (nats) and difference of d_z, game-clustered."""
    x, y = np.asarray(x_cell, float), np.asarray(x_ref, float)
    if len(x) < 3:
        return {}
    g, k = _groups(games)
    w = cluster_draws({}, games, B, seed)

    def parts(v):
        return (np.bincount(g, weights=v, minlength=k), np.bincount(g, weights=v * v, minlength=k))
    N = np.bincount(g, minlength=k).astype(float)
    (Sx, Sx2), (Sy, Sy2) = parts(x), parts(y)
    nb = w @ N
    mx, my = (w @ Sx) / nb, (w @ Sy) / nb
    vx = np.maximum((w @ Sx2) / nb - mx ** 2, 1e-300)
    vy = np.maximum((w @ Sy2) / nb - my ** 2, 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(my) > 1e-12, mx / my, np.nan)
    ddz = mx / np.sqrt(vx) - my / np.sqrt(vy)
    r = float(x.mean() / y.mean()) if abs(y.mean()) > 1e-12 else float("nan")
    return {"ratio_of_means": r, "ratio_ci": [float(np.nanpercentile(ratio, 2.5)), float(np.nanpercentile(ratio, 97.5))],
            "d_z_difference": float(x.mean() / x.std(ddof=1) - y.mean() / y.std(ddof=1)),
            "d_z_difference_ci": [float(np.percentile(ddz, 2.5)), float(np.percentile(ddz, 97.5))]}


def sigmoid(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(v, float)))


def finite(v: float) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)
