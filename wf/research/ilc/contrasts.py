"""Growth and its separation into causes (PB-ILC, step 2): the one set of readings used on planted cases and the house."""
from __future__ import annotations

import numpy as np
from scipy.stats import t as T

MARGIN = 0.15          # nats: an interval inside this is "negligible"
INTEREST = 0.25        # nats: the smallest growth of interest (the equivalence margin of the frozen house loop)


def interval(v, level: float) -> tuple[float, float, float]:
    v = np.asarray(v, float)
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    h = float(T.ppf(0.5 + level / 2, len(v) - 1)) * se
    return m, m - h, m + h


def reading(v, level: float) -> dict:
    m, a, b = interval(v, level)
    if -MARGIN < a and b < MARGIN:
        r = "negligible"
    elif a > 0:
        r = "positive"
    elif b < 0:
        r = "negative"
    else:
        r = "not determined"
    return {"mean": m, "lo": a, "hi": b, "n": len(np.asarray(v)), "sd": float(np.std(v, ddof=1)), "reading": r}


def change(x: np.ndarray, last: int = 10) -> np.ndarray:
    """Signed change per run: mean over rounds last-3..last minus the value after one round. x: runs x rounds."""
    return x[:, last - 4:last].mean(1) - x[:, 0]


def size_change(x: np.ndarray, last: int = 10) -> np.ndarray:
    """F1's quantity: |late mean| - |value after one round|."""
    return np.abs(x[:, last - 4:last].mean(1)) - np.abs(x[:, 0])


def separate(loop, shadow, frozen, recode, population, level: float, last: int = 10) -> dict:
    """Arrays runs x rounds (population: rounds). loop, shadow, recode and frozen share seeds row by row."""
    d = {k: change(np.asarray(v, float), last) for k, v in
         dict(loop=loop, shadow=shadow, frozen=frozen, recode=recode).items()}
    pop = float(change(np.asarray(population, float)[None], last)[0])
    return {"loop": reading(d["loop"], level),
            "selection": reading(d["loop"] - d["shadow"], level),
            "visitation": reading(d["shadow"] - d["frozen"], level),
            "pooling": reading(d["loop"] - d["recode"], level),
            "noise": reading(d["loop"] - pop, level),
            "frozen": reading(d["frozen"], level), "population": pop}
