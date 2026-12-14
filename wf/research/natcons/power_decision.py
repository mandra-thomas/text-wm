"""Power of the matched-state decision-level P1 at the archived natural exposure (CPU; synthetic outcomes).

Exposure is not simulated: each game's number of pivotal settled-failing goal-object (SFG) decisions is taken from the
archived natural states (``archive.stage1b_report``, blind decisions only, per model and threshold), and games are
resampled with replacement. Only the aware-versus-blind response at those decisions is synthetic: at each pivotal
decision the pair (aware executes the SFG, blind executes it) is discordant toward aware with probability
``delta * (1 - r) / (1 - 2 r)`` and toward blind with probability ``delta * r / (1 - 2 r)``, so the net shift is
``delta`` and ``r`` is the share of discordant pairs that are reversals (``r = 0``: monotone coupling; the archived
Stage 1b yes/no scores give r of 0 to 0.25 on SFG candidates; ``independent``: separate draws with blind acceptance
``p_b``). P1 is the per-game sum of (aware - blind) SFG executions, tested by a two-sided whole-game sign-flip test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wf.research.natcons.decision import signflip_p


@dataclass(frozen=True)
class Cell:
    delta: float
    coupling: str  # "reversal" (with r) or "independent"
    r: float = 0.0
    p_b: float = 0.10


def simulate_power(counts: np.ndarray, cell: Cell, n_games: int | None = None, sims: int = 1000, seed: int = 0,
                   alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    counts = np.asarray(counts, int)
    n = n_games or counts.size
    rej = 0
    means = []
    for _ in range(sims):
        k = counts[rng.integers(0, counts.size, size=n)]
        tot = int(k.sum())
        if cell.coupling == "independent":
            a = rng.random(tot) < cell.p_b + cell.delta
            b = rng.random(tot) < cell.p_b
            d = a.astype(int) - b.astype(int)
        else:
            up = cell.delta * (1 - cell.r) / (1 - 2 * cell.r)
            down = cell.delta * cell.r / (1 - 2 * cell.r)
            u = rng.random(tot)
            d = (u < up).astype(int) - ((u >= up) & (u < up + down)).astype(int)
        g = np.repeat(np.arange(n), k)
        D = np.bincount(g, weights=d, minlength=n)
        means.append(D.mean())
        rej += signflip_p(D, seed=int(rng.integers(1 << 30)), n_flip=999) < alpha
    return {"delta": cell.delta, "coupling": cell.coupling, "r": cell.r, "n_games": n,
            "pivotal_total_expected": float(counts.mean() * n), "power": rej / sims,
            "mean_estimate": float(np.mean(means)), "sims": sims, "synthetic_response": True}


def needed_total(cell: Cell, target: float = 0.8, sims: int = 400, seed: int = 1,
                 grid: tuple[int, ...] = (20, 40, 60, 80, 120, 160, 240, 320, 480)) -> dict:
    """Pivotal SFG decisions needed in total for the target power, with exposure spread as in the archive (13% of
    games carry any): one pivotal decision in each of ``n`` games is the most favourable spread, so this uses games
    holding 1 to 3 (mean 2) and zero elsewhere, 134 games per 18 exposed."""
    rows, hit = [], None
    rng = np.random.default_rng(seed)
    for tot in grid:
        exposed = max(1, tot // 2)
        n = max(134, int(round(exposed / 0.13)))
        counts = np.zeros(n, int)
        idx = rng.choice(n, size=exposed, replace=False)
        counts[idx] = 1 + rng.integers(0, 3, size=exposed)
        scale = tot / counts.sum()
        counts = np.round(counts * scale).astype(int)
        r = simulate_power(counts, cell, n_games=n, sims=sims, seed=seed)
        rows.append({"pivotal_total": int(counts.sum()), "games": n, "power": r["power"]})
        if hit is None and r["power"] >= target:
            hit = int(counts.sum())
    return {"cell": cell.__dict__, "target": target, "rows": rows, "needed": hit}


def simulate_power_clustered(games: list[list[int]], cell: Cell, n_games: int | None = None, sims: int = 1000,
                             seed: int = 0, alpha: float = 0.05) -> dict:
    """As simulate_power, but every repeated decision on the same action in the same game shares one draw (review
    B4a): ``games`` holds, per archived game, the sizes of its (game, action) clusters of pivotal decisions."""
    rng = np.random.default_rng(seed)
    n = n_games or len(games)
    rej, means, distinct = 0, [], []
    for _ in range(sims):
        pick = rng.integers(0, len(games), size=n)
        D = np.zeros(n)
        nd = 0
        for gi, k in enumerate(pick):
            for size in games[k]:
                nd += 1
                if cell.coupling == "independent":
                    d = int(rng.random() < cell.p_b + cell.delta) - int(rng.random() < cell.p_b)
                else:
                    up = cell.delta * (1 - cell.r) / (1 - 2 * cell.r)
                    down = cell.delta * cell.r / (1 - 2 * cell.r)
                    u = rng.random()
                    d = int(u < up) - int(up <= u < up + down)
                D[gi] += d * size
        means.append(D.mean())
        distinct.append(nd)
        rej += signflip_p(D, seed=int(rng.integers(1 << 30)), n_flip=999) < alpha
    return {"delta": cell.delta, "coupling": cell.coupling, "r": cell.r, "n_games": n, "clustered": True,
            "distinct_expected": float(np.mean(distinct)), "power": rej / sims, "mean_estimate": float(np.mean(means)),
            "sims": sims, "synthetic_response": True}


def games_needed(games: list[list[int]], cell: Cell, target: float = 0.8, sims: int = 300, seed: int = 3,
                 grid: tuple[int, ...] = (134, 268, 402, 536, 804, 1072, 1608)) -> dict:
    """Games (resampled from the archive, so the archived spread is kept) needed for the target power."""
    rows, hit = [], None
    for n in grid:
        r = simulate_power_clustered(games, cell, n_games=n, sims=sims, seed=seed)
        rows.append({"games": n, "distinct_expected": r["distinct_expected"], "power": r["power"]})
        if hit is None and r["power"] >= target:
            hit = rows[-1]
    return {"cell": cell.__dict__, "target": target, "rows": rows, "needed": hit}
