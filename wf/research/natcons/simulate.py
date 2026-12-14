"""Simulation of the natural-consequence evaluation and its power (synthetic; ``synthetic: true`` in every output).

Generative model (natcons_design.md section 7; review findings 3, 5, 10 and 15 in section 10 qualify it), per game g, paired arms aware (A) and goal-blind (B):

* exposure: the game is exposed with probability ``p_exposed``; an exposed game meets ``N_g`` consequential
  decisions, negative binomial with mean ``m_exposed`` and dispersion ``k_disp`` (shifted to at least 1);
* decisions: at each consequential decision one uniform draw U is shared by both arms (both world models score the
  same state; the blind arm accepts the failing candidate if U < p_blind, the aware arm if U < p_blind + delta).
  This monotone coupling is the "uniform shift" reading of PC-58 for Qwen3-8B and is the most favourable bound;
  ``coupling="independent"`` draws the two arms independently (the least favourable bound, review finding 5);
* matched-state outcome (primary, decision level): D_g = (aware acceptances - blind acceptances) of settled-failing
  candidates at the same states, divided by nothing (count per episode);
* closed-loop success (secondary): game success probability s_g ~ Beta around ``s0``; each task-caused extra
  failing execution lowers it by ``h``; once the arms' executed actions differ, their successes are drawn
  independently (divergence), otherwise they are identical.

Planted effects: ``delta`` and ``h`` are the planted parameters; the tests in ``tests/research/test_natcons.py``
recover them.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class Scenario:
    n_games: int = 134
    p_exposed: float = 0.41  # Stage 3 valid_unseen share of games with any strict failing-take visit
    m_exposed: float = 6.25  # visits per exposed episode (2.567 / 0.410)
    k_disp: float = 1.1  # negative-binomial dispersion; not anchored to a committed quantity (review finding 15)
    p_blind: float = 0.043  # Qwen3-8B blind acceptance of failing takes at log-odds 0 (PC-58)
    delta: float = 0.114  # aware-minus-blind acceptance difference (PC-58, Qwen3-8B valid_unseen)
    s0: float = 0.45  # success of a competent agent (with-list agent's rate, agent_harm_design.md 7.3)
    s_conc: float = 4.0  # Beta concentration of per-game success
    h: float = 0.0  # success lost per task-caused extra failing execution (planted)
    p_diverge_given_pivot: float = 1.0  # probability that a pivotal decision makes the episodes diverge
    coupling: str = "monotone"  # "monotone" (shared draw) or "independent" (separate draws per arm)


def draw_exposure(rng: np.random.Generator, sc: Scenario, n: int) -> np.ndarray:
    exposed = rng.random(n) < sc.p_exposed
    m1 = max(sc.m_exposed - 1.0, 1e-9)
    p = sc.k_disp / (sc.k_disp + m1)
    counts = 1 + rng.negative_binomial(sc.k_disp, p, size=n)
    return np.where(exposed, counts, 0)


def simulate_dataset(rng: np.random.Generator, sc: Scenario) -> dict:
    n = sc.n_games
    N = draw_exposure(rng, sc, n)
    acc_a = np.zeros(n, dtype=int)
    acc_b = np.zeros(n, dtype=int)
    for g in range(n):
        if N[g]:
            u = rng.random(N[g])
            acc_b[g] = int((u < sc.p_blind).sum())
            if sc.coupling == "independent":
                u = rng.random(N[g])
            acc_a[g] = int((u < sc.p_blind + sc.delta).sum())
    extra = acc_a - acc_b  # can be negative under independent coupling (aware executes fewer failing actions)
    a = sc.s0 * sc.s_conc
    b = (1 - sc.s0) * sc.s_conc
    s_g = rng.beta(a, b, size=n)
    pivot = (extra != 0) & (rng.random(n) < sc.p_diverge_given_pivot)
    u_b = rng.random(n)
    succ_b = u_b < s_g
    s_a = np.clip(s_g - sc.h * extra, 0, 1)
    u_a = np.where(pivot, rng.random(n), u_b)
    succ_a = u_a < s_a
    return {"N": N, "acc_aware": acc_a, "acc_blind": acc_b, "succ_aware": succ_a, "succ_blind": succ_b}


def signflip_p(diff: np.ndarray, rng: np.random.Generator, n_flip: int = 2000) -> float:
    """Two-sided whole-game sign-flip permutation test of mean difference zero."""
    obs = abs(diff.mean())
    if not np.any(diff):
        return 1.0
    signs = rng.choice((-1.0, 1.0), size=(n_flip, diff.size))
    null = np.abs((signs * diff).mean(axis=1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_flip + 1))


def mcnemar_exact_p(b10: int, b01: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts."""
    from math import comb

    n = b10 + b01
    if n == 0:
        return 1.0
    k = min(b10, b01)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def power(sc: Scenario, sims: int = 300, alpha: float = 0.05, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rej_dec = rej_succ = rej_succ2 = 0
    est_dec, est_succ, disc = [], [], []
    for _ in range(sims):
        d = simulate_dataset(rng, sc)
        diff = (d["acc_aware"] - d["acc_blind"]).astype(float)
        est_dec.append(diff.mean())
        rej_dec += signflip_p(diff, rng, 999) < alpha
        sa, sb = d["succ_aware"], d["succ_blind"]
        b10 = int((sa & ~sb).sum())
        b01 = int((~sa & sb).sum())
        disc.append((b10 + b01) / sc.n_games)
        est_succ.append(sa.mean() - sb.mean())
        p_mc = mcnemar_exact_p(b10, b01)
        rej_succ += p_mc < alpha and sa.mean() < sb.mean()  # harm direction at two-sided alpha (one-sided alpha/2)
        rej_succ2 += p_mc < alpha  # two-sided, either direction (review finding 10)
    expected_exposure = sc.p_exposed * sc.m_exposed
    return {
        "synthetic": True,
        "scenario": asdict(sc),
        "sims": sims,
        "expected_consequential_decisions_per_episode": expected_exposure,
        "expected_task_caused_failing_per_episode": expected_exposure * sc.delta,
        "power_decision_level": rej_dec / sims,
        "mean_est_decision_level": float(np.mean(est_dec)),
        "power_success_harm": rej_succ / sims,
        "power_success_two_sided": rej_succ2 / sims,
        "mean_est_success_diff": float(np.mean(est_succ)),
        "mean_discordance": float(np.mean(disc)),
    }


def exposure_needed(base: Scenario, target_power: float = 0.8, outcome: str = "success", sims: int = 200,
                    grid: tuple[float, ...] = (0.5, 1, 2, 4, 8, 16), seed: int = 1) -> dict:
    """Smallest mean consequential decisions per episode (scaling ``m_exposed`` at fixed ``p_exposed``, then raising
    ``p_exposed`` to 1) at which the outcome's power reaches the target. Returns the grid and the first passing value."""
    from dataclasses import replace

    rows = []
    hit = None
    for e in grid:
        p_exp = min(1.0, max(base.p_exposed, e / 30.0))
        sc = replace(base, p_exposed=p_exp, m_exposed=max(1.0, e / p_exp))
        r = power(sc, sims=sims, seed=seed)
        pw = r["power_decision_level"] if outcome == "decision" else r["power_success_harm"]
        rows.append({"exposure_per_episode": e, "share_of_30_steps": e / 30.0, "power": pw, "mean_success_diff": r["mean_est_success_diff"],
                     "mean_discordance": r["mean_discordance"]})
        if hit is None and pw >= target_power:
            hit = e
    return {"synthetic": True, "outcome": outcome, "target_power": target_power, "rows": rows, "needed": hit,
            "base": asdict(base)}
