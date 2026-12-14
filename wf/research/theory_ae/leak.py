"""Exposure-weighted history-blind leak (Proposition F, theory_agent_experience.md section 4.4).

A learner pools the settled class R (failed retries of an object, success probability 0) with a class U of other takes
of that object that it cannot tell apart from R, taking a share c of U's logged histories into the pool, with c the
same under both task lines. Its success prediction on a retry under line g is the logged-frequency average

    f_g = c n_U(g) pbar_U(g) / (n_R(g) + c n_U(g)),

and, as c -> 0 (the models register retries strongly, so f_g is small), the goal contrast in log-odds tends to

    Delta = ln(n_U(al) pbar_U(al) / (n_U(ot) pbar_U(ot))) - ln(n_R(al) / n_R(ot))
          = ln(N_succ(al) / N_succ(ot)) - ln(N_retry(al) / N_retry(ot))

for U = every logged take of the object (the history-blind class, DR's account A4'), in the limit of small c (corrections
of order c). c cancels: the prediction has no free parameter; each arm's value comes from its own logging counts. The
first term equals the probability-ratio history-blind offset only when the object's take counts are equal under the two
lines (true in DR, not in B2); the second is retry exposure.
"""
from __future__ import annotations

import math


def exposure_leak(counts: dict) -> float:
    """counts: training-set counts with keys 'take_success|aligned', 'take_success|other', 'retry|aligned',
    'retry|other' (DR_datastats.json, B2_exposure.json)."""
    return (math.log(counts["take_success|aligned"] / counts["take_success|other"])
            - math.log(counts["retry|aligned"] / counts["retry|other"]))


def exposure_leak_exact_small_c(counts: dict, c: float) -> float:
    """The same contrast without the small-f approximation, for a given pooling share c (for tests)."""
    def f(line):
        nU, nS, nR = counts[f"take|{line}"], counts[f"take_success|{line}"], counts[f"retry|{line}"]
        return c * nS / (nR + c * nU)
    fa, fo = f("aligned"), f("other")
    return math.log(fa / (1 - fa)) - math.log(fo / (1 - fo))


def mean_counts(rows: list) -> dict:
    keys = set().union(*rows)
    return {k: sum(r.get(k, 0) for r in rows) / len(rows) for k in keys if all(isinstance(r.get(k, 0), (int, float))
                                                                               for r in rows)}


__all__ = ["exposure_leak", "exposure_leak_exact_small_c", "mean_counts"]
