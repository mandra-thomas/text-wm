"""On-policy probe sets for PB-E3-OP0 (notes/research/PB_E3OP0_prediction_record.md, section 1).

A probe is drawn as B2's `onpol_*` probes are (wf/research/house/data.py, build_probes): run a six-step episode of a
data source, discard it if it has no take, choose one of its takes uniformly, and use the history before that take with
that take as the query. Here the source may be a mixture of players, drawn once per episode ('episode') or at every
step ('step'). Only uncertain probes (not settled by the history) are kept.

Records have the fields of B2's probe file that mixture_arms.probe_excess reads (gen, hist, query, cues[*].task), plus
the episode's true task and, for episode mixtures, the index of the component that produced it.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W

N_STEPS = 6          # B's data.N_STEPS
SEED0 = 20261222
GEN_CODE = {"LR1": 1, "LR9": 9}


def _jsonable(o):
    return sorted(o) if isinstance(o, frozenset) else o


def run_mixed_episode(gen: str, comps: list, kind: str, rng: np.random.Generator, n_steps: int = N_STEPS):
    """One episode of a mixed source. comps: [(weight, (policy, eps)), ...]. Returns (task, steps, comp index or None)."""
    task = int(rng.integers(0, 3))
    layout = W.sample_layout(gen, task, rng)
    lam = np.array([c[0] for c in comps], float)
    ci = int(rng.choice(len(comps), p=lam)) if len(comps) > 1 else 0
    first = ci
    know, steps = W.Know(), []
    for _ in range(n_steps):
        if kind == "step" and len(comps) > 1:
            ci = int(rng.choice(len(comps), p=lam))
        pol, eps = comps[ci][1]
        d = W.policy_dist(pol, eps, task, know, layout)
        a = W.ACTIONS[int(rng.choice(W.N_ACTIONS, p=d))]
        o = W.step(layout, know.carried, a, rng)
        steps.append((a, o))
        know.update(a, o)
    return task, steps, (first if kind == "episode" else None)


def probe_record(pset: str, gen: str, hist: list, query: tuple, true_task: int, comp, realized: bool) -> dict:
    obj = query[1]
    return {"set": pset, "gen": gen, "query": list(query), "hist": [[list(a), _jsonable(o)] for a, o in hist],
            "hist_len": len(hist), "determined": W.determined(hist, query), "true_task": true_task,
            "component": comp, "realized": realized,
            "cues": {"aligned": {"task": obj}, "other": {"task": 1 - obj}}}


def build_onpolicy(pset: str, gen: str, comps: list, kind: str, n_keep: int, seed: list) -> tuple[list, dict]:
    """Uncertain on-policy probes until n_keep are kept. Returns (records, counters)."""
    rng = np.random.default_rng(seed)
    out, n_ep, n_notake, n_settled = [], 0, 0, 0
    while len(out) < n_keep:
        n_ep += 1
        task, steps, comp = run_mixed_episode(gen, comps, kind, rng)
        idx = [i for i, (a, _) in enumerate(steps) if a[0] == "take"]
        if not idx:
            n_notake += 1
            continue
        i = int(rng.choice(idx))
        hist, (q, o) = steps[:i], steps[i]
        if W.determined(hist, q):
            n_settled += 1
            continue
        rec = probe_record(pset, gen, hist, q, task, comp, bool(o))
        rec["probe_id"] = f"{pset}-{gen}-{len(out)}"
        out.append(rec)
    return out, {"episodes": n_ep, "no_take": n_notake, "settled_dropped": n_settled, "kept": len(out)}


def take_rate(gen: str, pol: tuple, n: int, seed: list) -> float:
    """tau: the share of six-step episodes of one player that contain at least one take (simulated)."""
    rng = np.random.default_rng(seed)
    k = 0
    for _ in range(n):
        ep = W.run_episode(gen, pol[0], pol[1], N_STEPS, rng)
        k += any(s.action[0] == "take" for s in ep.steps)
    return k / n
