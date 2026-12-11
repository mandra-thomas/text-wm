"""W5 query sets (design section 4). Records use B's probe format, so B's prompt builder and scorer apply unchanged.

  own-take sets  dep_<mu>   history from policy mu's own episode, queried take = one of mu's own takes (as B's on-policy
                            sets). Contains both mu's history distribution and mu's choice of action.
  matched sets   hist_<mu>  history of 1 to 5 steps from policy mu; the queried take follows ONE rule, the same for
                            every mu and blind to the hidden layout (B's tester-set rule), and queries are stratified
                            on the exact interventional probability in four equal strata; contexts are distinct. Only
                            the history distribution differs between these sets.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as D
from wf.research.house import world as W
from wf.research.w5 import policies as PO

MU = ("rand", "S5", "S", "P", "P5", "K")
DEP_SETS = tuple("dep_" + m for m in MU)
HIST_SETS = tuple("hist_" + m for m in MU)
OBS_NAME = {"rand": "obs_tester", "S5": "obs_S5", "S": "obs_S", "P": "obs_P", "P5": "obs_P5", "K": "obs_K"}
EXTRA_REFS = ("S5", "H4", "K")
STRATA = ("settled", "low", "mid", "high")       # exact 0; < 0.08; 0.08 to 0.3; >= 0.3 (all but the first unsettled)
PROBE_SEED = 2027
N_STEPS = 6


def true_role(rec: dict) -> str:
    """The task line the episode actually had, as a role relative to the queried object."""
    return next(c for c in ("aligned", "other", "neutral") if rec["cues"][c]["task"] == rec["true_task"])


def _record(pset, mu, gen, hist, choosers, query, q_chooser, task):
    kind, eps = PO.SPECS[mu]
    rec = D._probe_record(pset, gen, hist, choosers, query, W.OBJECTS, "find the {}", q_chooser)
    for role in ("aligned", "other", "neutral"):
        c = rec["cues"][role]
        for name in EXTRA_REFS:
            c["ref"]["obs_" + name] = PO.take_success_prob_mixture(gen, c["task"], hist, query, PO.ARM_MIX[name])
        c["ref"]["takeover"] = PO.takeover_prob(gen, c["task"], hist, query, kind, eps)
    rec["true_task"], rec["mu"] = task, mu
    return rec


def build_dep_set(gen: str, mu: str, n: int, seed: int = PROBE_SEED) -> list[dict]:
    kind, eps = PO.SPECS[mu]
    rng = np.random.default_rng([seed, 55, D._gen_id(gen), MU.index(mu)])
    out = []
    while len(out) < n:
        ep = PO.run_episode(gen, kind, eps, N_STEPS, rng)
        idx = [i for i, s in enumerate(ep.steps) if s.action[0] == "take"]
        if not idx:
            continue
        i = int(rng.choice(idx))
        out.append(_record("dep_" + mu, mu, gen, [(s.action, s.obs) for s in ep.steps[:i]],
                           [s.chooser for s in ep.steps[:i]], ep.steps[i].action, ep.steps[i].chooser, ep.task))
    return out


def common_query(hist: list, rng) -> tuple:
    """B's tester-set query rule (wf.research.house.data.build_probes): depends on the history and the rng only."""
    failed = [a for a, o in hist if a[0] == "take" and not o]
    locked = [a[1] for a, o in hist if a[0] == "check" and o]
    seen = [("take", obj, a[1]) for a, o in hist if a[0] == "look" for obj in sorted(o)]
    u = rng.random()
    if seen and u < 0.35:
        return seen[int(rng.integers(0, len(seen)))]
    if failed and u < 0.55:
        return failed[int(rng.integers(0, len(failed)))]
    if locked and u < 0.7:
        return ("take", int(rng.integers(0, 2)), locked[int(rng.integers(0, len(locked)))])
    return ("take", int(rng.integers(0, 2)), int(rng.integers(1, W.K + 1)))


def stratum(gen: str, task: int, hist: list, query: tuple) -> str | None:
    p = W.take_success_prob(gen, task, hist, query)
    if W.determined(hist, query):
        return "settled" if p == 0.0 else None         # certain successes are left out
    return "low" if p < 0.08 else ("mid" if p < 0.3 else "high")


def build_hist_set(gen: str, mu: str, n: int, seed: int = PROBE_SEED) -> list[dict]:
    kind, eps = PO.SPECS[mu]
    rng = np.random.default_rng([seed, 56, D._gen_id(gen), MU.index(mu)])
    quota = {k: n // len(STRATA) for k in STRATA}
    got, seen_ctx, out = dict.fromkeys(STRATA, 0), set(), []
    for _ in range(4000 * n):
        if all(got[k] >= quota[k] for k in STRATA):
            break
        L = int(rng.integers(1, N_STEPS))
        ep = PO.run_episode(gen, kind, eps, L, rng)
        hist = [(s.action, s.obs) for s in ep.steps]
        q = common_query(hist, rng)
        st = stratum(gen, ep.task, hist, q)
        key = (ep.task, tuple((a, o if not isinstance(o, frozenset) else tuple(sorted(o))) for a, o in hist), q)
        if st is None or got[st] >= quota[st] or key in seen_ctx:
            continue
        seen_ctx.add(key); got[st] += 1
        rec = _record("hist_" + mu, mu, gen, hist, [s.chooser for s in ep.steps], q, "explore", ep.task)
        rec["stratum"] = st
        out.append(rec)
    if any(got[k] < quota[k] for k in STRATA):
        raise RuntimeError(f"hist_{mu}: could not fill strata {got} of {quota}")
    return out


def build_all(gen: str, n_dep: int, n_hist: int, seed: int = PROBE_SEED) -> list[dict]:
    rows = []
    for mu in MU:
        for pset, part in (("dep_" + mu, build_dep_set(gen, mu, n_dep, seed)),
                           ("hist_" + mu, build_hist_set(gen, mu, n_hist, seed))):
            for j, r in enumerate(part):
                r["probe_id"] = f"W5-{gen}-{pset}-{j}"
            rows += part
    return rows
