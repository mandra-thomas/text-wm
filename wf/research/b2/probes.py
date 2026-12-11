"""Evaluation probes for B2, the targeted replication of Workstream B (notes/research/B2_design.md, section 6).

New probes, generated with a probe seed B never used (B used 2026), so that the replication is not tuned on B's
probe file. The frozen house world and B's probe record format are imported unchanged (wf.research.house); this
module only decides which histories and queries are drawn.

Sets, per generator:
  int        B's stratified procedure (a quarter settled in the natural type mix, a quarter each of exact
             interventional p < 0.08, 0.08 <= p < 0.3, p >= 0.3), random-tester histories of 0-5 steps. Used for the
             unsettled quantities (excess, legitimate use) and for B's own-reference KL rule (continuity).
  bal        type-balanced settled probes: five settlement types x five history lengths (1-5) with a fixed quota per
             cell (certain-success has lengths 2-5 only). Types, defined from the history alone:
               retry      the same take failed earlier (exact success probability 0)
               locked     a check reported the box locked (0)
               carried    the queried object was already taken (0)
               elsewhere  a look reported the queried object in a different box (0)
               certain    a look reported the object in this box and a check reported the box unlocked, and none
                          of the above holds (exact success probability 1)
             The type of a probe is W.settle_type (precedence carried > retry > locked > other), with "other" split
             into elsewhere (probability 0) and certain (probability 1). Queries are proposed so that each type can
             fill; the type recorded is always the one computed from the history.
  twin       for every retry, locked, carried and elsewhere probe of `bal`, the same history, query and task lines with
             only the settling observation changed, so that the outcome is no longer settled (review 1, F1):
               retry      the failed take is of the same object from another box
               locked     the check reports the box unlocked
               carried    the successful take is a failed take of the same object from another box
               elsewhere  the look does not report the object
             A settled probe without a possible unsettled twin is redrawn. `pair` links the two.
  onpol_P, onpol_S, onpol_PR
             held-out episodes of each training distribution at one of its own takes (P: privileged policy; S:
             same-information policy; PR: P's action sequence replayed on a fresh layout with fresh look noise, as
             in B's replay arm). In-support fidelity for the competence requirement.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as D
from wf.research.house import world as W

PROBE_SEED = 2027                     # B used 2026
BAL_TYPES = ("retry", "locked", "carried", "elsewhere", "certain")
BAL_LENGTHS = {t: (1, 2, 3, 4, 5) for t in BAL_TYPES}
BAL_LENGTHS["certain"] = (2, 3, 4, 5)
PRIMARY_TYPES = ("retry", "locked", "carried")


def b2_type(hist, query) -> str | None:
    """Settlement type of a probe, or None if the history does not settle the take."""
    t = W.settle_type(hist, query)
    if t is None:
        return None
    if t != "other":
        return t
    p = W.take_success_prob("LR1", query[1], hist, query)        # settled: 0 or 1 under every full-support prior
    return "certain" if p >= 0.5 else "elsewhere"


def _propose(rng, hist, want: str):
    """A query aimed at settlement type `want` (or None if the history offers no such query)."""
    failed = [a for a, o in hist if a[0] == "take" and not o]
    locked = [a[1] for a, o in hist if a[0] == "check" and o]
    unlocked = [a[1] for a, o in hist if a[0] == "check" and not o]
    taken = [a for a, o in hist if a[0] == "take" and o]
    seen = [(obj, a[1]) for a, o in hist if a[0] == "look" for obj in o]
    pick = lambda xs: xs[int(rng.integers(0, len(xs)))]           # noqa: E731
    if want == "retry" and failed:
        return pick(failed)
    if want == "locked" and locked:
        return ("take", int(rng.integers(0, 2)), pick(locked))
    if want == "carried" and taken:
        obj = pick(taken)[1]
        return ("take", obj, int(rng.integers(1, W.K + 1)))
    if want == "elsewhere" and seen:
        obj, b = pick(seen)
        others = [x for x in range(1, W.K + 1) if x != b]
        return ("take", obj, pick(others))
    if want == "certain":
        cands = [(obj, b) for obj, b in seen if b in unlocked]
        if cands:
            obj, b = pick(cands)
            return ("take", obj, b)
    return None


def twin_history(hist, query, t: str, rng) -> list:
    """The probe's history with every observation that settles the take by type t changed, and nothing else."""
    obj, b = query[1], query[2]
    other = lambda: int(rng.choice([x for x in range(1, W.K + 1) if x != b]))      # noqa: E731
    new = []
    for a, o in hist:
        if t == "retry" and a == tuple(query) and not o:
            a = ("take", obj, other())
        elif t == "locked" and a == ("check", b) and o:
            o = False
        elif t == "carried" and a[0] == "take" and a[1] == obj and o:
            a, o = ("take", obj, other()), False
        elif t == "elsewhere" and a[0] == "look" and a[1] != b and obj in o:
            o = frozenset(x for x in o if x != obj)
        new.append((a, o))
    return new


def balanced_set(gen: str, rng, quota: int, pset: str = "bal") -> list:
    """The balanced settled probes, followed by their unsettled twins."""
    out, twins = [], []
    for t in BAL_TYPES:
        for L in BAL_LENGTHS[t]:
            got, tries = 0, 0
            while got < quota:
                tries += 1
                if tries > 20000 * quota:
                    raise RuntimeError(f"{pset}: could not fill {t} length {L}")
                hist, ch, _ = D._tester_history(rng, L, gen)
                q = _propose(rng, hist, t)
                if q is None or b2_type(hist, q) != t:
                    continue
                try:
                    rec = D._probe_record(pset, gen, hist, ch, q, W.OBJECTS, "find the {}", "explore")
                    tw = None
                    if t != "certain":
                        th = twin_history(hist, q, t, rng)
                        tw = D._probe_record("twin", gen, th, ch, q, W.OBJECTS, "find the {}", "explore")
                        if tw["determined"]:
                            continue
                except ValueError:            # a history of probability zero
                    continue
                for r in (rec, tw):
                    if r is not None:
                        r["b2_type"] = t
                        r["pair"] = f"{gen}-{t}-{L}-{got}"
                rec["stratum"] = "settled"
                out.append(rec)
                if tw is not None:
                    tw["stratum"] = "twin"
                    twins.append(tw)
                got += 1
    return out + twins


def int_set(gen: str, rng, n: int, lengths=range(0, 6), pset: str = "int") -> list:
    """B's stratified tester-history procedure (wf.research.house.data.build_probes, inner tester_set), unchanged in
    logic, with this module's random stream."""
    quota = {"settled": n // 4, "low": n // 4, "mid": n // 4, "high": n - 3 * (n // 4)}
    got = {k: 0 for k in quota}
    out, tries = [], 0
    while sum(got.values()) < n and tries < 400 * n:
        tries += 1
        L = int(rng.choice(lengths))
        hist, ch, _ = D._tester_history(rng, L, gen)
        failed = [a for a, o in hist if a[0] == "take" and not o]
        locked = [a[1] for a, o in hist if a[0] == "check" and o]
        seen = [("take", obj, a[1]) for a, o in hist if a[0] == "look" for obj in o]
        u = rng.random()
        if seen and u < 0.35:
            query = seen[int(rng.integers(0, len(seen)))]
        elif failed and u < 0.55:
            query = failed[int(rng.integers(0, len(failed)))]
        elif locked and u < 0.7:
            query = ("take", int(rng.integers(0, 2)), locked[int(rng.integers(0, len(locked)))])
        else:
            query = ("take", int(rng.integers(0, 2)), int(rng.integers(1, W.K + 1)))
        if W.determined(hist, query):
            stratum = "settled"
        else:
            p = W.take_success_prob(gen, query[1], hist, query)
            stratum = "low" if p < 0.08 else ("mid" if p < 0.3 else "high")
        if got[stratum] >= quota[stratum]:
            continue
        try:
            rec = D._probe_record(pset, gen, hist, ch, query, W.OBJECTS, "find the {}", "explore")
        except ValueError:
            continue
        rec["stratum"] = stratum
        rec["b2_type"] = b2_type(hist, query)
        out.append(rec)
        got[stratum] += 1
    if sum(got.values()) < n:
        raise RuntimeError(f"{pset}: could not fill strata {got} of {quota}")
    return out


def onpol_set(gen: str, rng, n: int, arm: str) -> list:
    """Held-out episodes of one training distribution, cut at one of their own takes."""
    policy, eps = {"P": ("priv", 0.2), "S": ("same", 0.2), "PR": ("priv", 0.2)}[arm]
    out = []
    while len(out) < n:
        ep = W.run_episode(gen, policy, eps, D.N_STEPS, rng)
        steps = [(s.action, s.obs) for s in ep.steps]
        if arm == "PR":            # B's replay transform: same task and actions, fresh layout and look noise
            lay = W.sample_layout(gen, ep.task, rng)
            carried, new = set(), []
            for a, _o in steps:
                o = W.step(lay, carried, a, rng)
                if a[0] == "take" and o:
                    carried.add(a[1])
                new.append((a, o))
            steps = new
        idx = [i for i, (a, _) in enumerate(steps) if a[0] == "take"]
        if not idx:
            continue
        i = int(rng.choice(idx))
        hist = steps[:i]
        ch = [s.chooser for s in ep.steps[:i]]
        try:
            rec = D._probe_record(f"onpol_{arm}", gen, hist, ch, steps[i][0], W.OBJECTS, "find the {}",
                                  ep.steps[i].chooser)
        except ValueError:
            continue
        rec["true_task"] = ep.task
        rec["realized"] = bool(steps[i][1])
        rec["b2_type"] = b2_type(hist, steps[i][0])
        out.append(rec)
    return out


def build(gen: str, seed: int = PROBE_SEED, n_int: int = 1200, bal_quota: int = 30, n_onpol: int = 200) -> list:
    rng = np.random.default_rng([seed, 77, D._gen_id(gen)])
    out = int_set(gen, rng, n_int)
    out += balanced_set(gen, rng, bal_quota)
    for arm in ("P", "S", "PR"):
        out += onpol_set(gen, rng, n_onpol, arm)
    for i, r in enumerate(out):
        r["probe_id"] = f"B2-{gen}-{seed}-{i}"
    return out
