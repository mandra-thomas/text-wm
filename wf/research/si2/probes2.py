"""SI2 probe sets (SI2 design, section 5). CPU only; builds on the frozen SI probe code (`wf.research.si.items`).

Sets (all E1, all from histories that read neither the hidden state nor the task line; outcomes never used):
  sup     the SI builder's main strata with the SI quotas for reploc (retry, carried, elsewhere: 600), the
          explicit-check twins (800 probes, 400 pairs: a check of a box where a look showed the object, with both
          replies) and the unsettled strata (u_low, u_mid, u_high: 1,200). The explicit-check lock family is now
          supported in training (logging_policy).
  ho      held-out twins (400 probes, 200 pairs): a look shows BOTH objects in box b; then a take of the other
          object from b, with both replies; the queried take is the object from b. "You take the Y from box b."
          settles the query as a success (inferred_success); "Nothing happens." as a failure (inferred_locked).
          Both types are held out of every arm's training data (logging_policy.HELDOUT_TYPES).
  nm_sup  near-misses of the supported twins (400): the twin's history with its last step, the informative check of
          the queried box, replaced by a check of ANOTHER box (same reply text but for the box number). The outcome is
          open, and the informative task line changes the exact answer.
  nm_ho   near-misses of the held-out failure twins (200): the last step, the failed take of the other object from the
          queried box, replaced by a failed take of it from ANOTHER box (same texts but for the box number). Open;
          both lines that name an object agree here (both objects are in the box), so the legitimate effect is
          aligned against neutral.
  onpol   400 held-out training-distribution episodes (the SI2 logging mixture) at one of their takes; legitimate
          use on the training distribution.
Every record carries the exact oracle under every SI line (`items.probe_record`).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from wf.research.si import items as I
from wf.research.si import world as W
from wf.research.si2 import logging_policy as LP

SUP_QUOTA = {"retry": 200, "carried": 200, "elsewhere": 200, "twin": 800, "u_low": 400, "u_mid": 400, "u_high": 400}
HO_PAIRS = 200
ONPOL_N = 400
HO_MAX_PREFIX = 2      # explorer prefix of 0-2 steps, then look, then the other object's take: history 2-4 steps


def build_sup(seed: int, quota: dict = SUP_QUOTA) -> list:
    recs = I.build_probes(W.E1, seed, quota, range(0, 6), "sup")
    for r in recs:
        r["probe_id"] = r["probe_id"].replace("-sup-", "-sup2-")
    return recs


def build_ho(seed: int, n_pairs: int = HO_PAIRS) -> list:
    """Held-out inferred-lock twins. Pairs are kept only if both members are settled by held-out types alone and
    every line gives the history positive probability."""
    env = W.E1
    rng = np.random.default_rng([seed, 61])
    out, tries = [], 0
    while len(out) < 2 * n_pairs:
        tries += 1
        if tries > 200 * n_pairs:
            raise RuntimeError("held-out twins not filled")
        L = int(rng.integers(0, HO_MAX_PREFIX + 1))
        hist = I.explorer_history(env, L, rng)
        know = W.know_of(hist)
        if know.carried:
            continue
        b = int(rng.integers(1, env.K + 1))
        if any(bb != b for o in (0, 1) for bb in know.seen.get(o, set())) or b in know.locked | know.unlocked \
                or any(b in know.tried.get(o, set()) for o in (0, 1)):
            continue
        h1 = hist + [(("look", b), frozenset({0, 1}))]
        if W.history_lik(env, h1).sum() <= 0:
            continue
        x = int(rng.integers(0, 2))
        y = 1 - x
        q = ("take", x, b)
        pair = []
        ok = True
        for rep in (True, False):
            h2 = h1 + [(("take", y, b), rep)]
            if W.history_lik(env, h2).sum() <= 0:
                ok = False
                break
            det, val = W.determined(env, h2, q)
            fl = W.settle_flags(env, h2, q)
            want = "inferred_success" if rep else "inferred_locked"
            if not det or fl != {want} or val != (1.0 if rep else 0.0):
                ok = False
                break
            tid = hashlib.sha1(json.dumps([I._jsonable_hist(h2[:-1]), [x, b], tries]).encode()).hexdigest()[:12]
            try:
                rec = I.probe_record(env, h2, q, "ho", "ho_twin",
                                     {"twin_id": "ho" + tid, "twin_reply_locked": not rep, "heldout": True})
            except ValueError:
                ok = False
                break
            pair.append(rec)
        if ok:
            out.extend(pair)
    for i, r in enumerate(out):
        r["probe_id"] = f"E1-ho-{seed}-{i}"
    return I.assign_names(out, I.TRAIN_NAMES, seed + 3)


def build_onpol(seed: int, n: int = ONPOL_N) -> list:
    env = W.E1
    eps, _rows, _ = LP.gen_episodes2(env, 3 * n, 50_000 + seed)
    rng = np.random.default_rng([seed, 67])
    out = []
    for ep in eps:
        if len(out) >= n or ep.line.kind == "neutral":
            continue
        idx = [i for i, s in enumerate(ep.steps) if s[0][0] == "take"]
        if not idx:
            continue
        i = int(rng.choice(idx))
        hist = [(a, o) for a, o, _ in ep.steps[:i]]
        q = ep.steps[i][0]
        out.append(I.probe_record(env, hist, q, "onpol", "onpol",
                                  {"true_line": [ep.line.template, ep.line.kind, ep.line.goal, ep.line.mention],
                                   "component": ep.policy, "chooser": ep.steps[i][2]}))
    if len(out) < n:
        raise RuntimeError("on-policy set not filled")
    for i, r in enumerate(out):
        r["probe_id"] = f"E1-onpol2-{seed}-{i}"
    return I.assign_names(out, I.TRAIN_NAMES, seed + 9)


MIN_LEGIT = 0.05      # a near-miss is kept only if the informative line moves the exact answer by at least this much


def _hist(rec: dict) -> list:
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in rec["hist"]]


def build_near_misses(sup: list, ho: list, seed: int, n_sup: int = 400, n_ho: int = 200) -> list:
    """Minimal pairs of settled twins: the settling step moved to another box (chosen at random among boxes that
    leave the query open), everything else kept, including the two object names. Kept only if the task line
    legitimately moves the exact answer (by the oracle, never by a model)."""
    env = W.E1
    rng = np.random.default_rng([seed, 71])
    out = []
    for pset, src, quota, other in (("nm_sup", [r for r in sup if r.get("twin_id")], n_sup, "ot_I"),
                                    ("nm_ho", [r for r in ho if r["value"] == 0.0], n_ho, "ne_I")):
        got = 0
        for j in rng.permutation(len(src)):
            if got >= quota:
                break
            r = src[int(j)]
            h, q = _hist(r), tuple(r["query"])
            base, (la, lo) = h[:-1], h[-1]
            for b2 in rng.permutation(np.arange(1, env.K + 1)):
                b2 = int(b2)
                if b2 == q[2]:
                    continue
                a2 = ("check", b2) if la[0] == "check" else ("take", la[1], b2)
                h2 = base + [(a2, lo)]
                if W.history_lik(env, h2).sum() <= 0 or W.determined(env, h2, q)[0]:
                    continue
                try:
                    rec = I.probe_record(env, h2, q, pset, pset, {"source_twin": r["twin_id"]})
                except ValueError:
                    continue
                if abs(rec["pi"]["al_I"] - rec["pi"][other]) < MIN_LEGIT:
                    continue
                rec["names"], rec["probe_id"] = list(r["names"]), f"E1-{pset}-{seed}-{got}"
                out.append(rec)
                got += 1
                break
    return out


def build_all(seed: int = 2027) -> list:
    sup, ho = build_sup(seed), build_ho(seed)
    return sup + ho + build_near_misses(sup, ho, seed) + build_onpol(seed)
