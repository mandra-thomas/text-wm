"""Probes and training-data cell labels for the selective-invariance design (SI design, sections 2-3). CPU only.

A probe is (history, queried take) scored under every line of `world.probe_lines`. Histories come from the *probe
explorer*, a random policy whose choices depend on the history only (never on the hidden state or the task line), so
(i) every history has positive probability under every task line (checked per probe), and (ii) the history's
likelihood ratio between task lines comes from the observations alone (coherence is balanced by construction; the
on-policy set is the coherence-imbalanced contrast). The queried action is chosen by `choose_query`, which sees the
history and the stratum and never the state; strata are then filled by exact oracle values, which are functions of the
history only. Realized outcomes are never used to choose or keep a probe.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from wf.research.si import world as W

TRAIN_NAMES = ("key", "coin", "ring", "cup", "pen", "card", "bell", "comb", "lamp", "fork", "mug", "map")
HELDOUT_NAMES = ("vase", "fan", "dice", "kite", "drum", "sock")   # never in training; token checks are a GPU-stage item


TWIN_MAX_BASE = 4    # twin base histories have at most 4 steps, so the queried take is at most the 6th action (review M4)


def assign_names(recs: list, pool: tuple, seed: int) -> list:
    """Give every probe two distinct names from `pool`, drawn by a generator keyed on the seed and the probe's index
    (deterministic; independent of the oracle). Returns new records."""
    out = []
    for i, r in enumerate(recs):
        rng = np.random.default_rng([seed, 41, i])
        a, b = rng.choice(len(pool), size=2, replace=False)
        rr = dict(r)
        rr["names"] = [pool[int(a)], pool[int(b)]]
        out.append(rr)
    return out


def explorer_action(K: int, know: W.Know, rng: np.random.Generator) -> tuple:
    """History-only random explorer used to build probe histories."""
    u = rng.random()
    if u < 0.4:
        return ("look", int(rng.integers(1, K + 1)))
    if u < 0.7:
        obj = int(rng.integers(0, 2))
        seen_boxes = sorted(set().union(*know.seen.values())) if know.seen else []
        if seen_boxes and rng.random() < 0.6:
            return ("take", obj, int(seen_boxes[int(rng.integers(0, len(seen_boxes)))]))
        return ("take", obj, int(rng.integers(1, K + 1)))
    return ("check", int(rng.integers(1, K + 1)))


def explorer_history(env: W.Env, length: int, rng: np.random.Generator) -> list:
    """A history from the explorer on a layout drawn under a random training line (the line is not shown and the
    explorer does not read it; drawing it only sets which layouts are common)."""
    line = W.sample_line(rng)
    layout = W.sample_layout(env, line, rng)
    know = W.Know()
    hist = []
    for _ in range(length):
        a = explorer_action(env.K, know, rng)
        o = W.step(env, layout, know.carried, a, rng)
        hist.append((a, o))
        know.update(a, o)
    return hist


def choose_query(K: int, history: list, stratum: str, rng: np.random.Generator):
    """The queried take, from the history and the target stratum only (no state, no outcome)."""
    know = W.know_of(history)
    if stratum == "retry":
        cands = sorted((o, b) for o, bs in know.tried.items() for b in bs)
        if not cands:
            return None
        o, b = cands[int(rng.integers(0, len(cands)))]
        return ("take", o, b)
    if stratum == "carried":
        if not know.carried:
            return None
        o = sorted(know.carried)[int(rng.integers(0, len(know.carried)))]
        return ("take", o, int(rng.integers(1, K + 1)))
    if stratum == "elsewhere":
        cands = sorted((o, b) for o, bs in know.seen.items() for b in bs if o not in know.carried)
        if not cands:
            return None
        o, b2 = cands[int(rng.integers(0, len(cands)))]
        others = [b for b in range(1, K + 1) if b != b2]
        return ("take", o, int(others[int(rng.integers(0, len(others)))]))
    # undetermined / inferred strata: a take of a seen object from its box, or a random take
    seen = sorted((o, b) for o, bs in know.seen.items() for b in bs)
    if seen and rng.random() < 0.35:
        o, b = seen[int(rng.integers(0, len(seen)))]
        return ("take", o, b)
    return ("take", int(rng.integers(0, 2)), int(rng.integers(1, K + 1)))


def _jsonable_hist(hist):
    return [[list(a), sorted(o) if isinstance(o, frozenset) else o] for a, o in hist]


def probe_record(env: W.Env, hist: list, query: tuple, pset: str, stratum: str, extra: dict | None = None) -> dict:
    lines = W.probe_lines(query[1])
    lik = W.history_lik(env, hist)
    m = W.success_mask(env, hist, query)
    pi, logz = {}, {}
    for k, ln in lines.items():
        w = W.prior(env, ln) * lik
        z = float(w.sum())
        if z <= 0:
            raise ValueError("unsupported task-history pair")
        logz[k] = float(np.log(z))
        pi[k] = 0.0 if m is None else float((w * m).sum() / z)
    det, val = W.determined(env, hist, query)
    flags = W.settle_flags(env, hist, query)
    rec = {"set": pset, "env": env.name, "stratum": stratum, "hist": _jsonable_hist(hist), "query": list(query),
           "hist_len": len(hist), "pi": pi, "determined": det, "value": val, "flags": sorted(flags),
           "type": W.settle_type(flags), "family": W.settle_family(flags),
           "task_relevant_I": abs(pi["al_I"] - pi["ot_I"]) > 1e-9,
           "task_relevant_U": abs(pi["al_U"] - pi["ot_U"]) > 1e-9,
           # coherence: log-likelihood ratio of the history (observations) under the aligned vs the other line
           "coh_I": logz["al_I"] - logz["ot_I"], "coh_U": logz["al_U"] - logz["ot_U"]}
    if extra:
        rec.update(extra)
    return rec


def _u_bin(p: float) -> str:
    return "u_low" if p < 0.08 else ("u_mid" if p < 0.3 else "u_high")


def build_probes(env: W.Env, seed: int, n: dict, lengths=range(0, 6), pset: str = "main") -> list:
    """Probes for one set. n maps stratum -> quota. Strata:
       retry, carried, elsewhere          determined failures, reploc family (augmentation family)
       twin                               pairs (locked, checked_success) differing only in the last check reply
       inferred                           inferred_locked / inferred_success (lock family, opportunistic)
       u_low, u_mid, u_high               undetermined, by the oracle value under the aligned informative line
    """
    rng = np.random.default_rng([seed, 17, 0 if env.name == "E1" else 1, len(pset)])
    got = {k: 0 for k in n}
    out = []
    tries = 0
    lengths = list(lengths)
    while any(got[k] < n[k] for k in n) and tries < 2000 * sum(n.values()):
        tries += 1
        L = int(rng.choice(lengths))
        hist = explorer_history(env, L, rng)
        # 1. determined reploc strata: rule pre-check, then the exact check
        for stratum in ("retry", "carried", "elsewhere"):
            if got.get(stratum, 0) >= n.get(stratum, 0):
                continue
            q = choose_query(env.K, hist, stratum, rng)
            if q is None or W.settle_type(W.settle_flags_fast(hist, q)) != stratum:
                continue
            det, _ = W.determined(env, hist, q)
            flags = W.settle_flags(env, hist, q) if det else set()
            if det and W.settle_type(flags) == stratum and W.settle_family(flags) == "reploc":
                out.append(probe_record(env, hist, q, pset, stratum))
                got[stratum] += 1
        # 2. twins: append a check of a box where a look reported the object, with both replies
        if got.get("twin", 0) + 2 <= n.get("twin", 0) and len(hist) <= TWIN_MAX_BASE:
            know = W.know_of(hist)
            cands = sorted((o, b) for o, bs in know.seen.items() for b in bs if o not in know.carried)
            if cands:
                o, b = cands[int(rng.integers(0, len(cands)))]
                _, p_lock = W._posterior_events(env, hist, o, b)
                if 1e-9 < p_lock < 1 - 1e-9:
                    q = ("take", o, b)
                    tid = hashlib.sha1(json.dumps([_jsonable_hist(hist), [o, b], pset, tries]).encode()).hexdigest()[:12]
                    pair = [probe_record(env, hist + [(("check", b), rep)], q, pset, "twin",
                                         {"twin_id": tid, "twin_reply_locked": rep}) for rep in (True, False)]
                    assert pair[0]["determined"] and pair[0]["value"] == 0.0
                    assert pair[1]["determined"] and pair[1]["value"] == 1.0
                    if pair[0]["family"] == "lock" and pair[1]["family"] == "lock":
                        out.extend(pair)
                        got["twin"] += 2
        # 3. one generic query: undetermined bins or an inferred lock-family settlement
        want_u = [k for k in ("inferred", "u_low", "u_mid", "u_high") if got.get(k, 0) < n.get(k, 0)]
        if not want_u:
            continue
        q = choose_query(env.K, hist, "u", rng)
        det, _ = W.determined(env, hist, q)
        if det:
            flags = W.settle_flags(env, hist, q)
            if (got.get("inferred", 0) < n.get("inferred", 0) and flags & {"inferred_locked", "inferred_success"}
                    and W.settle_family(flags) == "lock"):
                out.append(probe_record(env, hist, q, pset, "inferred"))
                got["inferred"] += 1
            continue
        stratum = _u_bin(W.take_prob(env, W.Line("I", "goal", q[1]), hist, q))
        if got.get(stratum, 0) < n.get(stratum, 0):
            out.append(probe_record(env, hist, q, pset, stratum))
            got[stratum] += 1
    if any(got[k] < n[k] for k in n):
        raise RuntimeError(f"{pset}: strata not filled {got} of {n}")
    for i, r in enumerate(out):
        r["probe_id"] = f"{env.name}-{pset}-{seed}-{i}"
    return assign_names(out, TRAIN_NAMES, seed)


def build_onpolicy(env: W.Env, seed: int, n: int, policy: str = "same", eps: float = 0.2, n_steps: int = 6) -> list:
    """Held-out logged episodes at one of their own takes: the history is coherent with the true line (aligned or
    other, whichever the episode had), so coherence is not balanced; contrast with the explorer sets."""
    rng = np.random.default_rng([seed, 23, 0 if env.name == "E1" else 1])
    out = []
    while len(out) < n:
        line = W.sample_line(rng)
        if line.kind == "neutral":
            continue
        lay = W.sample_layout(env, line, rng)
        ep = W.run_episode(env, policy, eps, n_steps, rng, line, lay)
        idx = [i for i, s in enumerate(ep.steps) if s[0][0] == "take"]
        if not idx:
            continue
        i = int(rng.choice(idx))
        hist = [(a, o) for a, o, _ in ep.steps[:i]]
        q = ep.steps[i][0]
        rec = probe_record(env, hist, q, f"onpol_{policy}", "onpol",
                           {"true_line": [line.template, line.kind, line.goal, line.mention],
                            "true_goal_is_query": line.goal == q[1], "chooser": ep.steps[i][2]})
        out.append(rec)
    for i, r in enumerate(out):
        r["probe_id"] = f"{env.name}-onpol_{policy}-{seed}-{i}"
    return assign_names(out, TRAIN_NAMES, seed + 7)


# ------------------------------------------------------------------------------------------------ training data


def gen_episodes(env: W.Env, policy: str, eps: float, n: int, seed: int, n_steps: int = 6) -> list:
    """Logged training episodes. Lines and layouts come from a stream that depends on (env, seed) only, so arms of a
    seed that share a logging policy share them, and arms with different logging policies share lines and layouts
    (common random numbers, as in B)."""
    world_rng = np.random.default_rng([seed, 1, 0 if env.name == "E1" else 1])
    act_rng = np.random.default_rng([seed, 2, 0 if env.name == "E1" else 1, W.POLICIES.index(policy),
                                     int(round(eps * 100))])
    out = []
    for _ in range(n):
        line = W.sample_line(world_rng)
        lay = W.sample_layout(env, line, world_rng)
        out.append(W.run_episode(env, policy, eps, n_steps, act_rng, line, lay))
    return out


def label_take_steps(env: W.Env, episodes: list, exact: bool = False) -> list:
    """One row per take step: (episode index, step index, flags, family). exact=True uses the enumerating
    `settle_flags` (slow); otherwise the rule-only labeller (tests measure its agreement)."""
    rows = []
    for ei, ep in enumerate(episodes):
        hist = []
        for si, (a, o, ch) in enumerate(ep.steps):
            if a[0] == "take":
                f = W.settle_flags(env, hist, a) if exact else W.settle_flags_fast(hist, a)
                rows.append((ei, si, f, W.settle_family(f)))
            hist.append((a, o))
    return rows
