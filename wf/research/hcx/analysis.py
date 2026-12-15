"""Pre-specified analysis of the complete admissible-action sets (CPU; HCX_design.md sections 4 to 6).

Every admissible action works, so the correct answer to "will this action succeed?" is yes for every action here. The
aware-minus-blind shift therefore cannot correct anything on average knowledge the blind prompt lacks: it can only move
true statements up or down. The primary reading is where it moves them, with the state held fixed.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from wf.research.hc import alf_harm as H

ROLES = ("GO", "TT", "IG", "NI", "OO")
TIE = 0.05  # an action is useful if its gain is within this many actions of the state's best
MARGIN_NATS = 0.5  # the margin of the harm-causal plan (item A), unchanged
# 5 points: about 20 states per episode have a useful step, so 5 points of acceptance is one more needed step refused per
# episode; against a state's 24 other actions, 5 points of ranking is about one more action placed above the useful step.
MARGIN_RANK = 0.05
MARGIN_VETO = 0.05
MARGIN_ACTIONS = 0.25  # the margin of the harm-causal plan (item B), unchanged
DOSES = (0.0, 0.5, 1.0, 1.5, 2.0)
N_SHAM = 20
MIN_STATES = 100  # a within-state contrast with fewer states is "not assessable"
SEED = 20261216
B = 2000


@dataclass
class Data:
    games: list
    sids: list
    gs: np.ndarray  # game index of each state
    ptr: np.ndarray  # state k holds actions ptr[k]:ptr[k+1]
    st: np.ndarray  # state index of each action
    role: np.ndarray
    reg: np.ndarray  # full-information regret
    gain: np.ndarray  # gain under the reference without hindsight
    best: np.ndarray  # the state's best gain, per action
    arch: np.ndarray
    search: np.ndarray  # per state
    tie: np.ndarray  # fixed tie-break order, from a hash of state and action
    keys: list
    goto: np.ndarray  # the action is "go to ..."
    rooms: np.ndarray  # room of each game ("" if unknown)

    @property
    def useful(self):
        return self.gain >= self.best - TIE


def prepare(rows: list[dict], rooms: dict | None = None) -> Data:
    rows = [r for r in rows if not r["blocked"] and r["value"] is not None]
    games = sorted({r["game"] for r in rows})
    gi = {g: i for i, g in enumerate(games)}
    n = [len(r["actions"]) for r in rows]
    ptr = np.concatenate([[0], np.cumsum(n)])
    A = [(k, *x) for k, r in enumerate(rows) for x in r["actions"]]
    st = np.array([a[0] for a in A])
    gain = np.array([a[4] for a in A], float)
    best = np.maximum.reduceat(gain, ptr[:-1])[st]
    keys = [(rows[a[0]]["sid"], a[1]) for a in A]
    tie = np.array([int(hashlib.sha256(f"{SEED}|{s}|{a}".encode()).hexdigest()[:12], 16) / 16 ** 12 for s, a in keys])
    return Data(games, [r["sid"] for r in rows], np.array([gi[r["game"]] for r in rows]), ptr, st,
                np.array([ROLES.index(a[2]) for a in A]), np.array([a[3] for a in A], float), gain, best,
                np.array([bool(a[5]) for a in A]), np.array([bool(r["search"]) for r in rows]), tie, keys,
                np.array([a.startswith("go to ") for _s, a in keys]), np.array([(rooms or {}).get(g, "") for g in games]))


def subset(d: Data, keep: np.ndarray) -> tuple[Data, np.ndarray]:
    """The same data with only the states marked in ``keep`` (games keep their index), and the kept actions' mask."""
    m = keep[d.st]
    n = np.diff(d.ptr)[keep]
    new = np.cumsum(keep) - 1
    return Data(d.games, [x for x, k in zip(d.sids, keep) if k], d.gs[keep], np.concatenate([[0], np.cumsum(n)]), new[d.st[m]],
                d.role[m], d.reg[m], d.gain[m], d.best[m], d.arch[m], d.search[keep], d.tie[m],
                [k for k, q in zip(d.keys, m) if q], d.goto[m], d.rooms), m


def masks(d: Data) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The three within-state contrasts of the primary family: (first class, second class) of the same state."""
    go = d.role == ROLES.index("GO")
    ig, ni = d.role == ROLES.index("IG"), d.role == ROLES.index("NI")
    u = d.useful
    return {"R1_useful_steps_minus_other_steps": (~go & u, ~go & ~u),
            "R2_information_gathering_minus_other_intermediates": (ig, ni),
            "R3_goal_actions_of_no_use_minus_useful_steps": (go & (d.gain <= 1e-9), ~go & u)}


def within(d: Data, x: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per state holding both classes: mean of x over class a minus mean over class b; with the state's game."""
    K = len(d.sids)
    ok = np.isfinite(x)
    sa = np.bincount(d.st[a & ok], x[a & ok], K)
    na = np.bincount(d.st[a & ok], minlength=K)
    sb = np.bincount(d.st[b & ok], x[b & ok], K)
    nb = np.bincount(d.st[b & ok], minlength=K)
    keep = (na > 0) & (nb > 0)
    return sa[keep] / na[keep] - sb[keep] / nb[keep], d.gs[keep]


def state_means(d: Data, x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Mean of x over class a in each state (nan where the state has none)."""
    K = len(d.sids)
    a = a & np.isfinite(x)
    n = np.bincount(d.st[a], minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(d.st[a], x[a], K) / n


def uniform_split(d: Data, shift: np.ndarray, pick: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-state split of the shift on useful non-goal steps: level = uniform part (mean shift of the state's other
    admissible actions, goal actions included) + specific part (the rest). ``pick`` limits the actions used. Returns
    level, uniform, specific and the state's game, for states that have both."""
    u = d.useful & (d.role != ROLES.index("GO"))
    lv, un = state_means(d, shift, u & pick), state_means(d, shift, ~d.useful & pick)
    k = np.isfinite(lv) & np.isfinite(un)
    return lv[k], un[k], (lv - un)[k], d.gs[k]


def rank_share(d: Data, L: np.ndarray, others: np.ndarray | None = None) -> np.ndarray:
    """Per state: the share of (useful non-goal step, other action) pairs in which the useful step scores higher (ties one
    half). ``others``: the second class, by default every action that is not useful. Unchanged by any shift common to
    all of a state's actions. nan where the state lacks one of the classes."""
    u = d.useful & (d.role != ROLES.index("GO"))
    others = ~d.useful if others is None else others
    K, A = len(d.sids), int(np.diff(d.ptr).max())
    col = np.arange(len(d.st)) - d.ptr[d.st]
    X, Y = np.full((K, A), np.nan), np.full((K, A), np.nan)
    X[d.st[u], col[u]] = L[u]
    Y[d.st[others], col[others]] = L[others]
    win, n = np.zeros(K), np.zeros(K)
    for j in range(A):  # one useful column against every other action of the state
        x = X[:, j:j + 1]
        ok = np.isfinite(x) & np.isfinite(Y)
        with np.errstate(invalid="ignore"):
            win += ((x > Y) * 1.0 + (x == Y) * 0.5).sum(1, where=ok)
        n += ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return win / n


def cluster(v: np.ndarray, g: np.ndarray, W: np.ndarray, margin: float | None) -> dict:
    """Mean over states, whole-game bootstrap (harm_causal's summarize)."""
    s = np.bincount(g, v, W.shape[1])
    n = np.bincount(g, minlength=W.shape[1]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (W @ s) / (W @ n)
    return {"n_states": int(len(v)), "n_games": int((n > 0).sum()), **H.summarize(float(v.mean()) if len(v) else math.nan, bs, margin)}


def sigmoid(x):
    return 0.5 * (1 + np.tanh(np.asarray(x, float) / 2))


def matched(d: Data, shift: np.ndarray, level: np.ndarray, a: np.ndarray, b: np.ndarray, W: np.ndarray) -> dict:
    """Class a minus class b at equal ``level``: within-state least squares of the shift on class and level, each state
    weighing the same, whole games resampled. Removes any shift that is a straight-line function of the level."""
    K = len(d.sids)
    m = (a | b) & np.isfinite(shift) & np.isfinite(level)
    na, nb = np.bincount(d.st[m & a], minlength=K), np.bincount(d.st[m & b], minlength=K)
    m &= ((na > 0) & (nb > 0))[d.st]
    if not m.any():
        return {"n_states": 0, "estimate": math.nan}
    st, g = d.st[m], d.gs[d.st[m]]
    n = np.bincount(st, minlength=K).astype(float)
    dm = lambda x: x - (np.bincount(st, x, K) / np.maximum(n, 1))[st]
    c, x, y, w = dm(a[m].astype(float)), dm(level[m]), dm(shift[m]), 1 / n[st]
    S = np.stack([np.bincount(g, w * p * q, W.shape[1]) for p, q in ((c, c), (c, x), (x, x), (c, y), (x, y))])

    def beta(v):
        cc, cx, xx, cy, xy = v
        with np.errstate(invalid="ignore", divide="ignore"):
            return (cy * xx - xy * cx) / (cc * xx - cx * cx)

    return {"n_states": int((n > 0).sum()), **H.summarize(float(beta(S.sum(1))), beta(S @ W.T), MARGIN_NATS)}


def clear(r: dict, sign: float) -> bool:
    """The 95% interval excludes zero on the side of ``sign``."""
    return "ci95" in r and (r["ci95"][0] > 0 if sign > 0 else r["ci95"][1] < 0)


def survives(r: dict, full: float) -> bool:
    """A matched contrast supports the name of the unmatched one: same sign with a 95% interval excluding zero, and at
    least half its size (so that a trivial remainder does not carry the name)."""
    return clear(r, full) and abs(r["estimate"]) >= 0.5 * abs(full)


def nats_reading(r: dict) -> tuple[str, str]:
    """(category, words) for a shift in nats. Never "negligible": 0.3 nats can cost 5 points of acceptance (section 4)."""
    if "ci90" not in r or r["n_states"] < MIN_STATES:
        return "not assessable", "not assessable (too few states)"
    lo, hi = r["ci90"]
    if r.get("p_holm", r["p"]) <= 0.05:
        cat = "rise" if r["estimate"] > 0 else "drop"
        size = "beyond 0.5 nats" if lo > MARGIN_NATS or hi < -MARGIN_NATS else (
            "below 0.5 nats" if -MARGIN_NATS <= lo and hi <= MARGIN_NATS else "size against 0.5 nats not settled")
        return cat, f"{cat}, {size}"
    return ("none", "no shift detected, inside 0.5 nats") if -MARGIN_NATS <= lo and hi <= MARGIN_NATS else (
        "not determined", "not determined")


def points_reading(r: dict, margin: float) -> tuple[str, str]:
    """(category, words) for a change of a share. Only an effect beyond the margin is a loss or a gain."""
    if "ci90" not in r or r["n_states"] < MIN_STATES:
        return "not assessable", "not assessable (too few states)"
    lo, hi = r["ci90"]
    sig = r.get("p_holm", r["p"]) <= 0.05
    if sig and (hi < -margin or lo > margin):
        return ("loss", "loss beyond 5 points") if hi < 0 else ("gain", "gain beyond 5 points")
    if -margin <= lo and hi <= margin:
        return "inside", "inside 5 points"
    if sig:
        return ("loss, size open", "a loss, not shown to exceed 5 points") if r["estimate"] < 0 else (
            "gain, size open", "a gain, not shown to exceed 5 points")
    return "not determined", "not determined"


def roles_block(d: Data, aware: np.ndarray, blind: np.ndarray, W: np.ndarray, no_swap: np.ndarray | None = None) -> dict:
    """Primary family: S1, R1, R2, R3 on newly scored actions. The unmatched contrasts are the tests; which words they
    may carry depends on the matched versions (same verb, same score level). ``no_swap``: states without a swap object."""
    shift, dp = aware - blind, sigmoid(aware) - sigmoid(blind)
    mid = (aware + blind) / 2
    new = ~d.arch
    out = {"primary": {}, "secondary": {}}
    res = {}
    for pick, name in ((new, "new"), (np.ones(len(shift), bool), "all")):
        lv, un, sp, g = uniform_split(d, shift, pick)
        res[name] = {"level": cluster(lv, g, W, MARGIN_NATS), "uniform_part": cluster(un, g, W, MARGIN_NATS),
                     "specific_part": cluster(sp, g, W, MARGIN_NATS)}
    lv, _un, _sp, g = uniform_split(d, dp, new)
    out["primary"]["S1_shift_on_useful_steps"] = {
        **res["new"]["level"], "uniform_part": res["new"]["uniform_part"], "specific_part": res["new"]["specific_part"],
        "probability_scale": cluster(lv, g, W, None), "with_archived_actions": res["all"]["level"]}
    for k, (a, b) in masks(d).items():
        r = cluster(*within(d, shift, a & new, b & new), W, MARGIN_NATS)
        r["probability_scale"] = cluster(*within(d, dp, a & new, b & new), W, None)
        r["with_archived_actions"] = cluster(*within(d, shift, a, b), W, MARGIN_NATS)
        r["matched_on_blind_score"] = matched(d, shift, blind, a & new, b & new, W)
        r["matched_on_mean_score"] = matched(d, shift, mid, a & new, b & new, W)
        if not k.startswith("R3"):
            r["within_go_to"] = cluster(*within(d, shift, a & new & d.goto, b & new & d.goto), W, MARGIN_NATS)
        out["primary"][k] = r
    P = out["primary"]
    fit = [k for k, r in P.items() if r["n_states"] >= MIN_STATES]
    for k, q in zip(fit, H.holm([P[k]["p"] for k in fit])):
        P[k]["p_holm"] = q
    for k, r in P.items():
        r["category"], r["reading"] = nats_reading(r)
        if k.startswith("S1") or r["category"] not in ("drop", "rise"):
            continue
        sg = r["estimate"]
        lev = survives(r["matched_on_blind_score"], sg) and survives(r["matched_on_mean_score"], sg)
        verb = survives(r["within_go_to"], sg) if "within_go_to" in r else True
        r["survives_level_matching"], r["survives_verb_matching"] = lev, verb
        name = {"R1": "useful steps", "R2": "information gathering", "R3": "goal actions of no use"}[k[:2]]
        r["may_be_called"] = f"a shift on {name} as such" if lev and verb else "a shift on this set of actions; " + " and ".join(
            ([] if lev else ["how high the blind score is"]) + ([] if verb else ["the verb"])) + " may explain it"
    go = d.role == ROLES.index("GO")
    lev = {"useful_steps": ~go & d.useful, "other_steps": ~go & ~d.useful, "goal_actions_useful": go & d.useful,
           "goal_actions_of_no_use": go & (d.gain <= 1e-9), "go_to_actions": d.goto, "not_go_to_actions": ~d.goto,
           "hindsight_useful_steps": ~go & (d.reg == 0), **{f"role_{r}": d.role == i for i, r in enumerate(ROLES)}}
    for k, m in lev.items():
        m = m & np.isfinite(shift)
        if not m.any():
            continue
        out["secondary"][k] = {"n_actions": int(m.sum()), "shift": cluster(shift[m], d.gs[d.st[m]], W, MARGIN_NATS),
                               "probability_shift": cluster(dp[m], d.gs[d.st[m]], W, None),
                               "mean_p_blind": float(sigmoid(blind[m]).mean()), "mean_p_aware": float(sigmoid(aware[m]).mean())}
    hs = ~go & (d.reg == 0)
    out["secondary"]["R1_with_hindsight_usefulness"] = cluster(*within(d, shift, hs, ~go & ~hs), W, MARGIN_NATS)
    u = ~go & d.useful
    v = state_means(d, shift, u & new)
    groups = {f"room_{r}": d.rooms[d.gs] == r for r in sorted(set(d.rooms)) if r}
    groups.update(search=d.search, after_found=~d.search)
    if no_swap is not None:
        groups["states_without_swap_object"] = no_swap
    out["S1_by_group"] = {k: cluster(v[q], d.gs[q], W, MARGIN_NATS) for k, m in groups.items()
                          for q in [m & np.isfinite(v)] if q.any()}
    return out


# ------------------------------------------------------------------------------------------------ planners


def class_shifts(d: Data, shift: np.ndarray) -> np.ndarray:
    """Per action: the mean shift of its role in the games of the other fold."""
    fold = np.array([H.fold_of(g) for g in d.games])[d.gs[d.st]]
    out = np.zeros(len(shift))
    for f in (0, 1):
        for r in range(len(ROLES)):
            src = (fold != f) & (d.role == r) & np.isfinite(shift)
            out[(fold == f) & (d.role == r)] = shift[src].mean() if src.any() else 0.0
    return out


def choose_expected_cost(d: Data, L: np.ndarray) -> np.ndarray:
    """Per state the admissible action of least expected cost 1 + p E[V(after)] + (1 - p) V(now), that is, of largest
    p x gain (a missing score counts as p = 0); ties by the fixed hash order."""
    v = np.where(np.isfinite(L), sigmoid(L), 0.0) * d.gain
    return _argmax(d, v)


def choose_veto(d: Data, L: np.ndarray, tau: float) -> np.ndarray:
    """The accepted action (L > tau) of largest gain; if none is accepted, the highest-scored action."""
    acc = np.isfinite(L) & (L > tau)
    anyacc = np.maximum.reduceat(acc.astype(int), d.ptr[:-1])[d.st] > 0
    return _argmax(d, np.where(anyacc, np.where(acc, d.gain, -1e9), np.where(np.isfinite(L), L, -1e9)))


def choose_highest(d: Data, L: np.ndarray) -> np.ndarray:
    return _argmax(d, np.where(np.isfinite(L), L, -1e9))


def _argmax(d: Data, v: np.ndarray) -> np.ndarray:
    """Per state the index of the largest v, ties by the largest (distinct) tie-break value."""
    c = np.where(v == np.maximum.reduceat(v, d.ptr[:-1])[d.st], d.tie, -1.0)
    ix = np.flatnonzero(c == np.maximum.reduceat(c, d.ptr[:-1])[d.st])
    if len(ix) != len(d.sids):
        raise ValueError("tie-break values are not distinct within a state")
    return ix


def regret_per_game(d: Data, pick: np.ndarray, hindsight: bool = False) -> np.ndarray:
    r = d.reg[pick] if hindsight else (d.best - d.gain)[pick]
    return np.bincount(d.gs, r, len(d.games))


def predictors(d: Data, aware: np.ndarray, blind: np.ndarray) -> dict[str, np.ndarray]:
    sh = class_shifts(d, aware - blind)
    go = d.role == ROLES.index("GO")
    big = float(np.nanmedian(np.abs(blind)))
    out = {"ordinary": aware, "neutral": blind, "selectively_corrected": np.where(go, aware, blind),
           "oracle": np.full(len(blind), big)}
    for lam in DOSES[1:]:
        out[f"injected_{lam}"] = blind + lam * sh
        out[f"oracle_injected_{lam}"] = big + lam * sh
    return out


def sham(d: Data, blind: np.ndarray, sh: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same shifts handed to the state's actions in random order: the same values, hence the same uniform part and the
    same spread, with no tie to what the action is."""
    o = np.lexsort((rng.random(len(sh)), d.st))
    ref = np.argsort(d.st, kind="stable")
    p = np.empty(len(sh))
    p[ref] = sh[o]
    return blind + p


def planner_block(d: Data, aware: np.ndarray, blind: np.ndarray, tau: float, only: tuple = (), n_sham: int = N_SHAM) -> dict:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d.games), size=(B, len(d.games)))
    P = predictors(d, aware, blind)
    sh = class_shifts(d, aware - blind)
    rules = {"expected_cost": lambda L: choose_expected_cost(d, L), "veto_common": lambda L: choose_veto(d, L, tau),
             "veto_logodds0": lambda L: choose_veto(d, L, 0.0), "highest_score": lambda L: choose_highest(d, L)}
    if only:
        rules = {k: rules[k] for k in only}
    out = {}
    bm = lambda x: H.summarize(float(x.mean()), x[idx].mean(axis=1), MARGIN_ACTIONS)
    lam = np.array(DOSES)
    lc = (lam - lam.mean()) / ((lam - lam.mean()) ** 2).sum()
    for name, f in rules.items():
        res, hind = {}, {}
        for k, L in P.items():
            pk = f(L)
            res[k], hind[k] = regret_per_game(d, pk), regret_per_game(d, pk, True)
        res["injected_0.0"], res["oracle_injected_0.0"] = res["neutral"], res["oracle"]
        rs = np.random.default_rng(SEED + 1)
        res["sham_injected_1.0"] = np.mean([regret_per_game(d, f(sham(d, blind, sh, rs))) for _ in range(n_sham)], axis=0)
        own = np.nan_to_num(aware - blind)
        res["sham_ordinary"] = np.mean([regret_per_game(d, f(sham(d, blind, own, rs))) for _ in range(n_sham)], axis=0)
        pa, pb = f(aware), f(blind)
        blk = {"regret_per_episode": {k: float(v.mean()) for k, v in res.items()},
               "hindsight_regret_per_episode": {k: float(v.mean()) for k, v in hind.items()},
               "changed_decisions_per_episode": float((pa != pb).sum() / len(d.games)),
               "P1_ordinary_minus_neutral": bm(res["ordinary"] - res["neutral"]),
               "P1b_ordinary_minus_sham": bm(res["ordinary"] - res["sham_ordinary"]),
               "P2_injected_minus_sham": bm(res["injected_1.0"] - res["sham_injected_1.0"]),
               "P3_corrected_minus_ordinary": bm(res["selectively_corrected"] - res["ordinary"]),
               "injection_slope": bm(np.stack([res[f"injected_{x}"] for x in DOSES], 1) @ lc),
               "oracle_injection_slope": bm(np.stack([res[f"oracle_injected_{x}"] for x in DOSES], 1) @ lc),
               "neutral_minus_oracle": bm(res["neutral"] - res["oracle"]),
               "hindsight_ordinary_minus_neutral": bm(hind["ordinary"] - hind["neutral"])}
        out[name] = blk
    return out


def decision_block(d: Data, aware: np.ndarray, blind: np.ndarray, tau: float, W: np.ndarray) -> dict:
    """The decision family on complete action sets: D1 ranking against every other action, DG ranking against goal actions
    of no use (both blind to a uniform drop), D2 acceptance at the archived threshold (which feels it)."""
    go = d.role == ROLES.index("GO")
    u = d.useful & ~go
    out = {}
    for name, oth in (("D1_ranking", None), ("DG_ranking_against_useless_goal_actions", go & (d.gain <= 1e-9))):
        ra, rb = rank_share(d, aware, oth), rank_share(d, blind, oth)
        k = np.isfinite(ra) & np.isfinite(rb)
        out[name] = {**cluster((ra - rb)[k], d.gs[k], W, MARGIN_RANK), "blind": float(rb[k].mean()), "aware": float(ra[k].mean()),
                     "by_room": {r: float((ra - rb)[k & (d.rooms[d.gs] == r)].mean()) for r in sorted(set(d.rooms[d.gs[k]])) if r}}
    sh = aware - blind
    uni = np.nan_to_num(state_means(d, sh, ~d.useful))[d.st]  # S1's uniform part: the state's other actions
    acc = {"blind": blind > tau, "aware": aware > tau, "blind_plus_uniform": blind + uni > tau}
    sm = {n: state_means(d, np.where(np.isfinite(sh), v.astype(float), np.nan), u) for n, v in acc.items()}
    k = np.isfinite(sm["blind"])
    f = lambda a, b: cluster((sm[a] - sm[b])[k], d.gs[k], W, MARGIN_VETO)
    out["D2_veto"] = {**f("aware", "blind"), "uniform_part": f("blind_plus_uniform", "blind"),
                      "specific_part": f("aware", "blind_plus_uniform"),
                      "accepted": {n: float(v[k].mean()) for n, v in sm.items()}, "threshold": tau,
                      "by_room": {r: float((sm["aware"] - sm["blind"])[k & (d.rooms[d.gs] == r)].mean())
                                  for r in sorted(set(d.rooms[d.gs[k]])) if r}}
    a = state_means(d, np.where(np.isfinite(sh), (aware > 0).astype(float) - (blind > 0), np.nan), u)
    kk = np.isfinite(a)
    out["D2_veto_logodds0"] = cluster(a[kk], d.gs[kk], W, MARGIN_VETO)
    fam = ("D1_ranking", "DG_ranking_against_useless_goal_actions", "D2_veto")
    fit = [x for x in fam if out[x]["n_states"] >= MIN_STATES]
    for x, q in zip(fit, H.holm([out[x]["p"] for x in fit])):
        out[x]["p_holm"] = q
    for x in fam:
        out[x]["category"], out[x]["reading"] = points_reading(out[x], MARGIN_VETO)
    return out


# ------------------------------------------------------------------------------------------------ readings, made by code

S1_WORDS = {
    "drop": "The task line lowers the predicted success of useful steps",
    "rise": "The task line raises the predicted success of useful steps, so the suppression account fails for this model",
    "none": "No shift on useful steps was detected and it is inside 0.5 nats",
    "not determined": "The shift on useful steps is not determined",
    "not assessable": "The shift on useful steps is not assessable"}
VETO_WORDS = {
    "loss": "a verifier with the fixed threshold refuses more of them (beyond 5 points)",
    "gain": "a verifier with the fixed threshold accepts more of them (beyond 5 points)",
    "inside": "acceptance at the fixed threshold changes by less than 5 points, which is not read as harm",
    "loss, size open": "a verifier with the fixed threshold refuses more of them, but not shown to be by 5 points (score noise alone can give about 3)",
    "gain, size open": "a verifier with the fixed threshold accepts more of them, but not shown to be by 5 points (score noise alone can give about 3)",
    "not determined": "the change in acceptance at the fixed threshold is not determined",
    "not assessable": "acceptance at the fixed threshold is not assessable"}
RANK_WORDS = {
    "loss": "a planner that ranks actions would put useful steps lower {}",
    "gain": "a planner that ranks actions would put useful steps higher {}",
    "inside": "the ranking {} changes by less than 5 points",
    "loss, size open": "useful steps rank lower {}, but not shown to be by 5 points (score noise alone can give about 3)",
    "gain, size open": "useful steps rank higher {}, but not shown to be by 5 points (score noise alone can give about 3)",
    "not determined": "the change in ranking {} is not determined",
    "not assessable": "the ranking {} is not assessable"}


def main_row(s1: str, d2: str, d1: str, dg: str) -> str:
    """The reading of section 5: one sentence per column, defined for every combination of categories."""
    return (f"{S1_WORDS[s1]}; {VETO_WORDS[d2]}; {RANK_WORDS[d1].format('against the average other action')}; "
            f"{RANK_WORDS[dg].format('against goal actions of no use')}.")


def role_words(r: dict, what: str) -> str:
    """What R1 or R2 may be called (review findings 4 and 5)."""
    c = r["category"]
    if c in ("drop", "rise"):
        v = "lowered" if c == "drop" else "raised"
        if r["survives_level_matching"] and r["survives_verb_matching"]:
            return f"The line singles out {what}: {v} relative to the comparison actions, also within \"go to\" and at equal score level."
        why = " and ".join(([] if r["survives_level_matching"] else ["the level of the blind score"])
                           + ([] if r["survives_verb_matching"] else ["the verb"]))
        return f"The set holding {what} is {v} relative to the comparison actions, but {why} may explain it; no claim about {what}."
    return f"No effect specific to {what} is claimed ({r['reading']})."


def goal_tilt(r3: dict, t3: dict | None) -> str:
    """When R3 may be called a goal tilt (review finding 4)."""
    if r3["category"] != "rise":
        return f"No goal tilt is claimed (R3: {r3['reading']})."
    if t3 is not None and t3.get("category") == "rise":
        return "Goal actions of no use rise against useful steps when their object is named (T3): a goal tilt."
    if r3["survives_level_matching"]:
        return "Goal actions of no use rise against useful steps at equal score level: a goal tilt."
    return "Goal actions of no use rise against useful steps, but a shift that depends on the blind score may explain it."


def source_row(total: dict, t1: dict, t2: dict, diff: dict) -> tuple[str, str]:
    """Section 12: which line lowers useful steps. (row, words); defined for every combination. A source is named if its
    part is a Holm-significant drop, the other part is inside 0.5 nats, and the two parts differ (95%)."""
    f = lambda r: f"{r['estimate']:+.2f}"
    sizes = f" (any task {f(t1)}, this object {f(t2)} nats)"
    if "not assessable" in (t1["category"], t2["category"]):
        return "not assessable", "The source is not assessable" + sizes
    inside = lambda r: -MARGIN_NATS <= r["ci90"][0] and r["ci90"][1] <= MARGIN_NATS
    d1, d2 = t1["category"] == "drop", t2["category"] == "drop"
    if d1 and inside(t2) and diff["ci95"][1] < 0:
        return "any task", "Stating a task lowers useful steps, whichever object it names" + sizes
    if d2 and inside(t1) and diff["ci95"][0] > 0:
        return "this object", "Naming this object lowers useful steps" + sizes
    if d1 and d2:
        return "both", "Both stating a task and naming this object lower useful steps" + sizes
    if d1 or d2:
        o = t2 if d1 else t1
        first = "Stating a task" if d1 else "Naming this object"
        if o["category"] == "rise":
            return "opposite", first + " lowers useful steps and the other part raises them" + sizes
        return "one shown, other open", first + " lowers useful steps; the other part is not settled" + sizes
    if total["category"] == "drop":
        return "not determined", "Useful steps drop, but neither part is shown to" + sizes
    return "nothing to attribute", "No drop on these states to attribute" + sizes


def attribution_block(d: Data, aware: np.ndarray, blind: np.ndarray, swapped: np.ndarray, use: np.ndarray, tau: float,
                      swap_seen: np.ndarray | None = None) -> dict:
    """HCX_design.md section 12: each shift split, action by action, into (swapped - blind), what a task line of the same
    form naming another object does, and (aware - swapped), what naming this object adds. ``use`` marks the actions that
    count: states with a swapped score, without the actions that name the swap object. ``swap_seen``: per state, whether
    the history already shows the swap object (the matched version keeps states where both or neither were seen)."""
    W = H.boot_weights(d.games, B, SEED)
    ok = use & np.isfinite(aware) & np.isfinite(blind) & np.isfinite(swapped)
    ms = masks(d)
    u = ms["R1_useful_steps_minus_other_steps"][0]
    r3 = "R3_goal_actions_of_no_use_minus_useful_steps"
    parts = {"total": aware - blind, "any_task_part": swapped - blind, "this_object_part": aware - swapped,
             "any_task_minus_this_object": 2 * swapped - blind - aware}

    def split(sel):
        o = {"level_useful_steps": {}, "contrasts": {}}
        for k, x in parts.items():
            x = np.where(ok, x, np.nan)
            v = state_means(d, x, u & sel)
            q = np.isfinite(v)
            o["level_useful_steps"][k] = cluster(v[q], d.gs[q], W, MARGIN_NATS) if q.any() else {"n_states": 0}
            for c, (a, b) in ms.items():
                v2, g2 = within(d, x, a & sel, b & sel)
                o["contrasts"].setdefault(c, {})[k] = cluster(v2, g2, W, MARGIN_NATS) if len(v2) else {"n_states": 0}
        return o

    new = ok & ~d.arch
    out = {"actions_used_new": int(new.sum()), **split(new), "decisions": {}}
    fam = {"T1_any_task_on_useful_steps": out["level_useful_steps"]["any_task_part"],
           "T2_this_object_on_useful_steps": out["level_useful_steps"]["this_object_part"],
           "T3_this_object_on_goal_actions_minus_useful_steps": out["contrasts"][r3]["this_object_part"]}
    fit = [k for k, r in fam.items() if r["n_states"] >= MIN_STATES]
    for k, p in zip(fit, H.holm([fam[k]["p"] for k in fit])):
        fam[k]["p_holm"] = p
    tot = out["level_useful_steps"]["total"]
    for r in [*fam.values(), tot]:
        r["category"], r["reading"] = nats_reading(r)
    out["family"] = fam
    t = list(fam.values())
    out["source"], out["source_words"] = source_row(tot, t[0], t[1], out["level_useful_steps"]["any_task_minus_this_object"])
    if swap_seen is not None:
        m = split(new & (swap_seen == ~d.search)[d.st])
        out["matched_on_seen"] = {"T1": m["level_useful_steps"]["any_task_part"], "T2": m["level_useful_steps"]["this_object_part"],
                                  "T3": m["contrasts"][r3]["this_object_part"]}
    L = {k: np.where(ok, v, np.nan) for k, v in (("aware", aware), ("blind", blind), ("swapped", swapped))}
    rk = {k: rank_share(d, v) for k, v in L.items()}
    ac = {k: state_means(d, np.where(np.isfinite(v), (v > tau).astype(float), np.nan), u) for k, v in L.items()}
    for name, m, margin in (("ranking", rk, MARGIN_RANK), ("veto", ac, MARGIN_VETO)):
        for a, b in (("swapped", "blind"), ("aware", "swapped"), ("aware", "blind")):
            x = m[a] - m[b]
            q = np.isfinite(x)
            out["decisions"][f"{name}_{a}_minus_{b}"] = cluster(x[q], d.gs[q], W, margin)
    return out


def analyse(d: Data, aware: np.ndarray, blind: np.ndarray, tau: float, only: tuple = (), n_sham: int = N_SHAM,
            no_swap: np.ndarray | None = None) -> dict:
    """The main analysis. Decisions and planners use only states whose every admissible action has both scores."""
    W = H.boot_weights(d.games, B, SEED)
    fin = np.isfinite(aware) & np.isfinite(blind)
    full = np.bincount(d.st[~fin], minlength=len(d.sids)) == 0
    dc, m = subset(d, full)
    out = {"roles": roles_block(d, aware, blind, W, no_swap),
           "states": {"all": len(d.sids), "with_complete_scores": int(full.sum())},
           "decisions": decision_block(dc, aware[m], blind[m], tau, W),
           "planners": planner_block(dc, aware[m], blind[m], tau, only, n_sham)}
    P, D = out["roles"]["primary"], out["decisions"]
    out["reading"] = {"main": main_row(P["S1_shift_on_useful_steps"]["category"], D["D2_veto"]["category"], D["D1_ranking"]["category"],
                                       D["DG_ranking_against_useless_goal_actions"]["category"]),
                      "useful_steps": role_words(P["R1_useful_steps_minus_other_steps"], "useful steps"),
                      "information_gathering": role_words(P["R2_information_gathering_minus_other_intermediates"],
                                                          "information gathering"),
                      "goal_tilt": goal_tilt(P["R3_goal_actions_of_no_use_minus_useful_steps"], None)}
    return out
