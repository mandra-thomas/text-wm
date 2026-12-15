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
MARGIN_RANK = 0.05  # change in the share of (useful, other) pairs ranked correctly
MARGIN_VETO = 0.05  # change in the share of useful steps accepted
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

    @property
    def useful(self):
        return self.gain >= self.best - TIE


def prepare(rows: list[dict]) -> Data:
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
                np.array([bool(a[5]) for a in A]), np.array([bool(r["search"]) for r in rows]), tie, keys)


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


def rank_share(d: Data, L: np.ndarray) -> np.ndarray:
    """Per state: the share of (useful non-goal step, other action) pairs in which the useful step scores higher (ties one
    half). Unchanged by any shift common to all of a state's actions. nan where the state lacks one of the classes."""
    u = d.useful & (d.role != ROLES.index("GO"))
    K, A = len(d.sids), int(np.diff(d.ptr).max())
    col = np.arange(len(d.st)) - d.ptr[d.st]
    X, Y = np.full((K, A), np.nan), np.full((K, A), np.nan)
    X[d.st[u], col[u]] = L[u]
    Y[d.st[~d.useful], col[~d.useful]] = L[~d.useful]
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


def roles_block(d: Data, aware: np.ndarray, blind: np.ndarray, W: np.ndarray) -> dict:
    shift, dp = aware - blind, sigmoid(aware) - sigmoid(blind)
    out = {"primary": {}, "secondary": {}}
    ps = {}
    # S1, the first primary: the level shift on useful non-goal steps, with its exact uniform / specific split
    res = {}
    for pick, name in ((~d.arch, "new"), (np.ones(len(shift), bool), "all")):
        lv, un, sp, g = uniform_split(d, shift, pick)
        res[name] = {"level": cluster(lv, g, W, MARGIN_NATS), "uniform_part": cluster(un, g, W, MARGIN_NATS),
                     "specific_part": cluster(sp, g, W, MARGIN_NATS)}
    lv, _un, _sp, g = uniform_split(d, dp, ~d.arch)
    s1 = {**res["new"]["level"], "uniform_part": res["new"]["uniform_part"], "specific_part": res["new"]["specific_part"],
          "probability_scale": cluster(lv, g, W, None), "complete_sets": res["all"]["level"],
          "complete_sets_split": {k: res["all"][k] for k in ("uniform_part", "specific_part")}}
    out["primary"]["S1_shift_on_useful_steps"] = s1
    if s1["n_states"] >= MIN_STATES:
        ps["S1_shift_on_useful_steps"] = s1["p"]
    for k, (a, b) in masks(d).items():
        new = ~d.arch
        r = cluster(*within(d, shift, a & new, b & new), W, MARGIN_NATS)
        r["probability_scale"] = cluster(*within(d, dp, a & new, b & new), W, None)
        r["complete_sets"] = cluster(*within(d, shift, a, b), W, MARGIN_NATS)
        out["primary"][k] = r
        if r["n_states"] >= MIN_STATES:
            ps[k] = r["p"]
    for k, p in zip(ps, H.holm(list(ps.values()))):
        out["primary"][k]["p_holm"] = p
    for k, r in out["primary"].items():
        r["reading"] = H.reading(r, MARGIN_NATS) if k in ps else "not assessable (too few states)"
        c = r["complete_sets"]
        r["same_sign_in_complete_sets"] = bool(r["estimate"] * c["estimate"] > 0) if c["n_states"] else None
    go = d.role == ROLES.index("GO")
    lev = {"useful_steps": ~go & d.useful, "other_steps": ~go & ~d.useful, "goal_actions_useful": go & d.useful,
           "goal_actions_of_no_use": go & (d.gain <= 1e-9),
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
    for name, s in (("search", d.search), ("after_found", ~d.search)):
        a, b = masks(d)["R1_useful_steps_minus_other_steps"]
        ph = s[d.st]
        if (a & ph).any():
            out["secondary"][f"R1_{name}"] = cluster(*within(d, shift, a & ph, b & ph), W, MARGIN_NATS)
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
    """D1 ranking (blind to a uniform drop) and D2 veto at the common threshold (which feels it), on complete sets."""
    ra, rb = rank_share(d, aware), rank_share(d, blind)
    k = np.isfinite(ra) & np.isfinite(rb)
    out = {"D1_ranking": {**cluster((ra - rb)[k], d.gs[k], W, MARGIN_RANK), "blind": float(rb[k].mean()),
                          "aware": float(ra[k].mean())}}
    u = d.useful & (d.role != ROLES.index("GO"))
    sh = aware - blind
    uni = state_means(d, sh, np.ones(len(sh), bool))[d.st]  # the state's mean shift over all its actions
    acc = {"blind": blind > tau, "aware": aware > tau, "blind_plus_uniform": blind + uni > tau}
    sm = {n: state_means(d, np.where(np.isfinite(sh), v.astype(float), np.nan), u) for n, v in acc.items()}
    k = np.isfinite(sm["blind"])
    f = lambda a, b: cluster((sm[a] - sm[b])[k], d.gs[k], W, MARGIN_VETO)
    out["D2_veto"] = {**f("aware", "blind"), "uniform_part": f("blind_plus_uniform", "blind"),
                      "specific_part": f("aware", "blind_plus_uniform"),
                      "accepted": {n: float(v[k].mean()) for n, v in sm.items()}, "threshold": tau}
    for n, t in (("D2_veto_logodds0", 0.0),):
        a = state_means(d, np.where(np.isfinite(sh), (aware > t).astype(float) - (blind > t), np.nan), u)
        kk = np.isfinite(a)
        out[n] = cluster(a[kk], d.gs[kk], W, MARGIN_VETO)
    return out


def attribution_block(d: Data, aware: np.ndarray, blind: np.ndarray, swapped: np.ndarray, use: np.ndarray, tau: float) -> dict:
    """HCX_design.md section 12: each shift split, action by action, into (swapped - blind), what a task line of the same
    form naming another object does, and (aware - swapped), what naming this object adds. ``use`` marks the actions that
    count: states with a swapped score, without the actions that name the swap object."""
    W = H.boot_weights(d.games, B, SEED)
    ok = use & np.isfinite(aware) & np.isfinite(blind) & np.isfinite(swapped)
    new = ok & ~d.arch
    parts = {"total": aware - blind, "any_task_part": swapped - blind, "this_object_part": aware - swapped}
    parts = {k: np.where(ok, v, np.nan) for k, v in parts.items()}
    ms = masks(d)
    u = ms["R1_useful_steps_minus_other_steps"][0]
    out = {"actions_used_new": int(new.sum()), "level_useful_steps": {}, "contrasts": {}, "decisions": {}}
    for k, x in parts.items():
        v = state_means(d, x, u & new)
        q = np.isfinite(v)
        out["level_useful_steps"][k] = cluster(v[q], d.gs[q], W, MARGIN_NATS)
        for c, (a, b) in ms.items():
            out["contrasts"].setdefault(c, {})[k] = cluster(*within(d, x, a & new, b & new), W, MARGIN_NATS)
    r3 = "R3_goal_actions_of_no_use_minus_useful_steps"
    fam = {"T1_any_task_on_useful_steps": out["level_useful_steps"]["any_task_part"],
           "T2_this_object_on_useful_steps": out["level_useful_steps"]["this_object_part"],
           "T3_this_object_on_goal_actions_minus_useful_steps": out["contrasts"][r3]["this_object_part"]}
    fit = [k for k, r in fam.items() if r["n_states"] >= MIN_STATES]
    for k, p in zip(fit, H.holm([fam[k]["p"] for k in fit])):
        fam[k]["p_holm"] = p
    for k, r in fam.items():
        r["reading"] = H.reading(r, MARGIN_NATS) if k in fit else "not assessable (too few states)"
    out["family"] = fam
    L = {"aware": np.where(ok, aware, np.nan), "blind": np.where(ok, blind, np.nan), "swapped": np.where(ok, swapped, np.nan)}
    rk = {k: rank_share(d, v) for k, v in L.items()}
    ac = {k: state_means(d, np.where(np.isfinite(v), (v > tau).astype(float), np.nan), u) for k, v in L.items()}
    for name, m, margin in (("ranking", rk, MARGIN_RANK), ("veto", ac, MARGIN_VETO)):
        for a, b in (("swapped", "blind"), ("aware", "swapped"), ("aware", "blind")):
            x = m[a] - m[b]
            q = np.isfinite(x)
            out["decisions"][f"{name}_{a}_minus_{b}"] = cluster(x[q], d.gs[q], W, margin)
    return out


def analyse(d: Data, aware: np.ndarray, blind: np.ndarray, tau: float, only: tuple = (), n_sham: int = N_SHAM) -> dict:
    W = H.boot_weights(d.games, B, SEED)
    out = {"roles": roles_block(d, aware, blind, W), "decisions": decision_block(d, aware, blind, tau, W)}
    out["planners"] = planner_block(d, aware, blind, tau, only, n_sham)
    # the decision family: ranking and veto (Holm over the two). Planner regret is secondary: the expected-cost planner
    # knows each action's value, so its regret is near zero whatever the scores (the power file shows it), and the veto
    # planner's regret rises with score noise alone, so it is read against its noise-matched sham.
    fam = {"D1_ranking": MARGIN_RANK, "D2_veto": MARGIN_VETO}
    for k, q in zip(fam, H.holm([out["decisions"][k]["p"] for k in fam])):
        r = out["decisions"][k]
        r["p_holm"] = q
        r["reading"] = H.reading(r, fam[k])
        # score noise alone gives small non-zero values here (hcx_power.json), so only an effect beyond the margin counts
        r["counts_as_decision_harm"] = bool(q <= 0.05 and r["ci90"][1] < -fam[k])
    return out
