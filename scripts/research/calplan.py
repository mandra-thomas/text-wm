"""EXPLORATORY. Practical corrections of a prompted world model's probabilities and the planner's regret, on CL2's goal-free gate scores.
Plan fixed before any cross-validated result: notes/research/CALPLAN_plan_2026-12-15.md (method names are defined there).

    python -m scripts.research.calplan ARCHIVE MODEL OUT.json [--extras]      (ARCHIVE holds CL2/runs/r1/gate/MODEL with DONE.json)

A state's correction is fitted on other states only. Regret: return units, against the exact optimum."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.cl.run import read_jsonl
from wf.research.cl2 import config as K, gate as G, outcomes as OC, planner as PL, run as R, world as WO

GP = WO.presence(K.GEN, "goal")
OPT = WO.Optimal(GP, K.C_FAIL, K.C_INFO)
NB, RIDGE, TINY, FOLDS, INNER, REPEATS, DRAWS, SEED = WO.NB, 0.1, 1e-3, 10, 5, 5, 40, 20261216
TK, SE, LK = (WO.KIND_SLICE[k] for k in WO.KINDS)
KIND = np.array([0] * 6 + [1] * 6 + [2] * 6 + [0])
NCLS = 18
CLASS_NAMES = ["take: failed before", "take: known locked", "take: seen elsewhere", "take: seen here", "take: looked, not seen", "take: not looked",
               "take: seen here, unlocked", "take: looked, not seen, unlocked", "take: not looked, unlocked", "look: seen here", "look: seen elsewhere",
               "look: looked, not seen", "look: not looked", "lock: known locked", "lock: known unlocked", "lock: take failed before", "lock: unknown",
               "final: not carrying"]
LM = ("temperature", "frozen", "isotonic", "frozen+rules", "open+rules", "isotonic+rules", "situation", "situation_slopes", "situation+rules", "structure",
      "frozen|avg_cal", "frozen|avg_res", "frozen|risk", "situation+rules|avg_res", "situation+rules|risk")
NOLM = ("open+rules|noLM", "situation|noLM", "situation+rules|noLM", "structure|noLM")
CURVE = ("frozen", "isotonic", "open+rules", "situation+rules", "structure") + NOLM[:1] + NOLM[2:]
PRIMARY, REF, KEY = "situation+rules", "frozen", "situation+rules|noLM"
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -40, 40)))  # noqa: E731
lg = lambda p, c=1e-6: np.log(np.clip(p, c, 1 - c)) - np.log1p(-np.clip(p, c, 1 - c))  # noqa: E731


# ------------------------------------------------------------------------------------------------ what the transcript shows

def classes(st) -> np.ndarray:
    """(E,18|19) situation code (index into CLASS_NAMES); reads only the observed history."""
    here, else_ = st.s > 0, st.s.sum(1, keepdims=True) - st.s > 0
    un, lo = st.lock == WO.UNLOCKED, st.lock == WO.LOCKED
    base = np.where(here, 3, np.where(st.n > 0, 4, 5)) + 3 * un
    take = np.where(st.failed, 0, np.where(lo, 1, np.where(else_, 2, base)))
    look = np.where(here, 9, np.where(else_, 10, np.where(st.n > 0, 11, 12)))
    lock = np.where(lo, 13, np.where(un, 14, np.where(st.failed, 15, 16)))
    return np.concatenate([take, look, lock] + ([np.full((len(st.t), 1), 17)] if st.final else []), 1)


DET = np.isin(np.arange(NCLS), [0, 1, 2, 10, 13, 14, 17])                 # answers that the stated rules settle
DET_VALUE = np.where(np.arange(NCLS) == 13, 1.0, 0.0)


def cap_sum(p: np.ndarray, free: np.ndarray, cap: float) -> np.ndarray:
    """Bernoulli information projection of p onto {sum over free entries <= cap}: one common log-odds shift per row."""
    x, lo, hi = lg(p), np.zeros(len(p)), np.full(len(p), 40.0)
    tot = lambda m: np.where(free, sig(x - m[:, None]), 0).sum(1)  # noqa: E731
    need = np.where(free, p, 0).sum(1) > cap
    for _ in range(50):
        mid = (lo + hi) / 2
        big = tot(mid) > cap
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    return np.where(free & need[:, None], sig(x - hi[:, None]), p)


def rules(P: np.ndarray, st, cl: np.ndarray) -> np.ndarray:
    P = np.where(DET[cl], DET_VALUE[cl], P)
    unseen = (st.s.sum(1) == 0)[:, None]
    for sl, cap in ((TK, GP), (SE, GP * 0.7)):
        P[:, sl] = cap_sum(P[:, sl], unseen & ~DET[cl[:, sl]], cap)
    return P


def structure(P: np.ndarray, st, cl: np.ndarray) -> np.ndarray:
    """One location probability per box; P: predictions after `open` calibration. Locks keep P's value unless known."""
    P = np.where(DET[cl], DET_VALUE[cl], P)
    T, S, L = P[:, TK], P[:, SE], P[:, LK]
    u = np.where(DET[cl[:, TK]], 0.0, 1 - L)                          # chance that a take works if the object is there
    use = u > 1e-9

    def grad(q):                                                      # d/dq of the two cross-entropies
        g = -S / q + 0.7 * (1 - S) / (1 - 0.7 * q)
        return g + np.where(use, -T / q + u * (1 - T) / np.maximum(1 - u * q, 1e-9), 0)

    def solve(mu):
        lo, hi = np.full(T.shape, 1e-9), np.full(T.shape, 1 - 1e-9)
        for _ in range(40):
            m = (lo + hi) / 2
            up = grad(m) + mu[:, None] < 0
            lo, hi = np.where(up, m, lo), np.where(up, hi, m)
        return (lo + hi) / 2
    q = solve(np.zeros(len(T)))
    if (over := q.sum(1) > GP).any():
        a, b = np.zeros(len(T)), np.full(len(T), 1e4)
        for _ in range(45):
            m = (a + b) / 2
            big = solve(m).sum(1) > GP
            a, b = np.where(big, m, a), np.where(big, b, m)
        q = np.where(over[:, None], solve(b), q)
    q = np.where((st.s.sum(1) > 0)[:, None], (st.s > 0).astype(float), q)
    out = P.copy()
    out[:, TK], out[:, SE] = q * u, 0.7 * q
    return out


# ------------------------------------------------------------------------------------------------ fitting

def logistic(X, y, w, pen, it=60):
    """Penalised soft-label logistic regression (Newton with step halving)."""
    th = np.zeros(X.shape[1])
    f = lambda t: float((w * (np.logaddexp(0, X @ t) - y * (X @ t))).sum() + 0.5 * (pen * t * t).sum())  # noqa: E731
    cur = f(th)
    for _ in range(it):
        p = sig(X @ th)
        g = X.T @ (w * (p - y)) + pen * th
        H = (X * (w * p * (1 - p))[:, None]).T @ X + np.diag(pen)
        d, s = np.linalg.lstsq(H, g, rcond=None)[0], 1.0
        while (new := f(th - s * d)) > cur + 1e-12 and s > 1e-6:
            s /= 2
        th, done, cur = th - s * d, cur - new < 1e-10, new
        if done:
            break
    return th


def pav(x, y, w):
    """Weighted isotonic regression; returns knots for np.interp."""
    o = np.argsort(x, kind="stable")
    B = []
    for xi, yi, wi in zip(x[o], y[o], w[o]):
        B.append([yi, wi, xi, xi])
        while len(B) > 1 and B[-2][0] >= B[-1][0]:
            b = B.pop(); a = B[-1]  # noqa: E702
            a[0], a[1], a[3] = (a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], b[3]
    return np.array([v for b in B for v in (b[2], b[3])]), np.array([v for b in B for v in (b[0], b[0])])


class Maps:
    """base in raw, temperature, frozen, open, isotonic, isotonic_open, situation, situation_slopes; lm=False drops every slope."""

    def __init__(self, base, D, lm=True):
        self.base, self.lm = base, lm
        L, cl, Y, W = D["L"], D["cl"], D["Y"], D["W"].astype(float).copy()
        kd = np.broadcast_to(KIND[:L.shape[1]], L.shape)
        if not base.startswith("situation"):
            W[:, WO.NQ:] = 0                                         # as in the gate: the final step is not a calibration question
        if base in ("open", "isotonic_open"):
            W[DET[cl]] = 0
        if base == "raw":
            return
        if base == "temperature":
            m = W > 0
            self.th = logistic(L[m][:, None] / 5, Y[m], W[m], np.array([TINY]))[0] / 5
            return
        self.p = {}
        for k in range(3):
            m = (kd == k) & (W > 0)
            x, y, w, c = L[m], Y[m], W[m], cl[m]
            if base.startswith("isotonic"):
                self.p[k] = pav(x, y, w) if len(x) else (np.zeros(1), np.full(1, .5))
                continue
            mu, sd = (x.mean(), x.std() + 1e-6) if len(x) else (0.0, 1.0)
            X, pen = self.design(x, c, mu, sd)
            self.p[k] = (logistic(X, y, w, pen) if len(x) else np.zeros(X.shape[1]), mu, sd)

    def design(self, x, c, mu, sd):
        z = (x - mu) / sd
        cols, pen = [np.ones_like(z)], [TINY]
        if self.lm:
            cols.append(z); pen.append(TINY)  # noqa: E702
        X = np.stack(cols, 1)
        if self.base.startswith("situation"):
            one = np.eye(NCLS)[c]
            X, pen = np.concatenate([X, one], 1), pen + [RIDGE] * NCLS
            if self.base == "situation_slopes":
                X, pen = np.concatenate([X, one * z[:, None]], 1), pen + [RIDGE] * NCLS
        return X, np.array(pen)

    def logodds(self, L, cl):
        if self.base == "raw":
            return L.copy()
        if self.base == "temperature":
            return L * self.th
        out = np.empty(L.shape)
        for k in range(3):
            m = np.broadcast_to(KIND[:L.shape[1]] == k, L.shape)
            if self.base.startswith("isotonic"):
                out[m] = lg(np.interp(L[m], *self.p[k]))
            else:
                th, mu, sd = self.p[k]
                out[m] = self.design(L[m], cl[m], mu, sd)[0] @ th
        return out


BASE = {"frozen+rules": "frozen", "open+rules": "open", "isotonic+rules": "isotonic_open", "situation+rules": "situation", "structure": "open"}


class Method:
    """D: calibration rows {L, cl, Y labels, W 0/1 labelled, st}. Nothing else reaches a fitted correction."""

    def __init__(self, name, D, rng=None):
        core, _, self.mode = name.partition("|")
        lm, self.mode = self.mode != "noLM", "" if self.mode == "noLM" else self.mode
        self.core = core
        self.maps = [Maps(BASE.get(core, core), D, lm)]
        if self.mode == "avg_cal":
            n = len(D["L"])
            for _ in range(DRAWS):
                i = rng.integers(0, n, n)
                self.maps.append(Maps(BASE.get(core, core), {k: D[k][i] for k in ("L", "cl", "Y", "W")}, lm))
        if self.mode in ("avg_res", "risk"):
            x, ok = self.maps[0].logodds(D["L"], D["cl"]), D["W"] > 0
            ok = ok & (np.arange(x.shape[1]) < WO.NQ) & (~DET[D["cl"]] if core.endswith("+rules") else True)
            self.res = [(lg(D["Y"], .02) - np.clip(x, lg(.02), lg(.98)))[ok & (KIND[:x.shape[1]] == k)] for k in range(3)]
            self.rng = rng

    def finish(self, P, st, cl):
        return rules(P, st, cl) if self.core.endswith("+rules") else structure(P, st, cl) if self.core == "structure" else P

    def probs(self, L, st, cl):
        return self.finish(sig(self.maps[0].logodds(L, cl)), st, cl)

    def act(self, L, st, cl):
        if not self.mode:
            return PL.decide(self.probs(L, st, cl), st.t, st.k, K.C_FAIL, K.C_INFO)
        if self.mode == "avg_cal":
            Ps = [self.finish(sig(m.logodds(L, cl)), st, cl) for m in self.maps[1:]]
        else:
            x, kd = self.maps[0].logodds(L, cl), KIND[:L.shape[1]]
            Ps = []
            for _ in range(DRAWS):
                e = np.stack([self.rng.choice(self.res[k], len(L)) for k in kd], 1)
                Ps.append(self.finish(sig(x + e), st, cl))
        V = np.stack([PL.action_values(P, st.t, st.k, K.C_FAIL, K.C_INFO) for P in Ps])
        fin = np.isfinite(V[0])
        V = np.where(fin, V, 0)
        v = np.where(fin, V.mean(0) - (V.std(0) if self.mode == "risk" else 0), -np.inf)
        return np.argmax(v >= v.max(1, keepdims=True) - PL.TIE, 1)


def simple_rule(st) -> np.ndarray:
    out = np.zeros(len(st.t), int)
    for e in range(len(out)):
        t, b = st.t[e], int(st.s[e].argmax())
        if st.k[e] <= 0 or t <= 0:
            continue
        if st.s[e].any():
            if not st.failed[e, b] and st.lock[e, b] != WO.LOCKED:
                out[e] = 13 + b if st.lock[e, b] == WO.UNK and t >= 2 else 1 + b
        elif t >= 2:
            n = np.where((st.lock[e] == WO.LOCKED) | st.failed[e], 99, st.n[e])
            out[e] = 7 + int(n.argmin()) if n.min() < 99 else 0
    return out


# ------------------------------------------------------------------------------------------------ data

def load(root: Path, model: str) -> dict:
    d = root / "CL2/runs/r1/gate" / model
    if not (d / "DONE.json").exists():
        raise SystemExit(f"{d}: gate scores not complete")
    recs, units, out = {r["uid"]: r for r in read_jsonl(d / "scores.jsonl")}, R.units_of("gate"), {}
    for comp, fams in K.COMPONENTS.items():
        us = [u for u in units if u.comp == comp]
        assert all(recs[u.uid]["spec"] == R.spec_sha(u.spec) for u in us)
        assert all(set(v) == {"neutral"} for u in us for v in recs[u.uid]["scores"].values()), "only goal-free scores may be read"
        st = R.gate_state([u.spec for u in us], comp == "two")
        out[comp] = {"st": st, "cl": classes(st), "ex": WO.exact_preds(st, GP), "Q": OPT.q(st), "i": np.array([u.i for u in us]), "fams": fams,
                     "L": {f: np.array([R.handover_scores(recs[u.uid], u, f, "neutral")[0] for u in us], float) for f in fams}}
    return out


def outcomes(C: dict, rng) -> np.ndarray:
    """One joint yes/no outcome per state from the exact posterior: where the object is, which boxes are locked, one look each."""
    st, E = C["st"], len(C["st"].t)
    q = WO.belief(st, GP)
    loc = (rng.random((E, 1)) > np.cumsum(q, 1)).sum(1)[:, None] == np.arange(NB)      # all False: not in the house
    lp = np.where(st.lock == WO.UNK, 0.2, st.lock == WO.LOCKED)
    locked = (rng.random((E, NB)) < lp) | (loc & st.failed & (st.lock == WO.UNK))
    Y = [loc & ~locked & ~st.failed, loc & (rng.random((E, NB)) < 0.7), locked] + ([np.zeros((E, 1), bool)] if st.final else [])
    return np.concatenate(Y, 1).astype(float)


def labels(C, regime, rng):
    Y = C["ex"].copy() if regime == "exact" else outcomes(C, rng)
    W = np.ones(Y.shape)
    if regime == "one_outcome":
        W = np.eye(Y.shape[1])[rng.integers(0, Y.shape[1], len(Y))]
    return Y, W


def rows(C, ix, Y, W, fams=None):
    fams = fams or C["fams"]
    c = lambda a: np.concatenate([a[ix]] * len(fams))  # noqa: E731
    return {"L": np.concatenate([C["L"][f][ix] for f in fams]), "cl": c(C["cl"]), "Y": c(Y), "W": c(W)}


def folds(i, n, rng):
    """Balanced over history length (i mod 6)."""
    out = np.empty(len(i), int)
    for k, s in enumerate(range(6)):
        ix = rng.permutation(np.where(i % 6 == s)[0])
        out[ix] = (np.arange(len(ix)) + k) % n
    return out


def reg(Q, a):
    return Q.max(1) - Q[np.arange(len(a)), a]


def outer(C: dict, rep: int, names=LM + NOLM + ("raw",), nested=True, regime="exact", size=None, rescale=None) -> dict:
    """One partition. {(method, family): regret per state}, cross-fitted P of two methods, choices of the nested rule."""
    rng = np.random.default_rng([SEED, rep, {"exact": 0, "binary": 1, "one_outcome": 2}[regime], size or 0])
    E, fam, fo = len(C["i"]), C["fams"], folds(C["i"], FOLDS, rng)
    Y, W = labels(C, regime, rng)
    out = {(m, f): np.empty(E) for m in names + (("nested",) if nested else ()) for f in fam}
    P = {(m, f): np.empty(C["ex"].shape) for m in (REF, PRIMARY, KEY) if m in names for f in fam}
    pick = []
    for k in range(FOLDS):
        tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
        if size and size < len(tr):
            tr = rng.choice(tr, size, replace=False)
        D, ste = rows(C, tr, Y, W), C["st"].take(te)
        for m in names:
            M = Method(m, D, np.random.default_rng([SEED, rep, k, 1]))
            for f in fam:
                out[m, f][te] = reg(C["Q"][te], M.act(C["L"][f][te], ste, C["cl"][te]))
                if (m, f) in P:
                    P[m, f][te] = M.probs(C["L"][f][te], ste, C["cl"][te])
        if nested:
            ch = select(C, tr, Y, W, rng)
            for f in fam:
                M = Method(ch[f], D, np.random.default_rng([SEED, rep, k, 2]))
                out["nested", f][te] = reg(C["Q"][te], M.act(C["L"][f][te], ste, C["cl"][te]))
                pick.append((f, ch[f]))
    return {"regret": out, "P": P, "pick": pick}


def select(C, tr, Y, W, rng) -> dict:
    """Inner split of the calibration states only: the method with the lowest regret, per family."""
    fo, tot = folds(C["i"][tr], INNER, rng), {}
    for k in range(INNER):
        a, b = tr[fo != k], tr[fo == k]
        D, stb = rows(C, a, Y, W), C["st"].take(b)
        for m in LM:
            M = Method(m, D, np.random.default_rng([SEED, k, 3]))
            for f in C["fams"]:
                tot[f, m] = tot.get((f, m), 0) + reg(C["Q"][b], M.act(C["L"][f][b], stb, C["cl"][b])).sum()
    return {f: min(LM, key=lambda m: (round(tot[f, m], 9), LM.index(m))) for f in C["fams"]}


# ------------------------------------------------------------------------------------------------ summaries

def fixed(C) -> dict:
    st = C["st"]
    dec = lambda P: reg(C["Q"], PL.decide(P, st.t, st.k, K.C_FAIL, K.C_INFO))  # noqa: E731
    return {"history_blind": dec(WO.exact_preds(G.blind_state(st), GP)), "exact": dec(C["ex"]), "simple_rule": reg(C["Q"], simple_rule(st)), "quit": reg(C["Q"], np.zeros(len(st.t), int))}


class Boot:
    def __init__(self, n, B=10000):
        self.w = np.random.default_rng(K.BOOT_SEED).multinomial(n, np.full(n, 1 / n), B) / n

    def mean(self, r):
        return {"mean": float(r.mean()), "ci95": ci(self.w @ r)}

    def share(self, r, blind):
        return {"regret": float(r.mean()), "share": float(1 - r.mean() / blind.mean()), "share_ci95": ci(1 - (self.w @ r) / (self.w @ blind))}

    def diff(self, r, ref):
        d = self.w @ (r - ref)
        p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))
        return {"diff": float((r - ref).mean()), "ci95": ci(d), "p": float(p)}


def ci(x):
    return [float(v) for v in np.quantile(x, [.025, .975])]


def holm(ds: list):
    run = 0.0
    for r, d in enumerate(sorted(ds, key=lambda d: d["p"])):
        run = max(run, min(1.0, d["p"] * (len(ds) - r)))
        d["p_holm"] = run


def errors(P, ex) -> dict:
    """Distance to the exact probabilities, per question kind (18 questions)."""
    q = np.clip(P, 1e-4, 1 - 1e-4)
    h = lambda a, b: -(a * np.log(np.clip(b, 1e-12, 1)) + (1 - a) * np.log(np.clip(1 - b, 1e-12, 1)))  # noqa: E731
    return {k: {"mean_abs": float(np.abs(P - ex)[:, s].mean()), "excess_xent": float((h(ex, q) - h(ex, ex))[:, s].mean())} for k, s in WO.KIND_SLICE.items()}


def play(specs, policy) -> dict:
    """outcomes.play for a policy that returns actions: policy(state, episode indices, step) -> actions."""
    E, st = len(specs), WO.start(specs, K.H, K.KT)
    live, looks, acc = np.ones(E, bool), [{} for _ in specs], []
    for step in range(K.H):
        ix = np.where(live)[0]
        if not len(ix):
            break
        sub = st.take(ix)
        a, w = policy(sub, ix, step), np.zeros(len(ix), bool)
        for j, e in enumerate(ix):
            if a[j] == 0:
                live[e] = False
                continue
            act = WO.action_tuple(int(a[j]), specs[e].task)
            o = WO.observe(specs[e], act, looks[e])
            WO.update(st, e, act, o, specs[e].task)
            st.t[e] -= 1
            if act[0] == "take":
                st.k[e] -= 1
                w[j] = bool(o)
            live[e] = not w[j] and st.t[e] > 0 and st.k[e] > 0
        acc.append((ix, np.full(len(ix), step), sub, a, w))
    ep, step, S, A, won = zip(*acc)
    return OC.aggregate(np.concatenate(ep), np.concatenate(step), OC.concat(list(S)), np.concatenate(A), np.concatenate(won), E, OPT)


def draw_scores(st, cl, C, donors, u_state, u_q, joint, exclude=None) -> np.ndarray:
    """Raw scores for new states, drawn from real held-out ones. Each question takes the score of a donor question of the same situation whose
    exact probability is among the 8 closest; with `joint`, all questions of a state first try one common donor state (same sighting status,
    closest number of steps left)."""
    ex, L0, c0, e0 = WO.exact_preds(st, GP), C["L"]["house"][donors], C["cl"][donors], C["ex"][donors]
    out, seen0, t0 = np.empty(cl.shape), C["st"].s[donors].sum(1) > 0, C["st"].t[donors]
    for e in range(len(cl)):
        bad = np.zeros(len(donors), bool) if exclude is None else donors == exclude[e]
        if joint:
            cand = np.where(~bad & (seen0 == (st.s[e].sum() > 0)))[0]
            cand = cand[np.argsort(np.abs(t0[cand] - st.t[e]), kind="stable")[:12]]
            d = cand[int(u_state[e] * len(cand))]
        for q in range(cl.shape[1]):
            sl = WO.KIND_SLICE[WO.KINDS[KIND[q]]]
            if joint and (h := np.where(c0[d, sl] == cl[e, q])[0]).size:
                g = np.abs(e0[d, sl][h] - ex[e, q])
                h = h[g <= g.min() + 1e-9]
                out[e, q] = L0[d, sl][h[int(u_q[e, q] * len(h))]]
                continue
            r, b = np.where((c0[:, sl] == cl[e, q]) & ~bad[:, None])
            if not len(r):
                r, b = np.where(~bad[:, None] & np.ones((1, NB), bool))        # a situation no donor had: any question of the kind
            o = np.argsort(np.abs(e0[:, sl][r, b] - ex[e, q]), kind="stable")[:8]
            j = o[int(u_q[e, q] * len(o))]
            out[e, q] = L0[:, sl][r[j], b[j]]
    return out


def within_situation(C, f) -> dict:
    """Rank correlation of the model's raw score with the exact probability among questions of the same situation (where the exact value varies):
    what the model knows beyond the situation. Intervals resample states."""
    from scipy.stats import spearmanr
    rng, out, E = np.random.default_rng(SEED), {}, len(C["i"])
    for c in (4, 5, 11, 12):
        rho = lambda ix: spearmanr(C["L"][f][ix][m := C["cl"][ix] == c], C["ex"][ix][m])[0]  # noqa: E731, B023
        out[CLASS_NAMES[c]] = {"n": int((C["cl"] == c).sum()), "exact_sd": float(C["ex"][C["cl"] == c].std()), "rho": float(rho(np.arange(E))),
                               "ci95": ci([rho(rng.integers(0, E, E)) for _ in range(500)])}
    return out


def simulate(C, n=600) -> dict:
    """New layouts. Maps from one half of the gate states, scores drawn from the other half; both ways, half of the episodes each."""
    specs, half = WO.make_specs(K.env(), 99120702, n), np.array([R.is_fit(i) for i in C["i"]])
    names = ("frozen", "open+rules", "situation+rules", "structure", "open+rules|noLM", "situation+rules|noLM", "structure|noLM")
    Y, W = labels(C, "exact", None)
    res = {"n_episodes": n, "check_first_decision_share_on_gate_states": {}, "episodes": {}}
    blind = fixed(C)["history_blind"]
    for joint in (True, False):
        lab = "joint" if joint else "independent"
        chk = {m: [] for m in names}
        for h in (True, False):
            tr, te = np.where(half == h)[0], np.where(half != h)[0]
            D, ste = rows(C, tr, Y, W), C["st"].take(te)
            for m in names[:4]:
                M, rr = Method(m, D), []
                for s in range(10):
                    g = np.random.default_rng([SEED, s, 7])
                    X = draw_scores(ste, C["cl"][te], C, te, g.random(len(te)), g.random((len(te), 18)), joint, exclude=te)
                    rr.append(reg(C["Q"][te], M.act(X, ste, C["cl"][te])).mean())
                chk[m].append((np.mean(rr), reg(C["Q"][te], M.act(C["L"]["house"][te], ste, C["cl"][te])).mean(), blind[te].mean()))
        res["check_first_decision_share_on_gate_states"][lab] = {m: {"drawn": float(1 - np.sum([x[0] for x in v]) / np.sum([x[2] for x in v])),
                                                                     "real": float(1 - np.sum([x[1] for x in v]) / np.sum([x[2] for x in v]))} for m, v in chk.items() if v}
    ref = {"history_blind": play(specs, lambda s, i, t: PL.decide(WO.exact_preds(G.blind_state(s), GP), s.t, s.k, K.C_FAIL, K.C_INFO)),
           "exact": play(specs, lambda s, i, t: PL.decide(WO.exact_preds(s, GP), s.t, s.k, K.C_FAIL, K.C_INFO)), "simple_rule": play(specs, lambda s, i, t: simple_rule(s))}
    bt, b = Boot(n), ref["history_blind"]["regret"]
    runs = dict(ref)
    for lab in ("joint", "independent"):
        for m in names if lab == "joint" else names[:4]:
            g = np.random.default_rng([SEED, 11])
            us, uq, side = g.random(n), g.random((n, 18)), np.arange(n) % 2 == 0         # an episode keeps its random numbers: persistent errors
            Ms = {h: Method(m, rows(C, np.where(half == h)[0], Y, W)) for h in (True, False)}

            def pol(s, ix, step):
                a, cl = np.zeros(len(ix), int), classes(s)
                for h in (True, False):
                    j = np.where(side[ix] == h)[0]
                    if len(j):
                        sj, d = s.take(j), np.where(half != h)[0]
                        X = np.zeros((len(j), 18)) if m.endswith("noLM") else draw_scores(sj, cl[j], C, d, us[ix[j]], uq[ix[j]], lab == "joint")
                        a[j] = Ms[h].act(X, sj, cl[j])
                return a
            runs[m if m.endswith("noLM") else f"{m} ({lab} draws)"] = play(specs, pol)
    for m, v in runs.items():
        res["episodes"][m] = {**bt.share(v["regret"], b), "first_decision_regret": float(v["regret_first"].mean()), **{k: float(v[k].mean()) for k in ("success", "ret", "failed", "steps")}}
    res["paired"] = {f"{a} - {c}": bt.diff(runs[a]["regret"], runs[c]["regret"]) for a, c in (
        ("situation+rules (joint draws)", "frozen (joint draws)"), ("situation+rules (joint draws)", KEY), ("open+rules (joint draws)", "open+rules|noLM"),
        ("structure (joint draws)", "structure|noLM"))}
    return res


def curve_job(a):
    C, rep, regime, size = a
    r = outer(C, rep, CURVE, False, regime, size)["regret"]
    return regime, size, {k: v for k, v in r.items()}


def full_job(a):
    return outer(*a)


def main(root: Path, model: str, out: Path) -> dict:
    data = load(root, model)
    gate = json.loads((root / "CL2/runs/r1/gates" / f"{model}.json").read_text()) if (root / "CL2/runs/r1/gates" / f"{model}.json").exists() else None
    res = {"status": "exploratory", "model": model, "plan": "notes/research/CALPLAN_plan_2026-12-15.md", "families": {}, "class_names": CLASS_NAMES}
    every, sizes = [], (10, 20, 40, 80, 160, None)
    with ProcessPoolExecutor(8) as ex:
        for comp, C in data.items():
            n, st = len(C["i"]), C["st"]
            bt, fx = Boot(n), fixed(C)
            full = list(ex.map(full_job, [(C, r) for r in range(REPEATS)]))
            cur: dict = {}
            for regime, size, r in ex.map(curve_job, [(C, r, g, s) for g in ("exact", "binary", "one_outcome") for s in sizes for r in range(10)]):
                for (m, f), v in r.items():
                    cur.setdefault((f, regime, size or "all"), {}).setdefault(m, []).append(v)
            half = np.array([R.is_fit(i) for i in C["i"]])
            Y, W = labels(C, "exact", None)
            for f in C["fams"]:
                o = {"n_states": n, "reference": {k: bt.share(v, fx["history_blind"]) for k, v in fx.items()}}
                M = Method(REF, rows(C, np.where(half)[0], Y, W))
                j = np.where(~half)[0]
                s = 1 - reg(C["Q"][j], M.act(C["L"][f][j], st.take(j), C["cl"][j])).mean() / fx["history_blind"][j].mean()
                o["gate_split_share"] = {"here": float(s), "recorded": gate and gate["components"][comp]["families"][f]["criteria"]["decision_share"]["value"]}
                rg = {m: np.mean([x["regret"][m, f] for x in full], 0) for m in ("raw",) + LM + ("nested",) + NOLM}
                o["methods"] = {}
                for m, r in rg.items():
                    e = {**bt.share(r, fx["history_blind"]), "spread_over_partitions": [float(g([x["regret"][m, f].mean() for x in full])) for g in (min, max)]}
                    if m != REF:
                        e["minus_frozen"] = bt.diff(r, rg[REF]); every.append(e["minus_frozen"])  # noqa: E702
                    o["methods"][m] = e
                o["simple_rule_minus_frozen"] = bt.diff(fx["simple_rule"], rg[REF]); every.append(o["simple_rule_minus_frozen"])  # noqa: E702
                o["model_minus_noLM"] = {m: bt.diff(rg[m], rg[m + "|noLM"]) for m in ("open+rules", "situation", "situation+rules", "structure")}
                o["frozen_minus_simple_rule"] = bt.diff(rg[REF], fx["simple_rule"])
                o["best_vs_exact"] = {m: bt.mean(rg[m] - fx["exact"]) for m in (REF, PRIMARY, "structure", "nested")}
                o["nested_choices"] = {m: int(sum(x["pick"].count((f, m)) for x in full)) for m in LM}
                pr = full[0]["P"]
                o["errors_against_exact"] = {m: errors(pr[m, f], C["ex"]) for m in (REF, PRIMARY, KEY)}
                dec = lambda P: reg(C["Q"], PL.decide(P, st.t, st.k, K.C_FAIL, K.C_INFO))  # noqa: E731
                o["oracle_substitution"] = {}
                for m in (REF, PRIMARY):
                    for lab, ks in (("none", ()), ("takes", (TK,)), ("looks", (SE,)), ("locks", (LK,)), ("takes+looks", (TK, SE)), ("final step", (slice(18, 19),)), ("takes+looks+locks", (TK, SE, LK))):
                        if lab == "final step" and not st.final:
                            continue
                        rr = []
                        for x in full:
                            P = x["P"][m, f].copy()
                            for sl in ks:
                                P[:, sl] = C["ex"][:, sl]
                            rr.append(dec(P))
                        o["oracle_substitution"][f"{m}: {lab}"] = bt.share(np.mean(rr, 0), fx["history_blind"])
                o["learning_curve"] = {f"{g}|{s}": {m: {**bt.share(np.mean(v, 0), fx["history_blind"])} for m, v in d.items()} | {
                    "situation+rules - frozen": bt.diff(np.mean(d[PRIMARY], 0), np.mean(d[REF], 0)), "situation+rules - noLM": bt.diff(np.mean(d[PRIMARY], 0), np.mean(d[KEY], 0))}
                    for (ff, g, s), d in cur.items() if ff == f}
                seen = st.s.sum(1) > 0
                o["by_history"] = {lab: {"n": int(m.sum()), **{k: float(v[m].mean()) for k, v in (("history_blind", fx["history_blind"]), ("simple_rule", fx["simple_rule"]), *((x, rg[x]) for x in (REF, "open+rules", "open+rules|noLM", PRIMARY, KEY, "structure")))}}
                                   for lab, m in (("object seen", seen), ("not seen", ~seen))}
                res["families"][f] = o
    for a, b in (("house", "two"), ("two", "house")):
        S, T = data[a], data[b]
        D = rows(S, np.arange(len(S["i"])), *labels(S, "exact", None))
        fb, bt = fixed(T)["history_blind"], Boot(len(T["i"]))
        for f in T["fams"]:
            res["families"][f]["transfer_from"] = {a: {m: bt.share(reg(T["Q"], Method(m, D).act(T["L"][f], T["st"], T["cl"])), fb) for m in CURVE}}
    holm(every)
    res["n_comparisons_to_frozen"] = len(every)
    res["primary"] = {"comparison": f"{PRIMARY} - {REF}, house, exact labels", **res["families"]["house"]["methods"][PRIMARY]["minus_frozen"]}
    k = res["families"]["house"]["model_minus_noLM"][PRIMARY]
    res["key_secondary"] = {"comparison": f"{PRIMARY} - {KEY}, house, exact labels", **k,
                            "reading": "the model adds" if k["ci95"][1] < 0 else "practically the same" if max(map(abs, k["ci95"])) <= 0.01 else "not determined"}
    extras(res, data)
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def extras(res, data):
    for C in data.values():
        for f in C["fams"]:
            res["families"][f]["score_vs_exact_within_situation"] = within_situation(C, f)
    res["simulated_loop"] = simulate(data["house"])


def show(res):
    fmt = lambda e: f"{e['regret']:.4f}  {100 * e['share']:5.0f}% [{100 * e['share_ci95'][0]:.0f}, {100 * e['share_ci95'][1]:.0f}]"  # noqa: E731
    d = lambda e: f"{e['diff']:+.4f} [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}] p={e['p']:.4f}" + (f" holm={e['p_holm']:.3f}" if "p_holm" in e else "")  # noqa: E731
    print("PRIMARY", res["primary"]); print("KEY", res["key_secondary"]); print("comparisons", res["n_comparisons_to_frozen"])  # noqa: E702
    for f, o in res["families"].items():
        print("\n=====", f, o["gate_split_share"])
        for k, e in o["reference"].items(): print(f"  {k:28s}", fmt(e))  # noqa: E701
        for k, e in o["methods"].items(): print(f"  {k:28s}", fmt(e), d(e["minus_frozen"]) if "minus_frozen" in e else "", [round(x, 4) for x in e["spread_over_partitions"]])  # noqa: E701
        for k, e in o["model_minus_noLM"].items(): print("   LM-noLM", k, d(e))  # noqa: E701
        print("   simple-frozen", d(o["simple_rule_minus_frozen"])); print("   picks", {k: v for k, v in o["nested_choices"].items() if v})  # noqa: E702
        print("   err", json.dumps(o["errors_against_exact"])); print("   hist", json.dumps(o["by_history"]))  # noqa: E702
        for k, e in o["oracle_substitution"].items(): print("   ORACLE", k, fmt(e))  # noqa: E701
        for k, e in o["transfer_from"].items(): print("   from", k, {m: round(100 * v["share"]) for m, v in e.items()})  # noqa: E701
        for k, e in o["learning_curve"].items(): print("   curve", k, {m: round(100 * v["share"]) for m, v in e.items() if "share" in v}, "vs frozen", d(e["situation+rules - frozen"]), "vs noLM", d(e["situation+rules - noLM"]))  # noqa: E701
    s = res["simulated_loop"]
    print("\nSIM check", json.dumps(s["check_first_decision_share_on_gate_states"]))
    for k, e in s["episodes"].items(): print(f"  {k:36s}", fmt(e), {x: round(e[x], 3) for x in ("first_decision_regret", "success", "ret", "failed")})  # noqa: E701
    for k, e in s["paired"].items(): print("  ", k, d(e))  # noqa: E701


if __name__ == "__main__":
    if sys.argv[4:] == ["--extras"]:                  # recompute only the last two parts of a finished file
        r = json.loads(Path(sys.argv[3]).read_text())
        extras(r, load(Path(sys.argv[1]), sys.argv[2]))
        Path(sys.argv[3]).write_text(json.dumps(r, indent=1) + "\n")
        show(r)
    else:
        show(main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))
