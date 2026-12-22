"""The value-of-information planner of W8c (wf.research.w8c.core) on a fixed lookahead tree, vectorised.

Configuration: three forced prefix steps, then H = 3 planner steps and a budget of K = 2 takes. Every root has the same
tree shape, so a predictor is three arrays per episode:

    R[18, 4]        outcome distribution of the 18 goal-relevant actions at the root
    C[42, 18, 4]    the same after each of the 42 non-terminal (action, outcome) pairs (a successful take ends the episode)
    G[42, 42, 6]    success probability of the six goal takes after each pair of pairs (the last step: only takes matter)

The action order is the planner's (six looks, six goal takes, six checks), outcomes are in W8c's order. Decisions are
W8c's (finite-horizon expectimax under the predictor, its tie rule); a test checks values and choices against W8c's code
and the policy value against DR3p's exact policy evaluation.

The policy value is exact: every outcome of every chosen action is weighted by its exact interventional probability.
Regret is decomposed without remainder by the performance-difference identity: the regret of a policy equals the sum over
the decisions it makes of (reach probability) x (optimal value at that node minus the optimal value of the chosen action).
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W
from wf.research.pbcor import exact as X
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C

L0, H, K = 3, 3, 2
NA, NC = 18, 42
TIE = C.TIE
KINDA = np.array(["look"] * 6 + ["take"] * 6 + ["check"] * 6)
# the 42 children, as (planner action index, outcome index): looks x 4, failed takes, checks x 2
CHILD = [(a, o) for a in range(6) for o in range(4)] + [(a, 1) for a in range(6, 12)] + \
        [(a, o) for a in range(12, 18) for o in (0, 1)]
CH_A = np.array([a for a, _ in CHILD]); CH_O = np.array([o for _, o in CHILD])
IS_TAKE_CHILD = (CH_A >= 6) & (CH_A < 12)
CIDX = -np.ones((NA, 4), dtype=int)
for _i, (_a, _o) in enumerate(CHILD):
    CIDX[_a, _o] = _i
VALID = np.array([[o < (4 if k == "look" else 2) for o in range(4)] for k in KINDA])
PRIO = np.array([C.priority(a) for a in C.planner_actions(0)])


def params(gen: str) -> PL.Params:
    return PL.Params(gen=gen, L0=L0, H=H, K=K, tau=0.5)


def roots(gen: str, seed: int, n: int) -> list:
    """[(goal, prefix history)] of n natural episodes (W8's generator)."""
    p = params(gen)
    out = []
    for i in range(n):
        s = PL.make_spec(p, seed, i)
        out.append((s.task, [(a, o) for a, o in s.prefix]))
    return out


# ------------------------------------------------------------------------------------------------ exact trees


def _aidx(goal: int) -> np.ndarray:
    return np.array([W.ACTION_INDEX[a] for a in C.planner_actions(goal)])


def choice_tree(task: int, goal: int, eps: float, know: W.Know, acts: np.ndarray) -> np.ndarray:
    return X.choice_rows(task, know, eps)[:, acts]                   # (49, 18)


class ExactTree:
    """Interventional masses and the privileged logger's factors on one root's tree, under one task line."""

    def __init__(self, gen: str, task: int, goal: int, hist: list, eps: float):
        acts = _aidx(goal)
        lik = X.lik_table()[0]                                       # the goal is never carried in the tree
        c0 = X.Context(gen, task, eps, hist)
        carried = c0.carried_idx()
        lik = X.lik_table()[carried]
        La = lik[acts]                                               # (18, 4, S)
        w0 = c0.w
        self.J0 = np.einsum("aos,s,sj->aoj", La, w0, X.ONEHOT, optimize=True)                      # (18,4,49)
        wc = w0[None] * La[CH_A, CH_O]                               # (42, S)
        # J1[c, a, o, j]
        LaS = La.reshape(NA * 4, -1)
        self.J1 = np.empty((NC, NA, 4, X.NJ))
        self.J2 = np.empty((NC, NC, X.NJ))
        Lc = La[CH_A, CH_O]                                          # (42, S)
        order = np.argsort(X.JOINT, kind="stable")
        cuts = np.searchsorted(X.JOINT[order], np.arange(X.NJ))
        for c in range(NC):
            z = (wc[c][None] * LaS)[:, order]
            self.J1[c] = np.add.reduceat(z, cuts, axis=1).reshape(NA, 4, X.NJ)
        # grandchildren: total mass per signature = J1 at the (action, outcome) of the second step
        self.J2 = self.J1[:, CH_A, CH_O]                             # (42, 42, 49)
        # the logger's factors: M (product of mu) and N (product of marginal propensities) at each node
        self.sig = X.JS[goal]
        r0 = choice_tree(task, goal, eps, c0.know, acts)             # (49, 18)
        self.F0 = c0.M[:, None] * r0
        self.N0 = c0.N[0] * self._marg(self.J0[0].sum(0), c0.M, r0)  # (18,) N including the query
        M1 = self.F0[:, CH_A].T                                      # (42, 49)
        N1 = self.N0[CH_A]
        self.F1 = np.empty((NC, NA, X.NJ)); self.N1 = np.empty((NC, NA))
        self.F2 = np.empty((NC, NC, 6, X.NJ)); self.N2 = np.empty((NC, NC, 6))
        self.len0 = len(hist)
        A18 = C.planner_actions(goal)
        OUT = [C.outcomes(a) for a in A18]
        cache: dict = {}

        def rows(kn):
            key = W._know_key(kn)
            if key not in cache:
                cache[key] = X.choice_rows(task, kn, eps)[:, acts]
            return cache[key]

        for c, (a, o) in enumerate(CHILD):
            kn = c0.know.copy(); kn.update(A18[a], OUT[a][o])
            r1 = rows(kn)
            mass = self.J1[c][0].sum(0)
            self.F1[c] = (M1[c][:, None] * r1).T
            self.N1[c] = N1[c] * self._marg(mass, M1[c], r1)
            for d, (a2, o2) in enumerate(CHILD):
                k2 = kn.copy(); k2.update(A18[a2], OUT[a2][o2])
                r2 = rows(k2)[:, 6:12]
                M2 = self.F1[c, a2]
                self.F2[c, d] = (M2[:, None] * r2).T
                self.N2[c, d] = self.N1[c, a2] * self._marg(self.J2[c, d], M2, r2)
        self.SUCC = np.array([(self.sig == b) for b in range(1, 7)], float)         # (6, 49)

    @staticmethod
    def _marg(mass, M, r):
        b = mass * M
        z = b.sum()
        return (b @ r) / z if z > 0 else np.zeros(r.shape[1])

    def masses(self, kind: tuple):
        """Outcome masses (unnormalised) on the tree for a learner that is a factor of the signature."""
        if kind[0] == "int":
            k0 = np.ones_like(self.F0.T); k1 = np.ones_like(self.F1); k2 = np.ones_like(self.F2)
        else:
            F0, F1, F2 = self.F0.T, self.F1, self.F2
            if kind[0] in ("obs", "joint"):
                k0, k1, k2 = F0, F1, F2
            elif kind[0] == "clip":
                with np.errstate(divide="ignore", invalid="ignore"):
                    k0 = np.minimum(self.N0[:, None], kind[1] * F0)           # M * min(N/M, c) = min(N, c M)
                    k1 = np.minimum(self.N1[..., None], kind[1] * F1)
                    k2 = np.minimum(self.N2[..., None], kind[1] * F2)
            elif kind[0] == "mix":
                t = 1.0 / W.N_ACTIONS
                s, L = kind[1], self.len0
                k0 = (1 - s) * F0 + s * t ** (L + 1)
                k1 = (1 - s) * F1 + s * t ** (L + 2)
                k2 = (1 - s) * F2 + s * t ** (L + 3)
            else:
                raise ValueError(kind)
        r = np.einsum("aoj,aj->ao", self.J0, k0)
        c = np.einsum("caoj,caj->cao", self.J1, k1)
        jj = self.J2[:, :, None, :] * k2                                     # (42,42,6,49)
        suc = np.einsum("cdbj,bj->cdb", jj, self.SUCC)
        tot = jj.sum(-1)
        return r, c, np.stack([suc, tot - suc], -1)


def line_learner(gen: str, goal: int, hist: list, eps: float, kinds: list) -> dict:
    """Predictors on the tree, under the goal's own line, for the learners that mix the three lines' data: ("rand", q)
    and ("cons", lam) of exact.learner."""
    m = [ExactTree(gen, g, goal, hist, eps).masses(("joint",)) for g in range(3)]
    out = {}
    for k in kinds:
        if k[0] == "rand":
            q = k[1]
            out[k] = normalise(tuple((1 - q) * m[goal][i] + q * (m[0][i] + m[1][i] + m[2][i]) / 3.0 for i in range(3)))
        else:
            res = []
            for i in range(3):
                J = np.stack([x[i] for x in m])                              # (3, ..., outcomes)
                flat = J.reshape(3, -1, J.shape[-1])
                f = np.zeros(flat.shape[1:])
                for n in range(flat.shape[1]):
                    if flat[:, n].sum() > 0:
                        f[n] = X.cons_solve(flat[:, n], k[1])[goal]
                res.append(f.reshape(J.shape[1:]))
            out[k] = normalise(tuple(res))
    return out


def normalise(m):
    r, c, g = m
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(VALID, r / r.sum(-1, keepdims=True), 0.0)
        Cc = np.where(VALID[None], c / c.sum(-1, keepdims=True), 0.0)
        G = g[..., 0] / g.sum(-1)
    return np.nan_to_num(R), np.nan_to_num(Cc), np.nan_to_num(G)


# ------------------------------------------------------------------------------------------------ expectimax


def expectimax(R, Cc, G):
    """(Q0[18], Q1[42, 18], Q2[42, 42, 6]) of the planner under a predictor, for arrays with any leading batch axes."""
    Q2 = G.copy()
    dead = IS_TAKE_CHILD[:, None] & IS_TAKE_CHILD[None, :]                   # two failed takes: no budget left
    V2 = np.where(dead, 0.0, Q2.max(-1))                                     # (..., 42, 42)
    Q1 = _backup(Cc, V2, IS_TAKE_CHILD)
    V1 = Q1.max(-1)                                                          # (..., 42)
    Q0 = _backup(R[..., None, :, :], V1[..., None, :], np.array([False]))[..., 0, :]
    return Q0, Q1, Q2


def _backup(P, V, last_take):
    """P (..., n, 18, 4), V (..., n, 42) -> Q (..., n, 18). last_take[n]: the node has one take left, so a failed take
    there ends the episode."""
    PV = np.zeros(P.shape)
    PV[..., CH_A, CH_O] = V
    Q = (P * PV).sum(-1)
    t = P[..., 6:12, 0]
    cont = P[..., 6:12, 1] * PV[..., 6:12, 1] * (~last_take)[:, None]
    Q[..., 6:12] = t + cont
    return Q


def choose(Q, prio):
    """Highest value; ties within TIE go to the fixed priority."""
    best = Q.max(-1, keepdims=True)
    return np.where(Q >= best - TIE, prio, 10_000).argmin(-1)


NODE_KINDS = ("settled", "premature", "wrong_box", "deferred", "wrong_info")


def evaluate(pred: tuple, ex: tuple, exQ: tuple, settled_kind=None) -> dict:
    """Exact value of the planner driven by `pred`, against the exact planner. pred, ex: (R, C, G) for one episode batch
    (leading axis E); exQ = expectimax(*ex). Returns per-episode arrays.

    regret            V* minus the value of the policy
    reg_<kind>        the part of the regret incurred at decisions of one kind; the kinds partition it:
       settled        takes a box whose exact success probability is 0 (a retry, a box reported locked, or an object
                      known to be elsewhere) although the node still has value
       premature      takes a box of uncertain success where every optimal action gathers information
       wrong_box      takes an uncertain box where another take is optimal
       deferred       gathers information where every optimal action is a take
       wrong_info     gathers information, but not with an action that is optimal, where one that gathers is optimal
                      (a needed look or check is passed over for another one); split without remainder into
         suppressed   ... where a check is among the optimal actions (a necessary intermediate step, the lock check,
                      passed over)
         misdirected  ... where no check is optimal (a look in the wrong box: under-gathering or misdirected search)
    reg_info          premature + wrong_info: the information-gathering regret of the primary test
    reg_pass_info     premature + wrong_info + the settled part at nodes whose optimal actions all gather information:
                      everything lost by not doing a needed information action
    n_info            expected number of looks and checks before the first take or the end
    n_settled         expected number of settled-failing takes while the node still has value
    first_take        1 if the first decision is a take"""
    Q0, Q1, Q2 = expectimax(*pred)
    q0, q1, q2 = exQ
    E = Q0.shape[0]
    e = np.arange(E)
    out = {f"reg_{k}": np.zeros(E) for k in NODE_KINDS}
    out.update({k: np.zeros(E) for k in ("reg_pass_info", "reg_suppressed", "reg_misdirected", "n_info", "n_settled",
                                          "n_retry")})

    def account(reach, qstar, a, takes_p):
        """reach (E, m); qstar (E, m, A); a (E, m); takes_p exact success of the chosen action if a take else nan"""
        v = qstar.max(-1)
        qa = np.take_along_axis(qstar, a[..., None], -1)[..., 0]
        loss = reach * np.maximum(v - qa, 0.0)
        live = v > 1e-9
        bad = loss > 1e-15
        opt = qstar >= v[..., None] - TIE
        if qstar.shape[-1] == 6:
            is_take = np.ones(a.shape, bool); opt_take = np.ones(a.shape, bool); opt_info = np.zeros(a.shape, bool)
            opt_check = np.zeros(a.shape, bool)
        else:
            is_take = (a >= 6) & (a < 12)
            opt_take = opt[..., 6:12].any(-1)
            opt_check = opt[..., 12:].any(-1)
            opt_info = opt[..., :6].any(-1) | opt_check
        settled = is_take & (takes_p <= 1e-12)
        kind = {"settled": settled, "premature": is_take & ~settled & ~opt_take, "wrong_box": is_take & ~settled & opt_take,
                "deferred": ~is_take & ~opt_info, "wrong_info": ~is_take & opt_info}
        for k, m in kind.items():
            out[f"reg_{k}"] += (loss * (m & bad)).sum(-1)
        out["reg_pass_info"] += (loss * (bad & ~opt_take & opt_info)).sum(-1)
        out["reg_suppressed"] += (loss * (kind["wrong_info"] & bad & opt_check)).sum(-1)
        out["reg_misdirected"] += (loss * (kind["wrong_info"] & bad & ~opt_check)).sum(-1)
        out["n_settled"] += (reach * (settled & live)).sum(-1)
        return is_take, settled

    a0 = choose(Q0, PRIO)                                                     # (E,)
    ex_R, ex_C, ex_G = ex
    tp = np.where((a0 >= 6) & (a0 < 12), ex_R[e, a0, 0], np.nan)
    t0, _ = account(np.ones((E, 1)), q0[:, None], a0[:, None], tp[:, None])
    out["first_take"] = t0[:, 0].astype(float)
    # children reached
    reach1 = np.where(a0[:, None] == CH_A[None], ex_R[e][:, CH_A, CH_O], 0.0)   # (E, 42)
    a1 = choose(Q1, PRIO)                                                     # (E, 42)
    g = np.arange(NC)
    tp1 = np.where((a1 >= 6) & (a1 < 12), ex_C[e[:, None], g[None], a1, 0], np.nan)
    qq1 = q1
    t1, _ = account(reach1, qq1, a1, tp1)
    info0 = (~t0[:, 0]).astype(float)
    out["n_info"] += info0
    out["n_info"] += info0 * (reach1 * ~t1).sum(-1)
    reach2 = np.where(a1[:, :, None] == CH_A[None, None], ex_C[:, :, CH_A, CH_O], 0.0) * reach1[:, :, None]   # (E,42,42)
    dead = (IS_TAKE_CHILD[:, None] & IS_TAKE_CHILD[None, :])[None]
    reach2 = np.where(dead, 0.0, reach2)
    a2 = choose(Q2, np.arange(6))
    tp2 = np.take_along_axis(ex_G, a2[..., None], -1)[..., 0]
    account(reach2.reshape(E, -1), q2.reshape(E, -1, 6), a2.reshape(E, -1), tp2.reshape(E, -1))
    out["regret"] = sum(out[f"reg_{k}"] for k in NODE_KINDS)
    out["reg_info"] = out["reg_premature"] + out["reg_wrong_info"]
    out["v_star"] = q0.max(-1)
    # direct value, as a check on the decomposition
    v2 = np.where(dead, 0.0, tp2)
    P1 = np.take_along_axis(ex_C, a1[..., None, None], 2)[:, :, 0]             # (E,42,4) outcomes of the chosen action
    cont = np.zeros((E, NC, 4))
    for o in range(4):
        ci = CIDX[a1, o]
        cont[..., o] = np.where(ci >= 0, np.take_along_axis(v2, np.maximum(ci, 0)[..., None], -1)[..., 0], 0.0)
    tk1 = (a1 >= 6) & (a1 < 12)
    cont[..., 0] = np.where(tk1, 1.0, cont[..., 0])
    v1 = (P1 * cont).sum(-1)
    c0 = np.zeros((E, 4))
    for o in range(4):
        ci = CIDX[a0, o]
        c0[:, o] = np.where(ci >= 0, v1[e, np.maximum(ci, 0)], 0.0)
    c0[:, 0] = np.where(t0[:, 0], 1.0, c0[:, 0])
    out["value"] = (ex_R[e, a0] * c0).sum(-1)
    del out["n_retry"]
    return out
