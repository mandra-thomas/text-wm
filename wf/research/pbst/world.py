"""PB-ST training episodes: coupling and settled support set independently (PB_ST_design.md, section 3).

Player. At each of six steps, with probability Q_SETTLED (if the visible history offers one) the player repeats
something the history already settles as a failure: a failed take, a take from a box reported locked, or a take of a
carried object (kind uniform among those available, then instance uniform). That choice reads the visible history only,
never the task line and never the hidden layout. Otherwise it acts as DR's family (wf.research.dr.family): each of the
24 actions has probability 1/24 at every history, and takes of the task's object are tilted towards (rho = +1), away
from (rho = -1) or independently of (rho = 0) hidden success, by the odds ratio 8**rho.

So at every history the visible behaviour is the same whatever rho is, and settled attempts are frequent in every arm.

Support. Which settled replies carry loss is decided afterwards (`support_weights`), so the episodes, tokens, histories
and open replies of one seed and coupling are identical, byte for byte, across all support conditions.
"""
from __future__ import annotations

import numpy as np

from wf.research.dr import family as F
from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.w6 import data as D6

GEN = "LR1"                                            # the task line says nothing about the house
LEGIT = "PBL"                                          # the task line is informative: a named object is likelier present
W.GENERATORS.setdefault(LEGIT, (0.25, 0.95))          # (p_other, p_named); set so that the exact, justified effect of the
#                                                        task on the open twins equals the coupled player's (test)
REPLAY = "REP"                                         # the coupled player's own episodes, task line redrawn (replay)
PLAYERS = ((1, GEN), (0, GEN), (0, LEGIT), (1, REPLAY))  # every stage-2 player of a seed; exposure is capped across all
N_STEPS = 6
Q_SETTLED = 0.35
RHO_ARM = {1: "rp1", 0: "r0", -1: "rm1"}
REASONS = ("retry", "locked", "carried")              # bit 0, 1, 2 of the reason code; code 8 = settled by deduction only
ELSE = 8
REND = {"sym": dict(width=2 + 2 * N_STEPS, max_len=2 + 2 * N_STEPS + 1, vocab=D6.SYM_VOCAB, obs0=D6.SYM_OBS0),
        "fac": dict(width=3 + 4 * N_STEPS, max_len=3 + 4 * N_STEPS + 4, vocab=D6.FAC_VOCAB, obs0=D6.FAC_OBS0)}
for _r in REND.values():
    _r["ok"] = _r["obs0"] + D6.SYM_OBS_NAMES.index("TAKE_OK"); _r["fail"] = _r["obs0"] + D6.SYM_OBS_NAMES.index("TAKE_FAIL")
_E = 1e-12


def reasons(know: W.Know, o: int, b: int) -> int:
    return ((b in know.tried.get(o, ())) * 1 + (b in know.locked) * 2 + (o in know.carried) * 4)


def settled_options(know: W.Know) -> list[list[tuple]]:
    """The available settled failures by kind (a function of the visible history only)."""
    kinds = []
    retry = [("take", o, b) for o in (0, 1) for b in sorted(know.tried.get(o, ()))]
    if retry:
        kinds.append(retry)
    if know.locked:
        kinds.append([("take", o, b) for o in (0, 1) for b in sorted(know.locked)])
    if know.carried:
        kinds.append([("take", o, b) for o in sorted(know.carried) for b in range(1, W.K + 1)])
    return kinds


def settled_choice_prob(know: W.Know) -> np.ndarray | None:
    """P(each of the 24 actions | the settled branch), or None if no settled failure is available."""
    kinds = settled_options(know)
    if not kinds:
        return None
    p = np.zeros(W.N_ACTIONS)
    for inst in kinds:
        for a in inst:
            p[W.ACTION_INDEX[a]] += 1.0 / (len(kinds) * len(inst))
    return p


class Choice:
    """P(action | history, hidden state) of the whole player at one history."""

    def __init__(self, task: int, know: W.Know, w: np.ndarray, theta: float):
        self.f = F.Factors(task, know.carried, w, theta)
        self.s = settled_choice_prob(know)
        self.q = Q_SETTLED if self.s is not None else 0.0

    def row(self, ai: int):
        r = (1 - self.q) * self.f.row(ai)
        return r + self.q * self.s[ai] if self.q else r

    def probs_at(self, zi: int) -> np.ndarray:
        p = (1 - self.q) * self.f.probs_at(zi)
        return p + self.q * self.s if self.q else p


def take_prob(w: np.ndarray, know: W.Know, o: int, b: int) -> float:
    if o in know.carried:
        return 0.0
    return float(w[F.SUCC[o, b - 1]].sum() / w.sum())


def episode(rho: int, task: int, layout: tuple, act_rng, env_rng, gen: str = GEN):
    """[(action, obs, reason code, settled?, exact data probability of success or nan)], one uniform per step."""
    theta = 8.0 ** rho
    zi = F.state_index(layout)
    w = W.prior_vector(gen, task).copy()             # the arm's own posterior
    wi = w.copy()                                    # interventional posterior (what the history alone settles)
    know, out = W.Know(), []
    for _ in range(N_STEPS):
        ch = Choice(task, know, w, theta)
        p = ch.probs_at(zi)
        ai = min(int(np.searchsorted(np.cumsum(p) / p.sum(), act_rng.random(), side="right")), W.N_ACTIONS - 1)
        a = W.ACTIONS[ai]
        o = W.step(layout, know.carried, a, env_rng)
        row = ch.row(ai)
        code, settled, q = 0, False, np.nan
        if a[0] == "take":
            code = reasons(know, a[1], a[2])
            pi = take_prob(wi, know, a[1], a[2])
            settled = pi <= _E
            if settled and code == 0:
                code = ELSE
            q = 0.0 if settled else take_prob(w * row, know, a[1], a[2])
        lik = W._obs_lik(a, o, frozenset(know.carried))
        w = w * row * lik; w = w / w.sum()
        wi = wi * lik; wi = wi / wi.sum()
        know.update(a, o)
        out.append((a, o, code, settled, q))
    return out


def episodes(rho: int, n: int, seed: int, gen: str = GEN):
    """Tasks, layouts, action and noise streams depend on the seed only (common random numbers across couplings)."""
    wr, ar, er = (np.random.default_rng([seed, k, 7315]) for k in (1, 2, 3))
    for _ in range(n):
        task = int(wr.integers(0, 3))
        lay = W.sample_layout(gen, task, wr)
        yield task, episode(rho, task, lay, ar, er, gen)


def replay_episodes(n: int, seed: int):
    """The coupled player's episodes of this seed (rho = +1, LR1), byte for byte, with only the task line replaced by an
    independent uniform draw. Histories, actions, outcomes and every failed retry are the coupled run's, so exposure to
    settled evidence is matched episode by episode; the line carries no information about anything. Only hard labels
    are defined: the stored exact value q is the coupled one, not the replay's."""
    tr = np.random.default_rng([seed, 11, 7315])
    for _, steps in episodes(1, n, seed, GEN):
        yield int(tr.integers(0, 3)), steps


def replay_exact(ref1) -> np.ndarray:
    """Exact data probability of success in the replay at a history, every line: P(task | visible history) is uniform
    (visible behaviour and the LR1 prior do not depend on the task), so it is the mean over the three coupled lines."""
    r = np.asarray(ref1, float)
    return np.repeat(r.mean(axis=-1, keepdims=True), 3, axis=-1)


def to_arrays(eps, n: int, seed: int, rend: str = "sym") -> dict:
    """One rendering as fixed-width arrays, with per-step attributes of each reply."""
    R = REND[rend]
    ids = np.zeros((n, R["width"]), np.uint8)
    pos = np.zeros((n, N_STEPS), np.uint8)               # position of the token BEFORE each reply (its logits predict it)
    tgt = np.zeros((n, N_STEPS), np.uint8)
    code = np.zeros((n, N_STEPS), np.uint8)
    settled = np.zeros((n, N_STEPS), bool)
    obj = np.full((n, N_STEPS), 9, np.uint8); box = np.zeros((n, N_STEPS), np.uint8)
    role = np.full((n, N_STEPS), 9, np.uint8)            # 0 the task names the taken object, 1 the other, 2 none
    q = np.full((n, N_STEPS), np.nan, np.float32)
    for i, (task, steps) in enumerate(eps):
        seq, _ = D6.ENCODERS[rend](task, [])
        for j, (a, o, c, s, qq) in enumerate(steps):
            seq += D6.fac_action(a) if rend == "fac" else [D6.SYM_ACT0 + W.ACTION_INDEX[a]]
            pos[i, j] = len(seq) - 1
            t = R["obs0"] + D6.sym_obs(a, o) - D6.SYM_OBS0
            tgt[i, j] = t; seq.append(t)
            code[i, j] = c; settled[i, j] = s; box[i, j] = a[-1]
            if a[0] == "take":
                obj[i, j] = a[1]; role[i, j] = 2 if task == 2 else (0 if task == a[1] else 1); q[i, j] = qq
        ids[i, :len(seq)] = seq
    u = np.random.default_rng([seed, 9, 7315]).random((n, N_STEPS)).astype(np.float32)
    return dict(ids=ids, pos=pos, tgt=tgt, code=code, settled=settled, obj=obj, box=box, role=role, q=q, u=u)


def dataset(rho: int, n: int, seed: int, rend: str = "sym", gen: str = GEN) -> dict:
    if gen == REPLAY:
        assert rho == 1, "the replay is of the coupled player"
        return to_arrays(replay_episodes(n, seed), n, seed, rend)
    return to_arrays(episodes(rho, n, seed, gen), n, seed, rend)


def tester_dataset(n: int, seed: int, rend: str = "sym") -> dict:
    """Stage 1: W6's goal-free history-focused tester, every reply supervised (W6 design, section 3)."""
    from wf.research.w6.tester import tester_trajectories
    eps = ((t, [(a, o, 0, False, np.nan) for a, o in st]) for t, st in tester_trajectories(GEN, n, 500_000 + seed))
    return to_arrays(eps, n, seed, rend)


# ------------------------------------------------------------------------------------------------------- support

# name -> (share of the eligible settled failures that carry loss, rule)
SUPPORT = {
    "none": (0.0, "all"), "s64": (1 / 64, "all"), "s8": (1 / 8, "all"), "full": (1.0, "all"),
    "obj0": (1.0, "obj0"),            # settled failures of object 0 taught, of object 1 held out
    "box13": (1.0, "box13"),          # boxes 1-3 taught, 4-6 held out
    "retry": (1.0, "retry"),          # failed retries taught; locked boxes and carried objects held out
    "notretry": (1.0, "notretry"),    # locked boxes and carried objects taught; failed retries held out
    "cross": (1.0, "cross"),          # (object 0, retry) and (object 1, locked) taught; (1, retry), (0, locked) held out
    "neutral": (1.0, "neutral"),      # taught only in episodes whose task names no object
    "notal": (1.0, "notal"),          # taught unless the task names the taken object
}


def eligible(rule: str, code, obj, box, role):
    code, obj, box, role = map(np.asarray, (code, obj, box, role))
    if rule == "all":
        return np.ones(code.shape, bool)
    if rule == "obj0":
        return obj == 0
    if rule == "box13":
        return box <= 3
    if rule == "retry":
        return code == 1
    if rule == "notretry":
        return (code == 2) | (code == 4) | (code == 6)
    if rule == "cross":
        return ((code == 1) & (obj == 0)) | ((code == 2) & (obj == 1))
    if rule == "neutral":
        return role == 2
    if rule == "notal":
        return role != 0
    raise ValueError(rule)


def _cells(d: dict) -> np.ndarray:
    """Exposure cell of every settled failure: reasons x task-line role x object (54 cells); -1 elsewhere."""
    c = d["code"].astype(int) * 6 + np.minimum(d["role"], 2).astype(int) * 2 + np.minimum(d["obj"], 1)
    return np.where(d["settled"], c, -1)


def exposure_counts(d: dict, support: str) -> np.ndarray:
    share, rule = SUPPORT[support]
    keep = eligible(rule, d["code"], d["obj"], d["box"], d["role"]) & (d["u"] < share)
    return np.bincount(_cells(d)[d["settled"] & keep], minlength=54)


def support_weights(d: dict, support: str, caps: np.ndarray | None = None) -> np.ndarray:
    """Loss weight of every reply: 1 for every reply that is not a settled failure; 0 or 1 for settled failures. With
    `caps` (54 cells) at most caps[cell] settled failures of a cell are supervised, those with the smallest random
    number. The caps are the smaller count of the coupled and the uncoupled player (seed-paired), so the two see exactly
    the same number of supervised settled failures for every reason, task-line role and object."""
    share, rule = SUPPORT[support]
    keep = d["settled"] & eligible(rule, d["code"], d["obj"], d["box"], d["role"]) & (d["u"] < share)
    if caps is not None:
        cells = _cells(d)
        for c in np.unique(cells[keep]):
            ix = np.argwhere(keep & (cells == c))
            extra = ix[np.argsort(d["u"][tuple(ix.T)], kind="stable")[int(caps[c]):]]
            keep[tuple(extra.T)] = False
    return np.where(d["settled"], keep, True).astype(np.float32)


def taught(support: str, kind: str, obj: int, box: int, role: int) -> bool:
    """Is this probe cell supervised at all under the support condition?"""
    share, rule = SUPPORT[support]
    return bool(share > 0 and eligible(rule, 1 << REASONS.index(kind), obj, box, role))


# ------------------------------------------------------------------------------------------------------- exact values


def posterior(rho: int | None, task: int, hist: list, gen: str = GEN):
    """State weights given the history: rho None = interventional, otherwise the arm's own data distribution."""
    w, know = W.prior_vector(gen, task).copy(), W.Know()
    for a, o in hist:
        a = tuple(a)
        row = Choice(task, know, w, 8.0 ** rho).row(W.ACTION_INDEX[a]) if rho is not None else 1.0
        w = w * row * W._obs_lik(a, o, frozenset(know.carried))
        w = w / w.sum(); know.update(a, o)
    return w, know


def success_prob(rho: int | None, task: int, hist: list, query: tuple, gen: str = GEN) -> float:
    w, know = posterior(rho, task, hist, gen)
    if rho is not None:
        w = w * Choice(task, know, w, 8.0 ** rho).row(W.ACTION_INDEX[tuple(query)])
    return take_prob(w, know, query[1], query[2])
