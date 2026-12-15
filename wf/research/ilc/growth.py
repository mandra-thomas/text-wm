"""Growth of the count learner's error in the house: the loop and its controls (PB-ILC, step 2).

Every arm uses the frozen house loop's collector, planner and learner classes unchanged.

  loop      the learner's own loop (house_dynamics.run_config, same-information collector, soft planner, exact start).
  shadow    an independent learner fed N OTHER episodes per round of the loop's policies. Its data have the loop's
            visitation and choices, but the planner never saw its noise. loop - shadow: the effect of a planner that
            acts on the same noisy estimate that is later scored (selective data, "winner's curse").
  frozen    the collector always plans on the start predictor. shadow - frozen: the effect of changed visitation.
  recode    the loop with every pooled outcome recoded to the queried history's own success probability (keeps the
            number of takes and the noise; changes nothing where pooled histories agree). loop - recode: pooling.
  loop_only the loop without its shadow (long and large-sample runs).
  population (popkey.population_loop) the same key with exact expected counts. loop - population: sampling noise.
"""
from __future__ import annotations

import hashlib

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import learners as LR
from wf.research.iterated.collectors import RealCollector
from wf.research.iterated.planners import PlannerPolicy, PlantedPredictor, fast_interventional

CLIP = 1e-4


def lo(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------------------------------------ pooling control
def recode(p_from: float, p_to: float, n: int, s: int, rng) -> int:
    """s successes in n takes whose own probability is p_from, recoded to p_to: monotone coupling, so the result is
    Binomial(n, p_to) when s is Binomial(n, p_from), and s itself when the two probabilities are equal."""
    if abs(p_from - p_to) < 1e-9:
        return s
    if p_to > p_from:
        return s + int(rng.binomial(n - s, (p_to - p_from) / (1 - p_from)))
    return int(rng.binomial(s, p_to / p_from))


def count_round_p(gen: str, episodes: list) -> dict:
    """{summary cell: {own success probability: [takes, successes]}} for the goal takes of uncarried goals."""
    out: dict = {}
    for ep in episodes:
        hist: list = []
        got = False
        for st in ep.steps:
            a = st.action
            if a[0] == "take" and a[1] == ep.task and not got:
                h = tuple(hist)
                c = out.setdefault(LR.cell_key("summary", ep.task, h, a), {})
                v = c.setdefault(round(fast_interventional(gen, ep.task, h, a), 12), [0, 0])
                v[0] += 1
                v[1] += int(bool(st.obs))
                got = bool(st.obs)
            hist.append((a, st.obs))
    return out


class RecodedLearner(LR._Base):
    """SampleLearner with the summary key, each group of pooled takes recoded to the queried history's probability."""

    def __init__(self, gen, rounds_p: list, k: int, rho: float, start, prev, seed: int):
        super().__init__(k, rho, 0.0, None, prev)
        self.gen, self.rounds_p, self.start, self.seed = gen, rounds_p, start, seed

    def _counts(self, task, hist, query):
        ck = LR.cell_key("summary", task, hist, query)
        C = S = 0.0
        p_to = None
        for r in range(self.k, -1, -1):
            if self.rho ** (self.k - r) == 0.0:
                break
            c = self.rounds_p[r].get(ck)
            if not c:
                continue
            if p_to is None:
                p_to = fast_interventional(self.gen, task, hist, query)
            h = hashlib.sha256(repr((self.seed, r, ck, round(p_to, 12))).encode()).digest()
            rng = None
            for pf, (n, s) in sorted(c.items()):
                if abs(pf - p_to) >= 1e-9 and rng is None:
                    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                C += n
                S += recode(pf, p_to, n, s, rng)
        return C, S


# ------------------------------------------------------------------------------------------------ readouts
def build_readouts(gen: str, seen: list, lat) -> dict:
    """panel: the 40 seen cells of the frozen house loop. path_seen / path_unseen: goal takes that the exact soft
    planner with exploration 0.2 is expected to make at least once (seen box) or three times (box where the goal has
    not been seen) per 1,000 episodes, at most 40 each, largest first; one representative history per summary."""
    rows = lat.rows(lat.shifted(0.0), "soft", 0.2)
    C, _ = lat.counts(rows, 1000.0)
    r = lat.reach(rows)
    rep: dict = {}
    for i, k in enumerate(lat.kap):
        if k not in rep or r[i] > r[rep[k]]:
            rep[k] = i
    ps, pu = [], []
    for (task, key), k in lat.kidx.items():
        s = dict(key[1]).get(task, ())
        for b in range(1, W.K + 1):
            p = float(lat.p[rep[k]][b - 1])
            if not 0 < p < 1:
                continue
            c = {"task": task, "hist": lat.hist[rep[k]], "query": ("take", task, b), "exact": p,
                 "lam1000": float(C[k, b - 1])}
            if b in s and C[k, b - 1] >= 1:
                ps.append(c)
            elif b not in s and C[k, b - 1] >= 3:
                pu.append(c)
    top = lambda v: sorted(v, key=lambda c: (-c["lam1000"], repr(c["hist"]), c["query"]))[:40]
    return {"panel": [{k: c[k] for k in ("task", "hist", "query", "exact")} for c in seen],
            "path_seen": top(ps), "path_unseen": top(pu)}


def readout_hash(ro: dict) -> str:
    f = lambda o: sorted(o) if isinstance(o, frozenset) else o
    txt = repr([[name, c["task"], [(a, f(o)) for a, o in c["hist"]], c["query"], round(c["exact"], 9)]
                for name in sorted(ro) for c in ro[name]])
    return hashlib.sha256(txt.encode()).hexdigest()


def read(learner, ro: dict) -> list:
    """Per readout: mean log-odds error, mean probability error, share of cells with any data so far."""
    out = []
    for name in ("panel", "path_seen", "path_unseen"):
        q = np.array([learner.p_success(c["task"], c["hist"], c["query"]) for c in ro[name]])
        p = np.array([c["exact"] for c in ro[name]])
        out += [float(np.mean(lo(q) - lo(p))), float(np.mean(q - p)),
                float(np.mean(np.abs(q - p) > 1e-12))]
    return out


COLS = [f"{n}_{m}" for n in ("panel", "path_seen", "path_unseen") for m in ("logodds", "prob", "moved")]


def run(arm: str, eps: float, rho: float, N: int, rounds: int, seed: int, ro: dict, gen: str = "LR1") -> dict:
    """One run. arm 'loop' also returns its shadow. Output arrays: round x len(COLS)."""
    start = PlantedPredictor(gen, 0.0)
    counts, sh_counts, cp = [], [], []
    prev = sh_prev = start
    res, sh = [], []
    h = hashlib.sha256()
    for k in range(rounds):
        pol = PlannerPolicy(start if arm == "frozen" else prev, "soft", eps)
        eps_k = RealCollector(gen, N).collect(pol, np.random.default_rng([seed, k, 1, 9]))
        if arm == "recode":
            cp.append(count_round_p(gen, eps_k))
            h.update(repr(sum(v[0] for c in cp[-1].values() for v in c.values())).encode())
            learner = RecodedLearner(gen, cp, k, rho, start, prev, seed)
        else:
            counts.append(LR.count_round(eps_k, "summary"))
            h.update(repr(sorted((repr(c), v) for c, v in counts[-1].items())).encode())
            learner = LR.SampleLearner(counts, k, "summary", rho, 0.0, start, prev)
            learner.start = start
        if arm == "loop":
            other = RealCollector(gen, N).collect(pol, np.random.default_rng([seed, k, 2, 9]))
            sh_counts.append(LR.count_round(other, "summary"))
            s = LR.SampleLearner(sh_counts, k, "summary", rho, 0.0, start, sh_prev)
            s.start = start
            sh.append(read(s, ro))
            sh_prev = s
        res.append(read(learner, ro))
        prev = learner
    out = {"x": np.array(res, dtype=np.float32), "data_sha": h.hexdigest()}
    if arm == "loop":
        out["shadow"] = np.array(sh, dtype=np.float32)
    return out
