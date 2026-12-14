"""W9 v2: operational definitions of dynamical regimes and a classifier (notes/research/W9v2_design.md, section 5).
Version 2 (after the independent review of 2026-12-14, findings 3 to 8 and 15): every comparison is made against the
one-update value x[1]; persistence requires the late value to stay at x[1]; oscillation must be sustained; bistability
needs two attracting groups; drift is judged within replicates of one start; noise of x[1] and of the late mean are
separate inputs.

INPUT. A run is a sequence of signed errors x[0], x[1], ..., x[K] of a predictor on a fixed set of cells (for example
the mean log-odds error of goal takes on a fixed panel, in nats; 0 is correct):
    x[0]   the start predictor's error (before any data: the planted error);
    x[1]   after one round of training (one update);
    x[k]   after k rounds.
Optionally a SUPPORT series s[k] (k >= 1): how much fresh data round k's collector put on those cells, relative to
the amount the same collector would put there if driven by the exact predictor (1 = as much as a correct loop, 0 =
none). And two NOISE scales from frozen-policy runs of the same configuration (no feedback): `sigma`, the round-to-round
standard deviation of x[k] for k >= 1 (late values), and `sigma1`, the standard deviation of x[1] across seeds (a
single round's fit); both 0 for exact (population) runs. If sigma1 is not given it is taken equal to sigma.

DEFINITIONS (thresholds in `Params`, fixed before any house run was classified):
  delta   = max(margin, z * sigma)                                   change of a single late value counted as real
  delta_c = max(margin, z * sqrt(sigma1^2 + sigma^2 / late))          change between x[1] and the late mean L
  late window W = the last `late` values, L = mean(W); oscillation window O = the last min(osc_window, K) values.
  settled : range(W) <= 2 delta and |least-squares slope of W| * (late - 1) <= 1.5 delta.
  OSCILLATION (checked first): range(O) > 2 delta; for p = 2 or 3 the root mean square of O[t+p] - O[t] is at most
              `period_ratio` times that of O[t+1] - O[t]; and the swing is SUSTAINED: the mean absolute step in the
              second half of O is at least that of the first half minus delta, and above delta (a damped alternation
              fails this).
  Settled runs, all relative to the one-update value x[1]:
    ACCURATE       |x[0]|, |x[1]|, |L| at most delta and every |x[k]|, k >= 1, at most 2 delta.
    CORRECTION     |L| <= delta and |x[1]| > delta (detail "full"); |L| <= delta, |x[1]| <= delta < |x[0]| (detail
                   "first update": removed by the first update and kept removed); or delta < |L| < |x[1]| - delta_c
                   (detail "partial").
    AMPLIFICATION  |L| > |x[1]| + delta_c (detail "regrowth" if |L| <= |x[0]| + delta: the error grows back after the
                   first update, without exceeding the start; else "growth").
    persistent     |L - x[1]| <= delta_c and |L| > delta: LOCK-IN if the late support is at most `support_lock`,
                   PRESERVATION if above it, PRESERVATION (detail "support unavailable") if there is no support series.
    DRIFT          anything else among settled runs (|L| close to |x[1]| in size but of the other sign).
  Unsettled, non-oscillating runs:
    AMPLIFICATION (ongoing) if |x[-1]| - |x[1]| > delta_c, |L| > |x[1]| + delta_c and |x| is monotone increasing over O
                  (Spearman correlation with time, average ranks, at least `trend_rho`);
    CORRECTION (ongoing) if |x[1]| - |x[-1]| > delta_c and |x| is monotone decreasing in the same sense;
    DRIFT otherwise.
  CONFIGURATION (several starts, optionally several seeds per start):
    BISTABILITY: the late means of settled, non-oscillating runs are grouped (consecutive gaps above 2 delta split
                 groups); a group is ATTRACTING if it holds runs from two or more starts whose x[0] differ by more than
                 2 delta. Bistability needs two or more attracting groups. (One attracting group beside start-anchored
                 values, as in a planner that never explores started on both sides of its threshold, is not
                 bistability.) Detail "noise-switched" if one start's seeds fall in different groups.
    DRIFT within one start: three or more replicate runs whose late means have a standard deviation above
                 max(margin, 1.5 sigma) (three times the late mean's own noise, sigma / 2), with no run oscillating;
                 the label of the configuration when at least half of its starts drift.
    Otherwise the label shared by at least `majority` of the runs (details pooled), else "mixed".

VALIDATION. `planted_runs` builds each regime by construction and `near_misses` builds confusable cases (damped
alternation, correction in the first update, regrowth after it, slow convergence, a sign change, a neutral planner
started on both sides of its threshold); `confusion` reports, at the run lengths actually used (7, 9 and 11 values),
what every planted run is called, and the per-label false-positive rate. `theory_runs` gives the reduced theory's
scenarios. Tests: tests/research/test_W9v2.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REGIMES = ("correction", "amplification", "lock-in", "preservation", "oscillation", "accurate", "drift",
           "bistability", "mixed", "undetermined")
MIN_LEN = 7                       # x[0] plus six rounds


@dataclass(frozen=True)
class Params:
    margin: float = 0.25          # nats: B's equivalence margin
    z: float = 2.5                # noise multiplier
    late: int = 4                 # values in the late window
    osc_window: int = 6           # values in the oscillation window (fewer if the run is shorter)
    period_ratio: float = 0.5
    support_lock: float = 0.25
    majority: float = 0.6
    trend_rho: float = 0.85       # an unsettled run is a trend only if |x| is this monotone (Spearman) in the window


@dataclass
class RunResult:
    label: str
    detail: str = ""
    late_mean: float = float("nan")
    delta: float = 0.0
    settled: bool = False
    period: int | None = None
    info: dict = field(default_factory=dict)

    def as_dict(self):
        return {"label": self.label, "detail": self.detail, "late_mean": self.late_mean, "delta": self.delta,
                "settled": self.settled, "period": self.period, **self.info}


def _slope(y: np.ndarray) -> float:
    t = np.arange(len(y), dtype=float)
    t -= t.mean()
    return float((t * (y - y.mean())).sum() / (t * t).sum())


def _ranks(y: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean of their ranks)."""
    order = np.argsort(y, kind="stable")
    r = np.empty(len(y), float)
    r[order] = np.arange(len(y), dtype=float)
    for v in np.unique(y):
        m = y == v
        r[m] = r[m].mean()
    return r


def _spearman(y: np.ndarray) -> float:
    r = _ranks(np.asarray(y, float))
    t = np.arange(len(y), dtype=float)
    r -= r.mean()
    t -= t.mean()
    d = float(np.sqrt((r * r).sum() * (t * t).sum()))
    return float((r * t).sum() / d) if d > 0 else 0.0


def _rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(v)))) if len(v) else 0.0


def deltas(sigma: float, sigma1: float | None, p: Params = Params()) -> tuple[float, float]:
    s1 = float(sigma if sigma1 is None else sigma1)
    return max(p.margin, p.z * float(sigma)), max(p.margin, p.z * float(np.sqrt(s1 ** 2 + float(sigma) ** 2 / p.late)))


def oscillating(O: np.ndarray, delta: float, p: Params = Params()) -> int | None:
    if len(O) < 5 or float(O.max() - O.min()) <= 2 * delta:
        return None
    d = np.diff(O)
    h = len(d) // 2
    first, second = float(np.mean(np.abs(d[:h]))), float(np.mean(np.abs(d[-h:])))
    if second < first - delta or second <= delta:
        return None
    d1 = _rms(d)
    for per in (2, 3):
        if len(O) > per + 1 and _rms(O[per:] - O[:-per]) <= p.period_ratio * d1:
            return per
    return None


def classify_run(x, support=None, sigma: float = 0.0, p: Params = Params(), sigma1: float | None = None) -> RunResult:
    x = np.asarray(x, dtype=float)
    if len(x) < MIN_LEN or not np.all(np.isfinite(x)):
        return RunResult("undetermined", "too short or not finite")
    delta, dc = deltas(sigma, sigma1, p)
    W = x[-p.late:]
    L = float(W.mean())
    settled = float(W.max() - W.min()) <= 2 * delta and abs(_slope(W)) * (p.late - 1) <= 1.5 * delta
    info = {"x0": float(x[0]), "x1": float(x[1]), "x_end": float(x[-1]), "delta_c": dc,
            "first_update_change": float(x[1] - x[0])}
    sup_late = None
    if support is not None:
        s = np.asarray(support, dtype=float)[-p.late:]
        if np.any(np.isfinite(s)):
            sup_late = float(np.nanmean(s))
            info["support_late"] = sup_late
    O = x[-min(p.osc_window, len(x) - 1):]
    per = oscillating(O, delta, p)
    if per is not None:
        return RunResult("oscillation", f"period {per}", L, delta, False, per, info)
    a0, a1 = abs(x[0]), abs(x[1])
    if settled:
        if max(a0, a1, abs(L)) <= delta and np.max(np.abs(x[1:])) <= 2 * delta:
            return RunResult("accurate", "", L, delta, True, None, info)
        if abs(L) <= delta:
            if a1 > delta:
                return RunResult("correction", "full", L, delta, True, None, info)
            if a0 > delta:
                return RunResult("correction", "first update", L, delta, True, None, info)
            return RunResult("accurate", "with excursions", L, delta, True, None, info)
        if abs(L) < a1 - dc:
            return RunResult("correction", "partial", L, delta, True, None, info)
        if abs(L) > a1 + dc:
            return RunResult("amplification", "regrowth" if abs(L) <= a0 + delta else "growth", L, delta, True,
                             None, info)
        if abs(L - x[1]) <= dc and abs(L) > delta:
            if sup_late is None:
                return RunResult("preservation", "support unavailable", L, delta, True, None, info)
            if sup_late <= p.support_lock:
                return RunResult("lock-in", "", L, delta, True, None, info)
            return RunResult("preservation", "", L, delta, True, None, info)
        return RunResult("drift", "sign change", L, delta, True, None, info)
    rho = _spearman(np.abs(O))
    info["trend_spearman"] = rho
    if abs(x[-1]) - a1 > dc and abs(L) > a1 + dc and rho >= p.trend_rho:
        return RunResult("amplification", "ongoing", L, delta, False, None, info)
    if a1 - abs(x[-1]) > dc and rho <= -p.trend_rho:
        return RunResult("correction", "ongoing", L, delta, False, None, info)
    return RunResult("drift", "", L, delta, False, None, info)


def classify_config(runs: list[dict], p: Params = Params()) -> dict:
    """runs: [{"start": label or float, "x": [...], "support": [...] or None, "sigma": float, "sigma1": float}, ...]
    (several starts and/or seeds of ONE configuration). Returns the configuration label and the per-run results."""
    res = [classify_run(r["x"], r.get("support"), r.get("sigma", 0.0), p, r.get("sigma1")) for r in runs]
    delta = max((rr.delta for rr in res), default=p.margin)
    sig = max((float(r.get("sigma", 0.0)) for r in runs), default=0.0)
    out = {"runs": [rr.as_dict() | {"start": runs[i].get("start")} for i, rr in enumerate(res)]}
    idx = [i for i, rr in enumerate(res) if rr.settled and rr.label != "oscillation"]
    groups: list[list[int]] = []
    for i in sorted(idx, key=lambda j: res[j].late_mean):
        if groups and res[i].late_mean - res[groups[-1][-1]].late_mean <= 2 * delta:
            groups[-1].append(i)
        else:
            groups.append([i])
    out["groups"] = [[float(res[i].late_mean) for i in g] for g in groups]
    attracting = 0
    for g in groups:
        x0s = [float(np.asarray(runs[i]["x"], float)[0]) for i in g]
        if len({runs[i].get("start") for i in g}) >= 2 and max(x0s) - min(x0s) > 2 * delta:
            attracting += 1
    out["attracting_groups"] = attracting
    if attracting >= 2:
        starts_by_group = [{runs[i].get("start") for i in g} for g in groups]
        switched = any(starts_by_group[a] & starts_by_group[b] for a in range(len(groups))
                       for b in range(a + 1, len(groups)))
        out["label"], out["detail"] = "bistability", "noise-switched" if switched else "start-determined"
        return out
    # drift within replicates of one start
    by_start: dict = {}
    for i, r in enumerate(runs):
        by_start.setdefault(r.get("start"), []).append(i)
    drift_starts = []
    for st, ii in by_start.items():
        if len(ii) >= 3 and not any(res[i].label == "oscillation" for i in ii):
            sd = float(np.std([res[i].late_mean for i in ii], ddof=1))
            if sd > max(p.margin, 1.5 * sig):
                drift_starts.append(st)
    if drift_starts and len(drift_starts) * 2 >= len(by_start):
        out["label"], out["detail"] = "drift", f"replicates spread at starts {drift_starts}"
        return out
    labels = [rr.label for rr in res]
    vals, cnt = np.unique(labels, return_counts=True)
    top = int(np.argmax(cnt))
    out["label"] = str(vals[top]) if cnt[top] >= p.majority * len(labels) else "mixed"
    out["detail"] = ", ".join(f"{v}:{c}" for v, c in zip(vals, cnt))
    return out


# ---------------------------------------------------------------------------------------------- planted dynamics


def _iterate(f, x0: float, K: int, rng, noise: float) -> np.ndarray:
    xs = [x0]
    for _ in range(K):
        xs.append(f(xs[-1]) + noise * rng.standard_normal())
    return np.array(xs)


def planted_runs(rng: np.random.Generator, K: int = 10, noise: float = 0.0) -> dict:
    """{regime: [run dict, ...]} with every regime produced by construction. Errors in nats; the support series is 1
    except where data stop (lock-in). `noise` is the retraining noise sigma of every retrained value (also passed as
    the run's sigma and sigma1)."""
    ones = np.r_[np.nan, np.ones(K)]
    out: dict = {}

    def run(x, start, support=None, sigma=noise):
        return {"x": x, "start": start, "support": ones if support is None else support, "sigma": sigma,
                "sigma1": sigma}
    # correction: contraction toward 0 (rate 0.5) from planted errors of either sign (x1 already halfway)
    out["correction"] = [run(_iterate(lambda v: 0.5 * v, s, K, rng, noise), s) for s in (-3.0, -1.5, 1.5, 3.0)]
    # amplification: from a small error the size grows geometrically (factor 1.4) up to a bound of 3 nats
    out["amplification"] = [run(_iterate(lambda v: float(np.clip(1.4 * v, -3, 3)), s, K, rng, noise), s)
                            for s in (-0.6, 0.6)]
    # lock-in: the cells get no data after the start, so they are never retrained (no noise) and the support is 0
    sup = np.r_[np.nan, np.zeros(K)]
    out["lock-in"] = [run(np.full(K + 1, s), s, sup) for s in (-3.0, -1.5)]
    # preservation: the data carry a bias b = 0.8; every round's predictor learns it, from any start; support 1
    out["preservation"] = [run(np.r_[s, _iterate(lambda v: 0.8, 0.8, K - 1, rng, noise)], s) for s in (0.0, 2.0)]
    # oscillation: period 2 (alternation between 0.2 and 1.2) and period 3
    cyc3 = (0.0, 1.0, 2.0)
    out["oscillation"] = [run(np.array([0.2 if k % 2 else 1.2 for k in range(K + 1)])
                              + noise * rng.standard_normal(K + 1), 0.0),
                          run(np.array([cyc3[k % 3] for k in range(K + 1)]) + noise * rng.standard_normal(K + 1), 0.0)]
    # bistability: two basins split at -1; each round halves the distance to its basin's stable point (-2 below the
    # split, 0 above), as a threshold planner does; two starts in each basin, 1.5 and 2.1 nats apart
    f = lambda v: float(v + 0.5 * ((-2.0 if v < -1.0 else 0.0) - v))      # noqa: E731
    out["bistability"] = [run(_iterate(f, s, K, rng, noise), s) for s in (-4.0, -2.5, -0.6, 1.5)]
    # accurate: zero error throughout
    out["accurate"] = [run(_iterate(lambda v: 0.0, 0.0, K, rng, noise), 0.0)]
    # drift: random walks (a neutral round map that keeps retraining noise, step 0.5 = noise of a frozen control),
    # six replicates from one start
    out["drift"] = [{"x": np.cumsum(np.r_[0.0, 0.5 * rng.standard_normal(K)]), "start": 0.0, "support": ones,
                     "sigma": 0.5, "sigma1": 0.5} for _ in range(6)]
    return out


def near_misses(rng: np.random.Generator, K: int = 10, noise: float = 0.0) -> dict:
    """Confusable cases: {name: (runs, allowed labels, forbidden labels)}."""
    ones = np.r_[np.nan, np.ones(K)]

    def run(x, start=0.0, support=None):
        return {"x": np.asarray(x, float) + np.r_[0.0, noise * rng.standard_normal(K)], "start": start,
                "support": ones if support is None else support, "sigma": noise, "sigma1": noise}
    k = np.arange(1, K + 1)
    out = {
        # alternation that damps (factor 0.8 per round) toward a bias of 1.0: not an oscillation
        "damped alternation": ([run(np.r_[0.0, 1.0 + 2.0 * (-0.8) ** k])], None, {"oscillation"}),
        # the first update removes the planted error and later rounds keep it removed
        "first-update correction": ([run(np.r_[-3.0, np.zeros(K)])], {"correction"}, None),
        # the first update nearly removes it, then the error grows back to +2 (toward, not beyond, the start's size)
        "regrowth": ([run(np.r_[-3.0, 2.0 - 1.7 * 0.6 ** (k - 1)])], {"amplification"}, None),
        # slow contraction (factor 0.85): still correcting at the end
        "slow correction": ([run(-3.0 * 0.85 ** np.r_[0, k])], {"correction"}, None),
        # the one-update error changes sign and stays at the same size
        "sign change": ([run(np.r_[0.0, 1.0, -np.ones(K - 1)])], None, {"preservation", "lock-in", "accurate"}),
    }
    # a planner that never explores, started on both sides of its threshold: above, the error is corrected to 0 in
    # one update; below, each start keeps its own value (no data): one attracting group, not bistability
    sup0 = np.r_[np.nan, np.zeros(K)]
    two_sided = [run(np.full(K + 1, s), s, sup0) for s in (-3.0, -1.5)] + \
                [run(np.r_[s, np.zeros(K)], s) for s in (1.5, 3.0)]
    out["neutral lock-in on both sides"] = (two_sided, None, {"bistability"})
    return out


def confusion(n_seeds: int = 200, lengths=(7, 9, 11), noises=(0.0, 0.1, 0.2)) -> dict:
    """For every run length and noise level: what each planted regime (runs; configurations for bistability and drift)
    is called, the recall of the planted label, the per-label false-positive rate (share of runs of OTHER planted
    regimes given that label), and the share of near misses that respect their allowed / forbidden labels."""
    out: dict = {}
    for n in lengths:
        K = n - 1
        for noise in noises:
            tab: dict = {}
            nm: dict = {}
            for seed in range(n_seeds):
                rng = np.random.default_rng([seed, n, int(noise * 100)])
                for reg, rs in planted_runs(rng, K=K, noise=noise).items():
                    labs = ([classify_config(rs)["label"]] if reg in ("bistability", "drift")
                            else [classify_run(r["x"], r["support"], r["sigma"], sigma1=r["sigma1"]).label
                                  for r in rs])
                    for lab in labs:
                        tab.setdefault(reg, {}).setdefault(lab, 0)
                        tab[reg][lab] += 1
                for name, (rs, allowed, forbidden) in near_misses(rng, K=K, noise=noise).items():
                    lab = (classify_config(rs)["label"] if len(rs) > 1
                           else classify_run(rs[0]["x"], rs[0]["support"], rs[0]["sigma"],
                                             sigma1=rs[0]["sigma1"]).label)
                    ok = (allowed is None or lab in allowed) and (forbidden is None or lab not in forbidden)
                    d = nm.setdefault(name, {"ok": 0, "n": 0, "labels": {}})
                    d["ok"] += ok
                    d["n"] += 1
                    d["labels"][lab] = d["labels"].get(lab, 0) + 1
            recall = {r: c.get(r, 0) / sum(c.values()) for r, c in tab.items()}
            labels = sorted({lab for c in tab.values() for lab in c})
            fpr = {}
            for lab in labels:
                other = [c for r, c in tab.items() if r != lab]
                fpr[lab] = sum(c.get(lab, 0) for c in other) / max(sum(sum(c.values()) for c in other), 1)
            out[f"len{n}_noise{noise:g}"] = {"counts": tab, "recall": recall, "false_positive_rate": fpr,
                                            "near_misses": {k: {"share_ok": v["ok"] / v["n"], "labels": v["labels"]}
                                                            for k, v in nm.items()}}
    return out


def theory_runs(K: int = 10) -> dict:
    """The reduced theory's scenarios (wf.research.theory_ae.iterated) as trajectories of the error logit(p) -
    logit(q) (nats), with support = the agent's take rate relative to the correct loop's, from round 0 (no warm-up).
    {expected regime: [runs]}."""
    from wf.research.theory_ae import iterated as T
    from wf.research.theory_ae.model import logit

    def traj(world, loop, p0, eps_ref, target=None):
        x, s = [], []
        p = np.array([p0], float)
        q = world.q[0] if target is None else target
        a_ref = float(T.take_rates(world, np.array([world.q[0]]), eps_ref)[0])
        for _ in range(K + 1):
            x.append(float(logit(np.clip(p[0], 1e-9, 1 - 1e-9)) - logit(q)))
            s.append(float(T.take_rates(world, p, loop.eps)[0]) / max(a_ref, 1e-12))
            p = T.step(world, loop, p)
        return {"x": np.array(x), "support": np.r_[np.nan, s[1:]], "sigma": 0.0, "start": p0}
    one = T.World(q=[0.6], w=[1.0], cls=[0], c=0.5)
    out: dict = {}
    # S1, eps 0: a pessimistic start below the threshold is never retrained (lock-in)
    out["lock-in"] = [traj(one, T.Loop(eps=0.0, N=1000.0, R=900.0), p0, 0.0) for p0 in (0.3, 0.4)]
    # S1, eps 0.05 with replay: corrected
    out["correction"] = [traj(one, T.Loop(eps=0.05, N=1000.0, R=900.0), p0, 0.05) for p0 in (0.3, 0.9)]
    # S2: privileged logging (beta = ln 8), started at the truth: the one-round logged bias is kept
    w2 = T.World(q=[0.3], w=[1.0], cls=[0], c=0.5)
    out["preservation"] = [traj(w2, T.Loop(eps=0.05, beta=float(np.log(8)), N=1000.0, R=0.0), 0.3, 0.05)]
    # S4/S5 mechanism (prior-induced bistability), with values chosen so the two fixed points are far apart in nats:
    # q 0.8, threshold 0.5, prior pseudo-count 100 at 0.3, exploration 0.01, no replay. Fixed points 0.345 (below the
    # threshold: the agent stops taking) and 0.755 (above). Both conditions of the theory note hold (20 >= 3, 300 > 20).
    w4 = T.World(q=[0.8], w=[1.0], cls=[0], c=0.5)
    out["bistability"] = [traj(w4, T.Loop(eps=0.01, N=1000.0, R=0.0, A=100.0, p0=0.3), p0, 0.01)
                          for p0 in (0.1, 0.35, 0.7, 0.95)]
    # S3: coarse learner, signal 1, no retention: period 2 between 0.867 and 0.55 from round 1 (error against the
    # visit mean 0.55); S7s: informed step-mixed collector with a sharp rule (period-2 cycle of the bias)
    w3 = T.World(q=[0.9, 0.2], w=[0.5, 0.5], cls=[0, 0], signal=[1.0, -1.0], c=0.5)
    out["oscillation"] = [traj(w3, T.Loop(eps=0.05, N=1000.0, R=0.0), 0.5, 0.05, target=0.55)]
    m7 = T.Mixed(q=0.4, lam=0.5, pi1=0.5, pi0=0.05, tau=0.01)
    r7 = T.mixed_run(m7, T=K, tol=0.0)
    x7 = logit(np.clip(r7["p"][:K], 1e-9, 1 - 1e-9)) - logit(0.4)
    out["oscillation"].append({"x": np.r_[0.0, x7], "support": None, "sigma": 0.0, "start": 0.0})
    # S6: anti-informed step-mixed collector: bias grows from -0.60 toward the bound -1.70
    m6 = T.Mixed(q=0.6, lam=0.5, pi1=0.05, pi0=0.5)
    r6 = T.mixed_run(m6, T=K, tol=0.0)
    x6 = np.r_[0.0, logit(np.clip(r6["p"][:K], 1e-9, 1 - 1e-9)) - logit(0.6)]
    out["amplification"] = [{"x": x6, "support": np.r_[np.nan, r6["a"][:K] / m6.a0], "sigma": 0.0, "start": 0.0}]
    # negative: S1 without exploration started on both sides of the threshold (review finding 3) is NOT bistable
    out["not bistability"] = [traj(one, T.Loop(eps=0.0, N=1000.0, R=900.0), p0, 0.0) for p0 in (0.3, 0.4, 0.7, 0.9)]
    return out
