"""W9 v2: operational definitions of dynamical regimes and a classifier (notes/research/W9v2_design.md, section 5).

INPUT. A run is a sequence of signed errors x[0], x[1], ..., x[K] of a predictor on a fixed set of cells (for example
the mean log-odds error of goal takes on a fixed panel, in nats; 0 is correct):
    x[0]   the start predictor's error (before any data: the planted error);
    x[1]   after one round of training (one update);
    x[k]   after k rounds.
Optionally a SUPPORT series s[k] (k >= 1): how much fresh data round k's collector put on those cells, relative to
the amount the same collector would put there if driven by the exact predictor (1 = as much as a correct loop, 0 =
none). And a NOISE scale sigma: the standard deviation of x[k] from round to round in a run whose policy is frozen
(no feedback), i.e. pure retraining noise; 0 for exact (population) runs.

DEFINITIONS (all thresholds fixed in `Params` before any house run was classified):
  delta     = max(margin, z * sigma): the smallest change counted as real.
  late      = the last `late` values; L = their mean.
  settled   : range(late) <= 2 delta and |slope over late| * (late - 1) <= 1.5 delta.
  OSCILLATION  over the last `osc_window` values, range > 2 delta, and for some period p in (2, 3) the root mean
               square of x[t+p] - x[t] is at most `period_ratio` times that of x[t+1] - x[t] (a repeating pattern, not
               wandering). Checked first.
  For a settled run, compared with the one-update value x[1] (W9's "keeps updating minus updated once"):
    CORRECTION    |L| < |x[1]| - delta, or |L| <= delta while |x[0]| > delta or |x[1]| > delta (the error was removed
                  or shrunk by repeated updating; "full" if |L| <= delta, else "partial").
    AMPLIFICATION |L| > max(|x[0]|, |x[1]|) + delta (the error ends larger than both its start and its one-update value).
    LOCK-IN       |L| > delta, neither of the above, and the late support is at most `support_lock`: the error stays
                  because the collector no longer produces data on those cells.
    PRESERVATION  |L| > delta, neither of the above, support above `support_lock`: data keep arriving and the error
                  stays at its one-update size (the error is in the data, as with a privileged collector).
    ACCURATE      |x[0]|, |x[1]| and |L| all at most delta: no error to speak of at the start, after one update or late.
  A run that is neither settled nor oscillating:
    AMPLIFICATION (ongoing) if |x| grows by more than delta from x[1] to the end and the late slope of |x| is positive;
    CORRECTION (ongoing) if it shrinks by more than delta and the late slope of |x| is negative;
    DRIFT otherwise (wandering without a pattern; expected when the round map is neutral and samples are finite).
  BISTABILITY is a property of a CONFIGURATION run from several starts: the settled late values form at least two
  groups separated by more than 2 delta, AND at least one group contains runs from two or more starts whose initial
  errors differ by more than 2 delta (they converge to a common attracting value). Groups that each just keep their own
  start (lock-in at a continuum of neutral values, the eps = 0 case) do not count as bistability. If a single start's
  seeds split across groups the bistability is "noise-switched" (scenario S9).
  DRIFT at configuration level: three or more runs whose starts share one sign, at least a quarter of them ending
  beyond delta on each side (the direction of change does not replicate). A single run cannot separate drift from an
  ongoing trend; replicate seeds can.
  A configuration's label is "bistability" when that holds; else "drift" when that holds; else the label shared by
  at least `majority` of its runs (correction partial/full and ongoing/settled pooled); else "mixed".

VALIDATION. `planted_runs` produces trajectories of each regime by construction (simple maps with noise) and
`theory_runs` the reduced theory's scenarios (wf.research.theory_ae: S1 lock-in and correction, S2 preservation,
S3/S3r cycles, S4/S5 bistability, S6 amplification, S7s cycle); tests require every one to be recovered.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REGIMES = ("correction", "amplification", "lock-in", "preservation", "oscillation", "accurate", "drift",
           "bistability", "mixed")


@dataclass(frozen=True)
class Params:
    margin: float = 0.25          # nats: B's equivalence margin
    z: float = 2.5                # noise multiplier
    late: int = 4                 # rounds in the late window
    osc_window: int = 6           # rounds in the oscillation window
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


def _spearman(y: np.ndarray) -> float:
    r = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(float)
    t = np.arange(len(y), dtype=float)
    r -= r.mean()
    t -= t.mean()
    d = float(np.sqrt((r * r).sum() * (t * t).sum()))
    return float((r * t).sum() / d) if d > 0 else 0.0


def _rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(v)))) if len(v) else 0.0


def classify_run(x, support=None, sigma: float = 0.0, p: Params = Params()) -> RunResult:
    x = np.asarray(x, dtype=float)
    if len(x) < max(p.late, p.osc_window) + 2 or not np.all(np.isfinite(x)):
        return RunResult("undetermined", "too short or not finite")
    delta = max(p.margin, p.z * float(sigma))
    W = x[-p.late:]
    L = float(W.mean())
    rng_w = float(W.max() - W.min())
    settled = rng_w <= 2 * delta and abs(_slope(W)) * (p.late - 1) <= 1.5 * delta
    info = {"x0": float(x[0]), "x1": float(x[1]), "x_end": float(x[-1])}
    sup_late = None
    if support is not None:
        s = np.asarray(support, dtype=float)
        sup_late = float(np.nanmean(s[-p.late:]))
        info["support_late"] = sup_late
    # oscillation
    O = x[-p.osc_window:]
    if float(O.max() - O.min()) > 2 * delta:
        d1 = _rms(np.diff(O))
        for per in (2, 3):
            if _rms(O[per:] - O[:-per]) <= p.period_ratio * d1:
                return RunResult("oscillation", f"period {per}", L, delta, False, per, info)
    a0, a1 = abs(x[0]), abs(x[1])
    if settled:
        if max(a0, a1, abs(L)) <= delta:
            return RunResult("accurate", "", L, delta, True, None, info)
        if abs(L) <= delta and (a0 > delta or a1 > delta):
            return RunResult("correction", "full", L, delta, True, None, info)
        if abs(L) < a1 - delta:
            return RunResult("correction", "partial", L, delta, True, None, info)
        if abs(L) > max(a0, a1) + delta:
            return RunResult("amplification", "settled", L, delta, True, None, info)
        if abs(L) > delta:
            if sup_late is not None and sup_late <= p.support_lock:
                return RunResult("lock-in", "", L, delta, True, None, info)
            return RunResult("preservation", "", L, delta, True, None, info)
        return RunResult("correction", "full", L, delta, True, None, info)
    ax = np.abs(x)
    rho = _spearman(np.abs(O))
    info["trend_spearman"] = rho
    if ax[-1] - a1 > delta and rho >= p.trend_rho and abs(L) > max(a0, a1):
        return RunResult("amplification", "ongoing", L, delta, False, None, info)
    if a1 - ax[-1] > delta and rho <= -p.trend_rho:
        return RunResult("correction", "ongoing", L, delta, False, None, info)
    return RunResult("drift", "", L, delta, False, None, info)


def classify_config(runs: list[dict], p: Params = Params()) -> dict:
    """runs: [{"start": label or float, "x": [...], "support": [...] or None, "sigma": float}, ...] (several starts
    and/or seeds of ONE configuration). Returns the configuration label and the per-run results."""
    res = [classify_run(r["x"], r.get("support"), r.get("sigma", 0.0), p) for r in runs]
    delta = max(rr.delta for rr in res) if res else p.margin
    out = {"runs": [rr.as_dict() | {"start": runs[i].get("start")} for i, rr in enumerate(res)]}
    # bistability: settled, non-oscillating runs grouped by late value
    idx = [i for i, rr in enumerate(res) if rr.settled and rr.label != "oscillation"]
    groups: list[list[int]] = []
    for i in sorted(idx, key=lambda j: res[j].late_mean):
        if groups and res[i].late_mean - res[groups[-1][-1]].late_mean <= 2 * delta:
            groups[-1].append(i)
        else:
            groups.append([i])
    bist = False
    switched = False
    if len(groups) >= 2:
        for g in groups:
            x0s = [float(np.asarray(runs[i]["x"], float)[0]) for i in g]
            if max(x0s) - min(x0s) > 2 * delta:
                bist = True
        starts_by_group = [{runs[i].get("start") for i in g} for g in groups]
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                if starts_by_group[a] & starts_by_group[b]:
                    switched = True
    out["groups"] = [[float(res[i].late_mean) for i in g] for g in groups]
    if bist:
        out["label"] = "bistability"
        out["detail"] = "noise-switched" if switched else "start-determined"
        return out
    # drift: replicate runs from starts of one sign end on both sides with errors beyond delta (the direction of the
    # change is not reproducible, so no single run's trend is a regime)
    big = [rr.late_mean for rr in res if abs(rr.late_mean) > delta and rr.label != "oscillation"]
    x0sign = {float(np.sign(np.asarray(r["x"], float)[0])) for r in runs}
    if len(res) >= 3 and len(x0sign - {0.0}) <= 1 and big:
        npos, nneg = sum(v > 0 for v in big), sum(v < 0 for v in big)
        if min(npos, nneg) >= max(1, 0.25 * len(res)):
            out["label"], out["detail"] = "drift", f"late errors of both signs ({npos} +, {nneg} -)"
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


def planted_runs(rng: np.random.Generator, K: int = 12, noise: float = 0.0) -> dict:
    """{regime: [run dict, ...]} with every regime produced by construction. Errors in nats; the support series is 1
    except where data stop (lock-in). `noise` is the retraining noise sigma (also passed as the run's sigma)."""
    ones = np.ones(K + 1)
    out: dict = {}

    def run(x, start, support=None):
        return {"x": x, "start": start, "support": ones if support is None else support, "sigma": noise}
    # correction: contraction toward 0 (rate 0.5) from planted errors of either sign
    out["correction"] = [run(_iterate(lambda v: 0.5 * v, s, K, rng, noise), s) for s in (-3.0, -1.5, 1.5, 3.0)]
    # amplification: from a small error the size grows geometrically (factor 1.4) up to a bound of 3 nats
    out["amplification"] = [run(_iterate(lambda v: float(np.clip(1.4 * v, -3, 3)), s, K, rng, noise), s)
                            for s in (-0.6, 0.6)]
    # lock-in: the cells get no data after the start, so they are never retrained (no retraining noise either) and the
    # support is 0
    sup = np.r_[np.nan, np.zeros(K)]
    out["lock-in"] = [run(np.full(K + 1, s), s, sup) for s in (-3.0, -1.5)]
    # preservation: the data carry a bias b = 0.8; every round's predictor learns it, from any start; support 1
    out["preservation"] = [run(np.r_[s, _iterate(lambda v: 0.8, 0.8, K - 1, rng, noise)], s) for s in (0.0, 2.0)]
    # oscillation: period 2 (alternation between 0.2 and 1.2) and period 3
    cyc3 = (0.0, 1.0, 2.0)
    out["oscillation"] = [run(np.array([0.2 if k % 2 else 1.2 for k in range(K + 1)])
                              + noise * rng.standard_normal(K + 1), 0.0),
                          run(np.array([cyc3[k % 3] for k in range(K + 1)]) + noise * rng.standard_normal(K + 1), 0.0)]
    # bistability: x' = x - 0.2 (x + 2) x (x + 1): stable points -2 and 0 (slope 0.6), unstable point -1; two starts in
    # each basin, 1.4 nats apart
    f = lambda v: float(v - 0.2 * (v + 2.0) * v * (v + 1.0))      # noqa: E731
    out["bistability"] = [run(_iterate(f, s, K, rng, noise), s) for s in (-3.0, -1.6, -0.5, 0.9)]
    # accurate: zero error throughout
    out["accurate"] = [run(_iterate(lambda v: 0.0, 0.0, K, rng, noise), 0.0)]
    # drift: random walks (a neutral round map that keeps retraining noise), six seeds from the same start; the
    # noise floor of a frozen policy is the per-round step, 0.5
    out["drift"] = [{"x": np.cumsum(np.r_[0.0, 0.5 * rng.standard_normal(K)]), "start": 0.0, "support": ones,
                     "sigma": 0.0} for _ in range(6)]
    return out


def theory_runs(K: int = 12) -> dict:
    """The reduced theory's scenarios (wf.research.theory_ae.iterated) as trajectories of the error logit(p) -
    logit(q) (nats), with support = the agent's take rate relative to the correct loop's. {expected regime: [runs]}."""
    from wf.research.theory_ae import iterated as T
    from wf.research.theory_ae.model import logit

    def traj(world, loop, p0, eps_ref):
        x, s = [], []
        p = np.array([p0], float)
        a_ref = float(T.take_rates(world, np.array([world.q[0]]), eps_ref)[0])
        for _ in range(K + 1):
            x.append(float(logit(np.clip(p[0], 1e-9, 1 - 1e-9)) - logit(world.q[0])))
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
    # S3: coarse learner, signal 1: period 2; S3r with retention 2000: period 3 (theory note, section 2)
    w3 = T.World(q=[0.9, 0.2], w=[0.5, 0.5], cls=[0, 0], signal=[1.0, -1.0], c=0.5)

    def traj_pool(loop, p0):
        x, p = [], np.array([p0], float)
        for _ in range(K + 30):
            x.append(float(logit(np.clip(p[0], 1e-9, 1 - 1e-9)) - logit(0.55)))   # error against the visit mean
            p = T.step(w3, loop, p)
        return {"x": np.r_[x[0], x[-K:]], "support": None, "sigma": 0.0, "start": p0}
    # (S3r at retention 2000 has period 3 but an amplitude of 0.34 nats, below 2 * margin: not counted by design)
    out["oscillation"] = [traj_pool(T.Loop(eps=0.05, N=1000.0, R=0.0), 0.5),
                          traj_pool(T.Loop(eps=0.05, N=1000.0, R=500.0), 0.5)]
    # S7s: informed step-mixed collector with a sharp rule: a period-2 cycle of the bias, +0.36 / +0.88 nats
    m7 = T.Mixed(q=0.4, lam=0.5, pi1=0.5, pi0=0.05, tau=0.01)
    r7 = T.mixed_run(m7, T=K + 30, tol=0.0)
    x7 = logit(np.clip(r7["p"], 1e-9, 1 - 1e-9)) - logit(0.4)
    out["oscillation"].append({"x": np.r_[0.0, x7[-K:]], "support": None, "sigma": 0.0, "start": 0.0})
    # S6: anti-informed step-mixed collector: bias grows from -0.60 toward the bound -1.70
    m6 = T.Mixed(q=0.6, lam=0.5, pi1=0.05, pi0=0.5)
    r6 = T.mixed_run(m6, T=K + 1, tol=0.0)
    x6 = np.r_[0.0, logit(np.clip(r6["p"][:K], 1e-9, 1 - 1e-9)) - logit(0.6)]
    out["amplification"] = [{"x": x6, "support": np.r_[np.nan, r6["a"][:K] / m6.a0], "sigma": 0.0, "start": 0.0}]
    return out


def validation_table(n_seeds: int = 300, noises=(0.0, 0.1, 0.2), K: int = 12) -> dict:
    """Share of planted runs (configurations for bistability and drift) given their planted label, by noise level
    (design note, section 5.3)."""
    out: dict = {}
    for noise in noises:
        hit: dict = {}
        tot: dict = {}
        for seed in range(n_seeds):
            for reg, rs in planted_runs(np.random.default_rng(seed), K=K, noise=noise).items():
                if reg in ("bistability", "drift"):
                    labs = [classify_config(rs)["label"]]
                else:
                    labs = [classify_run(r["x"], r["support"], r["sigma"]).label for r in rs]
                tot[reg] = tot.get(reg, 0) + len(labs)
                hit[reg] = hit.get(reg, 0) + sum(lab == reg for lab in labs)
        out[f"{noise:g}"] = {r: hit[r] / tot[r] for r in tot}
    return out
