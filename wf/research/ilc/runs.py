"""Run types of PB-ILC beyond the growth arms: fixed pessimistic prior (basins) and mixed informed collector (cycles)."""
from __future__ import annotations

import numpy as np

from wf.research.ilc.growth import lo
from wf.research.iterated import house_dynamics as H
from wf.research.iterated import learners as LR
from wf.research.iterated.collectors import RealCollector
from wf.research.iterated.planners import PlannerPolicy, PlantedPredictor, deployment

GEN = "LR1"


def _err(pred, cells):
    q = np.array([pred.p_success(c["task"], c["hist"], c["query"]) for c in cells])
    return float(np.mean(lo(q) - lo(np.array([c["exact"] for c in cells])))), int((q >= 0.5).sum())


def basin_run(N: int, A: float, start: float, seed: int, rounds: int, freeze: bool, path: list, panel: list,
              specs: list, eps: float = 0.05, shift: float = -3.0) -> dict:
    """Threshold planner, same-information collector, fresh data, prior of A pseudo-counts `shift` nats off.
    x[0] is the start predictor. Columns: path error, path cells at or above 0.5, old panel error, goal obtained by
    the deployed planner."""
    s = PlantedPredictor(GEN, start)
    prior = PlantedPredictor(GEN, shift)

    def rec(pred):
        a, n = _err(pred, path)
        dv = H.deploy_value(GEN, deployment(PlannerPolicy(pred, "threshold", 0.0)), specs, 0)
        return [a, n, _err(pred, panel)[0], dv]
    out, counts, prev = [rec(s)], [], s
    for k in range(rounds):
        pol = PlannerPolicy(s if freeze else prev, "threshold", eps)
        ep = RealCollector(GEN, N).collect(pol, np.random.default_rng([seed, k, 1, 9]))
        counts = [{}] * k + [LR.count_round(ep, "summary")]          # fresh data: only the last round is read
        prev = LR.SampleLearner(counts, k, "summary", 0.0, A, prior, None)
        out.append(rec(prev))
    return {"x": np.array(out, dtype=np.float32)}


def cycle_run(planner: str, N: int, seed: int, rounds: int, freeze: bool, panel: list) -> dict:
    """Mixed informed collector (privileged share 0.5, exploration 0.2), fresh data, summary key, exact start.
    root: rounds x 2 tasks x 6 boxes, the estimates at the empty history; panel: the old panel's mean error."""
    s = PlantedPredictor(GEN, 0.0)
    counts, prev, root, pe = [], s, [], [0.0]
    for k in range(rounds):
        pol = PlannerPolicy(s if freeze else prev, planner, 0.2, 0.5, "informed")
        ep = RealCollector(GEN, N).collect(pol, np.random.default_rng([seed, k, 1, 9]))
        counts.append(LR.count_round(ep, "summary"))
        prev = LR.SampleLearner(counts, k, "summary", 0.0, 0.0, s, prev)
        prev.start = s
        root.append([[prev.p_success(t, (), ("take", t, b)) for b in range(1, 7)] for t in (0, 1)])
        pe.append(_err(prev, panel)[0])
    return {"root": np.array(root, dtype=np.float32), "panel": np.array(pe, dtype=np.float32)}
