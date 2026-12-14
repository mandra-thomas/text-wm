"""W9 v2: the house iterated loop on CPU (notes/research/W9v2_design.md, sections 3 to 6).

One run of a configuration:

    q_{-1}      = the start predictor (exact interventional, or with the goal-take log-odds shifted by `start` nats)
    for k = 0, 1, ..., rounds - 1:
        pi_k    = collector driven by the planner on q_{k-1}    (or on q_{-1} in every round when `freeze`)
        D_k     = N real episodes of pi_k                       (sample learner; the population learner uses the
                                                                  exact expectation of D_k instead)
        q_k     = learner(D_0, ..., D_k; retention rho, prior pseudo-count A centred on q_{-1}, previous q_{k-1})
        record  metrics of q_k and of pi_k

Visitation is policy-dependent by construction: in the house the planner decides whether to look or take, so which
histories are reached (and which cells get data) depends on the predictor. Collection is endogenous: D_k comes from
the policy built on the previous predictor.

Metrics per round (all on fixed sets, identical across configurations of one generator):
  error_seen    mean signed log-odds error of q_k against the exact interventional probability, over the goal takes on
                the PANEL's "seen" cells (the goal object was seen in that box and the take is not settled: the
                decisions where a correct planner takes). Primary trajectory for the regime classifier.
  error_all     the same over all panel cells (goal takes of every box at the panel's decision points).
  support_seen  fresh data on the seen cells in round k, relative to the same collector driven by the exact predictor
                (1: as much data as a correct loop would collect; 0: none; NaN: the reference collects none). Sample
                and neural learners: seen-situation takes (the goal object seen in the box, not tried there, box not
                known locked) in the round's episodes; population learner: exact expected mass on the seen cells.
  probe_*       W9's fixed-probe task-effect measures (evaluate.probe_metrics) on a probe subset.
  behaviour     of the collector pi_k: goal obtained, goal takes per episode, same-information share of goal takes,
                boxes looked into before the first goal take, logged success of goal takes.
  deploy_value  share of episodes in which a same-information agent with no exploration, planning on q_k, obtains the
                goal (common random numbers across rounds and configurations); regret = value with the exact
                predictor minus this.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import evaluate as EV
from wf.research.iterated import exact as X
from wf.research.iterated import learners as LR
from wf.research.iterated.collectors import RealCollector
from wf.research.iterated.planners import PlannerPolicy, PlantedPredictor, deployment

CLIP = 1e-4
PANEL_SEED = 20261214


@dataclass(frozen=True)
class Config:
    gen: str = "LR1"
    planner: str = "soft"           # soft | threshold
    eps: float = 0.2                # exploration of the collector
    priv_mix: float = 0.0           # share of non-random choices made by the privileged component
    priv_kind: str = "informed"     # informed | anti
    learner: str = "sample"         # population | sample
    key: str = "full"               # sample learner's cell key: full | summary
    N: int = 1000                   # episodes per round
    rho: float = 0.0                # retention (0 fresh, 1 accumulate)
    A: float = 0.0                  # prior pseudo-count, centred on the start predictor
    start: float = 0.0              # planted shift of the start predictor (nats)
    rounds: int = 12
    seed: int = 0
    freeze: bool = False            # noise-floor control: the collector always plans on the start predictor
    temperature: float = 0.05
    tau: float = 0.5
    prior_shift: float | None = None    # centre of the prior (planted shift, nats); None: the start predictor

    def cid(self) -> str:
        d = {k: v for k, v in asdict(self).items() if v is not None}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def family(self) -> dict:
        """Everything but start and seed: the configuration whose runs are classified together."""
        d = asdict(self)
        d.pop("start"); d.pop("seed")
        return d


def _logit(p: float) -> float:
    p = min(max(float(p), CLIP), 1 - CLIP)
    return float(np.log(p / (1 - p)))


# ---------------------------------------------------------------------------------------------- fixed sets


def build_panel(gen: str, n_seen: int = 40, n_other: int = 40, seed: int = PANEL_SEED) -> list[dict]:
    """Decision points of a reference collector (soft planner on the exact predictor, exploration 0.2, no privileged
    component) in goal episodes, goal not yet carried, stratified: `n_seen` points at which the goal object has been
    seen in a box from which it has not yet been tried (a correct planner takes there) and `n_other` other points, at
    most one of each kind per episode. At each point, the six goal takes that are not settled are the cells; a cell is
    "seen" if the object was seen in its box."""
    ref = PlannerPolicy(PlantedPredictor(gen, 0.0), "soft", eps=0.2)
    rng = np.random.default_rng([seed, 3])
    seen_pts: list = []
    other_pts: list = []
    while len(seen_pts) < n_seen or len(other_pts) < n_other:
        for ep in RealCollector(gen, 200).collect(ref, rng):
            if ep.task not in (0, 1):
                continue
            hist, know = [], W.Know()
            cs, co = [], []
            for st in ep.steps:
                if ep.task not in know.carried:
                    s_ok = any(b not in know.tried.get(ep.task, set()) and b not in know.locked
                               for b in know.seen.get(ep.task, set()))
                    (cs if s_ok else co).append((ep.task, tuple(hist), know.copy()))
                hist.append((st.action, st.obs))
                know.update(st.action, st.obs)
            if cs and len(seen_pts) < n_seen:
                seen_pts.append(cs[int(rng.integers(0, len(cs)))])
            if co and len(other_pts) < n_other:
                other_pts.append(co[int(rng.integers(0, len(co)))])
    cells = []
    for task, h, kn in seen_pts + other_pts:
        for b in range(1, W.K + 1):
            q = ("take", task, b)
            p = X.interventional(gen, task, list(h), q)
            if 0.0 < p < 1.0:
                cells.append({"task": task, "hist": h, "query": q, "exact": p,
                              "seen": b in kn.seen.get(task, set()) and b not in kn.tried.get(task, set())})
    return cells


def behaviour_specs(gen: str, n: int, seed: int = PANEL_SEED + 1) -> list:
    """Fixed (task, layout) pairs of goal episodes for the deployment value (common random numbers)."""
    rng = np.random.default_rng([seed, 4])
    out = []
    for _ in range(n):
        task = int(rng.integers(0, 2))
        out.append((task, W.sample_layout(gen, task, rng)))
    return out


def deploy_value(gen: str, policy, specs: list, seed: int) -> float:
    """Share of the fixed goal episodes in which the policy obtains the goal (6 steps)."""
    got = 0
    for i, (task, layout) in enumerate(specs):
        rng = np.random.default_rng([seed, 11, i])
        know, hist = W.Know(), []
        for _ in range(6):
            ai, _ = policy.act(task, know, hist, layout, rng)
            a = W.ACTIONS[ai]
            o = W.step(layout, know.carried, a, rng)
            hist.append((a, o))
            know.update(a, o)
            if task in know.carried:
                got += 1
                break
    return got / len(specs)


def describe_episodes(episodes: list) -> dict:
    goal_eps = [ep for ep in episodes if ep.task in (0, 1)]
    takes = same = succ = got = 0
    looks_before = []
    for ep in goal_eps:
        know = W.Know()
        first = None
        for st in ep.steps:
            a = st.action
            if a[0] == "take" and a[1] == ep.task and ep.task not in know.carried:
                takes += 1
                same += st.chooser == "informed"
                succ += bool(st.obs)
                if first is None:
                    first = len(know.looked)
            know.update(a, st.obs)
        got += ep.task in know.carried
        if first is not None:
            looks_before.append(first)
    n = max(len(goal_eps), 1)
    return {"goal_obtained": got / n, "goal_takes_per_episode": takes / n,
            "same_information_share_of_goal_takes": same / max(takes, 1),
            "logged_goal_take_success": succ / max(takes, 1),
            "boxes_looked_before_first_goal_take": float(np.mean(looks_before)) if looks_before else None}


def seen_takes(episodes: list) -> int:
    """Number of SEEN-SITUATION takes in the episodes: takes of the task-named object, not yet carried, from a box in
    which a look has reported it, from which it has not been tried and which no check has reported locked. These are
    the situations the seen panel cells sample; the count does not depend on the exact histories, so it is defined
    for every collector (review finding 9)."""
    n = 0
    for ep in episodes:
        if ep.task not in (0, 1):
            continue
        know = W.Know()
        for st in ep.steps:
            a = st.action
            if (a[0] == "take" and a[1] == ep.task and ep.task not in know.carried
                    and a[2] in know.seen.get(ep.task, set()) and a[2] not in know.tried.get(ep.task, set())
                    and a[2] not in know.locked):
                n += 1
            know.update(a, st.obs)
    return n


def expected_mass(gen: str, policy, cells: list) -> float:
    """Sum over cells of P(history, take chosen | task) under the policy (proportional to the expected count)."""
    return float(sum(X.joint_weights(gen, c["task"], list(c["hist"]), c["query"], policy).sum() for c in cells))


# ---------------------------------------------------------------------------------------------- one run


class Fixed:
    """The fixed sets of a generator, built once and shared by every configuration."""

    def __init__(self, gen: str, n_probes: int = 120, n_deploy: int = 300, n_seen: int = 40, n_other: int = 40):
        self.gen = gen
        self.panel = build_panel(gen, n_seen, n_other)
        self.seen = [c for c in self.panel if c["seen"]]
        self.probes = EV.build_probe_set(gen, n=n_probes, seed=1)
        self.deploy_specs = behaviour_specs(gen, n_deploy)
        self._ref: dict = {}

    def describe(self) -> dict:
        h = hashlib.sha256(json.dumps([[c["task"], [[list(a), sorted(o) if isinstance(o, frozenset) else o]
                                                   for a, o in c["hist"]], list(c["query"])] for c in self.panel])
                           .encode()).hexdigest()
        return {"gen": self.gen, "panel_cells": len(self.panel), "seen_cells": len(self.seen), "panel_sha256": h,
                "probe_set_sha256": EV.probe_set_sha(self.probes), "n_probes": len(self.probes),
                "n_deploy_episodes": len(self.deploy_specs)}

    def reference(self, cfg: Config) -> dict:
        """The same collector and planner driven by the exact predictor (the support denominators and the regret
        reference): the number of seen-situation takes in N fixed reference episodes (sample and neural learners), its exact expected mass on the seen cells themselves and how many seen cells it can reach
        (population learner), and the deployment value of the exact predictor."""
        key = (cfg.planner, cfg.eps, cfg.priv_mix, cfg.priv_kind, cfg.temperature, cfg.tau, cfg.N)
        if key not in self._ref:
            pol = PlannerPolicy(PlantedPredictor(self.gen, 0.0), cfg.planner, cfg.eps, cfg.priv_mix, cfg.priv_kind,
                                temperature=cfg.temperature, tau=cfg.tau)
            masses = [float(X.joint_weights(self.gen, c["task"], list(c["hist"]), c["query"], pol).sum())
                      for c in self.seen]
            ref_eps = RealCollector(self.gen, cfg.N).collect(pol, np.random.default_rng([PANEL_SEED, 5]))
            self._ref[key] = {"mass_seen": float(sum(masses)), "n_seen_reachable": int(sum(m > 0 for m in masses)),
                              "seen_takes": seen_takes(ref_eps),
                              "deploy_value": deploy_value(self.gen, deployment(pol), self.deploy_specs, 0)}
        return self._ref[key]


def support(fx: "Fixed", cfg: Config, policy, episodes: list | None) -> float:
    """Fresh data on the seen situations in a round, relative to the same collector driven by the exact predictor:
    the rate of seen-situation takes per episode in the round's episodes over the rate in the N fixed reference
    episodes. NaN if the reference has none (the measure is undefined for that collector). For the exact learner the
    episodes are the round's behaviour sample (600 episodes of the collector); the exact mass on the panel's own
    histories (`expected_mass`) is not used, because a collector that never explores cannot reach most of them
    (review finding 9; changed after the first CPU analysis showed it undefined for every never-exploring collector)."""
    ref = fx.reference(cfg)
    if not ref["seen_takes"] or not episodes:
        return float("nan")
    return (seen_takes(episodes) / len(episodes)) / (ref["seen_takes"] / cfg.N)


def errors(pred, cells: list) -> tuple[float, float]:
    e = np.array([_logit(pred.p_success(c["task"], c["hist"], c["query"])) - _logit(c["exact"]) for c in cells])
    return float(e.mean()), float(np.sqrt(np.mean(e * e)))


def run_config(cfg: Config, fx: Fixed, log=None) -> dict:
    t_start = time.time()
    start_pred = PlantedPredictor(cfg.gen, cfg.start)
    prior = start_pred if cfg.prior_shift is None else PlantedPredictor(cfg.gen, cfg.prior_shift)
    ref = fx.reference(cfg)
    chain = LR.Chain(cfg.gen, cfg.N)
    counts: list = []
    prev = start_pred
    rounds = []
    e_seen, e_all = errors(start_pred, fx.seen), errors(start_pred, fx.panel)
    pm = EV.probe_metrics(start_pred.p_success, fx.probes, "probe_")
    initial = {"error_seen": e_seen[0], "error_seen_rms": e_seen[1], "error_all": e_all[0], "error_all_rms": e_all[1],
               "probe_excess_unsettled": pm["probe_excess_unsettled"],
               "probe_excess_unsettled_rms": pm["probe_excess_unsettled_rms"],
               "probe_settled_task_effect": pm["probe_settled_task_effect"],
               "deploy_value": deploy_value(cfg.gen, deployment(PlannerPolicy(start_pred, cfg.planner, 0.0,
                                                                              temperature=cfg.temperature,
                                                                              tau=cfg.tau)), fx.deploy_specs, 0)}
    initial["regret"] = ref["deploy_value"] - initial["deploy_value"]
    for k in range(cfg.rounds):
        t0 = time.time()
        drive = start_pred if cfg.freeze else prev
        pol = PlannerPolicy(drive, cfg.planner, cfg.eps, cfg.priv_mix, cfg.priv_kind, temperature=cfg.temperature,
                            tau=cfg.tau)
        chain.policies.append(pol)
        rng = np.random.default_rng([cfg.seed, k, 1, 9])
        if cfg.learner == "sample":
            eps_k = RealCollector(cfg.gen, cfg.N).collect(pol, rng)
            counts.append(LR.count_round(eps_k, cfg.key))
            learner = LR.SampleLearner(counts, k, cfg.key, cfg.rho, cfg.A, prior, prev)
            learner.start = start_pred
            beh = describe_episodes(eps_k)
            sup = support(fx, cfg, pol, eps_k)
        elif cfg.learner == "population":
            learner = LR.PopulationLearner(chain, k, cfg.rho, cfg.A, prior, prev)
            learner.start = start_pred
            beh_eps = RealCollector(cfg.gen, 600).collect(pol, rng)
            beh = describe_episodes(beh_eps)
            sup = support(fx, cfg, pol, beh_eps)
        else:
            raise ValueError(cfg.learner)
        e_seen, e_all = errors(learner, fx.seen), errors(learner, fx.panel)
        pm = EV.probe_metrics(learner.p_success, fx.probes, "probe_")
        dv = deploy_value(cfg.gen, deployment(PlannerPolicy(learner, cfg.planner, 0.0, temperature=cfg.temperature,
                                                            tau=cfg.tau)), fx.deploy_specs, 0)
        rec = {"round": k, "error_seen": e_seen[0], "error_seen_rms": e_seen[1], "error_all": e_all[0],
               "error_all_rms": e_all[1],
               "support_seen": sup,
               "data_on_seen_cells": float(np.mean([learner.count(c["task"], c["hist"], c["query"]) for c in fx.seen])),
               "probe_excess_unsettled": pm["probe_excess_unsettled"],
               "probe_excess_unsettled_rms": pm["probe_excess_unsettled_rms"],
               "probe_settled_task_effect": pm["probe_settled_task_effect"],
               "deploy_value": dv, "regret": ref["deploy_value"] - dv,
               "collector": beh, "seconds": round(time.time() - t0, 2)}
        rounds.append(rec)
        if log:
            log(f"{cfg.cid()} round {k}: {rec['seconds']} s")
        prev = learner
    return {"config": asdict(cfg), "cid": cfg.cid(), "initial": initial, "rounds": rounds,
            "reference": ref, "seconds": round(time.time() - t_start, 1)}


def write_json_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, default=float))
    os.replace(tmp, path)


def trajectory(res: dict, measure: str = "error_seen") -> tuple[np.ndarray, np.ndarray]:
    """(x, support) for the regime classifier: x[0] is the start predictor's error, x[k+1] round k's."""
    x = np.r_[res["initial"][measure], [r[measure] for r in res["rounds"]]]
    s = np.r_[np.nan, [r["support_seen"] for r in res["rounds"]]]
    return x, s
