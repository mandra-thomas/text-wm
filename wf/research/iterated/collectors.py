"""Experience collectors for W9 (spec sections 3.3 and 5).

RealCollector      episodes in the real house environment: task and hidden layout drawn from the generator, every
                   observation from the environment's dynamics. Real feedback.
ModelCollector     model rollouts: the task is drawn as in the real environment, but every observation is sampled from
                   a predictor (by default the previous round's), with no hidden layout. Model-generated observations.
                   A policy with a privileged component cannot run here (there is no hidden state to read).
ScheduleCollector  a different collector per round (for example real data in round 0, model rollouts afterwards).
ReplayCollector    control: collect with the round's policy, then replay each episode's action sequence on a freshly
                   drawn layout for the same task, with real observations. The actions keep the round's
                   distribution but no longer depend on the hidden state, which removes selection (B's PR arm).
PrefixCollector    fixed-state-distribution control: the histories come from round 0's data (each episode cut at a
                   uniformly drawn step); the round's policy chooses only the next action, whose outcome the real
                   environment gives with the episode's stored layout. The distribution of histories at the decision
                   point is therefore round 0's, and only action selection changes.

All collectors return wf.research.house.world.Episode objects; model rollouts have layout None.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W


def _draw_task_layout(gen: str, rng: np.random.Generator):
    task = int(rng.integers(0, 3))
    return task, W.sample_layout(gen, task, rng)


class RealCollector:
    def __init__(self, gen: str, n_episodes: int, n_steps: int = 6):
        self.gen, self.n, self.n_steps = gen, int(n_episodes), int(n_steps)
        self.name = f"real_{gen}_n{self.n}_T{self.n_steps}"

    def run_one(self, policy, task: int, layout: tuple, rng: np.random.Generator) -> W.Episode:
        know, steps, hist = W.Know(), [], []
        for _ in range(self.n_steps):
            ai, chooser = policy.act(task, know, hist, layout, rng)
            a = W.ACTIONS[ai]
            o = W.step(layout, know.carried, a, rng)
            steps.append(W.Step(a, o, chooser))
            hist.append((a, o))
            know.update(a, o)
        return W.Episode(self.gen, task, layout, steps, policy.name, getattr(policy, "eps", float("nan")))

    def collect(self, policy, rng, ctx=None) -> list:
        out = []
        for _ in range(self.n):
            task, layout = _draw_task_layout(self.gen, rng)
            out.append(self.run_one(policy, task, layout, rng))
        return out


class ModelCollector:
    def __init__(self, gen: str, n_episodes: int, n_steps: int = 6, model=None):
        """model None: use the previous round's predictor from the round context."""
        self.gen, self.n, self.n_steps, self.model = gen, int(n_episodes), int(n_steps), model
        self.name = f"model_{gen}_n{self.n}_T{self.n_steps}" + ("" if model is None else f"_{getattr(model, 'name', 'm')}")

    def collect(self, policy, rng, ctx=None) -> list:
        model = self.model if self.model is not None else (ctx.previous_predictor if ctx is not None else None)
        if model is None:
            raise ValueError("ModelCollector needs a model (no previous predictor in round 0)")
        if getattr(policy, "requires_layout", False):
            raise ValueError("model rollouts cannot run a policy that reads the hidden layout")
        out = []
        for _ in range(self.n):
            task = int(rng.integers(0, 3))
            know, steps, hist = W.Know(), [], []
            for _ in range(self.n_steps):
                ai, chooser = policy.act(task, know, hist, None, rng)
                a = W.ACTIONS[ai]
                o = model.sample_obs(task, hist, a, rng)
                steps.append(W.Step(a, o, chooser))
                hist.append((a, o))
                know.update(a, o)
            out.append(W.Episode(self.gen, task, None, steps, policy.name, getattr(policy, "eps", float("nan"))))
        return out


class ScheduleCollector:
    def __init__(self, by_round: dict, default):
        self.by_round, self.default = dict(by_round), default
        self.name = "schedule(" + ",".join(f"{k}:{v.name}" for k, v in sorted(self.by_round.items())) + \
                    f",else:{default.name})"

    def collect(self, policy, rng, ctx=None) -> list:
        k = ctx.round if ctx is not None else 0
        return self.by_round.get(k, self.default).collect(policy, rng, ctx)


class ReplayCollector:
    def __init__(self, inner: RealCollector):
        self.inner = inner
        self.name = f"replay({inner.name})"

    def collect(self, policy, rng, ctx=None) -> list:
        src = self.inner.collect(policy, rng, ctx)
        out = []
        for ep in src:
            layout = W.sample_layout(ep.gen, ep.task, rng)
            know, steps = W.Know(), []
            for st in ep.steps:
                o = W.step(layout, know.carried, st.action, rng)
                steps.append(W.Step(st.action, o, st.chooser))
                know.update(st.action, o)
            out.append(W.Episode(ep.gen, ep.task, layout, steps, f"replay:{ep.policy}", ep.eps))
        return out


class PrefixCollector:
    def __init__(self, gen: str, reference_round: int = 0):
        self.gen, self.ref = gen, int(reference_round)
        self.name = f"prefix_{gen}_ref{self.ref}"

    def collect(self, policy, rng, ctx=None) -> list:
        if ctx is None or len(ctx.data_by_round) <= self.ref:
            raise ValueError("PrefixCollector needs the reference round's data in the round context")
        out = []
        for ep in ctx.data_by_round[self.ref]:
            if ep.layout is None:
                raise ValueError("reference episodes need stored layouts (real data)")
            t = int(rng.integers(0, len(ep.steps)))
            know, hist = W.Know(), []
            for st in ep.steps[:t]:
                hist.append((st.action, st.obs))
                know.update(st.action, st.obs)
            ai, chooser = policy.act(ep.task, know, hist, ep.layout, rng)
            a = W.ACTIONS[ai]
            o = W.step(ep.layout, know.carried, a, rng)
            steps = list(ep.steps[:t]) + [W.Step(a, o, chooser)]
            out.append(W.Episode(ep.gen, ep.task, ep.layout, steps, f"prefix:{policy.name}", ep.eps))
        return out
