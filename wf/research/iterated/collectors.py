"""Experience collectors for W9 (spec sections 3.3 and 5).

RealCollector      episodes in the real house environment. Real feedback.
ModelCollector     model rollouts: every observation is sampled from a predictor (by default the previous round's).
ScheduleCollector  a different collector per round (for example real data in round 0, model rollouts afterwards).
RedrawCollector    selection-removed control: exactly RealCollector's episodes (same random streams), but the reply to
                   LEARN for each take is redrawn from the exact interventional probability given the recorded history.
                   The histories and actions are identical to the real arm's; only selection on hidden state goes.
DecisionCollector  state-distribution contrast: the model learns only the last step of each episode. `prefix` acts up
                   to a uniformly drawn cut; the round's policy makes the last choice. With `prefix` = a fixed reference
                   policy the decision points keep the same distribution in every round; with prefix="own" they are the
                   round's own. Both give the same number of learned decisions. New layouts are drawn every round: reusing
                   an earlier round's episodes would let a predictor trained on their outcomes leak hidden state.
ReplayCollector    B's replayed arm: the actions replayed on fresh layouts. Removes selection but also changes the
                   histories, so it is a secondary control.

Random streams: each `collect` spawns a WORLD stream (tasks and layouts) and an ACTION stream from its generator, so two
arms with the same seed and round share tasks and layouts whatever their policies (common random numbers).

Each collector declares the exact conditional its data follow (`reference(ctx)`), so a wrong reference cannot be
paired with it: `reference(ctx)` returns fn(task, history, query) -> probability, None, or raises where not computed.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import exact as X
from wf.research.iterated.episodes import TrainEpisode


def draw_worlds(gen: str, n: int, world_rng: np.random.Generator) -> list:
    out = []
    for _ in range(n):
        task = int(world_rng.integers(0, 3))
        out.append((task, W.sample_layout(gen, task, world_rng)))
    return out


def _rounds_used(ctx) -> list[int]:
    return [ctx.round] if ctx.mode == "fresh" else list(range(ctx.round + 1))


def _pooled(gen, ctx, joint):
    """Reference for data pooled over the training rounds; `joint(r, t, h, q)` gives round r's state weights."""
    rounds = _rounds_used(ctx)
    n = [len(ctx.data_by_round[r]) for r in rounds]

    def fn(t, h, q):
        return X.success_from_weights(sum(k * joint(r, t, h, q) for k, r in zip(n, rounds)), h, q)
    return fn


class RealCollector:
    kind = "policy"

    def __init__(self, gen: str, n_episodes: int, n_steps: int = 6):
        self.gen, self.n, self.n_steps = gen, int(n_episodes), int(n_steps)
        self.name = f"real_{gen}_n{self.n}_T{self.n_steps}"

    def _episode(self, policy, task, layout, rng, n_steps) -> tuple[list, list, W.Know]:
        know, steps, hist = W.Know(), [], []
        for _ in range(n_steps):
            ai, chooser = policy.act(task, know, list(hist), layout, rng)
            a = W.ACTIONS[ai]
            o = W.step(layout, know.carried, a, rng)
            steps.append(W.Step(a, o, chooser))
            hist.append((a, o))
            know.update(a, o)
        return steps, hist, know

    def collect(self, policy, rng, ctx=None) -> list:
        world, act = rng.spawn(2)
        out = []
        for task, layout in draw_worlds(self.gen, self.n, world):
            steps, _, _ = self._episode(policy, task, layout, act, self.n_steps)
            out.append(W.Episode(self.gen, task, layout, steps, policy.name, policy.eps))
        return out

    def reference(self, ctx):
        return _pooled(self.gen, ctx, lambda r, t, h, q: X.joint_weights(self.gen, t, h, q, ctx.policies[r]))


class RedrawCollector:
    kind = "interventional"

    def __init__(self, inner: RealCollector):
        self.inner, self.gen = inner, inner.gen
        self.name = f"redraw({inner.name})"

    def collect(self, policy, rng, ctx=None) -> list:
        src = self.inner.collect(policy, rng, ctx)               # spawns its two streams first, so the episodes match
        lab = rng.spawn(1)[0]
        out = []
        for ep in src:
            hist, targets = [], []
            for st in ep.steps:
                if st.action[0] == "take":
                    targets.append(bool(lab.random() < X.interventional(self.gen, ep.task, hist, st.action)))
                else:
                    targets.append(st.obs)
                hist.append((st.action, st.obs))
            out.append(TrainEpisode(ep.gen, ep.task, ep.layout, ep.steps, ep.policy, ep.eps, 0, targets))
        return out

    def reference(self, ctx):
        return lambda t, h, q: X.interventional(self.gen, t, h, q)


class ReplayCollector:
    kind = "interventional"

    def __init__(self, inner: RealCollector):
        self.inner, self.gen = inner, inner.gen
        self.name = f"replay({inner.name})"

    def collect(self, policy, rng, ctx=None) -> list:
        src = self.inner.collect(policy, rng, ctx)
        new = rng.spawn(1)[0]
        out = []
        for ep in src:
            layout = W.sample_layout(ep.gen, ep.task, new)
            know, steps = W.Know(), []
            for st in ep.steps:
                o = W.step(layout, know.carried, st.action, new)
                steps.append(W.Step(st.action, o, st.chooser))
                know.update(st.action, o)
            out.append(W.Episode(ep.gen, ep.task, layout, steps, f"replay:{ep.policy}", ep.eps))
        return out

    def reference(self, ctx):
        return lambda t, h, q: X.interventional(self.gen, t, h, q)


class DecisionCollector:
    kind = "decision"

    def __init__(self, gen: str, n_episodes: int, prefix, n_steps: int = 6):
        """prefix: a fixed policy, or "own" (the round's policy makes the prefix too)."""
        self.gen, self.n, self.n_steps, self.prefix = gen, int(n_episodes), int(n_steps), prefix
        self.real = RealCollector(gen, n_episodes, n_steps)
        self.name = f"decision_{gen}_n{self.n}_prefix:{prefix if prefix == 'own' else prefix.name}"

    def collect(self, policy, rng, ctx=None) -> list:
        world, act = rng.spawn(2)
        first = policy if self.prefix == "own" else self.prefix
        out = []
        for task, layout in draw_worlds(self.gen, self.n, world):
            t = int(world.integers(0, self.n_steps))
            steps, hist, know = self.real._episode(first, task, layout, act, t)
            ai, chooser = policy.act(task, know, list(hist), layout, act)
            a = W.ACTIONS[ai]
            steps.append(W.Step(a, W.step(layout, know.carried, a, act), chooser))
            out.append(TrainEpisode(self.gen, task, layout, steps, f"decision:{policy.name}", policy.eps, t))
        return out

    def reference(self, ctx):
        if ctx.mode != "fresh":
            raise NotImplementedError("decision data: the pooled reference is not implemented")
        pol = ctx.policies[ctx.round]
        first = pol if self.prefix == "own" else self.prefix
        return lambda t, h, q: X.observational(self.gen, t, h, q, first, pol)


class ModelCollector:
    kind = "model"

    def __init__(self, gen: str, n_episodes: int, n_steps: int = 6, model=None, source_round: int | None = None):
        """The simulating predictor: `model` if given; else round `source_round`'s predictor in every round (the
        one-generation control); else the previous round's."""
        self.gen, self.n, self.n_steps, self.model = gen, int(n_episodes), int(n_steps), model
        self.source_round = source_round
        self.name = f"model_{gen}_n{self.n}_T{self.n_steps}" + \
            ("" if source_round is None else f"_from{source_round}") + \
            ("" if model is None else f"_{getattr(model, 'name', 'm')}")

    def _model(self, ctx):
        if self.model is not None:
            return self.model
        if ctx is None or not ctx.predictors:
            return None
        return ctx.predictors[-1 if self.source_round is None else self.source_round]

    def collect(self, policy, rng, ctx=None) -> list:
        model = self._model(ctx)
        if model is None:
            raise ValueError("ModelCollector needs a model (no previous predictor in round 0)")
        if policy.requires_layout:
            raise ValueError("model rollouts cannot run a policy that reads the hidden layout")
        world, act = rng.spawn(2)
        out = []
        for task, _ in draw_worlds(self.gen, self.n, world):          # layouts drawn only to keep streams aligned
            know, steps, hist = W.Know(), [], []
            for _ in range(self.n_steps):
                ai, chooser = policy.act(task, know, list(hist), None, act)
                a = W.ACTIONS[ai]
                o = model.sample_obs(task, list(hist), a, act)
                steps.append(W.Step(a, o, chooser))
                hist.append((a, o))
                know.update(a, o)
            out.append(W.Episode(self.gen, task, None, steps, policy.name, policy.eps))
        return out

    def reference(self, ctx):
        if ctx.mode != "fresh":
            raise NotImplementedError("model rollouts: the pooled reference is not implemented")
        model = self._model(ctx)
        return None if model is None else model.p_success


class ScheduleCollector:
    kind = "schedule"

    def __init__(self, by_round: dict, default):
        self.by_round, self.default = dict(by_round), default
        self.name = "schedule(" + ",".join(f"{k}:{v.name}" for k, v in sorted(self.by_round.items())) + \
                    f",else:{default.name})"

    def _for(self, k):
        return self.by_round.get(k, self.default)

    def collect(self, policy, rng, ctx=None) -> list:
        return self._for(ctx.round if ctx is not None else 0).collect(policy, rng, ctx)

    def reference(self, ctx):
        if len({self._for(r).kind for r in _rounds_used(ctx)}) > 1:
            raise NotImplementedError("the pooled reference of rounds with different collectors is not implemented")
        return self._for(ctx.round).reference(ctx)
