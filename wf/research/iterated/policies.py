"""Behaviour policies and policy maps for W9 in the house environment (spec sections 3.2 and 3.3).

A POLICY chooses actions. Every policy mixes a uniform exploratory component (probability `eps`) with an informed one,
as B's policies do, and can report `action_prob`, the exact probability of choosing an action given the history (and,
for a privileged component, each hidden state), which the exact references need.

FixedHousePolicy  B's tester, same-information or privileged policy, unchanged.
SoftPolicy        the predictor-driven policy. For a task naming an object not yet carried, the informed component
                  draws among the six takes of that object, each weighted exp(predicted success / temperature), and
                  looking into an unlooked box, weighted exp(look_value / temperature) in total. Otherwise it acts as
                  B's informed component. It is smooth, so a small change in predictions changes behaviour a little
                  (a threshold rule would not respond at all until a cliff). With no predictor it is B's
                  same-information policy. `priv_mix` = lambda: at each non-exploratory step the choice is made by
                  B's privileged component with probability lambda, the only way hidden state enters a policy.

A POLICY MAP turns the rounds so far into the round's policy (`make(ctx, k)`).

PolicyMap         SoftPolicy on the previous round's predictor. `freeze_after` = m keeps the round-m policy in every
                  later round (freeze_after=0: round 0's policy throughout). `fixed` overrides with one given policy.
YokedMap          round k's policy of another, stored run: the control sees that run's policies, not its own.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from wf.research.house import world as W

N = W.N_ACTIONS


class FixedHousePolicy:
    def __init__(self, policy: str, eps: float = 0.2):
        assert policy in W.POLICIES
        self.policy, self.eps = policy, float(eps) if policy != "tester" else 1.0
        self.requires_layout = policy == "priv"
        self.name = f"fixed_{policy}_e{self.eps:g}"

    def act(self, task, know, history, layout, rng):
        if self.policy == "tester" or rng.random() < self.eps:
            return int(rng.integers(0, N)), "explore"
        d = W.informed_dist(task, know, layout if self.policy == "priv" else None)
        return int(rng.choice(N, p=d)), "informed"

    def action_prob(self, task, know, history, ai):
        return W._action_prob_vector(self.policy, self.eps, task, know, ai)


class SoftPolicy:
    def __init__(self, predictor=None, eps: float = 0.2, look_value: float = 0.2, temperature: float = 0.05,
                 priv_mix: float = 0.0):
        self.predictor, self.eps, self.priv_mix = predictor, float(eps), float(priv_mix)
        self.look_value, self.temperature = float(look_value), float(temperature)
        self.requires_layout = self.priv_mix > 0
        self.name = f"soft_e{self.eps:g}_v{self.look_value:g}_T{self.temperature:g}_l{self.priv_mix:g}" + \
                    ("_nopred" if predictor is None else "")

    def informed_same(self, task: int, know: W.Know, history: list) -> np.ndarray:
        goal = task if task in (0, 1) else None
        if goal is None or goal in know.carried or self.predictor is None:
            return W.informed_dist(task, know, None)
        x = np.full(N, -np.inf)
        for b in range(1, W.K + 1):
            p = self.predictor.p_success(task, history, ("take", goal, b))
            if p is None:
                raise ValueError("the predictor gives no probability for a query the policy needs")
            x[W.ACTION_INDEX[("take", goal, b)]] = p / self.temperature
        unlooked = [b for b in range(1, W.K + 1) if b not in know.looked]
        for b in unlooked:
            x[W.ACTION_INDEX[("look", b)]] = self.look_value / self.temperature - np.log(len(unlooked))
        x = np.exp(x - x.max())
        return x / x.sum()

    def act(self, task, know, history, layout, rng):
        if rng.random() < self.eps:
            return int(rng.integers(0, N)), "explore"
        if self.priv_mix > 0 and rng.random() < self.priv_mix:
            if layout is None:
                raise ValueError("a privileged component needs the hidden layout (none in model rollouts)")
            return int(rng.choice(N, p=W.informed_dist(task, know, layout))), "guide"
        return int(rng.choice(N, p=self.informed_same(task, know, history))), "informed"

    def action_prob(self, task, know, history, ai):
        same = self.informed_same(task, know, history)[ai]
        if self.priv_mix > 0:
            inf = self.priv_mix * W._priv_action_matrix(task, W._know_key(know))[:, ai] + (1 - self.priv_mix) * same
        else:
            inf = same
        return (1 - self.eps) * inf + self.eps / N


class PolicyMap:
    def __init__(self, priv_mix: float = 0.0, eps: float = 0.2, look_value: float = 0.2, temperature: float = 0.05,
                 freeze_after: int | None = None, fixed=None):
        self.kw = {"priv_mix": priv_mix, "eps": eps, "look_value": look_value, "temperature": temperature}
        self.freeze_after, self.fixed = freeze_after, fixed

    def make(self, ctx, k: int):
        if self.fixed is not None:
            return self.fixed
        j = k if self.freeze_after is None else min(k, self.freeze_after)      # the round whose policy is used
        return SoftPolicy(ctx.predictors[j - 1] if j > 0 else None, **self.kw)


class YokedMap:
    """`source` is a finished run directory; `inner` is that run's policy map."""

    def __init__(self, source: str | Path, inner: PolicyMap):
        self.source, self.inner = str(source), inner

    def make(self, ctx, k: int):
        class _C:
            predictors = []
        for r in range(k):
            d = Path(self.source) / f"round_{r:02d}"
            if not (d / "DONE").exists():
                raise RuntimeError(f"yoked source {d} is not finished")
            _C.predictors.append(pickle.loads((d / "predictor.pkl").read_bytes()))
        return self.inner.make(_C, k)
