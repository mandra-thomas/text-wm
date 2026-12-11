"""Behaviour policies for W9 in the house environment (spec section 3.2).

Every policy mixes an exploratory component (uniform over the 24 actions, probability `eps`) with an informed one, as
B's policies do. Every policy can report `action_prob`, the exact probability of choosing an action given the history
(and, for a privileged component, each hidden state), which is what the exact observational references need.

FixedHousePolicy      B's tester, same-information or privileged policy (wf.research.house.world.policy_dist),
                      unchanged across rounds: the fixed-policy control.
PredictorGreedyPolicy the policy-improvement step. Its informed component uses the current predictor: for a task that
                      names an object not yet carried, it takes that object from the box with the highest predicted
                      success if that prediction reaches `threshold`; otherwise it looks into a box not yet looked
                      into; when none is left, it tries the best-predicted take. For the neutral task, or once the
                      goal object is carried, it behaves like B's informed component (look, else check).
                      With `priv_mix` = lambda > 0, at each step the informed choice is made by B's privileged
                      component with probability lambda (a step-level mixture): this is the only way hidden-state
                      information enters a W9 policy, and it is what creates selection.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W

N = W.N_ACTIONS
_UNI = np.full(N, 1.0 / N)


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


class PredictorGreedyPolicy:
    def __init__(self, predictor, eps: float = 0.2, threshold: float = 0.5, priv_mix: float = 0.0, label: str = ""):
        self.predictor, self.eps, self.threshold, self.priv_mix = predictor, float(eps), float(threshold), float(priv_mix)
        self.requires_layout = self.priv_mix > 0
        self.name = f"greedy_e{self.eps:g}_t{self.threshold:g}_l{self.priv_mix:g}{('_' + label) if label else ''}"

    # informed same-information component: a distribution over actions (deterministic where the rule is)
    def informed_same(self, task: int, know: W.Know, history: list) -> np.ndarray:
        goal = task if task in (0, 1) else None
        if goal is None or goal in know.carried or self.predictor is None:
            return W.informed_dist(task, know, None)
        p = np.zeros(N)
        preds = [self.predictor.p_success(task, history, ("take", goal, b)) for b in range(1, W.K + 1)]
        best = int(np.argmax(preds))                     # ties: lowest box
        if preds[best] >= self.threshold:
            p[W.ACTION_INDEX[("take", goal, best + 1)]] = 1.0
            return p
        unlooked = [b for b in range(1, W.K + 1) if b not in know.looked]
        if unlooked:
            for b in unlooked:
                p[W.ACTION_INDEX[("look", b)]] = 1.0 / len(unlooked)
            return p
        p[W.ACTION_INDEX[("take", goal, best + 1)]] = 1.0
        return p

    def act(self, task, know, history, layout, rng):
        if rng.random() < self.eps:
            return int(rng.integers(0, N)), "explore"
        if self.priv_mix > 0 and rng.random() < self.priv_mix:
            if layout is None:
                raise ValueError("a privileged component needs the hidden layout (not available in model rollouts)")
            return int(rng.choice(N, p=W.informed_dist(task, know, layout))), "guide"
        return int(rng.choice(N, p=self.informed_same(task, know, history))), "informed"

    def action_prob(self, task, know, history, ai):
        same = self.informed_same(task, know, history)[ai]
        if self.priv_mix > 0:
            priv = W._priv_action_matrix(task, W._know_key(know))[:, ai]
            inf = self.priv_mix * priv + (1 - self.priv_mix) * same
        else:
            inf = same
        return (1 - self.eps) * inf + self.eps / N
