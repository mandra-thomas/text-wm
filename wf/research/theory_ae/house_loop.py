"""Exact iterated learning in the house (notes/research/iterated_learning_dynamics.md, section 6). Exploratory.

Population dynamics only: the round-k predictor is the EXACT logged conditional of the round-k policy (W9's
`ExactLearner`, fresh mode), so there is no sampling error in the predictor; behaviour statistics of each round's policy
are Monte Carlo over fresh episodes with real hidden layouts. W9's modules (`wf/research/iterated/`, copied unchanged
from origin/research/W9-iterated at 69f5fc7) supply the policy rule, the exact learner and the fixed probe set.

Two privileged components, mixed step by step with the predictor-driven same-information component (W9's priv_mix):
  informed       B's privileged player (takes where it knows the goal can be taken, otherwise searches);
  anti           takes the goal object uniformly from the boxes where the take would FAIL (defined here).

    python -m wf.research.theory_ae.house_loop --rounds 4 --probes 120 --episodes 300 --out notes/research/theory_ae_house_loop.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import evaluate as EV
from wf.research.iterated import exact as X
from wf.research.iterated.policies import SoftPolicy
from wf.research.iterated.predictors import ExactInterventional, ExactLearner

GEN = "LR1"
# success mask of take(obj, box) over hidden states (object there and box unlocked)
SUCC = np.zeros((2, W.K, W.N_STATES), dtype=bool)
for _g, _loc in ((0, W.S_LOC0), (1, W.S_LOC1)):
    for _b in range(1, W.K + 1):
        SUCC[_g, _b - 1] = (_loc == _b) & (W.S_LOCKS[:, _b - 1] == 0)
N_FAIL = W.K - SUCC.sum(axis=1)                                      # (2, N_STATES): boxes where a take fails


class AntiSoftPolicy(SoftPolicy):
    """SoftPolicy whose privileged component is anti-informed: for a goal task with the goal not carried, it takes the
    goal object uniformly from the boxes where the take would fail in the hidden state; otherwise it acts as B's
    same-information informed component."""

    def _anti_row(self, task, know, layout):
        goal = task if task in (0, 1) else None
        if goal is None or goal in know.carried:
            return W.informed_dist(task, know, None)
        zi = int(np.flatnonzero((W.S_LOC0 == layout[0]) & (W.S_LOC1 == layout[1])
                                & np.all(W.S_LOCKS == np.array(layout[2]), axis=1))[0])
        p = np.zeros(W.N_ACTIONS)
        for b in range(1, W.K + 1):
            if not SUCC[goal, b - 1, zi]:
                p[W.ACTION_INDEX[("take", goal, b)]] = 1.0 / N_FAIL[goal, zi]
        return p

    def act(self, task, know, history, layout, rng):
        if rng.random() < self.eps:
            return int(rng.integers(0, W.N_ACTIONS)), "explore"
        if self.priv_mix > 0 and rng.random() < self.priv_mix:
            return int(rng.choice(W.N_ACTIONS, p=self._anti_row(task, know, layout))), "guide"
        return int(rng.choice(W.N_ACTIONS, p=self.informed_same(task, know, history))), "informed"

    def action_prob(self, task, know, history, ai):
        same = self.informed_same(task, know, history)[ai]
        goal = task if task in (0, 1) else None
        if goal is None or goal in know.carried:
            col = W.informed_dist(task, know, None)[ai]
        else:
            a = W.ACTIONS[ai]
            if a[0] == "take" and a[1] == goal:
                col = (~SUCC[goal, a[2] - 1]) / N_FAIL[goal]
            else:
                col = 0.0
        return (1 - self.eps) * (self.priv_mix * col + (1 - self.priv_mix) * same) + self.eps / W.N_ACTIONS


def make_policy(kind: str, predictor, lam: float):
    cls = AntiSoftPolicy if kind == "anti" else SoftPolicy
    return cls(predictor, eps=0.2, look_value=0.2, temperature=0.05, priv_mix=lam)


def behaviour(policy, n: int, seed: int) -> dict:
    """Monte Carlo statistics of the policy over n fresh object-task episodes (6 steps, real layouts):
    visited states   mean number of boxes looked into before the first goal take (episodes with a goal take);
    action selection goal takes per episode, and the share of them made by the same-information component;
    information      mean exact logged-minus-interventional log odds over the goal takes taken (coupling);
    outcomes         logged success rate of goal takes, and the share of episodes in which the goal is taken."""
    rng = np.random.default_rng([seed, 5])
    looks_before, takes, same_takes, succ, got, coupling = [], 0, 0, 0, 0, []
    for _ in range(n):
        task = int(rng.integers(0, 2))
        layout = W.sample_layout(GEN, task, rng)
        know, hist, first = W.Know(), [], None
        for _ in range(6):
            ai, who = policy.act(task, know, hist, layout, rng)
            a = W.ACTIONS[ai]
            if a[0] == "take" and a[1] == task and task not in know.carried:
                takes += 1
                same_takes += who == "informed"
                if first is None:
                    first = len(know.looked)
                pl = X.observational(GEN, task, hist, a, policy)
                pi = X.interventional(GEN, task, hist, a)
                if pl is not None and 0 < pi < 1 and 0 < pl < 1:
                    coupling.append(float(np.log(pl / (1 - pl)) - np.log(pi / (1 - pi))))
            o = W.step(layout, know.carried, a, rng)
            if a[0] == "take" and a[1] == task and o and task not in know.carried:
                succ += 1
                got += 1
            hist.append((a, o))
            know.update(a, o)
        if first is not None:
            looks_before.append(first)
    return {"boxes_looked_before_first_goal_take": float(np.mean(looks_before)) if looks_before else None,
            "goal_takes_per_episode": takes / n, "same_information_share_of_goal_takes": same_takes / max(takes, 1),
            "logged_goal_take_success": succ / max(takes, 1), "goal_obtained_share": got / n,
            "mean_coupling_nats_at_taken_goal_takes": float(np.mean(coupling)) if coupling else None,
            "n_episodes": n}


def run(kind: str, rounds: int, probes: list, n_episodes: int, lam: float = 0.5, seed: int = 0,
        start: str = "none") -> list:
    """start "none": round 0's same-information component is B's same-information player (no predictor; the
    pre-registered setup). start "exact" (added POST HOC, after the pre-registered run showed that the change of rule
    between round 0 and round 1 dominates): round 0 already uses the soft rule, driven by the exact interventional
    predictor, so that from round 0 to round 1 only the predictor's error changes."""
    unset = [p for p in probes if not p["settled"]]
    pred = ExactInterventional(GEN) if start == "exact" else None
    out = []
    for k in range(rounds):
        policy = make_policy(kind, pred, lam)
        t0 = time.time()
        beh = behaviour(policy, n_episodes, seed * 100 + k)
        learner = ExactLearner(GEN, policy)
        m = EV.probe_metrics(learner.p_success, unset, "")
        out.append({"round": k, "excess_unsettled": m["excess_unsettled"],
                    "excess_unsettled_prob": m["excess_unsettled_prob"],
                    "optimism_neutral": m["optimism_neutral"], "policy_behaviour": beh,
                    "seconds": round(time.time() - t0, 1)})
        print(json.dumps(out[-1]), flush=True)
        pred = learner
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--probes", type=int, default=120)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--kinds", nargs="+", default=["informed", "anti"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    probes = EV.build_probe_set(GEN, n=a.probes)
    res = {"gen": GEN, "lam": 0.5, "policy": "W9 SoftPolicy eps 0.2, look value 0.2, temperature 0.05",
           "probe_set_sha256": EV.probe_set_sha(probes), "n_probes": len(probes),
           "n_unsettled": sum(not p["settled"] for p in probes), "runs": {}}
    # the same-information policy with the exact interventional predictor, for reference (no privileged component)
    for kind in a.kinds:
        res["runs"][kind] = run(kind, a.rounds, probes, a.episodes)
        res["runs"][kind + "|start_exact (post hoc)"] = run(kind, a.rounds, probes, a.episodes, start="exact")
    res["reference_no_privilege_exact_predictor"] = behaviour(SoftPolicy(ExactInterventional(GEN), eps=0.2,
                                                                         look_value=0.2, temperature=0.05),
                                                              a.episodes, 999)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
