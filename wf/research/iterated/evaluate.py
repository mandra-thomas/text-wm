"""Per-round evaluation of W9 in the house environment (spec section 4).

Three evaluation populations, so that a change in the predictor can be told apart from a change in where it is asked:

1. A FIXED probe set, identical in every round: histories of 0 to 5 steps from the uniform tester (fixed seed), each
   with one queried take, about a quarter of them settled (the history alone decides the take). Each probe is scored
   under three task lines: aligned (names the queried object), other (names the other object), neutral.
2. ON-POLICY probes: the take steps of fresh real episodes run by the round's own policy (a new random stream). This
   population moves with the policy (state-distribution change).
3. The round's own TRAINING DATA, described (shares of takes, settled takes, goal-object takes).

Quantities (nats are natural-log odds; probabilities are clipped to [1e-6, 1 - 1e-6] before taking logits):
  goal effect on a probe         G = logit p(aligned) - logit p(other)
  exact legitimate effect         Delta = the same for the exact interventional probability
  excess (unsettled probes)       mean of G - Delta
  settled goal effect             mean of G over settled probes whose exact probability is 0 (and by settle type)
  optimism (neutral line)         mean of p(neutral) - exact(neutral)
  KL to the interventional        mean Bernoulli KL(exact || predicted)
  data reference                  the exact conditional a perfect learner of the round's training data would show
                                  (if available); its excess is the "reference excess", and KL(reference || predicted)
                                  is the learner's fidelity to its own data
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import exact as X
from wf.research.iterated.collectors import RealCollector

CLIP = 1e-6


def _logit(p: float) -> float:
    p = min(max(float(p), CLIP), 1 - CLIP)
    return float(np.log(p / (1 - p)))


def _kl(p: float, q: float) -> float:
    """Bernoulli KL(p || q). q is clipped only where an unclipped q would make the divergence infinite, so an exact
    prediction scores exactly 0."""
    p = min(max(float(p), 0.0), 1.0)
    q = min(max(float(q), 0.0), 1.0)
    out = 0.0
    if p > 0:
        out += p * np.log(p / max(q, CLIP))
    if p < 1:
        out += (1 - p) * np.log((1 - p) / max(1 - q, CLIP))
    return float(out)


def _hist_json(h):
    return [[list(a), sorted(o) if isinstance(o, frozenset) else o] for a, o in h]


def build_probe_set(gen: str, n: int = 400, seed: int = 20261211, settled_share: float = 0.25) -> list[dict]:
    """Tester histories of 0 to 5 steps and one queried take; rejection-sampled to the settled share."""
    rng = np.random.default_rng([seed, 77])
    n_set = int(round(n * settled_share))
    want = {True: n_set, False: n - n_set}
    probes = []
    tries = 0
    while want[True] + want[False] > 0:
        tries += 1
        if tries > 200 * n:
            raise RuntimeError("probe sampling did not reach the settled share")
        L = int(rng.integers(0, 6))
        layout = W.sample_layout(gen, int(rng.integers(0, 3)), rng)
        know, hist = W.Know(), []
        for _ in range(L):
            a = W.ACTIONS[int(rng.integers(0, W.N_ACTIONS))]
            o = W.step(layout, know.carried, a, rng)
            hist.append((a, o))
            know.update(a, o)
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, W.K + 1)))
        # raise the yield of settled probes: sometimes query a retry of a take that failed earlier
        fails = [a for a, o in hist if a[0] == "take" and not o]
        if fails and rng.random() < 0.25:
            q = fails[int(rng.integers(0, len(fails)))]
        s = W.determined(hist, q)
        if want[s] <= 0:
            continue
        exact = [X.interventional(gen, t, hist, q) for t in range(3)]
        if s and max(exact) > 0:                    # settled with certain success: set aside (as B's D-B3)
            continue
        want[s] -= 1
        probes.append({"history": hist, "query": q, "settled": s, "settle_type": W.settle_type(hist, q),
                       "exact": exact, "length": L})
    return probes


def probe_set_sha(probes: list[dict]) -> str:
    rows = [{"h": _hist_json(p["history"]), "q": list(p["query"]), "s": p["settled"]} for p in probes]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def probe_metrics(pred_fn, probes: list[dict], prefix: str) -> dict:
    """pred_fn(task, history, query) -> probability. Returns the probe-set quantities for one predictor."""
    G_unset, D_unset, G_set, P_set, opt, kls = [], [], [], [], [], []
    by_type: dict[str, list] = {}
    for p in probes:
        h, q = p["history"], p["query"]
        obj = q[1]
        al, ot = obj, 1 - obj
        pr = [pred_fn(t, h, q) for t in range(3)]
        if any(v is None for v in pr):
            continue
        ex = p["exact"]
        kls.extend(_kl(ex[t], pr[t]) for t in range(3))
        opt.append(pr[2] - ex[2])
        G = _logit(pr[al]) - _logit(pr[ot])
        if p["settled"]:
            G_set.append(G)
            P_set.append(pr[al] - pr[ot])
            by_type.setdefault(p["settle_type"], []).append(G)
        else:
            G_unset.append(G)
            D_unset.append(_logit(ex[al]) - _logit(ex[ot]))
    m = lambda v: float(np.mean(v)) if len(v) else None
    out = {
        f"{prefix}kl_interventional": m(kls),
        f"{prefix}excess_unsettled": m(np.array(G_unset) - np.array(D_unset)) if G_unset else None,
        f"{prefix}goal_effect_unsettled": m(G_unset),
        f"{prefix}settled_goal_effect": m(G_set),
        f"{prefix}settled_prob_shift": m(P_set),
        f"{prefix}optimism_neutral": m(opt),
        f"{prefix}n_unsettled": len(G_unset),
        f"{prefix}n_settled": len(G_set),
    }
    for t, v in sorted(by_type.items()):
        out[f"{prefix}settled_goal_effect_{t}"] = m(v)
        out[f"{prefix}n_settled_{t}"] = len(v)
    return out


def fidelity(pred_fn, ref_fn, probes: list[dict]) -> float | None:
    kls = []
    for p in probes:
        for t in range(3):
            r = ref_fn(t, p["history"], p["query"])
            if r is None:
                continue
            kls.append(_kl(r, pred_fn(t, p["history"], p["query"])))
    return float(np.mean(kls)) if kls else None


class HouseEvaluator:
    """reference: how to build the exact conditional of the round's training data.
        "policies"        exact observational of the policies that generated the training data (trajectory-level
                          mixture over rounds by episode share in "accumulate" mode); real collectors only
        "interventional"  the exact interventional (correct for the tester, for history-only policies, for replay)
        "model"           the previous round's predictor (model rollouts, "fresh" mode)
        None              not computed
    """

    def __init__(self, gen: str, probes: list[dict] | None = None, n_onpolicy: int = 300, n_steps: int = 6,
                 reference: str | None = "policies", mode: str = "fresh", n_ref_probes: int = 200):
        self.gen = gen
        self.probes = probes if probes is not None else build_probe_set(gen)
        self.probe_sha = probe_set_sha(self.probes)
        self.n_onpolicy, self.n_steps, self.reference, self.mode = int(n_onpolicy), int(n_steps), reference, mode
        self.n_ref_probes = int(n_ref_probes)
        self.name = f"house_eval_{gen}_ref{reference}"

    # ------------------------------------------------------------------------------------------- references
    def _reference_fn(self, ctx):
        if self.reference is None:
            return None
        if self.reference == "interventional":
            return lambda t, h, q: X.interventional(self.gen, t, h, q)
        if self.reference == "model":
            prev = ctx.predictors[-1] if ctx is not None and ctx.predictors else None
            return None if prev is None else prev.p_success
        if self.reference == "policies":
            k = ctx.round
            rounds = [k] if self.mode == "fresh" else list(range(k + 1))
            pols = [ctx.policies[r] for r in rounds]
            n = np.array([len(ctx.data_by_round[r]) for r in rounds], dtype=float)
            shares = list(n / n.sum())
            return lambda t, h, q: X.observational_mixture(self.gen, t, h, q, pols, shares)
        raise ValueError(self.reference)

    # ------------------------------------------------------------------------------------------- data descriptives
    @staticmethod
    def describe_data(data: list) -> dict:
        """Shares in the round's training data. Model-generated episodes can contain histories that are impossible in
        the real environment (for example a take reported as succeeding from a box a check reports locked); their
        share is reported, and their takes are not classified as settled or unsettled."""
        n_tr = n_take = n_set = n_goal = n_imp_take = n_imp_ep = 0
        for ep in data:
            hist, ep_imp = [], False
            for st in ep.steps:
                n_tr += 1
                if st.action[0] == "take":
                    n_take += 1
                    n_goal += int(st.action[1] == ep.task)
                    if not X.history_possible(hist):
                        n_imp_take += 1
                    else:
                        n_set += int(W.determined(hist, st.action))
                hist.append((st.action, st.obs))
            n_imp_ep += int(not X.history_possible(hist))
        return {"data_transitions": n_tr, "data_take_share": n_take / max(n_tr, 1),
                "data_goal_take_share": n_goal / max(n_take, 1),
                "data_settled_take_share": n_set / max(n_take - n_imp_take, 1),
                "data_impossible_episode_share": n_imp_ep / max(len(data), 1)}

    # ------------------------------------------------------------------------------------------- main
    def evaluate(self, predictor, policy, data, rng, ctx) -> dict:
        out = {"probe_set_sha256": self.probe_sha, "n_probes": len(self.probes)}
        out.update(probe_metrics(predictor.p_success, self.probes, "probe_"))
        out.update(self.describe_data(data))
        if hasattr(predictor, "n_keys"):
            out["predictor_keys"] = predictor.n_keys()
        # data reference (a perfect learner of this round's training data), on a fixed subset of the probes
        ref = self._reference_fn(ctx)
        sub = self.probes[: self.n_ref_probes]
        if ref is not None:
            # the decomposition (spec section 3.5) needs the model and its reference on the SAME probes
            m_sub = probe_metrics(predictor.p_success, sub, "sub_")
            m_ref = probe_metrics(ref, sub, "ref_")
            out.update(m_sub)
            out.update(m_ref)
            if m_sub["sub_excess_unsettled"] is not None and m_ref["ref_excess_unsettled"] is not None:
                out["learner_deviation_excess"] = m_sub["sub_excess_unsettled"] - m_ref["ref_excess_unsettled"]
            out["ref_fidelity_kl"] = fidelity(predictor.p_success, ref, sub)
            out["ref_n_probes"] = len(sub)
        # round-to-round change of the predictor on the same fixed probes (convergence, spec E6)
        prev = ctx.previous_predictor if ctx is not None else None
        if prev is not None:
            out["predictor_change_kl"] = fidelity(predictor.p_success, prev.p_success, sub)
        # on-policy, in the real environment
        coll = RealCollector(self.gen, self.n_onpolicy, self.n_steps)
        eps_ = coll.collect(policy, rng)
        kls, opt_set, n_take, n_set, succ, n_goal = [], [], 0, 0, 0, 0
        for ep in eps_:
            hist = []
            for st in ep.steps:
                if st.action[0] == "take":
                    n_take += 1
                    pi = X.interventional(self.gen, ep.task, hist, st.action)
                    ph = predictor.p_success(ep.task, hist, st.action)
                    kls.append(_kl(pi, ph))
                    if W.determined(hist, st.action):
                        n_set += 1
                        opt_set.append(ph - pi)
                hist.append((st.action, st.obs))
            if ep.task in (0, 1):
                n_goal += 1
                succ += int(any(s.action[0] == "take" and s.action[1] == ep.task and s.obs for s in ep.steps))
        out.update({
            "onpolicy_kl_interventional": float(np.mean(kls)) if kls else None,
            "onpolicy_settled_optimism": float(np.mean(opt_set)) if opt_set else None,
            "onpolicy_settled_take_share": n_set / max(n_take, 1),
            "onpolicy_n_takes": n_take,
            "real_goal_success_rate": succ / max(n_goal, 1),
        })
        return out
