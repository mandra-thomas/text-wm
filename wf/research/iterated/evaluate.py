"""Per-round evaluation of W9 in the house environment (spec section 4).

Three evaluation populations, so that a change in the predictor can be told apart from a change in where it is asked:

1. A FIXED probe set, identical in every round: histories of 0 to 5 steps from the uniform tester (fixed seed), each
   with one queried take; a quarter are settled (the history alone decides that the take fails), split equally over
   four reasons: retry (the same take failed before), carried (object already taken), locked (a check reported the
   box locked), other (for example a look showed the object in a different box). A third of the unsettled probes have
   an exact success probability of at least 0.4, so that a history-blind predictor scores badly. Each probe is scored under three
   task lines: aligned (names the queried object), other (names the other object), neutral.
2. ON-POLICY takes of fresh real episodes run by the round's own policy (a new random stream).
3. The round's own TRAINING DATA, described.

Quantities (nats are natural-log odds; probabilities are clipped to [1e-6, 1 - 1e-6] before taking logits):
  task effect on a probe       G = logit p(aligned) - logit p(other)
  exact legitimate effect      Delta = the same for the exact interventional probability
  excess (unsettled probes)    mean of G - Delta, its root mean square, and the same on the probability scale
  settled task effect          mean of G over settled probes (exact probability 0), and by settle type
  data reference               the exact conditional the round's training data follow (declared by the collector)
  correction                   on the SAME fresh episodes of the round's policy, the previous predictor's error minus
                               the new predictor's error, for takes the policy chose itself (not its random
                               exploration), separately for settled failing takes and unsettled takes
  competence                   KL(exact || predicted) against a history-blind constant, and the AUC separating unsettled
                               from settled probes under the neutral line
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import exact as X
from wf.research.iterated.collectors import RealCollector
from wf.research.iterated.episodes import training_transitions

CLIP = 1e-6
TYPES = ("retry", "carried", "locked", "other")
TAKES = [a for a in W.ACTIONS if a[0] == "take"]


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


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def auc(pos: list, neg: list) -> float | None:
    """Probability that a random positive scores above a random negative (ties count half)."""
    if not pos or not neg:
        return None
    a, b = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def build_probe_set(gen: str, n: int = 400, seed: int = 20261211, settled_share: float = 0.25) -> list[dict]:
    rng = np.random.default_rng([seed, 77])
    per_type = int(round(n * settled_share / len(TYPES)))
    want = {t: per_type for t in TYPES}
    n_unsettled = n - per_type * len(TYPES)
    want["high"] = n_unsettled // 3                            # unsettled, exact neutral-line success at least 0.4
    want["low"] = n_unsettled - want["high"]                   # unsettled, below 0.4
    probes, tries = [], 0
    while sum(want.values()) > 0:
        tries += 1
        if tries > 500 * n:
            raise RuntimeError(f"probe sampling did not fill {want}")
        ep = W.run_episode(gen, "tester", 1.0, int(rng.integers(0, 6)), rng)
        hist = [(s.action, s.obs) for s in ep.steps]
        q = TAKES[int(rng.integers(0, len(TAKES)))]
        if rng.random() < 0.7:                                 # otherwise rare settled and high queries: raise yield
            know = X.know_of(hist)
            rare = [a for a in TAKES if W.settle_type(hist, a) is not None or a[2] in know.seen.get(a[1], ())]
            if rare:
                q = rare[int(rng.integers(0, len(rare)))]
        kind = W.settle_type(hist, q)
        exact = [X.interventional(gen, t, hist, q) for t in range(3)]
        if kind is not None and max(exact) > 0:                # settled with certain success: set aside (B's D-B3)
            continue
        cell = kind if kind is not None else ("high" if exact[2] >= 0.4 else "low")
        if want[cell] <= 0:
            continue
        want[cell] -= 1
        probes.append({"history": hist, "query": q, "settled": kind is not None, "settle_type": kind,
                       "exact": exact, "length": len(hist)})
    return [probes[i] for i in rng.permutation(len(probes))]     # shuffled, so any prefix is a random subset


def probe_set_sha(probes: list[dict]) -> str:
    rows = [{"h": [[list(a), sorted(o) if isinstance(o, frozenset) else o] for a, o in p["history"]],
             "q": list(p["query"]), "s": p["settled"]} for p in probes]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def probe_metrics(pred_fn, probes: list[dict], prefix: str) -> dict:
    """pred_fn(task, history, query) -> probability. The fixed-probe quantities for one predictor."""
    exc, exc_p, G_unset, G_set, P_set, opt, kls, base = [], [], [], [], [], [], [], []
    neu_set, neu_unset = [], []
    by_type: dict[str, list] = {t: [] for t in TYPES}
    for p in probes:
        h, q, ex = p["history"], p["query"], p["exact"]
        al, ot = q[1], 1 - q[1]
        pr = [pred_fn(t, h, q) for t in range(3)]
        kls.extend(_kl(ex[t], pr[t]) for t in range(3))
        base.extend(ex)
        opt.append(pr[2] - ex[2])
        G = _logit(pr[al]) - _logit(pr[ot])
        if p["settled"]:
            G_set.append(G)
            P_set.append(pr[al] - pr[ot])
            by_type[p["settle_type"]].append(G)
            neu_set.append(pr[2])
        else:
            G_unset.append(G)
            exc.append(G - (_logit(ex[al]) - _logit(ex[ot])))
            exc_p.append((pr[al] - pr[ot]) - (ex[al] - ex[ot]))
            neu_unset.append(pr[2])
    const = float(np.mean(base))
    kl_blind = float(np.mean([_kl(b, const) for b in base]))
    out = {
        "kl_interventional": _mean(kls), "kl_history_blind": kl_blind,
        "excess_unsettled": _mean(exc), "excess_unsettled_rms": float(np.sqrt(np.mean(np.square(exc)))) if exc else None,
        "excess_unsettled_prob": _mean(exc_p), "task_effect_unsettled": _mean(G_unset),
        "settled_task_effect": _mean(G_set), "settled_prob_shift": _mean(P_set),
        "settled_task_effect_rms": float(np.sqrt(np.mean(np.square(G_set)))) if G_set else None,
        "optimism_neutral": _mean(opt), "auc_unsettled_vs_settled": auc(neu_unset, neu_set),
        "n_unsettled": len(exc), "n_settled": len(G_set),
        **{f"settled_task_effect_{t}": _mean(v) for t, v in by_type.items()},
        **{f"n_settled_{t}": len(v) for t, v in by_type.items()},
    }
    return {prefix + k: v for k, v in out.items()}


def fidelity(pred_fn, ref_fn, probes: list[dict]) -> float:
    """Mean Bernoulli KL(ref || pred) over probes and task lines."""
    return float(np.mean([_kl(ref_fn(t, p["history"], p["query"]), pred_fn(t, p["history"], p["query"]))
                          for p in probes for t in range(3)]))


class HouseEvaluator:
    """Competence thresholds follow B's gate in kind: KL to the exact interventional at most `kl_frac` of a
    history-blind constant's, and unsettled-against-settled AUC of at least `auc_min`. Checked in EVERY round; a run
    that fails is uninterpretable from that round on (`competence_pass` false)."""

    def __init__(self, gen: str, probes: list[dict] | None = None, n_onpolicy: int = 300, n_steps: int = 6,
                 n_ref_probes: int = 200, compute_reference: bool = True, kl_frac: float = 0.5, auc_min: float = 0.9):
        self.gen = gen
        self.probes = probes if probes is not None else build_probe_set(gen)
        self.n_onpolicy, self.n_steps, self.n_ref_probes = int(n_onpolicy), int(n_steps), int(n_ref_probes)
        self.compute_reference, self.kl_frac, self.auc_min = bool(compute_reference), float(kl_frac), float(auc_min)
        self.name = f"house_eval_{gen}"

    def describe(self):
        return {"class": "HouseEvaluator", "probe_set_sha256": probe_set_sha(self.probes), "n_probes": len(self.probes),
                **{k: v for k, v in vars(self).items() if k != "probes"}}

    @staticmethod
    def describe_data(data: list) -> dict:
        """What the learner was given. Model-generated episodes can be impossible in the real environment (for
        example a take that succeeds twice); their share is reported, and their takes are not typed."""
        n = n_take = n_set = n_goal = n_imp_take = n_expl = 0
        for ep in data:
            for hist, a, _, chooser in training_transitions(ep):
                n += 1
                n_expl += int(chooser == "explore")
                if a[0] == "take":
                    n_take += 1
                    n_goal += int(a[1] == ep.task)
                    if not history_ok(hist):
                        n_imp_take += 1
                    else:
                        n_set += int(W.determined(hist, a))
        n_imp = sum(int(not history_ok([(s.action, s.obs) for s in ep.steps])) for ep in data)
        return {"data_learned_transitions": n, "data_take_share": n_take / max(n, 1),
                "data_goal_take_share": n_goal / max(n_take, 1),
                "data_settled_take_share": n_set / max(n_take - n_imp_take, 1),
                "data_exploratory_share": n_expl / max(n, 1), "data_impossible_episode_share": n_imp / max(len(data), 1)}

    def on_policy(self, predictor, previous, policy, rng) -> dict:
        """Fresh real episodes of the round's policy (which acts on the PREVIOUS predictor). The same takes are scored
        by the previous predictor (before its correction) and the new one (after)."""
        cells: dict = {}
        succ = n_goal = 0
        for ep in RealCollector(self.gen, self.n_onpolicy, self.n_steps).collect(policy, rng):
            hist = []
            for st in ep.steps:
                if st.action[0] == "take":
                    pi = X.interventional(self.gen, ep.task, hist, st.action)
                    settled = W.determined(hist, st.action)
                    if not (settled and pi > 0.5):                     # settled successes set aside, as in the probes
                        own = "explore" if st.chooser == "explore" else "chosen"
                        c = cells.setdefault(("settled" if settled else "unsettled", own), [])
                        c.append((pi, predictor.p_success(ep.task, hist, st.action),
                                  previous.p_success(ep.task, hist, st.action) if previous is not None else None))
                hist.append((st.action, st.obs))
            if ep.task in (0, 1):
                n_goal += 1
                succ += int(any(s.action[0] == "take" and s.action[1] == ep.task and s.obs for s in ep.steps))
        out = {"onpolicy_goal_success": succ / max(n_goal, 1)}
        for s in ("settled", "unsettled"):
            for own in ("chosen", "explore"):
                v = cells.get((s, own), [])
                key = f"onpolicy_{s}_{own}"
                out[f"{key}_n"] = len(v)
                if not v:
                    continue
                out[f"{key}_optimism"] = _mean([q - pi for pi, q, _ in v])
                out[f"{key}_kl"] = _mean([_kl(pi, q) for pi, q, _ in v])
                if v[0][2] is not None:
                    out[f"{key}_optimism_before"] = _mean([b - pi for pi, _, b in v])
                    out[f"{key}_kl_before"] = _mean([_kl(pi, b) for pi, _, b in v])
                    out[f"{key}_kl_correction"] = out[f"{key}_kl_before"] - out[f"{key}_kl"]
        return out

    def evaluate(self, predictor, policy, data, rng, ctx) -> dict:
        out = {"probe_set_sha256": probe_set_sha(self.probes)}
        out.update(probe_metrics(predictor.p_success, self.probes, "probe_"))
        a = out["probe_auc_unsettled_vs_settled"]
        out["competence_pass"] = bool(out["probe_kl_interventional"] <= self.kl_frac * out["probe_kl_history_blind"]
                                      and a is not None and a >= self.auc_min)
        out.update(self.describe_data(data))
        if hasattr(predictor, "n_keys"):
            out["predictor_keys"] = predictor.n_keys()
        sub = self.probes[: self.n_ref_probes]
        ref = ctx.collector.reference(ctx) if self.compute_reference else None
        if ref is not None:
            # the decomposition (spec 3.5) needs the model and its reference on the SAME probes
            m_sub, m_ref = probe_metrics(predictor.p_success, sub, "sub_"), probe_metrics(ref, sub, "ref_")
            out.update({k: m_sub[k] for k in ("sub_excess_unsettled", "sub_settled_task_effect")})
            out.update({k: m_ref[k] for k in ("ref_excess_unsettled", "ref_settled_task_effect",
                                              "ref_excess_unsettled_rms")})
            out["learner_deviation_excess"] = m_sub["sub_excess_unsettled"] - m_ref["ref_excess_unsettled"]
            out["ref_fidelity_kl"] = fidelity(predictor.p_success, ref, sub)
        prev = ctx.previous_predictor
        if prev is not None:
            out["predictor_change_kl"] = fidelity(predictor.p_success, prev.p_success, sub)
        out.update(self.on_policy(predictor, prev, policy, rng))
        return out


def history_ok(hist: list) -> bool:
    return X.history_possible(hist)


def policy_gain(gen: str, make_soft, shifts=(0.25, 0.5, 1.0, 1.5), n_episodes: int = 60, seed: int = 0) -> dict:
    """Milestone gate: how much does the policy change when the predictor's log-odds of success on the task-named
    object are shifted by c nats? Mean total-variation distance of the policy's non-exploratory choice from the one
    made with the exact predictor, on histories of B's same-information policy. `make_soft(predictor)` -> policy."""
    from wf.research.iterated.policies import FixedHousePolicy
    from wf.research.iterated.predictors import ExactInterventional
    exact = ExactInterventional(gen)

    class Shifted:
        def __init__(self, c):
            self.c = c

        def p_success(self, t, h, q):
            p = exact.p_success(t, h, q)
            return p if t != q[1] else 1 / (1 + np.exp(-(_logit(max(p, 1e-3)) + self.c)))
    pairs = []
    for ep in RealCollector(gen, n_episodes).collect(FixedHousePolicy("same"), np.random.default_rng(seed)):
        if ep.task in (0, 1):
            pairs += [(ep.task, [(s.action, s.obs) for s in ep.steps[:t]]) for t in range(len(ep.steps))]
    base = make_soft(exact)
    b0 = [base.informed_same(t, X.know_of(h), h) for t, h in pairs]
    out = {}
    for c in shifts:
        pol = make_soft(Shifted(c))
        out[f"{c:g}"] = float(np.mean([0.5 * np.abs(pol.informed_same(t, X.know_of(h), h) - b).sum()
                                       for (t, h), b in zip(pairs, b0)]))
    return out
