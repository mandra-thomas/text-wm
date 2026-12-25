"""Generate fresh six-box predictor rows without opening any model scores."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import pickle

import numpy as np

from wf.research.house import world as house
from wf.research.theory_ae import coarse_mix, mixture_arms

SHARE = 0.10
RATES = (0.2, 0.5)
WORLDS = ("LR1", "LR9")
LINES = ("named", "other", "neutral")
DRAWS = 100_000


def source_forecasts(world, history, query, task, rate):
    comps = mixture_arms.episode_mix(SHARE, ("priv", rate), ("same", rate))
    sources = ("priv", "same")
    before = [house.posterior_weights(world, task, history, policy=policy, eps=rate)
              for policy in sources]
    after = [house.posterior_weights(world, task, history, query, policy, rate)
             for policy in sources]
    mass_before = [float(weights.sum()) for weights in before]
    mass_after = [float(weights.sum()) for weights in after]
    success_mask = house._succ_mask(history, query)
    exact_intervention = house.take_success_prob(world, task, history, query)
    if success_mask is None:
        success_mask = np.zeros(house.N_STATES, dtype=bool)
    source_rates = [float(weights[success_mask].sum() / mass)
                    for weights, mass in zip(after, mass_after, strict=True)]
    priors = np.array([SHARE, 1 - SHARE])
    before_posterior = priors * mass_before / np.dot(priors, mass_before)
    after_posterior = priors * mass_after / np.dot(priors, mass_after)
    query_likelihood = np.array(mass_after) / mass_before
    fixed_prior_update = priors * query_likelihood
    fixed_prior_update /= fixed_prior_update.sum()
    exact = float(np.dot(after_posterior, source_rates))
    reference = mixture_arms.success_prob(world, task, history, query, comps)
    if abs(reference - exact) > 2e-12:
        raise ValueError("Source decomposition disagrees with direct enumeration")
    return {
        "interventional": exact_intervention,
        "episode": exact,
        "step": mixture_arms.success_prob(world, task, history, query, comps, "step"),
        "fixed_post_action_share": float(np.dot(priors, source_rates)),
        "fixed_pre_action_share": float(np.dot(fixed_prior_update, source_rates)),
        "history_only_source": float(np.dot(before_posterior, source_rates)),
        "privileged": source_rates[0],
        "same_information": source_rates[1],
        "source_history": float(before_posterior[0]),
        "source_with_query": float(after_posterior[0]),
        "history_log_likelihood_ratio": math.log(mass_before[0] / mass_before[1]),
        "query_likelihood_by_source": query_likelihood.tolist(),
    }


def load_coarse(archive, expected_hashes):
    result = {}
    for world in WORLDS:
        path = archive / f"coarse_tables_{world}_le5.pkl"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_hashes[path.name]:
            raise ValueError(f"Unexpected coarse table digest for {path.name}")
        result[world] = coarse_mix.c1_sums(pickle.loads(data))
    return result


def family_events(obj, box):
    neighbor = box % house.K + 1
    third = neighbor % house.K + 1
    seen = (("look", box), frozenset({obj}))
    empty = (("look", box), frozenset())
    auxiliary_look = (("look", neighbor), frozenset())
    return {
        "seen_and_empty_look": (empty, seen, auxiliary_look),
        "seen_and_unlocked_check": (seen, auxiliary_look, (("check", neighbor), False)),
        "both_objects_seen": (seen, (("look", neighbor), frozenset({1 - obj})),
                              (("look", third), frozenset())),
        "both_objects_seen_fixed_recency": (seen, (("look", neighbor), frozenset({1 - obj})),
                                             (("look", third), frozenset()),
                                             (("check", third), False)),
        "other_order_shared_lock": (empty, auxiliary_look, (("look", box), frozenset({1 - obj})),
                                      (("look", third), frozenset()), seen),
        "other_order_distinct_lock": (empty, auxiliary_look, (("look", neighbor), frozenset({1 - obj})),
                                        (("look", third), frozenset()), seen),
        "seen_and_failed_take": (seen, auxiliary_look, (("take", obj, neighbor), False)),
        "other_object_seen_only": (empty, (("look", neighbor), frozenset({1 - obj})),
                                    (("check", neighbor), False)),
    }



def render_history(history):
    return [[list(action), sorted(reply) if isinstance(reply, frozenset) else reply]
            for action, reply in history]


def logit(p):
    if not 0 < p < 1:
        raise ValueError("Log odds require an interior outcome probability")
    return math.log(p) - math.log1p(-p)


def contrasts(lines):
    probability_predictions = ("episode", "step", "fixed_post_action_share",
                               "fixed_pre_action_share", "history_only_source",
                               "privileged", "box_blind")
    output = {}
    for name in ("named", "other"):
        line, neutral = lines[name], lines["neutral"]
        d_int = logit(line["interventional"]) - logit(neutral["interventional"])
        d = {key: logit(line[key]) - logit(neutral[key]) - d_int
             for key in probability_predictions if key in line and key in neutral}
        d["pure_excess_scaled"] = SHARE * d["privileged"]
        d["legitimate"] = d_int
        output[f"{name}_minus_neutral"] = d
    a, b = output.values()
    output["named_minus_other"] = {key: value - b[key] for key, value in a.items() if key in b}
    return output


def make_family(world, obj, box, kind, events, rate, coarse):
    query = ("take", obj, box)
    rows, knowledge_keys = [], set()
    if kind == "both_objects_seen_fixed_recency":
        # Both object mentions stay in fixed slots. Swap only the auxiliary actions.
        orders = [(events[2], events[0], events[1], events[3]),
                  (events[3], events[0], events[1], events[2])]
    elif kind.startswith("other_order_"):
        orders = [events, (events[0], events[1], events[3], events[2], events[4])]
    else:
        orders = itertools.permutations(events)
    for order, history in enumerate(orders):
        knowledge = house.Know()
        for action, reply in history:
            knowledge.update(action, reply)
        knowledge_keys.add(house._know_key(knowledge))
        lines = {}
        for role, task in zip(LINES, (obj, 1 - obj, 2), strict=True):
            forecasts = source_forecasts(world, history, query, task, rate)
            if coarse is not None:
                _, coarse_class, _ = coarse_mix.classes(task, history, query)
                p_source, s_source = ("P", "S") if rate == 0.2 else ("P5", "S5")
                coarse_mass = coarse[world][coarse_class]
                value = coarse_mix.mix_p(coarse_mass, [(SHARE, p_source), (1 - SHARE, s_source)])
                if 0 < value < 1:
                    forecasts["box_blind"] = value
            lines[role] = forecasts
        rows.append({"order": order, "history": render_history(history),
                     "lines": lines, "contrasts_nats": contrasts(lines)})
    if len(knowledge_keys) != 1:
        raise ValueError("Terminal knowledge changed")
    for role in LINES:
        values = [row["lines"][role]["interventional"] for row in rows]
        if max(values) - min(values) > 2e-12:
            raise ValueError("Interventional event changed")
    lrs = [row["lines"]["named"]["history_log_likelihood_ratio"] for row in rows]
    tolerance = 2e-12
    return {
        "world": world, "object": obj, "box": box, "family": kind, "rate": rate,
        "query": query, "rows": rows,
        "lowest_history_lr_order": next(i for i, value in enumerate(lrs)
                                        if value <= min(lrs) + tolerance),
        "highest_history_lr_order": next(i for i, value in enumerate(lrs)
                                         if value >= max(lrs) - tolerance),
    }


def mc_from_scalar(world, history, query, task, rate, seed):
    """Sample layouts, weight forced actions and integrate or sample their replies.

    Unlike the reference implementation, policy calls are scalar on layouts.
    The scalar environment step is used for the query, which is deterministic.
    Reply factors for past looks are computed directly from their miss rule.
    """
    rng = np.random.default_rng(seed)
    layouts = house._states_layouts()
    counts = rng.multinomial(DRAWS, house.prior_vector(world, task))
    inclusive, successes, exclusive, pre = [], [], [], []
    for layout, n in zip(layouts, counts, strict=True):
        if n == 0:
            continue
        knowledge = house.Know()
        likelihood = 1.0
        probabilities = np.ones(2)
        for action, reply in history:
            for index, policy in enumerate(("priv", "same")):
                probabilities[index] *= house.policy_dist(
                    policy, rate, task, knowledge, layout)[house.ACTION_INDEX[action]]
            if action[0] == "look":
                present = {obj for obj in range(2)
                           if layout[obj] == action[1] and obj not in knowledge.carried}
                likelihood *= ((1 - house.MISS) ** len(reply) *
                               house.MISS ** len(present - reply)) if reply <= present else 0.0
            elif action[0] == "check":
                likelihood *= float(bool(layout[2][action[1] - 1]) == reply)
            else:
                actual = house.step(layout, knowledge.carried, action, rng)
                likelihood *= float(actual == reply)
            knowledge.update(action, reply)
        pre.append((n, likelihood * probabilities[0] * SHARE,
                    likelihood * np.dot(probabilities, [SHARE, 1 - SHARE])))
        for index, policy in enumerate(("priv", "same")):
            probabilities[index] *= house.policy_dist(
                policy, rate, task, knowledge, layout)[house.ACTION_INDEX[query]]
        outcome = house.step(layout, knowledge.carried, query, rng)
        weighted = likelihood * float(np.dot(probabilities, [SHARE, 1 - SHARE]))
        inclusive.append((n, weighted * outcome, weighted))
        successes.append((n, likelihood * SHARE * probabilities[0], weighted))
        exclusive.append((n, likelihood * outcome, likelihood))
    output = {}
    for name, rows in (("episode", inclusive), ("interventional", exclusive),
                       ("source_history", pre), ("source_with_query", successes)):
        count, numerator, denominator = np.array(rows).T
        estimate = np.dot(count, numerator) / np.dot(count, denominator)
        centered = numerator - estimate * denominator
        se = math.sqrt(np.dot(count, centered ** 2) * DRAWS / (DRAWS - 1)) / np.dot(count, denominator)
        output[name] = {"estimate": float(estimate), "se": float(se)}
    return output


def validate_simulation():
    results = []
    history = family_events(0, 1)["both_objects_seen"]
    query = ("take", 0, 1)
    for index, (world, rate) in enumerate(itertools.product(WORLDS, RATES)):
        exact = source_forecasts(world, history, query, 0, rate)
        estimates = mc_from_scalar(world, history, query, 0, rate, 40619 + index)
        for key, row in estimates.items():
            row["exact"] = exact[key]
            row["abs_error"] = abs(row["estimate"] - row["exact"])
            if row["abs_error"] > max(0.004, 6 * row["se"]):
                raise ValueError(f"{world} rate {rate} Monte Carlo mismatch for {key}")
        results.append({"world": world, "rate": rate, "draws": DRAWS, "checks": estimates})
    return results


def complementary():
    """Two actions with identical pre-action information and physical success."""
    history = [(("check", 1), False), (("check", 2), False)]
    output = []
    for rate in RATES:
        rows = [source_forecasts("LR1", history, ("take", obj, 1), 0, rate)
                for obj in (0, 1)]
        for key in ("source_history", "interventional"):
            if abs(rows[0][key] - rows[1][key]) > 2e-12:
                raise ValueError(f"Complementary test failed to match {key}")
        output.append({"rate": rate, "queried_objects": [0, 1], "history": render_history(history),
                       "goal_object": 0, "query_box": 1, "lines": rows})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coarse-root", type=Path)
    parser.add_argument("--coarse-sums", type=Path)
    args = parser.parse_args()
    if (args.coarse_root is None) != (args.coarse_sums is None):
        parser.error("use both coarse options or neither")
    coarse = None
    if args.coarse_root:
        expected = {Path(name).name: digest for digest, name in
                    (line.split() for line in args.coarse_sums.read_text().splitlines())}
        coarse = load_coarse(args.coarse_root, expected)
    families = [
        make_family(world, obj, box, name, events, rate, coarse)
        for world, obj, box, rate in itertools.product(WORLDS, (0, 1), range(1, 7), RATES)
        for name, events in family_events(obj, box).items()
    ]
    for world, rate in itertools.product(WORLDS, RATES):
        selected = [row for row in families if row["world"] == world and row["rate"] == rate]
        gains = []
        for family in selected:
            low = family["rows"][family["lowest_history_lr_order"]]
            high = family["rows"][family["highest_history_lr_order"]]
            gains.append(abs(high["contrasts_nats"]["named_minus_neutral"]["episode"]
                             - low["contrasts_nats"]["named_minus_neutral"]["episode"]))
        if max(gains) < 0.1:
            raise ValueError(f"Matched panel cannot separate episode and length for {world}, {rate}")
    with args.output.open("x") as file:
        json.dump({"families": families, "complementary": complementary(),
                   "monte_carlo": validate_simulation()}, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
