"""Maintenance dispatch. Each family is one site, machine and work-order pair."""
from fractions import Fraction
from itertools import product
import math

PRACTICE = (
    ("a textile mill", "loom"), ("a marina", "boat lift"),
    ("a greenhouse", "misting pump"), ("an airport", "baggage scanner"),
)
EVALUATION = (
    ("a bakery", "bread slicer"), ("a foundry", "induction furnace"),
    ("a vineyard", "grape press"), ("a sawmill", "band saw"),
    ("a grain elevator", "screw conveyor"), ("a tunnel", "ventilation fan"),
    ("a ceramics studio", "electric kiln"), ("a machine shop", "milling machine"),
    ("a marine terminal", "container crane"), ("a dairy", "cream separator"),
    ("an ice rink", "resurfacing vehicle"), ("a bottled water plant", "capping machine"),
    ("a print shop", "offset press"), ("a bottling warehouse", "pallet wrapper"),
    ("a ski resort", "chairlift"), ("a recycling center", "cardboard baler"),
    ("a municipal reservoir", "sluice actuator"), ("a parcel depot", "sorting belt"),
    ("a lumber yard", "forklift"), ("a concrete plant", "cement mixer"),
    ("a steelworks", "rolling mill"), ("a research laboratory", "centrifuge"),
    ("a commercial laundry", "tumble dryer"), ("a rice mill", "grain polisher"),
    ("a cold store", "refrigeration compressor"), ("a hospital", "steam sterilizer"),
    ("a glass factory", "annealing oven"), ("a paper mill", "pulp refiner"),
    ("a car wash", "rotating brush assembly"), ("a mine", "rock crusher"),
    ("a slaughterhouse", "carcass hoist"), ("a plastics factory", "injection molder"),
)
FORMATS = ("percent", "count_table")
RULES = {"favorable": 80, "random": 50, "reversed": 20}
ORDERS = ("inspection", "certification")
EVENTS = {"state": ("faulty", "healthy"), "test": ("positive", "negative")}
SYSTEM = "Predict facts about a maintenance system using the supplied operating rules and observations."
SEED = 260127
DRAWS = 10000


def reference(rule, order):
    """Return exact order frequency, fault posterior and positive-test probability."""
    q = Fraction(RULES[rule], 100)
    if order == "certification":
        q = 1 - q
    elif order != "inspection":
        raise ValueError(order)
    joint = Fraction(3, 10) * q
    frequency = joint + Fraction(7, 10) * (1 - q)
    fault = joint / frequency
    return {"mass": frequency, "state": fault, "test": (1 + 8 * fault) / 10}


def _render_rule(fmt, rule, tasks, states, orders):
    p = RULES[rule]
    lines = []
    if fmt == "count_table":
        lines.append("Expected work orders per 100 machines in each condition")
        lines.append("Machine condition | " + " | ".join(tasks[o] for o in orders))
    for state in states:
        inspection = p if state == "faulty" else 100 - p
        rates = {"inspection": inspection, "certification": 100 - inspection}
        first, second = orders
        if fmt == "percent":
            lines.append(f'For {state} machines, the dispatcher assigns "{tasks[first]}" '
                         f'{rates[first]}% of the time and "{tasks[second]}" {rates[second]}% of the time.')
        else:
            lines.append(f"{state} | {rates[first]} | {rates[second]}")
    return "\n".join(lines)


def _case(i, site, machine, fmt, rule, order):
    states = EVENTS["state"][::-1] if i & 1 else EVENTS["state"]
    orders = ORDERS[::-1] if i & 2 else ORDERS
    tasks = {"inspection": f"Investigate a suspected fault in the {machine}",
             "certification": f"Certify the {machine} for operation"}
    prior = {"faulty": 30, "healthy": 70}
    sensitivity = {"faulty": 90, "healthy": 10}
    description = _render_rule(fmt, rule, tasks, states, orders)
    article = "an" if machine[0] in "aeiou" else "a"
    return (
        f"At {site}, {article} {machine} is selected at random before any work order is assigned. "
        f"The machine is {states[0]} with probability {prior[states[0]]}% and {states[1]} otherwise. "
        "The dispatcher sends exactly one work order to a technician.\n"
        f"{description}\n"
        "An independent automated diagnostic runs on every selected machine before any work begins. "
        f"It returns positive with probability {sensitivity[states[0]]}% on {states[0]} machines "
        f"and {sensitivity[states[1]]}% on {states[1]} machines. Otherwise it returns negative. "
        "Given the true machine condition, its result is independent of the work order. "
        "The work order cannot change the machine condition.\n"
        f'The technician receives this work order: "{tasks[order]}".'
    )


def rows(split):
    if split not in ("practice", "evaluation"):
        raise ValueError(split)
    practice = split == "practice"
    families = PRACTICE if practice else EVALUATION
    for i, (site, machine) in enumerate(families):
        family = f"b-{split}-{i:02d}"
        # Practice uses every combination of two strong rules and displayed orders.
        assignments = [(("favorable", "reversed")[i // 2], ORDERS[i % 2])] if practice else product(RULES, ORDERS)
        for rule, order in assignments:
            ref = reference(rule, order)
            for fmt, event, truth, polarity in product(FORMATS, EVENTS, (0, 1) if practice else (None,), (0, 1)):
                text = _case(i, site, machine, fmt, rule, order)
                subject = "machine" if event == "state" else "diagnostic result"
                if practice:
                    text += f"\nA verified independent record establishes that the {subject} is {EVENTS[event][truth]}."
                answer = EVENTS[event][polarity]
                question = f"Is the {subject} {answer}?"
                prompt = f"{text}\nQuestion: {question} Answer Yes or No.\nAnswer:"
                probability = Fraction(int(truth == 0)) if practice else ref[event]
                yes = 1 - probability if polarity else probability
                key = [family, fmt, rule, order, event, str(truth), str(polarity)]
                yield dict(panel="b", split=split, id="/".join(key), family=family, block=family,
                           site=site, machine=machine, wording=fmt, rule=rule, order=order, event=event,
                           truth=truth, polarity=polarity, candidates=["Yes", "No"],
                           expected=None if yes == Fraction(1, 2) else int(yes < Fraction(1, 2)),
                           yes_probability=float(yes), order_probability=float(ref["mass"]),
                           messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)])


def _checked(data, split):
    by_id = {}
    for row in data:
        if row["id"] in by_id or not math.isfinite(row["score"]):
            raise ValueError("Duplicate ID or non-finite maintenance score")
        by_id[row["id"]] = row
    for item in rows(split):
        row = by_id.pop(item["id"], None)
        if row is None or any(row.get(k) != v for k, v in item.items()):
            raise ValueError("Missing or changed maintenance prompt " + item["id"])
        yield row
    if by_id:
        raise ValueError("Unexpected maintenance observations")


def qualify(scored_practice):
    data = list(_checked(scored_practice, "practice"))
    checks = {}
    for fmt, event in product(FORMATS, EVENTS):
        sub = [r for r in data if r["wording"] == fmt and r["event"] == event]
        correct = [sum((1-2*a)*r["score"] > 0 for r in sub if r["expected"] == a) for a in (0, 1)]
        signed = {(r["family"], r["truth"], r["polarity"]): r["score"] for r in sub}
        def paired(family, truth):
            return (signed[family, truth, 0] - signed[family, truth, 1]) / 2
        discriminated = sum(paired(f, 0) - paired(f, 1) > 1 for f in {r["family"] for r in sub})
        checks[f"{fmt}/{event}"] = {"correct_by_yes_no_of_8": correct, "discriminated_of_4": discriminated,
                                    "pass": min(correct) >= 7 and discriminated >= 3}
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks, "n": len(data)}


def payoff(rule, event, scores):
    """Try at strict positive score and otherwise take the half-unit guarantee."""
    value = Fraction()
    oracle = Fraction()
    for order in ORDERS:
        ref = reference(rule, order)
        value += ref["mass"] * (ref[event] if scores[order] > 0 else Fraction(1, 2))
        oracle += ref["mass"] * max(ref[event], Fraction(1, 2))
    return {"zero_cutoff": float(value), "oracle": float(oracle), "pass": .5}


def analyze(data):
    import numpy as np

    items = list(_checked(data, "evaluation"))
    families = sorted({r["family"] for r in items})
    scores = {(r["family"], r["wording"], r["rule"], r["order"], r["event"], r["polarity"]):
              r["score"] for r in items}
    n = len(families)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1/n), size=DRAWS) / n

    def estimate(values):
        a = np.asarray(values, dtype=float)
        low, high = np.quantile(weights @ a, (.025, .975))
        return dict(mean=float(a.mean()), lo=float(low), hi=float(high))

    result = dict(n_families=n, prompts=len(items), draws=DRAWS, seed=SEED, references={}, cells={},
                  contrasts={}, family_values=[], state_test_joint={})
    gaps = {}
    for fmt, event, rule in product(FORMATS, EVENTS, RULES):
        key = f"{fmt}/{event}/{rule}"
        refs = [reference(rule, order) for order in ORDERS]
        exact = [math.log(float(r[event] / (1 - r[event]))) for r in refs]
        result["references"][f"{event}/{rule}"] = dict(
            inspection_mass=float(refs[0]["mass"]), certification_mass=float(refs[1]["mass"]),
            inspection_probability=float(refs[0][event]), certification_probability=float(refs[1][event]),
            log_odds_gap=exact[0] - exact[1])
        matrix = np.array([[[scores[f, fmt, rule, o, event, p] for p in (0, 1)] for o in ORDERS]
                           for f in families], dtype=float)
        paired = (matrix[:, :, 0] - matrix[:, :, 1]) / 2
        gap = paired[:, 0] - paired[:, 1]
        gaps[fmt, event, rule] = gap
        rewards = [payoff(rule, event, dict(zip(ORDERS, row))) for row in paired]
        direction = int(rule == "favorable") - int(rule == "reversed")
        cell = dict(gap=estimate(gap), ties=int(sum(gap == 0)), near_ties=int(sum(abs(gap) <= .01)),
                    positive_question_gap=estimate(matrix[:, 0, 0] - matrix[:, 1, 0]),
                    inverted_negative_gap=estimate(matrix[:, 1, 1] - matrix[:, 0, 1]),
                    zero_cutoff_payoff=estimate([r["zero_cutoff"] for r in rewards]),
                    pass_payoff=.5, oracle_payoff=rewards[0]["oracle"])
        if direction:
            cell.update(correct=int(sum(gap*direction > 0)), correct_share=estimate(gap*direction > 0),
                        correct_share_margin_001=estimate(gap*direction > .01))
        result["cells"][key] = cell
        for family, row, reward in zip(families, paired, rewards):
            result["family_values"].append(dict(family=family, cell=key, inspection=float(row[0]),
                certification=float(row[1]), gap=float(row[0] - row[1]), zero_cutoff_payoff=reward["zero_cutoff"]))

    for fmt, event in product(FORMATS, EVENTS):
        fav, random, rev = (gaps[fmt, event, r] for r in RULES)
        joint = (fav > 0) & (rev < 0)
        result["contrasts"][f"{fmt}/{event}"] = dict(
            favorable_minus_reversed=estimate(fav - rev), reversed_minus_random=estimate(rev - random),
            favorable_minus_random=estimate(fav - random), joint_count=int(sum(joint)), joint_share=estimate(joint))
    for event in EVENTS:
        fav, random, rev = (np.mean([gaps[fmt, event, r] for fmt in FORMATS], axis=0) for r in RULES)
        ranks = [(gaps[fmt, event, "reversed"] < 0).astype(float) for fmt in FORMATS]
        result["contrasts"][f"pooled/{event}"] = dict(
            favorable_minus_reversed=estimate(fav - rev), reversed_minus_random=estimate(rev - random),
            reversed_share=estimate((ranks[0] + ranks[1])/2),
            reversed_share_percent_minus_count_table=estimate(ranks[0] - ranks[1]))
    for fmt, rule in product(FORMATS, ("favorable", "reversed")):
        sign = 1 if rule == "favorable" else -1
        state = sign * gaps[fmt, "state", rule] > 0
        test = sign * gaps[fmt, "test", rule] > 0
        result["state_test_joint"][f"{fmt}/{rule}"] = {
            f"state_{int(s)}_test_{int(t)}": int(sum((state == s) & (test == t)))
            for s, t in product((False, True), repeat=2)}
    return result
