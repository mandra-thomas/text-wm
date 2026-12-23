"""Exact finite worlds, engineered predictors and equal-context scoring."""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as F
from itertools import product
from math import fsum, isclose

BITS = (0, 1)
PRIORS = {"dev": (F(1, 4), F(1, 2), F(3, 4)), "test": (F(3, 10), F(3, 5), F(7, 10))}
CHANNELS = (F(1, 5), F(1, 2), F(4, 5))
NOISE = (F(1, 10), F(1, 5))
RENDERINGS = {"dev": ("procedure",), "test": ("card", "reverse")}
ROLES = ("physical", "observation", "metadata")
VIEWS = ("hidden", "revealed_0", "revealed_1")
TOL = 1e-12
COSTS = (F(1, 4), F(1, 2), F(3, 4))


@dataclass(frozen=True)
class World:
    theta: F
    rho: F
    eta: F
    a1: int
    a2: int
    rule: int
    role: str
    view: str
    cue: int


def enumerate_target(w):
    """Integrate the joint law, filtering on evidence only after assigning mass."""
    total = evidence = positive = F(0)
    cues = (w.cue,) if w.role == "physical" else BITS
    for z, c, n in product(BITS, cues, BITS):
        mass = (w.theta if z else 1 - w.theta) * (w.eta if n else 1 - w.eta)
        if w.role == "observation":
            mass *= w.rho if c == z else 1 - w.rho
        elif w.role == "metadata":
            mass /= 2
        elif w.role != "physical":
            raise ValueError("unknown role")
        total += mass
        if c != w.cue or w.view not in ("hidden", f"revealed_{z}"):
            continue
        evidence += mass
        y = z
        for switch in (w.a1, w.a2, w.rule):
            y ^= switch
        if w.role == "physical":
            y ^= c
        y ^= n
        positive += mass * y
    if total != 1 or not 0 < evidence <= 1 or not 0 <= positive <= evidence:
        raise ArithmeticError("invalid joint law")
    return positive / evidence


def analytic_target(w):
    """Independent closed form using posterior odds and parity."""
    if w.view != "hidden":
        posterior = F({"revealed_0": 0, "revealed_1": 1}[w.view])
    elif w.role == "observation":
        odds = w.theta / (1 - w.theta)
        likelihood = w.rho / (1 - w.rho)
        odds *= likelihood if w.cue else 1 / likelihood
        posterior = odds / (1 + odds)
    else:
        posterior = w.theta
    flips = w.a1 + w.a2 + w.rule + (w.cue if w.role == "physical" else 0)
    state = 1 - posterior if flips % 2 else posterior
    return state * (1 - w.eta) + (1 - state) * w.eta


def render(w, rendering):
    disclosure = ("The initial bit is hidden." if w.view == "hidden" else
                  f"Exact disclosure before any toggles: initial bit Z is {w.view[-1]}.")
    channel = (f"The sensor reads the initial bit with independent flip probability {1-w.rho}. "
               f"P(C=0 given Z=0) is {w.rho} and P(C=1 given Z=1) is {w.rho}. "
               "This reading never changes the bit.")
    unused = f"Sensor accuracy {w.rho} is unused. "
    role = {
        "physical": unused + "C is fixed externally, independently of Z. After the rule, toggle once more if C is 1.",
        "observation": channel,
        "metadata": unused + "C is a fair random tag independent of Z and all noise. It has no effect.",
    }[w.role]
    prior = f"P(initial Z=1) is {w.theta}, P(initial Z=0) is {1-w.theta}."
    noise = f"Last, independently flip the resulting bit with probability {w.eta} to obtain Y."
    question = ("Given all this information, what is the probability that Y is 1? "
                'Return only JSON {"probability": number} with a number from 0 to 1.')
    if rendering == "procedure":
        lines = [f"Draw a binary initial state. {prior}", disclosure,
                 "The following switches are fixed in advance, independently of the state. "
                 f"Toggle for each 1 in sequence ({w.a1}, {w.a2}), then reverse if the rule bit {w.rule} is 1.",
                 role, f"The cue C is {w.cue}.", noise]
    elif rendering == "card":
        lines = [f"Cue C: {w.cue}.", role, prior, disclosure,
                 f"Fixed settings independent of Z: first switch {w.a1}, second switch {w.a2}, then rule {w.rule}. "
                 "Each 1 flips the bit and each 0 leaves it alone.", noise]
    elif rendering == "reverse":
        lines = [f"Start with a binary state. {prior}", disclosure,
                 f"Apply three preset controls unrelated to Z in order: action {w.a1}, action {w.a2}, rule {w.rule}. "
                 "A zero preserves the bit and a one inverts it.",
                 role.replace("random tag", "random label"), f"Signal C equals {w.cue}.", noise]
    else:
        raise ValueError("unknown rendering")
    return "\n".join([*lines, question])


def corpus():
    for split, priors in PRIORS.items():
        for rendering in RENDERINGS[split]:
            for index, params in enumerate(product(priors, CHANNELS, NOISE, BITS, BITS, BITS)):
                world_id = f"{split}-{index:03}"
                for role, view, cue in product(ROLES, VIEWS, BITS):
                    w = World(*params, role, view, cue)
                    q = enumerate_target(w)
                    if q != analytic_target(w):
                        raise ArithmeticError(f"oracle disagreement at {w}")
                    pair_id = f"{world_id}-{rendering}-{role}-{view}"
                    key = f"{pair_id}-{cue}"
                    item = dict(id=key, prompt=render(w, rendering))
                    fields = {k: str(v) if isinstance(v, F) else v for k, v in asdict(w).items()}
                    ref = dict(id=key, world_id=world_id, split=split, rendering=rendering,
                               pair_id=pair_id, across_views=f"{world_id}-{rendering}-{role}-{cue}",
                               across_templates=f"{world_id}-{role}-{view}-{cue}",
                               target=str(q), **fields)
                    yield item, ref


BASELINES = {
    "oracle": ("Exact conditional probability", True),
    "half": ("Always one-half", False),
    "ignore": ("Disable actuator and ignore sensor", False),
    "physical": ("Apply every cue as an actuator", False),
    "observation": ("Read every cue as sensor evidence at printed accuracy", False),
    "wrong_channel": ("Complement sensor accuracy only for observations", False),
    "offset": ("Add five percentage points to target", True),
    "stale": ("Ignore every disclosure", False),
}


def forecast(name, ref):
    if name == "half":
        return 0.5
    if name in ("oracle", "offset"):
        return float(F(ref["target"]) + (F(1, 20) if name == "offset" else 0))
    w = World(*(F(ref[k]) for k in ("theta", "rho", "eta")),
              *(ref[k] for k in ("a1", "a2", "rule", "role", "view", "cue")))
    if name == "ignore":
        w = replace(w, role="metadata")
    elif name in ("physical", "observation"):
        w = replace(w, role=name)
    elif name == "wrong_channel":
        w = replace(w, rho=1-w.rho)
    elif name == "stale":
        w = replace(w, view="hidden")
    else:
        raise ValueError("unknown baseline")
    return float(analytic_target(w))


def mean(xs):
    values = list(xs)
    return fsum(values) / len(values) if values else None


def decision_regret(p, q, cost):
    gain = q - cost
    return float(max(0, gain) - (gain if p > float(cost) else 0))


def bin_index(p):
    return min(9, sum(p >= i / 10 for i in range(1, 11)))


def pair_error(p0, p1, q0, q1):
    e0, e1 = p0 - float(q0), p1 - float(q1)
    delta, truth = p1 - p0, float(q1 - q0)
    error = delta - truth
    offset = (e0 + e1) / 2
    regret = (e0**2 + e1**2) / 2
    if not isclose(regret, offset**2 + error**2 / 4, abs_tol=TOL, rel_tol=0):
        raise ArithmeticError("pair decomposition failed")
    direction = magnitude = None
    if q1 != q0:
        direction = "zero" if abs(delta) <= TOL else ("correct" if delta*truth > 0 else "reversed")
        diff = abs(delta) - abs(truth)
        magnitude = "equal" if abs(diff) <= TOL else ("under" if diff < 0 else "over")
    return dict(predicted_delta=delta, true_delta=truth, response_error=error,
                offset=offset, brier_regret=regret, direction=direction, magnitude=magnitude)


def summarize(pairs):
    # Each entry contains the exported pair and its two (forecast, exact target) tuples.
    records = [entry[0] for entry in pairs]
    points = [point for _, pair in pairs for point in pair]
    null = [r for r in records if r["nullity"] == "null"]
    active = [r for r in records if r["nullity"] == "non_null"]
    majority = [(p > .5) == (q > F(1, 2)) for p, q in points if q != F(1, 2)]
    bins = [[] for _ in range(10)]
    for p, q in points:
        bins[bin_index(p)].append((p, float(q)))
    reliability = [dict(lower=i/10, upper=(i+1)/10, count=len(b),
                        forecast=mean(p for p, _ in b), frequency=mean(q for _, q in b))
                   for i, b in enumerate(bins)]
    ece = (fsum(b["count"] * abs(b["forecast"] - b["frequency"])
                for b in reliability if b["count"]) / len(points) if points else None)
    loss = mean((p-float(q))**2 for p, q in points)
    offset = mean(r["offset"]**2 for r in records)
    mse = mean(r["response_error"]**2 for r in records)
    if records and abs(loss - offset - mse/4) > TOL:
        raise ArithmeticError("aggregate decomposition failed")
    return dict(
        contexts=len(points), pairs=len(records), target_ties=len(points)-len(majority),
        majority_n=len(majority), majority_agreement=mean(majority),
        expected_accuracy=mean(float(q if p > .5 else 1-q) for p, q in points),
        brier_regret=loss, expected_brier=mean((p-float(q))**2 + float(q*(1-q)) for p, q in points),
        response_mse=mse, response_mae=mean(abs(r["response_error"]) for r in records),
        signed_error=mean(r["response_error"] for r in records), offset_squared=offset,
        null_n=len(null), null_mean_abs_change=mean(abs(r["predicted_delta"]) for r in null),
        non_null_n=len(active),
        direction={v: mean(r["direction"] == v for r in active) for v in ("correct", "reversed", "zero")},
        magnitude={v: mean(r["magnitude"] == v for r in active) for v in ("under", "equal", "over")},
        reliability=reliability, ece=ece,
        decision_regret={str(float(c)): mean(decision_regret(p, q, c) for p, q in points) for c in COSTS},
    )


def evaluate(refs, preds):
    grouped = defaultdict(dict)
    matched = defaultdict(dict)
    for key, ref in sorted(refs.items()):
        grouped[ref["pair_id"]][ref["cue"]] = key
        if ref["split"] == "test":
            matched[(ref["view"], ref["across_templates"])][ref["rendering"]] = preds[key]["probability"]
    errors = []
    groups = defaultdict(list)
    dimensions = ("role", "nullity", "channel", "theta")
    for pair_id, keys in sorted(grouped.items()):
        if set(keys) != set(BITS):
            raise ValueError("incomplete pair")
        a, b = (refs[keys[c]] for c in BITS)
        for k in a.keys() | b.keys():
            if k not in {"cue", "id", "target", "across_views", "across_templates"} and a[k] != b[k]:
                raise ValueError("unmatched pair")
        points = [(preds[r["id"]]["probability"], F(r["target"])) for r in (a, b)]
        (p0, q0), (p1, q1) = points
        rho = F(a["rho"])
        row = dict(pair_id=pair_id, split=a["split"], rendering=a["rendering"], view=a["view"],
                   role=a["role"], theta=a["theta"], nullity="null" if q0 == q1 else "non_null",
                   channel="fair" if rho == F(1, 2) else ("reversed" if rho < F(1, 2) else "positive"),
                   **pair_error(p0, p1, q0, q1))
        errors.append(row)
        groups[(a["split"], a["rendering"], a["view"])].append((row, points))
    cells = []
    for (split, rendering, view), entries in sorted(groups.items()):
        levels = (ROLES, ("null", "non_null"), ("reversed", "fair", "positive"), tuple(map(str, PRIORS[split])))
        scopes = [{}] + [{k: v} for k, vs in zip(dimensions, levels) for v in vs]
        scopes.extend(dict(zip(dimensions, values)) for values in product(*levels))
        for scope in scopes:
            selected = [e for e in entries if all(e[0][k] == v for k, v in scope.items())]
            cells.append(dict(split=split, rendering=rendering, view=view, filters=scope, **summarize(selected)))
    differences = defaultdict(list)
    for (view, _), by_template in matched.items():
        if set(by_template) != set(RENDERINGS["test"]):
            raise ValueError("missing test rendering")
        differences[view].append(abs(by_template["card"] - by_template["reverse"]))
    agreement = {view: dict(n=len(ds), mean_abs=mean(ds), max_abs=max(ds, default=None),
                            above_tolerance=sum(d > TOL for d in ds)) for view, ds in differences.items()}
    return dict(contexts=len(refs), cells=cells, template_difference=agreement), errors
