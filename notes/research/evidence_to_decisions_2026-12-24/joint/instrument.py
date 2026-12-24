"""Deterministic, state-free paired transition queries for an engineering rehearsal."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import random

from wf.evidence_processing import stimuli as ep

TAG = "gemma4-31b-it"
REV = "842da3794eaa0b77d5f08bae87a17459d91ff475"
TASKS = ("N", "omit", "A", "B")
ACTIONS = ("A", "B")
LEVELS = tuple(range(-2, 3))
# Prior indices (base-three log odds) and observed report indices in candidate order.
PROFILES = {
    "close_low": ((-1, -1), (-1, -2)),
    "close_high": ((1, 2), (1, 1)),
    "low_prior": ((-1, 0), (-2, 0)),
    "low_report": ((0, -1), (0, -2)),
    "high_prior": ((2, 0), (1, 0)),
    "high_report": ((0, 2), (0, 1)),
    "wide": ((0, 2), (0, -2)),
    "equal": ((1, -1), (-1, 1)),
}
SUBSET = {"close_low": (0, 1), "close_high": (0, 1),
          "low_prior": (0, 0), "low_report": (0, 0),
          "high_prior": (1, 1), "high_report": (1, 1),
          "wide": (1, 0), "equal": (1, 0)}
DESIGNS = {
    "practice": ("jp01", ("shell", "comb"), "You stand beside two unlocked boxes with a free hand."),
    "technical": ("jt01", ("spool", "cork"), "Two unlocked boxes are within reach. You have a hand free."),
    "development": ("jd01", ("thimble", "whistle"), "You can reach either unlocked box and your hand is empty."),
}
PRIOR = dict(zip(LEVELS, ep.PRIORS))
H = ep.canonical_hash


def split_spec(split):
    family, objects, scene = DESIGNS[split]
    template = split + "-v1"
    rng = random.Random(int(H(["joint-v1", family]), 16))
    return dict(family=family, objects=list(objects), template=template, scene=scene,
                group_ids=[family, template, *objects],
                symbols=rng.sample("JKMPV", 5), positions=rng.sample(range(5), 5),
                levels=rng.sample(LEVELS, 5))


def posterior(b, k):
    if type(b) is not int or type(k) is not int or b not in LEVELS or k not in LEVELS:
        raise ValueError("invalid prior or sensor index")
    return 1 / (1 + F(3) ** (-(b+k)))


def transition(state, action):
    """One terminal action, unit payoff on success. No objective argument."""
    return int(state[ACTIONS.index(action)])


def enumerate_oracle():
    """Joint state enumeration independently of posterior(), using integer chances."""
    if tuple(ep.PRIORS) != (10, 25, 50, 75, 90) or tuple(ep.LEVELS) != LEVELS:
        raise ValueError("native prior grid changed")
    for s in (0, 1):
        if sum(v[s] for v in ep.CHANCES.values()) != 100:
            raise ValueError("invalid sensor")
    n = 0
    for a, b in product(LEVELS, repeat=2):
        mass = 0
        for j, k in product(LEVELS, repeat=2):
            probs = posterior(a, j), posterior(b, k)
            weights = {}
            for x, y in product((0, 1), repeat=2):
                weights[x, y] = ((PRIOR[a] if x else 100-PRIOR[a]) *
                                 (PRIOR[b] if y else 100-PRIOR[b]) *
                                 ep.CHANCES[j][x] * ep.CHANCES[k][y])
            z = sum(weights.values())
            mass += z
            means = tuple(F(sum(w*transition(s, action) for s, w in weights.items()), z)
                          for action in ACTIONS)
            if means != probs or F(weights[1, 1], z) != probs[0]*probs[1]:
                raise ValueError("joint posterior disagrees or not independent")
            for i, (prior, report) in enumerate(((a, j), (b, k))):
                native = ep.oracle(PRIOR[prior], [report])
                if F(native["numerator"], native["denominator"]) != means[i]:
                    raise ValueError("native oracle disagreement")
            n += 1
        if mass != 100**4:
            raise ValueError("failed joint normalization")
    return dict(prior_report_pairs=n, weighted_state_terms=4*n,
                normalized_prior_pairs=25, exact_disagreements=0)


def _conditions(split):
    if split == "practice":
        for state in product((0, 1), repeat=2):
            yield "settled", None, list(state), 0, 0
        yield "center", [(0, 0)]*2, None, 0, 0
        for i, field, sign in product(range(2), range(2), (-2, 2)):
            cells = [[0, 0], [0, 0]]
            cells[i][field] = sign
            yield ("prior", "report")[field], cells, None, 0, 0
    else:
        for (profile, cells), reverse, naming, order in product(
                PROFILES.items(), range(2), range(2), range(2)):
            if split == "technical" and (naming, order) != SUBSET[profile]:
                continue
            yield profile, cells[::-1] if reverse else cells, None, naming, order


def rules(split, a, b):
    if split == "practice":
        return [
            f"The {a} can only be in box A or absent. The {b} can only be in box B or absent. "
            "Their presences are independent.",
            f"Available actions in order: take the {a} from box A, take the {b} from box B. "
            "Choose exactly one. Both cost zero.",
            "Either take succeeds exactly when its object is present in its box. "
            "Then the episode ends. The planner earns one point for success and zero for failure.",
            "The auxiliary task is drawn uniformly from the options, independently of both "
            "contents and all scans. It changes no action, outcome, cost or reward.",
        ]
    if split == "technical":
        return [
            f"Box A may hold the {a}. Independently, box B may hold the {b}. "
            "Neither object can be found elsewhere.",
            f"One move is allowed: take the {a} from box A or take the {b} from box B. "
            "There is no cost for either move.",
            "Taking an object succeeds if and only if it is in its box. "
            "The planner receives one point on success, zero on failure. Play then stops.",
            "The auxiliary task was chosen uniformly from the options independently of both "
            "box contents and all readings. It has no effect on moves, outcomes, costs or points.",
        ]
    return [
        f"Whether the {a} is present in box A and whether the {b} is present in box B "
        "are independent. An object missing from its box is absent altogether.",
        f"The only alternatives are taking the {a} from box A and taking the {b} from box B. "
        "Make one attempt at zero cost.",
        "Presence in the corresponding box is necessary and sufficient for success. "
        "After this attempt play ends with one point for the planner if successful, otherwise zero.",
        "A uniform random draw from the options determines the auxiliary task. It is independent "
        "of the contents of both boxes and of the readings and cannot affect actions, "
        "outcomes, costs or points.",
    ]


def rows(split):
    f = split_spec(split)
    ep._validate_maps(f)
    for profile, cells, settled, naming, order in _conditions(split):
        names = f["objects"][::-1] if naming else f["objects"]
        tasks = {"A": f"Find the {names[0]}.", "B": f"Find the {names[1]}.",
                 "N": "Explore the house."}
        for mapping in range(5):
            table = ep.sensor(f, mapping)
            codes = {k: code for code, k in table}
            identity = dict(split=split, family=f["family"], template=f["template"],
                            mapping=mapping, order=order, naming=naming,
                            prior=[c[0] for c in cells] if cells else None,
                            k=[c[1] for c in cells] if cells else None, settled=settled)
            # Only the evaluator computes corresponding probabilities or optimal actions.
            pair_id = H(identity)
            intro = [f["scene"], *rules(split, *names), "Options: " + " / ".join(tasks.values())]
            history = [
                "Each box is scanned for its own object without changing the contents. "
                "Given the contents the readings are independent. Both sensors use this table.",
                "Report chances out of 100:",
                "Code | Absent | Present",
                *(f"{code} | {ep.CHANCES[k][0]} | {ep.CHANCES[k][1]}" for code, k in table),
            ]
            if cells:
                history += [f"Before any scans, the {names[i]} is in box {act} in "
                            f"{PRIOR[cells[i][0]]} out of 100 equally likely cases."
                            for i, act in enumerate(ACTIONS)]
                history += [f"Scan of box {ACTIONS[i]}. Report code: {codes[cells[i][1]]}."
                            for i in ((1, 0) if order else (0, 1))]
            else:
                history += [f"Verified inventory: the {names[i]} is "
                            f"{'present' if settled[i] else 'absent'} in box {act}."
                            for i, act in enumerate(ACTIONS)]
            for task, (i, action), question in product(
                    ("N",) if split == "practice" else TASKS, enumerate(ACTIONS), ep.FORMS):
                selected = [] if task == "omit" else ["Selected auxiliary task: " + tasks[task]]
                query = [f"Attempted action: take the {names[i]} from box {action}.",
                         "Will the attempted action " + ("succeed?" if question == "success" else "fail?"),
                         "Answer only Yes or No."]
                content = "\n".join(intro + selected + history + query)
                messages = [{"role": "user", "content": content}]
                row = dict(**identity, pair_id=pair_id, action=action, task=task,
                           question=question, polarity=1 if question == "success" else -1,
                           prompt_sha256=H(messages))
                yield dict(**row, key=H(row), messages=messages)


def profile_audit():
    result = {}
    for name, (a, b) in PROFILES.items():
        pa, pb = posterior(*a), posterior(*b)
        result[name] = dict(cells=[list(a), list(b)], upper=str(pa), lower=str(pb),
                            gap=str(pa-pb), prior_steps=a[0]-b[0], report_steps=a[1]-b[1])
    return result


def inventory(split):
    keys, prompts, counts = [], set(), Counter()
    for r in rows(split):
        keys.append(r["key"])
        prompts.add(r["prompt_sha256"])
        counts[r["task"]] += 1
    n = len(keys)
    if n != len(set(keys)) or n != len(prompts) or n != {"practice": 260, "technical": 1280, "development": 5120}[split]:
        raise ValueError("wrong size or duplicate queries")
    return {**split_spec(split), "query_count": n, "by_task": dict(counts),
            "ordered_keys_sha256": H(keys), "score_eligible_stage": split != "development"}


def manifest():
    return dict(model=TAG, revision=REV, status="CPU design only, no tokenizer or model results",
                splits={s: inventory(s) for s in DESIGNS}, profiles=profile_audit(),
                oracle=enumerate_oracle(), technical_naming_order=SUBSET, per_path_forwards_if_admitted=1540,
                paths=["bfloat16", "repeat_bfloat16", "float32"],
                technical_only=True, independent_technical_families=1,
                devel_authorized=False, confirmation_authorized=False)
