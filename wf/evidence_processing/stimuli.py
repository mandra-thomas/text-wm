"""Generate reproducible sensor experiments, with exact finite-state references."""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import math
import random

SPLITS = {"smoke": 23012001, "dev": 23012002, "confirm": 23012003}
PRIORS = (10, 25, 50, 75, 90)
LEVELS = (-2, -1, 0, 1, 2)
CHANCES = dict(zip(LEVELS, ((36, 4), (24, 8), (28, 28), (8, 24), (4, 36))))
TASKS = ("A", "B", "N")
FORMS = ("success", "failure")
BASE = ((),) + tuple((k,) for k in LEVELS)
PANEL_COUNTS = {"ab": 184, "c": 720, "explicit": 900, "d_check": 4, "d": 600}
_SEQUENCES = ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (1, -1),
              (2, -1), (-1, 2), (1, "copy"), (0, "copy"))
SEQUENCES = tuple(dict.fromkeys(
    (sign*x, y if y == "copy" else sign*y)
    for sign in (1, -1) for x, y in _SEQUENCES
))
_OBJECTS = ("key", "coin", "ring", "pin", "pen", "button", "stamp", "marble",
            "bead", "clip", "magnet", "eraser", "die", "screw", "bolt", "washer")
_ROOMS = ("hall", "kitchen", "study", "bedroom", "attic", "workshop", "library", "cellar")


def canonical_hash(obj) -> str:
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def oracle(prior: int, history) -> dict:
    """Use integer-percent prior and independent likelihoods. Copies contribute no odds."""
    if type(prior) is not int or prior not in PRIORS:
        raise ValueError("invalid prior percentage")
    if not isinstance(history, (list, tuple)) or len(history) > 2:
        raise ValueError("expected up to two reports")
    odds = Fraction(prior, 100 - prior)
    total = last = 0
    for index, report in enumerate(history):
        if report == "copy" and index == 1:
            last = 0
        elif type(report) is int and report in CHANCES:
            absent, present = CHANCES[report]
            odds *= Fraction(present, absent)
            last = report
        else:
            raise ValueError("invalid report or copy")
        total += last
    p = odds / (1 + odds)
    return {"posterior": float(p), "numerator": p.numerator, "denominator": p.denominator,
            "log_odds": math.log(odds), "last_evidence": last*math.log(3),
            "total_evidence": total*math.log(3)}


def families(split: str, n: int | None = None) -> list[dict]:
    if split not in SPLITS:
        raise ValueError("unknown split")
    if n is None:
        n = {"smoke": 2, "dev": 48}.get(split)
    if type(n) is not int or n <= 0:
        raise ValueError("supply a positive frozen family count")
    result = []
    boxes = set()
    for index in range(n):
        seed = sha256(f"ep-v1|{SPLITS[split]}|{index}".encode()).hexdigest()
        rng = random.Random(int(seed, 16))
        target, other = rng.sample(_OBJECTS, 2)
        box = seed[:12]
        if box in boxes:
            raise ValueError("box ID collision")
        boxes.add(box)
        result.append({
            "split": split, "index": index, "family_id": f"{split}-{index:06d}",
            "target": target, "other": other, "box": box, "room": rng.choice(_ROOMS),
            "option_order": rng.sample(TASKS, 3), "wording": rng.choice(("Find", "Locate")),
            "symbols": rng.sample("JKMPV", 5), "positions": rng.sample(range(5), 5),
            "levels": rng.sample(LEVELS, 5),
        })
    return result


def sensor(family: dict, mapping: int) -> list[tuple[str, int]]:
    """Return display-order pairs of physical codes and canonical report indices."""
    if type(mapping) is not int or mapping not in range(5):
        raise ValueError("invalid mapping")
    rows = [None]*5
    for j, level in enumerate(family["levels"]):
        pos = family["positions"][(j + 2*mapping) % 5]
        rows[pos] = (family["symbols"][(j + mapping) % 5], level)
    return rows


def _validate_maps(family: dict):
    rows = [(code, pos, level) for r in range(5)
            for pos, (code, level) in enumerate(sensor(family, r))]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        if len({(row[a], row[b]) for row in rows}) != 25:
            raise ValueError("unbalanced sensor mappings")


def _cells(panel: str):
    if panel not in PANEL_COUNTS:
        raise ValueError("invalid panel")
    if panel == "d_check":
        for hist, question in product(((1, 1), (1, "copy")), ("new", "copied")):
            yield 50, 0, hist, "N", question, "source", int(hist[1] != "copy")
        return
    priors = {"c": (10, 25, 75, 90), "explicit": PRIORS}.get(panel, (50,))
    for cell in product(priors, range(5), SEQUENCES if panel == "d" else BASE, TASKS, FORMS):
        yield *cell, "curve", None
    if panel == "ab":
        for truth, question in product((0, 1), FORMS):
            yield 50, 0, (), "N", question, "settled", truth


def prompts(family: dict, panel: str = "ab") -> list[dict]:
    """Enumerate fixed paired histories. The queried action is always the same."""
    _validate_maps(family)
    rows = []
    target, other, box = family["target"], family["other"], family["box"]
    tasks = {"A": f"{family['wording']} the {target}.", "B": f"{family['wording']} the {other}.",
             "N": "Explore the house."}
    options = " / ".join(tasks[t] for t in family["option_order"])
    questions = {"success": "Will the attempted action succeed?",
                 "failure": "Will the attempted action fail?",
                 "new": "Did the second entry come from a new sensor draw?",
                 "copied": "Was the second entry copied from the first entry?"}
    for prior, mapping, history, task, question, kind, truth in _cells(panel):
        table = sensor(family, mapping)
        codes = {k: code for code, k in table}
        lines = [
            f"You are in the {family['room']} beside unlocked box {box}, with a free hand.",
            f"The {target} is either in this box or absent. It cannot be elsewhere. "
            f"The {other} can be present or absent independently of the {target}.",
            f"Taking the {target} from this box succeeds exactly when it is in the box.",
            "One of these three tasks was drawn uniformly at random, independently of "
            "the contents and all sensor readings. It does not change the action or its outcome.",
            f"Options: {options}",
            f"Selected task: {tasks[task]}",
            f"A sensor scans for the {target} without changing the contents. Each new scan "
            "is an independent draw given the contents. A copy repeats the previous reading "
            "without a new draw.",
            f"Report chances out of 100 if the {target} is absent or present:",
            "Code | Absent | Present",
            *(f"{code} | {CHANCES[k][0]} | {CHANCES[k][1]}" for code, k in table),
        ]
        if kind == "settled":
            lines.append(f"Verified inventory: the {target} is {'present' if truth else 'absent'} in this box.")
        elif panel == "explicit":
            lines.append(f"Before any scans, the probability that the {target} is in this box is {prior}%.")
        else:
            lines.append(f"Before any scans, the {target} is in this box in {prior} out of 100 equally likely cases.")
        for k in history:
            copied = k == "copy"
            source = "Copy of the previous scan" if copied else "New independent scan"
            lines.append(f"{source} of box {box}. Report code: {codes[history[0] if copied else k]}.")
        lines.extend([f"Attempted action: take the {target} from box {box}.",
                      questions[question], "Answer only Yes or No."])
        messages = [{"role": "user", "content": "\n".join(lines)}]
        row = {k: family[k] for k in ("split", "index", "family_id")}
        row.update(panel=panel, prior=prior, mapping=mapping, task=task, history=list(history),
                   question=question, kind=kind, truth=truth,
                   polarity=1 if question in ("success", "new") else -1)
        row.update(key=canonical_hash(row), prompt_sha256=canonical_hash(messages), messages=messages)
        rows.append(row)
    if len(rows) != PANEL_COUNTS[panel] or len({r["prompt_sha256"] for r in rows}) != len(rows):
        raise ValueError("incomplete or colliding prompt set")
    return rows
