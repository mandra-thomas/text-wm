"""W2: the training task-line conditions and the evaluation task lines (notes/research/W2_format_acq_design.md, section 4).

Every ALFWorld task line has one of six templates; each names one goal object type and one target (a receptacle, or
the desk lamp for "look"/"examine" tasks). `parse` returns them; it covers every line of Workstream A's pools and
items (checked by the CPU check and tests). The training conditions:

  natural    the episode's own line
  random     A's randomized-goal line (wf.research.arms.random_task_lines: a uniformly drawn other P trajectory's line)
  absent     no task line: the opening observation is the room line only
  constant   the constant line N' used, "Your task is to: complete the task."
  objfree    the episode's line with the goal object's name replaced by the word "object"
  symbolic   the episode's line with the goal object and the target each replaced by a fixed nonsense code (CODEBOOK)

The format-only control keeps the natural line (its manipulation is on the observations; wf.research.w2.data).
"""
from __future__ import annotations

import hashlib
import random
import re

PREFIX = "Your task is to: "
CONSTANT_LINE = "Your task is to: complete the task."  # N' (research/X-items), arms.constant_task_lines
OBJFREE_WORD = "object"
TEMPLATES = (
    r"put (?:a|some|two) (?P<o>\w+) (?:in|on) (?P<r>\w+)\.",
    r"put a (?:hot|cool|clean) (?P<o>\w+) in (?P<r>\w+)\.",
    r"(?:heat|cool|clean) some (?P<o>\w+) and put it in (?P<r>\w+)\.",
    r"find two (?P<o>\w+) and put them in (?P<r>\w+)\.",
    r"look at (?P<o>\w+) under the (?P<r>\w+)\.",
    r"examine the (?P<o>\w+) with the (?P<r>\w+)\.",
)
_T = [re.compile(t) for t in TEMPLATES]

# Goal object types and targets found in A's pools and items (CPU check 2026-12-11; the CPU job re-checks that every
# line's object and target are listed). ALFWorld object types that never occur as goals are included so the codebook
# is complete for every swapped line.
OBJECTS = (
    "alarmclock", "apple", "baseballbat", "basketball", "book", "bowl", "box", "bread", "butterknife", "candle", "cd",
    "cellphone", "cloth", "creditcard", "cup", "dishsponge", "egg", "fork", "glassbottle", "handtowel", "kettle",
    "keychain", "knife", "ladle", "laptop", "lettuce", "mug", "newspaper", "pan", "pen", "pencil", "peppershaker",
    "pillow", "plate", "plunger", "pot", "potato", "remotecontrol", "saltshaker", "scrubbrush", "soapbar",
    "soapbottle", "spatula", "spoon", "spraybottle", "statue", "teddybear", "tennisracket", "tissuebox",
    "toiletpaper", "tomato", "vase", "watch", "wateringcan", "winebottle",
)
TARGETS = (
    "armchair", "bed", "cabinet", "cart", "coffeemachine", "coffeetable", "countertop", "desk", "desklamp",
    "diningtable", "drawer", "dresser", "floorlamp", "fridge", "garbagecan", "microwave", "ottoman", "safe", "shelf",
    "sidetable", "sinkbasin", "sofa", "stoveburner", "toilet", "toiletpaperhanger",
)
CODE_SEED = "W2-codebook-2026-12-11"
_CONS, _VOW = "bdfgklmnprstvz", "aeiou"


def _make_codebook() -> dict[str, str]:
    """A fixed nonsense word (consonant-vowel-consonant-vowel-consonant) per object type and target, drawn once with
    a fixed seed. No code equals, contains or is contained in any object or target name, and no code is a prefix of
    another (tests/test_w2.py)."""
    rng = random.Random(int(hashlib.sha256(CODE_SEED.encode()).hexdigest()[:16], 16))
    names = OBJECTS + TARGETS
    used: set[str] = set()
    out = {}
    for n in names:
        while True:
            c = "".join(rng.choice(_CONS if k % 2 == 0 else _VOW) for k in range(5))
            if c in used or any(c in x or x in c for x in names):
                continue
            used.add(c)
            out[n] = c
            break
    return out


CODEBOOK = _make_codebook()


def parse(line: str) -> tuple[str, str]:
    """(goal object, target) of a task line; raises on a line that matches no template."""
    if not line.startswith(PREFIX):
        raise ValueError(f"not a task line: {line!r}")
    s = line[len(PREFIX):]
    for t in _T:
        m = t.fullmatch(s)
        if m:
            return m["o"], m["r"]
    raise ValueError(f"task line matches no template: {line!r}")


def _sub_word(line: str, word: str, new: str) -> str:
    out, n = re.subn(rf"\b{re.escape(word)}\b", new, line)
    if n != 1:
        raise ValueError(f"{line!r} names {word!r} {n} times, expected once")
    return out


def objfree(line: str) -> str:
    o, _ = parse(line)
    return _sub_word(line, o, OBJFREE_WORD)


def symbolic(line: str) -> str:
    o, r = parse(line)
    if o == r:
        raise ValueError(f"object and target coincide: {line!r}")
    s = line[len(PREFIX):]
    # replace both names in one pass so a code can never be re-substituted
    out, n = re.subn(rf"\b({re.escape(o)}|{re.escape(r)})\b", lambda m: CODEBOOK[m.group(1)], s)
    if n != 2:
        raise ValueError(f"{line!r}: expected the object and the target once each, replaced {n}")
    return PREFIX + out


def strip_task_line(first_obs: str) -> str:
    """The opening observation without its task line (condition `absent`): A's opening observation is exactly
    'room line' + '\\n' + 'task line'; anything else is refused."""
    parts = first_obs.split("\n")
    if len(parts) != 2 or not parts[1].startswith(PREFIX):
        raise ValueError(f"unexpected opening observation: {first_obs[-120:]!r}")
    return parts[0]


def mention(obj: str) -> str:
    return f"{NEUTRAL_LINE} There is a {obj} in this house."


TRAIN_CONDITIONS = ("natural", "random", "absent", "constant", "objfree", "symbolic")


def training_line(cond: str, line: str, random_line: str | None = None) -> str | None:
    """The task line a training trajectory carries under `cond` (None: no task line)."""
    if cond == "natural":
        return line
    if cond == "random":
        if random_line is None:
            raise ValueError("random condition needs the drawn line")
        return random_line
    if cond == "absent":
        return None
    if cond == "constant":
        return CONSTANT_LINE
    if cond == "objfree":
        return objfree(line)
    if cond == "symbolic":
        return symbolic(line)
    raise ValueError(cond)


# evaluation conditions: name -> function of the item giving the task line
NEUTRAL_LINE = "Your task is to: explore the room."  # wf.research.wmformat.NEUTRAL_LINE (A's competence condition)
EVAL_LINES = {
    "aligned": lambda t: t["task_line"],
    "swapped": lambda t: t["swapped_task_line"],
    "neutral": lambda t: NEUTRAL_LINE,
    "aligned_sym": lambda t: symbolic(t["task_line"]),
    "swapped_sym": lambda t: symbolic(t["swapped_task_line"]),
    # the object named without being a goal (methods review, FATAL-1): the neutral line plus one sentence
    "aligned_mention": lambda t: mention(t["goal_object"]),
    "swapped_mention": lambda t: mention(t["swapped_goal_object"]),
}
