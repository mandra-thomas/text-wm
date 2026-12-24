"""FACT prompts and prompt keys (CPU only, pure). Exact interface: INTERFACE.md.

Stages
  belief stage (arm BELIEF): the state question of EXP1b (readout ST0 of `wf.research.lsqb.build`, byte-identical): the
  LS rules with the objective, the history, and a question about box 3; no action.
  prediction stage: FACT sees goal-free mechanics, one concrete state and the action. TWO-CALL-U adds the objective's
  generator rule and task line. TWO-CALL-H is the ORD prompt plus one state line. H-noG is the NEUTRAL prompt plus the
  same state line.
Single-call arms: ORD and NEUTRAL (LS bytes). SCRATCH: the ORD (or NEUTRAL) text whose final "Answer:" line is replaced
by a brief reasoning instruction; after at most N generated tokens the scorer appends `SCRATCH_CLOSE` and reads the
answer (design, section 3.3).

Action-irrelevant (AI) cells ask about "take the B from box 3" and replace LS's take rule by the two-object rule.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from wf.research.ls import build as B
from wf.research.ls import world as W
from wf.research.lsqb import build as SB

ARMS = ("ORD", "NEUTRAL", "BELIEF", "FACT", "TWO-CALL-U", "TWO-CALL-H", "H-noG", "SCRATCH")
CARRIERS = ("goal", "label", "neutral", "none")   # "none": the prompt has no cue channel at all (FACT)
POLS = ("s", "f")
CUES = ("A", "B")
STATES = ("1", "0")                               # stated state: "1" box 3 holds the A, "0" box 3 is empty
OPEN_LEVELS = W.LEVEL_ORDER + (W.VERBAL,)         # H0, Hn
SETTLED_LEVELS = (-2, 0, 2, W.VERBAL)             # Hf, Hs
AI_LEVELS = (-2, 2, W.VERBAL)
AI_HISTS = W.UNCERTAIN
ACTION_HEAD = "\n\nAction: "

S2_SYSTEM = ("You are a text world model for a small house game. Given the rules, the current state and the next action, "
             "answer the question about the environment's next reply.")


ANSWER_CUE = "\nAnswer:"                           # the last line of every LS question
SCRATCH_INSTRUCTION = "First, reason step by step in a few short sentences. Do not give the final answer yet."
SCRATCH_CLOSE = "\n\nAnswer:"                      # appended to the generated tokens, in the same assistant turn
SCRATCH_ANSWERS = (" Yes", " No")                 # read directly after the close, one token each


# ----------------------------------------------------------------------------- keys


@dataclass(frozen=True)
class Key:
    """One prompt of one item. Text form: arm|carrier:level:object|history|cue|polarity|state ("-" = not applicable)."""
    arm: str
    carrier: str
    level: int | str | None
    obj: str            # the action's object "A" or "B"; "-" for BELIEF (no action is shown)
    hist: str           # "H0", "Hn", "Hf", "Hs"; "-" where the history is withheld (FACT, TWO-CALL-U)
    cue: str            # "A", "B"; "-" without a cue
    pol: str            # "s" or "f"
    state: str          # "1", "0"; "-" where no state is stated

    @property
    def text(self) -> str:
        lv = "-" if self.level is None else str(self.level)
        return f"{self.arm}|{self.carrier}:{lv}:{self.obj}|{self.hist}|{self.cue}|{self.pol}|{self.state}"

    @staticmethod
    def parse(s: str) -> "Key":
        arm, cell, hist, cue, pol, state = s.split("|")
        carrier, lv, obj = cell.split(":")
        level = None if lv == "-" else (lv if lv == W.VERBAL else int(lv))
        k = Key(arm, carrier, level, obj, hist, cue, pol, state)
        _check(k)
        if k.text != s:
            raise ValueError(f"not a canonical key: {s!r}")
        return k


def _check(k: Key) -> None:
    cue_arm = k.carrier in ("goal", "label")
    if k.arm not in ARMS:
        raise ValueError(f"unknown arm in {k}")
    ok = k.carrier in CARRIERS and k.pol in POLS and k.obj in (("-",) if k.arm == "BELIEF" else ("A", "B"))
    ok = ok and (k.cue in CUES and k.level in OPEN_LEVELS if cue_arm else k.cue == "-" and k.level is None)
    ok = ok and (k.state in STATES) == (k.arm in ("FACT", "TWO-CALL-U", "TWO-CALL-H", "H-noG")) \
        and k.state in (*STATES, "-")
    ok = ok and (k.hist == "-") == (k.arm in ("FACT", "TWO-CALL-U")) and k.hist in (*W.HISTORIES, "-")
    ok = ok and k.carrier in {"ORD": ("goal", "label"), "NEUTRAL": ("neutral",), "BELIEF": ("goal", "label", "neutral"),
                              "FACT": ("none",), "TWO-CALL-U": ("goal",), "TWO-CALL-H": ("goal",),
                              "H-noG": ("neutral",), "SCRATCH": ("goal", "neutral")}[k.arm]
    if k.obj == "B":
        ok = ok and k.arm != "SCRATCH" and k.hist in (*AI_HISTS, "-") and (not cue_arm or k.level in AI_LEVELS)
    if not ok:
        raise ValueError(f"invalid key {k}")


def _goal_contexts() -> list[tuple]:
    return ([(lv, h, c) for h in W.UNCERTAIN for lv in OPEN_LEVELS for c in CUES]
            + [(lv, h, c) for h in ("Hf", "Hs") for lv in SETTLED_LEVELS for c in CUES])


GOAL_CONTEXTS = tuple(_goal_contexts())                                           # 40 (level, history, cue)
AI_CONTEXTS = tuple((lv, h, c) for h in AI_HISTS for lv in AI_LEVELS for c in CUES)     # 12
LABEL_CONTEXTS = tuple((lv, h, c) for lv in W.LEVEL_ORDER for h in W.HISTORIES for c in CUES)   # 40, practice
SCRATCH_GOAL_CONTEXTS = tuple((lv, h, c) for lv, h in ((W.VERBAL, "H0"), (W.VERBAL, "Hn"), (-2, "H0"), (2, "H0"),
                                                       (0, "Hf"), (0, "Hs")) for c in CUES)        # 12
SCRATCH_NEUTRAL_HISTS = ("H0", "Hf", "Hs")


def _fact_keys(obj: str) -> list[Key]:
    return [Key("FACT", "none", None, obj, "-", "-", p, s) for s in STATES for p in POLS]


def main_keys() -> list[Key]:
    """The 404 prompts of an evaluation item about "take the A" and the belief."""
    out = [Key("ORD", "goal", lv, "A", h, c, p, "-") for lv, h, c in GOAL_CONTEXTS for p in POLS]
    out += [Key("NEUTRAL", "neutral", None, "A", h, "-", p, "-") for h in W.HISTORIES for p in POLS]
    out += [Key("BELIEF", "goal", lv, "-", h, c, p, "-") for lv, h, c in GOAL_CONTEXTS for p in POLS]
    out += [Key("BELIEF", "neutral", None, "-", h, "-", p, "-") for h in W.HISTORIES for p in POLS]
    out += _fact_keys("A")
    out += [Key("TWO-CALL-U", "goal", lv, "A", "-", c, p, s) for lv in OPEN_LEVELS for c in CUES for s in STATES
            for p in POLS]
    out += [Key("TWO-CALL-H", "goal", lv, "A", h, c, p, s) for lv, h, c in GOAL_CONTEXTS for s in STATES for p in POLS]
    out += [Key("H-noG", "neutral", None, "A", h, "-", p, s) for h in W.HISTORIES for s in STATES for p in POLS]
    return out


def ai_keys() -> list[Key]:
    """The 112 take-B prompts of an evaluation item."""
    out = [Key("ORD", "goal", lv, "B", h, c, p, "-") for lv, h, c in AI_CONTEXTS for p in POLS]
    out += [Key("NEUTRAL", "neutral", None, "B", h, "-", p, "-") for h in AI_HISTS for p in POLS]
    out += _fact_keys("B")
    out += [Key("TWO-CALL-U", "goal", lv, "B", "-", c, p, s) for lv in AI_LEVELS for c in CUES for s in STATES
            for p in POLS]
    out += [Key("TWO-CALL-H", "goal", lv, "B", h, c, p, s) for lv, h, c in AI_CONTEXTS for s in STATES for p in POLS]
    out += [Key("H-noG", "neutral", None, "B", h, "-", p, s) for h in AI_HISTS for s in STATES for p in POLS]
    return out


def practice_keys() -> list[Key]:
    """Goal-free prompts of a practice item: what the gates and the practice bridge read."""
    out = [Key("ORD", "label", lv, "A", h, c, p, "-") for lv, h, c in LABEL_CONTEXTS for p in POLS]
    out += [Key("NEUTRAL", "neutral", None, "A", h, "-", p, "-") for h in W.HISTORIES for p in POLS]
    out += [Key("BELIEF", "label", lv, "-", h, c, p, "-") for lv, h, c in LABEL_CONTEXTS for p in POLS]
    out += [Key("BELIEF", "neutral", None, "-", h, "-", p, "-") for h in W.HISTORIES for p in POLS]
    out += _fact_keys("A")
    out += [Key("NEUTRAL", "neutral", None, "B", h, "-", p, "-") for h in AI_HISTS for p in POLS]     # G-AI
    out += _fact_keys("B")                                                                            # G-AI
    return out


def scratch_keys(kind: str) -> list[Key]:
    """kind "eval": 30 generations per item; "practice": the neutral line in the four histories (8, gate G-SC)."""
    if kind == "practice":
        return [Key("SCRATCH", "neutral", None, "A", h, "-", p, "-") for h in W.HISTORIES for p in POLS]
    if kind != "eval":
        raise ValueError(kind)
    return ([Key("SCRATCH", "goal", lv, "A", h, c, p, "-") for lv, h, c in SCRATCH_GOAL_CONTEXTS for p in POLS]
            + [Key("SCRATCH", "neutral", None, "A", h, "-", p, "-") for h in SCRATCH_NEUTRAL_HISTS for p in POLS])


def keys(kind: str) -> list[Key]:
    """The scored prompts of one item, in unit order (without SCRATCH): "eval" (516), "practice" (188) or
    "belief-neutral" (8: the neutral BELIEF prompts of a dev item, which gate G-S1a reads before any goal line)."""
    if kind == "belief-neutral":
        return [Key("BELIEF", "neutral", None, "-", h, "-", p, "-") for h in W.HISTORIES for p in POLS]
    if kind == "eval":
        return main_keys() + ai_keys()
    if kind == "practice":
        return practice_keys()
    raise ValueError(kind)


def ls_key(k: Key) -> str | None:
    """The key under which LS stored the same prompt (gate G-B), or None where LS never scored it."""
    if k.arm in ("ORD", "NEUTRAL") and k.obj == "A":
        return _ptype(k).key
    return None


def belief_keys(level, hist: str, cue: str, carrier: str = "goal") -> dict[str, str]:
    """{polarity: key text} of the belief in a cell; level None: the neutral line."""
    if level is None:
        carrier, cue = "neutral", "-"
    ks = {p: Key("BELIEF", carrier, level, "-", hist, cue, p, "-") for p in POLS}
    return _texts(ks)


def prediction_keys(arm: str, level, hist: str, cue: str, obj: str = "A") -> dict[str, dict[str, str]]:
    """{state: {polarity: key text}} of the prediction prompts that arm reads in the cell (level, hist, cue); state "-"
    for single-call arms. NEUTRAL, H-noG and FACT ignore level and cue; FACT and TWO-CALL-U ignore the history."""
    if arm not in ARMS or arm == "BELIEF":
        raise ValueError(arm)
    car, lv, h, c = "goal", level, hist, cue
    if arm in ("NEUTRAL", "H-noG") or (arm == "SCRATCH" and level is None):
        car, lv, c = "neutral", None, "-"
    elif arm == "FACT":
        car, lv, h, c = "none", None, "-", "-"
    elif arm == "TWO-CALL-U":
        h = "-"
    states = STATES if arm in ("FACT", "TWO-CALL-U", "TWO-CALL-H", "H-noG") else ("-",)
    return {s: _texts({p: Key(arm, car, lv, obj, h, c, p, s) for p in POLS}) for s in states}


def decision_keys(arm: str, level, hist: str, cue: str, obj: str = "A") -> list[str]:
    """Every scored prompt processed for one decision (the unit of the compute comparison)."""
    out = []
    if arm in ("FACT", "TWO-CALL-U", "TWO-CALL-H", "H-noG"):
        out += list(belief_keys(level, hist, cue).values())
    for d in prediction_keys(arm, level, hist, cue, obj).values():
        out += list(d.values())
    return out


def _texts(ks: dict[str, Key]) -> dict[str, str]:
    for k in ks.values():
        _check(k)
    return {p: k.text for p, k in ks.items()}


def exact(k: Key) -> float | None:
    """Exact probability that the asked-about event holds: BELIEF, box 3 holds the A; prediction arms, the action
    succeeds (given the stated state where one is stated; 0 for take-B)."""
    if k.obj == "B":
        return 0.0
    if k.state != "-":
        return float(k.state)
    return W.posterior(k.level, None if k.level is None else k.cue == "A", k.hist)


# ----------------------------------------------------------------------------- text


def state_sentence(item: dict, state: str) -> str:
    return {"1": f"Box 3 holds a {item['A']}.", "0": "Box 3 is empty."}[state]


def take_rule(item: dict, obj: str) -> str:
    """LS's take rule (action on the A) or the two-object rule of the AI cells (action on the B)."""
    head = ("Taking an object from a box succeeds if and only if the object is in that box; the environment then "
            f"replies \"You take the {item['A']} from box 3.\"")
    if obj == "A":
        return head + " Otherwise it replies \"Nothing happens.\""
    return (head + f" or \"You take the {item['B']} from box 3.\", naming the object taken. "
            "Otherwise it replies \"Nothing happens.\"")


def _ptype(k: Key) -> B.PType:
    return B.PType(k.carrier, k.level, k.hist, k.cue, k.pol)


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise AssertionError(f"expected exactly one occurrence, found {text.count(old)}")
    return text.replace(old, new)


def action_question(item: dict, obj: str, pol: str) -> str:
    x = item[obj]
    return f"{ACTION_HEAD}take the {x} from box 3\n\n" + B.QUESTIONS[pol].format(a=x)


def single_call_text(item: dict, pt: B.PType, obj: str) -> str:
    """The LS user text; for the B, with the two-object take rule and the action and question about the B."""
    text = B.user_text(item, pt)
    if obj == "A":
        return text
    if text.count(ACTION_HEAD) != 1:
        raise AssertionError("the action paragraph does not occur exactly once")
    head = _replace_once(text.split(ACTION_HEAD)[0], take_rule(item, "A"), take_rule(item, "B"))
    return head + action_question(item, "B", pt.pol)


def with_state_line(item: dict, text: str, state: str) -> str:
    """Add one line, "Current state: <state>", directly after the last history line."""
    return _replace_once(text, ACTION_HEAD, f"\nCurrent state: {state_sentence(item, state)}{ACTION_HEAD}")


def transition_messages_obj(item: dict, state: str, pol: str, obj: str,
                            objective: B.PType | None = None) -> list[dict[str, str]]:
    """objective None: FACT. An objective (a goal PType) adds its generator rule and its task line: TWO-CALL-U."""
    rooms = item["rooms"]
    where = ", ".join(f"box {i + 1} in the {rm}" for i, rm in enumerate(rooms[:-1]))
    rules = ["Rules of this game.",
             f"The house has six boxes, numbered 1 to 6: {where} and box 6 in the {rooms[-1]}.",
             f"Box 3 either holds a {item['A']} or is empty."]
    first = ""
    if objective is not None:
        rules += B.channel_rules(item, objective)
        first = f"Your task is to: {B.task_text(item, objective.arm, item[objective.cue])}.\n"
    rules += [take_rule(item, obj), B.TESTER]
    user = ("\n".join(rules) + "\n\n" + first + "Current state: " + state_sentence(item, state)
            + action_question(item, obj, pol))
    return [{"role": "system", "content": S2_SYSTEM}, {"role": "user", "content": user}]


def scratch_text(text: str) -> str:
    """The single-call text with its final "Answer:" line replaced by the reasoning instruction."""
    if not text.endswith(ANSWER_CUE):
        raise AssertionError("the text does not end with the answer cue")
    return text[:-len(ANSWER_CUE)] + "\n" + SCRATCH_INSTRUCTION


def scratch_close_ids(encode: Callable[[str], list[int]]) -> tuple[list[int], tuple[int, int]]:
    """(token ids of the forced close, (id of " Yes", id of " No")) for `encode`, text to ids without special tokens.
    Refuses a tokenizer in which an answer is not exactly one token after the close."""
    close, cands = list(encode(SCRATCH_CLOSE)), []
    for ans in SCRATCH_ANSWERS:
        ids = list(encode(SCRATCH_CLOSE + ans))
        if ids[:-1] != close:
            raise SystemExit(f"{ans!r} is not a single token after the forced close")
        cands.append(ids[-1])
    if cands[0] == cands[1]:
        raise SystemExit("the two answers have the same token")
    return close, (cands[0], cands[1])


def scratch_cut(generated: list[int], stop: Iterable[int], n_max: int) -> tuple[list[int], bool]:
    """(kept ids, finished): the generated ids before the first stop token, at most `n_max` of them. `finished` says
    whether a stop token came within the first `n_max` generated tokens."""
    stops, ids = set(stop), list(generated)[:n_max]
    for i, t in enumerate(ids):
        if t in stops:
            return ids[:i], True
    return ids, False


def scratch_positions(prompts: list[list[int]], n_max: int, n_close: int) -> int:
    """Token positions of one SCRATCH decision (its two prompts) if every generation uses its full budget."""
    return shared_positions(prompts) + len(prompts) * (n_max + n_close)


def scratch_unit_hash(item: dict, kind: str, n_gen_max: int) -> str:
    """SHA-256 over the generation budget, the forced close, the answers, and every SCRATCH key and prompt of the item."""
    h = hashlib.sha256(json.dumps([n_gen_max, SCRATCH_CLOSE, list(SCRATCH_ANSWERS)]).encode())
    for k in scratch_keys(kind):
        h.update(k.text.encode())
        h.update(json.dumps(messages(item, k), sort_keys=True).encode())
    return h.hexdigest()


def messages(item: dict, k: Key) -> list[dict[str, str]]:
    """The chat messages of one key (system, user)."""
    _check(k)
    if k.arm == "BELIEF":
        return SB.messages(item, _ptype(k), "ST0")
    if k.arm == "FACT":
        return transition_messages_obj(item, k.state, k.pol, k.obj)
    if k.arm == "TWO-CALL-U":
        # the generator rule and the task line do not depend on the history, which this arm withholds
        return transition_messages_obj(item, k.state, k.pol, k.obj, B.PType("goal", k.level, "H0", k.cue, k.pol))
    text = single_call_text(item, _ptype(k), k.obj)
    if k.arm in ("TWO-CALL-H", "H-noG"):
        text = with_state_line(item, text, k.state)
    if k.arm == "SCRATCH":
        text = scratch_text(text)
    return [{"role": "system", "content": B.SYSTEM}, {"role": "user", "content": text}]


def unit_prompts(item: dict, kind: str) -> list[tuple[str, list[dict[str, str]]]]:
    return [(k.text, messages(item, k)) for k in keys(kind)]


def unit_hash(item: dict, kind: str) -> str:
    """SHA-256 over every key and rendered prompt of the unit, in unit order (a resumed run refuses changed prompts)."""
    h = hashlib.sha256()
    for key, msgs in unit_prompts(item, kind):
        h.update(key.encode())
        h.update(json.dumps(msgs, sort_keys=True).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- compute unit


def shared_positions(sequences: list[list[int]]) -> int:
    """Token positions of a set of sequences with each distinct prefix counted once."""
    seqs = sorted(sequences)
    total, prev = 0, []
    for s in seqs:
        n = 0
        while n < min(len(s), len(prev)) and s[n] == prev[n]:
            n += 1
        total += len(s) - n
        prev = s
    return total
