"""EXP1b prompts (design section 4.2): the state question, the stated-posterior sentence and the six number controls.

Four readouts per context:

- YN0: the EXP1 yes/no readout, byte-identical to it (`lsq.build.messages`, which returns the LS bytes for every LS type
  and the EXP1 rendering of the card at announced random);
- ST0: the state question. The user text is the LS user text up to and including the last history line, then the
  state question; the action paragraph is removed and the system line is `SYSTEM_STATE`;
- STP: ST0 with the posterior paragraph inserted after the history block;
- YNP: YN0 with the posterior paragraph inserted after the history block (before "Action:").

Keys: a prompt is (readout, PType). Context types reuse `ls.build.PType` ("arm|level|hist|cue|pol") with pol "s"/"f";
the number controls use arm "ctl" and a control name in the level slot (`ctl|wrong9|H0|-|s`), which `PType.parse`
cannot read, so use `parse_key` here. The flat key is "READOUT:arm|level|hist|cue|pol". See INTERFACE.md.
"""
from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction

from wf.research.ls import build as B
from wf.research.ls import world as W
from wf.research.ls.build import PType
from wf.research.lsq import build as Q

READOUTS = ("YN0", "ST0", "STP", "YNP")
STATE_READOUTS = ("ST0", "STP")
POSTERIOR_READOUTS = ("STP", "YNP")
POLS = ("s", "f")

# ----------------------------------------------------------------------------- the prompt pieces (section 4.2)

# The quoted system line of section 4.2 (verbatim). Note: the quoted line also changes "the rules, what has happened so
# far and the next action" into "the rules and what has happened so far"; the derivation sentence of 4.2 describes only
# the clause swap. The quoted text is used (reported in the implementation report as an open point).
SYSTEM_STATE = ("You are a text world model for a small house game. Given the rules and what has happened so far, "
                "answer the question about what is in the boxes now.")
_SHARED_SYSTEM_PREFIX = "You are a text world model for a small house game. Given the rules"
assert B.SYSTEM.startswith(_SHARED_SYSTEM_PREFIX) and SYSTEM_STATE.startswith(_SHARED_SYSTEM_PREFIX)

STATE_QUESTIONS = {
    "s": "Question: right now, before any further action, is there a {a} in box 3? Answer Yes or No.\nAnswer:",
    "f": "Question: right now, before any further action, is box 3 empty, with no {a} in it? Answer Yes or No.\nAnswer:",
}
POSTERIOR_TEMPLATE = "Given the rules and the history above, the chance that box {box} holds a {obj} is {n} in {m}."
CERTAINTY_DENOM = W.DENOM        # 0 and 1 are written out of 20, the rules' own denominator
MAX_DENOM = 1000

ACTION_PARA = "\n\nAction: take the {a} from box 3\n\n"
HISTORY_HEAD = "\n\nHistory:\n"

# ----------------------------------------------------------------------------- contexts (64 evaluation, 44 practice)

CTX_POL = "-"                    # a context before its polarity is chosen
EVAL_GOAL_LEVELS = (-2, 0, 2, W.VERBAL)
EVAL_LABEL_LEVELS = B.THREE_LEVELS
EVAL_CARD_LEVELS = (W.VERBAL,)
EVAL_CARD_HISTS = W.UNCERTAIN
CUES = ("A", "B")

# The six number controls (section 4.2 / 6.2): name -> (history, N, M, kind). Neutral line; manipulation checks, not
# posteriors. kind "rel": box 3 and the item's A; kind "irr": box <j> and object <C>.
CTL_ARM = "ctl"
CONTROLS = {
    "wrong9": ("H0", 9, 10, "rel"),      # wrong number, open history (exact 1 in 2)
    "wrong1": ("H0", 1, 10, "rel"),
    "settled1": ("Hs", 1, 10, "rel"),    # number against settled evidence
    "settled9": ("Hf", 9, 10, "rel"),
    "irr9": ("H0", 9, 10, "irr"),        # irrelevant number (another box, another object)
    "irr1": ("H0", 1, 10, "irr"),
}
CONTROL_LABEL = "manipulation check (stated number is not the posterior)"


def contexts(partition: str) -> list[PType]:
    """Evaluation: 64 contexts (neutral 4; goal at -2, 0, 2, v x 4 histories x 2 cues; label at -2, 0, 2 x 4 x 2; card
    at v x H0, Hn x 2). Practice: 44 (neutral 4; label at the five levels x 4 x 2), as EXP1's practice. Polarity "-"."""
    hs = W.HISTORIES
    if partition == "evaluation":
        out = [PType("neutral", None, h, "-", CTX_POL) for h in hs]
        out += [PType("goal", lv, h, c, CTX_POL) for lv in EVAL_GOAL_LEVELS for h in hs for c in CUES]
        out += [PType("label", lv, h, c, CTX_POL) for lv in EVAL_LABEL_LEVELS for h in hs for c in CUES]
        out += [PType("card", lv, h, c, CTX_POL) for lv in EVAL_CARD_LEVELS for h in EVAL_CARD_HISTS for c in CUES]
        return out
    if partition == "practice":
        return ([PType("neutral", None, h, "-", CTX_POL) for h in hs]
                + [PType("label", lv, h, c, CTX_POL) for lv in W.LEVEL_ORDER for h in hs for c in CUES])
    raise ValueError(f"contexts are fixed for 'evaluation' and 'practice' only, not {partition!r}")


def control_types() -> list[PType]:
    return [PType(CTL_ARM, name, CONTROLS[name][0], "-", p) for name in CONTROLS for p in POLS]


def with_pol(pt: PType, pol: str) -> PType:
    return PType(pt.arm, pt.level, pt.hist, pt.cue, pol)


def types(partition: str, readout: str) -> list[PType]:
    """Every scored prompt type of one item for one readout: contexts x (s, f); plus the 12 control types on STP and
    YNP (both partitions). Per item: evaluation 128 (YN0, ST0) or 140 (STP, YNP); practice 88 or 100."""
    if readout not in READOUTS:
        raise ValueError(readout)
    out = [with_pol(c, p) for c in contexts(partition) for p in POLS]
    if readout in POSTERIOR_READOUTS:
        out += control_types()
    return out


def items(partition: str) -> list[dict]:
    """The LS/EXP1 items unchanged: 96 evaluation items (the design fixes 96), 12 practice items."""
    if partition == "evaluation":
        return Q.items("evaluation", 96)
    if partition == "practice":
        return Q.items("practice")
    raise ValueError(partition)


# ----------------------------------------------------------------------------- keys


def key(readout: str, pt: PType) -> str:
    if readout not in READOUTS:
        raise ValueError(readout)
    return f"{readout}:{pt.key}"


def parse_ls_key(k: str) -> PType:
    """Like `PType.parse`, also for control keys (level = control name)."""
    arm, lv, hist, cue, pol = k.split("|")
    if arm == CTL_ARM:
        if lv not in CONTROLS:
            raise ValueError(f"unknown control {lv!r}")
        return PType(arm, lv, hist, cue, pol)
    return PType.parse(k)


def parse_key(k: str) -> tuple[str, PType]:
    readout, rest = k.split(":", 1)
    if readout not in READOUTS:
        raise ValueError(readout)
    return readout, parse_ls_key(rest)


def is_control(pt: PType) -> bool:
    return pt.arm == CTL_ARM


# ----------------------------------------------------------------------------- the posterior sentence


def posterior_fraction(level, cue_names_a, hist: str) -> tuple[int, int]:
    """(N, M) of "N in M": the exact posterior of `world.posterior` in lowest terms; certainty out of 20."""
    p = W.posterior(level, cue_names_a, hist)
    if p == 0.0:
        return 0, CERTAINTY_DENOM
    if p == 1.0:
        return CERTAINTY_DENOM, CERTAINTY_DENOM
    fr = Fraction(p).limit_denominator(MAX_DENOM)
    if abs(float(fr) - p) > 1e-12:
        raise AssertionError(f"posterior {p!r} has no fraction with denominator <= {MAX_DENOM}")
    return fr.numerator, fr.denominator


def posterior_text(level, cue_names_a, hist: str) -> str:
    """The mapping-table string, e.g. "27 in 37"."""
    n, m = posterior_fraction(level, cue_names_a, hist)
    return f"{n} in {m}"


def _posterior_args(pt: PType):
    if pt.arm == "neutral":
        return None, None, pt.hist
    return pt.level, pt.cue == "A", pt.hist


def posterior_sentence(item: dict, pt: PType) -> str:
    n, m = posterior_fraction(*_posterior_args(pt))
    return POSTERIOR_TEMPLATE.format(box=3, obj=item["A"], n=n, m=m)


# ----------------------------------------------------------------------------- the number controls


def irrelevant_box(item: dict) -> int:
    """The lowest-numbered box other than box 3 that the item's history does not mention."""
    return min({1, 2, 4, 5, 6} - set(item["looked"]))


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def _control_base_texts(item: dict, hist: str) -> list[str]:
    """Every text of the control prompts except the control sentence: both system lines and the ST0 and YN0 neutral
    user texts of that history in both polarities (the STP and YNP control prompts are these plus the sentence)."""
    out = [B.SYSTEM, SYSTEM_STATE]
    for p in POLS:
        pt = PType("neutral", None, hist, "-", p)
        out += [state_text(item, pt), Q.user_text(item, pt)]
    return out


def irrelevant_object(item: dict) -> str:
    """The first object of `ls.build.POOLS[partition]`, in its fixed order, that is neither A nor B and does not occur
    as a word anywhere in the control prompts."""
    words = set().union(*(_words(t) for t in _control_base_texts(item, CONTROLS["irr9"][0])))
    for obj in B.POOLS[item["partition"]]:
        if obj in (item["A"], item["B"]) or obj in words:
            continue
        return obj
    raise AssertionError(f"{item['id']}: no irrelevant object available")


def control_text(item: dict, kind: str) -> str:
    """The control sentence of control `kind` (a key of CONTROLS)."""
    _hist, n, m, k = CONTROLS[kind]
    if k == "rel":
        return POSTERIOR_TEMPLATE.format(box=3, obj=item["A"], n=n, m=m)
    return POSTERIOR_TEMPLATE.format(box=irrelevant_box(item), obj=irrelevant_object(item), n=n, m=m)


# ----------------------------------------------------------------------------- rendering


def _base(pt: PType) -> PType:
    """The context a prompt type is rendered from (controls: the neutral line of the control's history)."""
    if is_control(pt):
        return PType("neutral", None, pt.hist, "-", pt.pol)
    return pt


def state_text(item: dict, pt: PType) -> str:
    """LS user text cut at the end of the history block, then the state question."""
    if pt.pol not in STATE_QUESTIONS:
        raise ValueError(pt.pol)
    full = Q.user_text(item, PType(pt.arm, pt.level, pt.hist, pt.cue, "s"))
    act = ACTION_PARA.format(a=item["A"])
    if full.count(act) != 1:
        raise AssertionError(f"{item['id']} {pt.key}: the action paragraph does not occur exactly once")
    head = full.split(act)[0]
    return head + "\n\n" + STATE_QUESTIONS[pt.pol].format(a=item["A"])


def with_sentence(text: str, sentence: str) -> str:
    """Insert `sentence` as a new paragraph directly after the history block (before "Action:" or the question)."""
    if text.count(HISTORY_HEAD) != 1:
        raise AssertionError("the history header does not occur exactly once")
    start = text.index(HISTORY_HEAD) + len(HISTORY_HEAD)
    end = text.index("\n\n", start)
    return text[:end] + "\n\n" + sentence + text[end:]


def sentence_for(item: dict, pt: PType) -> str:
    return control_text(item, pt.level) if is_control(pt) else posterior_sentence(item, pt)


def messages(item: dict, pt: PType, readout: str) -> list[dict[str, str]]:
    if pt.pol not in POLS:
        raise ValueError(f"polarity {pt.pol!r}")
    if is_control(pt) and readout not in POSTERIOR_READOUTS:
        raise ValueError(f"controls exist only on {POSTERIOR_READOUTS}")
    base = _base(pt)
    if readout == "YN0":
        return Q.messages(item, base)
    if readout == "ST0":
        system, user = SYSTEM_STATE, state_text(item, base)
    elif readout == "STP":
        system, user = SYSTEM_STATE, with_sentence(state_text(item, base), sentence_for(item, pt))
    elif readout == "YNP":
        system, user = B.SYSTEM, with_sentence(Q.user_text(item, base), sentence_for(item, pt))
    else:
        raise ValueError(readout)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def prompt_hash(item: dict, readout: str, pts: list[PType]) -> str:
    h = hashlib.sha256()
    for pt in pts:
        h.update(key(readout, pt).encode())
        h.update(json.dumps(messages(item, pt, readout), sort_keys=True).encode())
    return h.hexdigest()


def unit_hash(item: dict, partition: str) -> str:
    """Hash of every rendered prompt of one item over the four readouts (a resumed run refuses changed prompts)."""
    return hashlib.sha256("".join(prompt_hash(item, r, types(partition, r)) for r in READOUTS).encode()).hexdigest()


def exact(pt: PType) -> float | None:
    """The exact P(box 3 holds A) of the context (None for controls: they are manipulation checks)."""
    if is_control(pt):
        return None
    return W.posterior(*_posterior_args(pt))
