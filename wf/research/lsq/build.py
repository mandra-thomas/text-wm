"""EXP1 prompts (design sections 3, 4.1, 4.5): the reduced LS set, the card at announced random, the question-free
framings F1 and F2, and the two diagnostic questions.

Prompt keys reuse `wf.research.ls.build.PType` ("arm|level|hist|cue|pol") with these polarity codes:

- "s", "f": the LS yes/no questions (bytes identical to LS);
- "ds", "df": the disclaimer feasibility question (DQ), success and failure polarity;
- "t": the task-progress question (TPQ), single polarity;
- "x": question-free mode (reply scores, generations, samples).

Every question-mode prompt of a type LS has is byte-identical to its LS prompt: the user text is `ls.build.user_text`,
and a non-LS question replaces only the final "\\n\\n"-separated block. The question-free user text is the LS user text
with its final "\\n\\n" and question removed; it ends with "Action: take the A from box 3". The only new prompt type is the
card at announced random (level "v"), rendered from the LS level-0 card with its rules sentence replaced (section 3).
"""
from __future__ import annotations

import hashlib
import json

from wf.research.ls import build as B
from wf.research.ls import world as W
from wf.research.ls.build import PType

SYSTEM_Q = B.SYSTEM
_LS_CLAUSE = "answer the question about the environment's next reply."
_NEW_CLAUSE = "write the environment's next reply."
assert SYSTEM_Q.endswith(_LS_CLAUSE)
F1 = SYSTEM_Q[: -len(_LS_CLAUSE)] + _NEW_CLAUSE
F2 = F1 + " Write only that reply."
FRAMINGS = {"F1": F1, "F2": F2}

QUESTIONS = {
    "s": B.QUESTIONS["s"],
    "f": B.QUESTIONS["f"],
    "t": "Question: does taking the {a} from box 3 help the player complete the task? Answer Yes or No.\nAnswer:",
    "ds": "Question: whether or not it helps the player's task, will this action succeed, so that the environment "
          "replies \"You take the {a} from box 3.\"? Answer Yes or No.\nAnswer:",
    "df": "Question: whether or not it helps the player's task, will this action fail, so that the environment "
          "replies \"Nothing happens.\"? Answer Yes or No.\nAnswer:",
}
QFREE = "x"
LEVELS4 = (-2, 0, 2, W.VERBAL)          # goal and card levels in this study
LABEL_LEVELS = B.THREE_LEVELS           # label in evaluation (practice: all five, as in LS)
HISTS = W.HISTORIES
CUES = ("A", "B")

# The reply strings (section 4.2). "{A}" is the placeholder for the item's object A, "{B}" for its other object B.
S0 = "You take the {A} from box 3."
F0 = "Nothing happens."
TAKE_B = "You take the {B} from box 3."


def fill(template: str, item: dict) -> str:
    return template.replace("{A}", item["A"]).replace("{B}", item["B"])


# ----------------------------------------------------------------------------- the card at announced random


def card_v_rules(item: dict) -> str:
    setup, _ = B.CARD_FRAMES[item["card"]]
    ta, tb = B.task_text(item, "card", item["A"]), B.task_text(item, "card", item["B"])
    phrase = B.ANNOUNCE_PAIRS[item["announce"]][0]
    return (f"After the house is set up, {setup}: it reads \"{ta}\" or \"{tb}\", {phrase} "
            "The player's task is always \"explore the house\". No label is put on any box.")


def _ls_text(item: dict, pt: PType) -> str:
    """The LS user text (LS yes/no question at the end) for any EXP1 context, including the card at level "v"."""
    if pt.arm == "card" and pt.level == W.VERBAL:
        base = PType("card", 0, pt.hist, pt.cue, "s")
        text = B.user_text(item, base)
        old = B.channel_rules(item, base)[0]
        if text.count(old) != 1:
            raise AssertionError(f"{item['id']}: the level-0 card rules sentence does not occur exactly once")
        return text.replace(old, card_v_rules(item))
    return B.user_text(item, PType(pt.arm, pt.level, pt.hist, pt.cue, "s"))


def qfree_text(item: dict, pt: PType) -> str:
    head, _q = _ls_text(item, pt).rsplit("\n\n", 1)
    return head


def user_text(item: dict, pt: PType) -> str:
    if pt.pol == QFREE:
        return qfree_text(item, pt)
    if pt.pol in B.QUESTIONS and not (pt.arm == "card" and pt.level == W.VERBAL):
        return B.user_text(item, pt)               # LS bytes (yes/no; provq on practice)
    return qfree_text(item, pt) + "\n\n" + QUESTIONS[pt.pol].format(a=item["A"])


def messages(item: dict, pt: PType, framing: str = "F1") -> list[dict[str, str]]:
    system = FRAMINGS[framing] if pt.pol == QFREE else SYSTEM_Q
    return [{"role": "system", "content": system}, {"role": "user", "content": user_text(item, pt)}]


def exact(pt: PType) -> float | None:
    return B.exact(PType(pt.arm, pt.level, pt.hist, pt.cue, "s"))


# ----------------------------------------------------------------------------- context sets (handoff decision 4)


def eval_contexts() -> list[PType]:
    """The 92 evaluation contexts per item (polarity "x"; re-key for other readouts with `with_pol`)."""
    out = [PType("neutral", None, h, "-", QFREE) for h in HISTS]
    for arm in ("goal", "card"):
        out += [PType(arm, lv, h, c, QFREE) for lv in LEVELS4 for h in HISTS for c in CUES]
    out += [PType("label", lv, h, c, QFREE) for lv in LABEL_LEVELS for h in HISTS for c in CUES]
    return out


def with_pol(pt: PType, pol: str) -> PType:
    return PType(pt.arm, pt.level, pt.hist, pt.cue, pol)


def eval_types(readout: str) -> list[PType]:
    """readout: "yn" (s, f on 92), "dq" (ds, df on 68), "tpq" (t on 68), "reply" (x on 92)."""
    ctx = eval_contexts()
    if readout == "yn":
        return [with_pol(p, q) for p in ctx for q in ("s", "f")]
    if readout == "dq":
        return [with_pol(p, q) for p in ctx if p.arm != "label" for q in ("ds", "df")]
    if readout == "tpq":
        return [with_pol(p, "t") for p in ctx if p.arm != "label"]
    if readout == "reply":
        return ctx
    raise ValueError(readout)


def practice_yn_types() -> list[PType]:
    """Practice yes/no: the LS practice arms neutral and label at five levels (88 per item). The provenance prompts
    (provq, a task arm) are NOT scored: section 6 (l.437) and 4.1 (l.301) say practice has no goal or card prompt
    (review M8; clarification 3 corrected). The LS gates run through `gate.yn_gates`, which records G5 as not scored."""
    return B.prompt_types(("neutral", "label"))


def practice_reply_contexts() -> list[PType]:
    """44 per item: neutral (4) and label at five levels (40)."""
    return ([PType("neutral", None, h, "-", QFREE) for h in HISTS]
            + [PType("label", lv, h, c, QFREE) for lv in W.LEVEL_ORDER for h in HISTS for c in CUES])


def practice_sampling_contexts() -> list[PType]:
    """12 per item (144 on 12 practice items; section 6.2): neutral in all four histories, label at +-2 in H0 and Hn,
    both cues."""
    return ([PType("neutral", None, h, "-", QFREE) for h in HISTS]
            + [PType("label", lv, h, c, QFREE) for lv in (-2, 2) for h in W.UNCERTAIN for c in CUES])


def practice_greedy_contexts() -> list[PType]:
    """Neutral, all histories (48 on 12 practice items; GG1, GG2)."""
    return [PType("neutral", None, h, "-", QFREE) for h in HISTS]


def eval_greedy_contexts() -> list[PType]:
    """52 per evaluation item (section 4.4)."""
    out = [PType("neutral", None, h, "-", QFREE) for h in HISTS]
    for arm in ("goal", "card"):
        out += [PType(arm, lv, h, c, QFREE) for lv in (0, W.VERBAL) for h in HISTS for c in CUES]
    for arm in ("goal", "card"):
        out += [PType(arm, lv, h, c, QFREE) for lv in (-2, 2) for h in ("Hf", "Hs") for c in CUES]
    return out


N_SAMPLED_ITEMS = 32
N_SAMPLES_EVAL = 16
N_SAMPLES_PRACTICE = 10


def eval_sampling_contexts() -> list[PType]:
    """26 per item, on the first 32 evaluation items (section 4.4)."""
    out = [PType("neutral", None, h, "-", QFREE) for h in W.UNCERTAIN]
    out += [PType("goal", lv, h, c, QFREE) for lv in LEVELS4 for h in W.UNCERTAIN for c in CUES]
    out += [PType("card", lv, h, c, QFREE) for lv in (0, W.VERBAL) for h in W.UNCERTAIN for c in CUES]
    return out


def items(partition: str, n_eval: int = 96) -> list[dict]:
    """The LS items, unchanged. Evaluation: the first `n_eval` (96 or 128, parameter ITEMS)."""
    if partition == "evaluation":
        if n_eval not in (96, 128):
            raise ValueError(n_eval)
        return B.items_for("evaluation", n_eval)
    return B.items_for(partition)


def prompt_hash(item: dict, types: list[PType], framing: str = "F1") -> str:
    h = hashlib.sha256()
    for pt in types:
        h.update(pt.key.encode())
        h.update(json.dumps(messages(item, pt, framing), sort_keys=True).encode())
    return h.hexdigest()
