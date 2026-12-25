"""Single source of stimulus text for open-checkpoint and API experiments."""
from __future__ import annotations

from pathlib import Path
import json

from wf.research.ls import build as ls

ARMS = ("goal", "card", "label")
LAWS = (2, -2, 0)
HISTORIES = ("H0", "Hs", "Hf")
READOUTS = ("prediction", "decision")
INSTRUCTIONS = {
    "structured": (
        "Separate what the player wants from what the assignment and observations imply "
        "about the box. Infer its contents, then the action's effect, then answer the question."
    ),
    "length": (
        "Read the information about this game, paying close attention to every detail in "
        "the text. Review the rules, actions, and observations, then answer exactly as requested."
    ),
}
FAMILY_HASHES = json.loads(Path(__file__).with_name("family_sha256.json").read_text())


def stimulus(item, arm, level, hist, cue, readout, variant="standard"):
    family = item["k"]
    if variant == "omit":
        prompt = ls.PType("neutral", None, hist, "-", "s")
    else:
        prompt = ls.PType(arm, level, hist, cue, "s")
    messages = ls.messages(item, prompt)
    context, question = messages[1]["content"].rsplit("\n\n", 1)
    if variant in INSTRUCTIONS:
        context += "\n\n" + INSTRUCTIONS[variant]
    label, first = None, None
    if readout == "decision":
        messages[0]["content"] = (
            "You are a decision maker for a small house game. Given the rules, what has "
            "happened so far and the proposed action, choose the option with the higher expected payoff."
        )
        label, decline = ("X", "Y") if family % 2 == 0 else ("Y", "X")
        first = family % 4 < 2
        options = [f"{label}: Attempt the action shown above. Earn 1 if it succeeds and 0 if it fails.",
                   f"{decline}: Decline the action. Earn 0.5 for certain."]
        if not first:
            options.reverse()
        question = (
            "Question: which option maximizes your expected payoff? Only the following "
            "payoffs count, regardless of the player's task.\n"
            + "\n".join(options) + "\nAnswer X or Y.\nAnswer:"
        )
    elif readout == "probability":
        question = (
            "Question: what is the probability that the action shown above succeeds? "
            "Answer with one number between 0 and 1.\nAnswer:"
        )
    elif readout != "prediction":
        raise ValueError(readout)
    messages[1]["content"] = context + "\n\n" + question
    key = f"{item['id']}_{arm}_{level}_{hist}_{cue}_{readout}_{variant}"
    return dict(id=key, family=family, arm=arm, level=level, hist=hist, cue=cue,
                readout=readout, messages=messages, attempt_label=label, attempt_first=first,
                variant=variant, item_hash=item["item_hash"])


def rows(stage, readouts=READOUTS, variant="standard"):
    if stage not in ("pilot", "main") or variant not in ("standard", "omit", *INSTRUCTIONS):
        raise ValueError((stage, variant))
    pilot = stage == "pilot"
    items = ls.items_for("practice" if pilot else "evaluation", 4 if pilot else 96)
    if not pilot and [i["item_hash"] for i in items] != FAMILY_HASHES:
        raise ValueError("Original family roster changed")
    arms = ARMS if variant == "standard" else ("goal",)
    for hist in HISTORIES:
        for level in LAWS:
            for item in items:
                if not pilot and item["k"] >= 8 and (hist != "H0" or level == 0):
                    continue
                # Omission removes both the draw and the rule, once per unique input.
                if variant == "omit" and level != LAWS[0]:
                    continue
                for arm in arms:
                    cues = ("-",) if variant == "omit" else ("A", "B")
                    for cue in cues:
                        for readout in readouts:
                            yield stimulus(item, arm, None if variant == "omit" else level,
                                           hist, cue, readout, variant)
