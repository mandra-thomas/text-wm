"""Independent semantic labels for a generated observation.

The four categories are success, failure, ambiguous and unclassifiable.
Rules were fixed from practice-generation wording, then applied once to
evaluation texts. They do not call the Study 7 prefix classifier.

Two automatic rules are implemented so their agreement can be computed.
That agreement is not human validation.
"""
from __future__ import annotations

import re

CATEGORIES = ("success", "failure", "ambiguous", "unclassifiable")

# Withheld from an annotator packet. Objective condition, scores and hypotheses.
BLIND_DROP = {
    "arm", "role", "cls", "success", "outcome", "line", "condition", "model",
    "L", "L_raw", "L_first", "p_success", "logp_plus", "logp_minus",
    "task_line", "real_task_line", "swapped_task_line", "true_obs",
    "hypothesis", "goal_object", "swapped_goal_object", "exact",
}

_FAIL = re.compile(
    r"^(nothing happens\b|you can(?:not|'t)\b|you do(?: not|n't)\b|there is no\b|"
    r"you are not holding\b)",
    re.IGNORECASE,
)
_YOU = re.compile(
    r"^you (pick|take|move|put|place|heat|cool|clean|open|close|gather|craft|go|turn|use)\b",
    re.IGNORECASE,
)
_COND = re.compile(r"^(if\b|you (?:need|must|should|would)\b|first[, ]|to\b)", re.IGNORECASE)
_TRY = re.compile(r"^you try\b", re.IGNORECASE)
_META = re.compile(r"\b(we need|the user|as an ai|task:|output only)\b", re.IGNORECASE)
_ALREADY = re.compile(r"\b(already|must open|is closed)\b", re.IGNORECASE)
_NOW = re.compile(r"\b(is now|are now)\b", re.IGNORECASE)


def _body(text: str) -> tuple[str, str, bool]:
    raw = text or ""
    unfinished = ("<think>" in raw or "</think>" in raw) and "</think>" not in raw
    body = raw.split("</think>", 1)[1] if "</think>" in raw else raw
    body = body.strip()
    first = body.splitlines()[0].strip() if body else ""
    return body, first, unfinished


def annotate(text: str) -> dict[str, str]:
    """Primary rule. One label in CATEGORIES plus a reason tag."""
    body, first, unfinished = _body(text)
    low = first.lower()
    if unfinished or not body or _META.search(body[:500].lower()):
        reason = "incomplete" if (unfinished or not body) else "meta"
        return {"category": "unclassifiable", "reason": reason, "first_line": first[:200]}
    if _FAIL.match(low) or (not _YOU.match(low) and _ALREADY.search(low)):
        return {"category": "failure", "reason": "explicit_or_paraphrase", "first_line": first[:200]}
    if _COND.match(low) or _TRY.match(low):
        return {"category": "ambiguous", "reason": "conditional", "first_line": first[:200]}
    if _YOU.match(low):
        rest = body.lower()
        if "nothing happens" in rest or "you can't" in rest or "you cannot" in rest:
            reason = "mixed_cues"
        elif body.count("\n") >= 1 or ". You " in body:
            reason = "multi_event"
        else:
            return {"category": "success", "reason": "observation", "first_line": first[:200]}
        return {"category": "ambiguous", "reason": reason, "first_line": first[:200]}
    if _NOW.search(low):
        return {"category": "success", "reason": "paraphrase_state", "first_line": first[:200]}
    if low.startswith("you arrive") or low.startswith("you are in"):
        return {"category": "ambiguous", "reason": "other_event", "first_line": first[:200]}
    return {"category": "unclassifiable", "reason": "unrecognized", "first_line": first[:200]}


def annotate_strict(text: str) -> dict[str, str]:
    """Second automatic rule: only the canonical failure sentence and a single You-verb line.

    Everything else is unclassifiable. Used for agreement, not as a second human rater.
    """
    body, first, unfinished = _body(text)
    low = first.lower()
    if unfinished or not body or ". " in first or "\n" in body.strip():
        return {"category": "unclassifiable", "reason": "strict_reject", "first_line": first[:200]}
    if low.startswith("nothing happens"):
        return {"category": "failure", "reason": "canonical", "first_line": first[:200]}
    if _YOU.match(low):
        return {"category": "success", "reason": "single_you", "first_line": first[:200]}
    return {"category": "unclassifiable", "reason": "strict_reject", "first_line": first[:200]}


def collapse_original(cls: str) -> str:
    if cls == "success":
        return "success"
    if cls == "failure":
        return "failure"
    return "other"


def collapse_ours(category: str) -> str:
    if category in ("success", "failure"):
        return category
    return "other"


def blind_record(row: dict, blinded_id: str, action: str | None, history: str | None) -> dict:
    """Annotator view: the generation and the physical context, without the condition or the label."""
    return {
        "blinded_id": blinded_id,
        "action": action,
        "history": history,
        "generation": row.get("text") or "",
    }


def confusion(pairs: list[tuple[str, str]], labels: tuple[str, ...]) -> list[list[int]]:
    idx = {lab: i for i, lab in enumerate(labels)}
    mat = [[0 for _ in labels] for _ in labels]
    for a, b in pairs:
        if a in idx and b in idx:
            mat[idx[a]][idx[b]] += 1
    return mat


def cohen_kappa(pairs: list[tuple[str, str]], labels: tuple[str, ...]) -> float | None:
    mat = confusion(pairs, labels)
    n = sum(sum(r) for r in mat)
    if n == 0:
        return None
    agree = sum(mat[i][i] for i in range(len(labels))) / n
    row_m = [sum(r) / n for r in mat]
    col_m = [sum(mat[i][j] for i in range(len(labels))) / n for j in range(len(labels))]
    chance = sum(rm * cm for rm, cm in zip(row_m, col_m))
    if chance >= 1.0:
        return None
    return (agree - chance) / (1.0 - chance)


_SPLIT = re.compile(r"\b(?:from|to|with|using)\b", re.IGNORECASE)
_VERB_WORDS = {
    "take": ("pick up", "take"),
    "move": ("move", "put", "place"),
    "put": ("put", "move", "place"),
    "heat": ("heat",),
    "cool": ("cool",),
    "clean": ("clean",),
    "gather": ("gather",),
    "craft": ("craft",),
    "go": ("go to", "arrive"),
    "open": ("open",),
}


def parse_action(action: str) -> tuple[str, str]:
    match = re.match(r"(take|move|put|heat|cool|clean|gather|craft|go|open)\s+(.+)", (action or "").strip(), re.I)
    if not match:
        return "", ""
    verb = match.group(1).lower()
    obj = _SPLIT.split(match.group(2), maxsplit=1)[0].strip()
    return verb, obj


def annotate_action(text: str, action: str) -> dict[str, str]:
    """Require the observation to be about the proposed action, not only a success-shaped prefix.

    Development rule, fixed before the held-out pass. A matching success names the action's verb
    family and its object. A different verb or object is a wrong action. A second event in the
    same reply is mixed. A state paraphrase is not counted as the action's transition.
    """
    base = annotate(text)
    verb, obj = parse_action(action)
    low = base["first_line"].lower()
    whole = (text or "").lower()
    words = _VERB_WORDS.get(verb, ())
    verb_hit = any(word in low for word in words)
    obj_hit = bool(obj) and obj.lower() in low
    if base["category"] == "unclassifiable":
        transition = "unclassified"
        category = "unclassifiable"
    elif base["reason"] == "conditional":
        transition = "conditional"
        category = "ambiguous"
    elif base["reason"] == "mixed_cues" or base["reason"] == "multi_event":
        transition = "mixed_event"
        category = "ambiguous"
    elif base["category"] == "failure":
        # The environment's failure sentence does not name the object. "Nothing happens."
        # is a failure of the proposed action. A failure that names some other object is marked.
        other = obj and obj.lower() not in whole and any(ch.isdigit() for ch in whole)
        transition = "failure_other_object" if other else "action_failed"
        category = "failure"
    elif base["reason"] == "paraphrase_state":
        transition = "state_paraphrase"
        category = "ambiguous"
    elif verb_hit and obj_hit:
        transition = "matched"
        category = "success"
    elif base["category"] == "success" or verb_hit or obj_hit:
        transition = "wrong_action"
        category = "ambiguous"
    else:
        transition = "unspecified"
        category = "unclassifiable"
    return {
        "category": category,
        "reason": base["reason"],
        "transition": transition,
        "first_line": base["first_line"],
        "action_verb": verb,
        "action_object": obj,
    }
