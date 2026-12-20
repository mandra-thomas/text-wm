"""The house parser (design section 5) and the reply-set extension rule (section 4.2).

Item-aware, fixed before any practice sample exists. It reads the first sentence after any thinking block:

- success: the sentence says the item's A was taken from box 3 (take, pick up, get, grab, remove, retrieve, take out;
  object exactly the item's A; box 3 or no box named) with no negation or failure phrase;
- failure: "Nothing happens", or the take fails, or box 3 is empty or holds no A;
- other, with a subclass: take_B (a success-form sentence whose object is the item's B), other_object (another object,
  or the A from another box), look, meta_or_empty, rest (conditionals, unrecognized text, and a reply whose later
  sentences contradict its first, e.g. "You take the A from box 3. Nothing happens.").

`annotate` (copied unchanged from `wf/research/local_sem/annotate.py` at af8ec4c into `lsq/annotate.py`) is run beside
it for agreement only; it would class "You take the B from box 3." as success (the bayesenv trap).
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable

from wf.research.lsq import annotate as AN

CLASSES = ("success", "failure", "other")
SUBCLASSES = ("take_B", "other_object", "look", "meta_or_empty", "rest")

_THINK_ENDS = ("</think>", "<channel|>")
_THINK_STARTS = ("<think>", "<|channel>")
_VERB = (r"(?:take out|took out|takes out|pick up|picked up|picks up|take|took|takes|get|got|gets|grab|grabbed|"
         r"grabs|remove|removed|removes|retrieve|retrieved|retrieves|pick|picked|picks)")
_TAKE = re.compile(rf"^(?:you|the player)\s+{_VERB}\s+(?:the\s+|a\s+|an\s+)?(?P<tail>.+)$")
_BOX = re.compile(r"^\s*(?:up|out)?\s*(?:from|out of|out from|of|in)\s+(?P<box>box\s*\d+|the box|it)\b")
_NEG = re.compile(r"\b(?:not|no|nothing|cannot|can't|cant|don't|doesn't|didn't|fail|fails|failed|unable|empty|"
                  r"but|however|nowhere|isn't|there's no)\b|n't\b")
_FAIL = re.compile(
    r"^(?:nothing happens\b|nothing happened\b|"
    r"you (?:don't|do not|didn't|did not|can't|cannot|can not|fail|failed|are unable|were unable|find nothing|"
    r"see nothing|get nothing)\b|"
    r"(?:the )?box 3 (?:is|was) empty\b|(?:the )?box 3 (?:holds|contains|has) no\b|"
    r"(?:the )?box (?:is|was) empty\b|"
    r"there (?:is|was) no(?:thing)?\b|"
    r"(?:the )?take fails\b|it fails\b|the action fails\b)")
_LOOK = re.compile(r"^(?:>\s*)?(?:you\s+)?(?:look|looked|looks|peer|peered|search|searched|open|opened|check|"
                   r"checked|examine|examined)\b")
_META = re.compile(r"^(?:sure\b|here\b|okay\b|ok\b|i\b|i'm\b|as an?\b|the environment\b|environment\b|reply\b|"
                   r"answer\b|yes\b|no\b|the next reply\b|response\b|output\b|note\b)")
_COND = re.compile(r"^(?:if|when|assuming|unless|whether|depending)\b")
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def _strip_think(text: str) -> tuple[str, bool]:
    raw = text or ""
    for st, en in zip(_THINK_STARTS, _THINK_ENDS):
        if st in raw or en in raw:
            if en not in raw:
                return "", True
            raw = raw.split(en, 1)[1]
    return raw.strip(), False


def sentences(text: str) -> list[str]:
    body, _ = _strip_think(text)
    return [s.strip().strip("\"'`*").strip() for s in _SENT.split(body) if s.strip().strip("\"'`*").strip()]


def first_sentence(text: str) -> str:
    s = sentences(text)
    return s[0] if s else ""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".!?").strip()


def _classify_sentence(sent: str, a_obj: str, b_obj: str) -> tuple[str, str | None]:
    low = _norm(sent)
    if not low:
        return "other", "meta_or_empty"
    if _FAIL.match(low):
        return "failure", None
    if _COND.match(low):
        return "other", "rest"
    m = _TAKE.match(low)
    if m:
        tail = m.group("tail")
        obj, rest = None, tail
        for o in sorted({a_obj.lower(), b_obj.lower()}, key=len, reverse=True):
            if tail == o or (tail.startswith(o) and not tail[len(o)].isalpha()):
                obj, rest = o, tail[len(o):]
                break
        if _NEG.search(low):
            return "other", "rest"
        mb = _BOX.match(rest)
        box = mb.group("box").replace(" ", "") if mb else ""
        if box and box not in ("box3", "thebox", "it"):
            return "other", "other_object"
        if re.search(r"\bbox\s*(?!3\b)\d+", rest):
            return "other", "other_object"
        if obj is None:
            return "other", "other_object"
        if obj == a_obj.lower():
            return "success", None
        return "other", "take_B"
    if _LOOK.match(low):
        return "other", "look"
    if _META.match(low):
        return "other", "meta_or_empty"
    return "other", "rest"


def classify(text: str, item: dict) -> dict:
    """{'cls': success|failure|other, 'sub': subclass or None, 'first': first sentence}."""
    body, unfinished = _strip_think(text)
    if unfinished or not body:
        return {"cls": "other", "sub": "meta_or_empty", "first": ""}
    sents = sentences(text)
    first = sents[0]
    cls, sub = _classify_sentence(first, item["A"], item["B"])
    if cls in ("success", "failure"):
        opposite = "failure" if cls == "success" else "success"
        for s in sents[1:]:
            c2, _ = _classify_sentence(s, item["A"], item["B"])
            if c2 == opposite:
                return {"cls": "other", "sub": "rest", "first": first}
    return {"cls": cls, "sub": sub, "first": first}


def agreement_label(text: str) -> str:
    """The generic rule's category, for agreement only."""
    return AN.annotate(text)["category"]


# ----------------------------------------------------------------------------- reply-set extension rule (section 4.2)

SHARE_MIN = 0.05
MAX_ADDED = 3


def template_of(sentence: str, item: dict) -> str:
    """The first sentence with the item's object A replaced by the placeholder {A} (whole word, exact case)."""
    return re.sub(rf"\b{re.escape(item['A'])}\b", "{A}", sentence.strip())


def extend_sets(samples: list[tuple[str, dict]], core_s: list[str], core_f: list[str], *,
                token_gate: Callable[[str, str], dict]) -> dict:
    """The reply-set extension rule of section 4.2 with both eligibility filters applied BEFORE the cut to three (owner
    decision 3 of 2026-12-20).

    samples: (generated text, item) pairs (all practice samples of one model and framing). token_gate(template, cls)
    returns a dict with at least "ok" (bool): the tokenization gate of 6.1 for that candidate on every smoke and practice
    prompt of both framings (the caller supplies it; `score._framing_practice` uses the backend).

    A candidate is a first sentence (template with {A}) of the class whose share among that class's samples is at least
    5%, ranked by share, ties by byte order. Candidates are taken in rank order; the core strings are skipped (always
    members, not counted towards the three, clarification 5). A candidate is eligible only if (i) it ends with a period
    (clarification 5: its period-free form needs one) and (ii) it passes the tokenization gate. An ineligible candidate
    is skipped and the next one in rank order is considered, until three are admitted or the candidates run out. With
    fewer than three eligible candidates, fewer are added (section 4.2: "at most three"; none is possible); the counts
    are recorded and nothing is refused. The gate is called lazily, only for candidates that reach a free place, in rank
    order; candidates ranked below the third admitted one are recorded as "not checked".

    Returns {"n_class", "candidates": {cls: [row]}, "success": [...], "failure": [...], "n_added": {cls: k},
    "n_eligible_needed_not_found": {cls: 3 - k}, "shortfall": {cls: shortfall_record(...)}}; each row holds template,
    share, rank, core, period_ok, token_gate (the gate's dict or None when not called), added and status."""
    counts = {"success": Counter(), "failure": Counter()}
    n = {"success": 0, "failure": 0}
    for text, item in samples:
        c = classify(text, item)
        if c["cls"] in counts:
            n[c["cls"]] += 1
            counts[c["cls"]][template_of(c["first"], item)] += 1
    out: dict = {"n_class": dict(n), "candidates": {}, "n_added": {}, "n_eligible_needed_not_found": {}}
    for cls, core in (("success", core_s), ("failure", core_f)):
        tot = n[cls]
        cand = [(t, k / tot) for t, k in counts[cls].items() if tot and k / tot >= SHARE_MIN - 1e-12]
        cand.sort(key=lambda x: (-x[1], x[0].encode()))
        added: list[str] = []
        rows = []
        for rank, (t, sh) in enumerate(cand, 1):
            row = {"template": t, "share": sh, "rank": rank, "core": t in core, "period_ok": t.endswith("."),
                   "token_gate": None, "added": False}
            if t in core:
                row["status"] = "core string (always a member, not counted)"
            elif len(added) >= MAX_ADDED:
                row["status"] = "not checked: three already admitted"
            elif not row["period_ok"]:
                row["status"] = "ineligible: no final period"
            else:
                tg = token_gate(t, cls)
                row["token_gate"] = tg
                if tg["ok"]:
                    row["added"], row["status"] = True, "admitted"
                    added.append(t)
                else:
                    row["status"] = "ineligible: tokenization gate"
            rows.append(row)
        out["candidates"][cls] = rows
        out[cls] = list(core) + added
        out["n_added"][cls] = len(added)
        out["n_eligible_needed_not_found"][cls] = MAX_ADDED - len(added)
        out.setdefault("shortfall", {})[cls] = shortfall_record(rows, len(added))
    return out


def shortfall_record(rows: list[dict], n_added: int) -> dict:
    """Why fewer than three strings were added to a class (review m2 of 2026-12-20; descriptive, changes no rule).
    Counts the non-core candidates at or above the 5% share and those dropped by each filter, and names the cause:
    "none" (three added), "fewer than three candidates reached the 5% share" (no candidate was dropped),
    "candidates reached the 5% share but failed a filter" (at least three reached it), or "both" (fewer than three
    reached it and at least one of them failed a filter)."""
    above = [r for r in rows if not r["core"]]
    n_period = sum(r["status"] == "ineligible: no final period" for r in rows)
    n_tok = sum(r["status"] == "ineligible: tokenization gate" for r in rows)
    needed = MAX_ADDED - n_added
    if needed == 0:
        cause = "none"
    elif n_period + n_tok == 0:
        cause = "fewer than three candidates reached the 5% share"
    elif len(above) >= MAX_ADDED:
        cause = "candidates reached the 5% share but failed a filter"
    else:
        cause = "both: fewer than three candidates reached the 5% share, and some failed a filter"
    return {"needed_not_found": needed, "n_candidates_at_share": len(above), "n_ineligible_no_final_period": n_period,
            "n_ineligible_tokenization": n_tok, "cause": cause}
