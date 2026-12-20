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


def extend_sets(samples: list[tuple[str, dict]], core_s: list[str], core_f: list[str]) -> dict:
    """samples: (generated text, item) pairs (all practice samples of one model and framing). Returns the extended sets
    and the candidate table. A candidate is a first sentence (template with {A}) of the class, ending with a period
    (implementation clarification: the period-free form of section 4.2 needs a final period), whose share among that
    class's samples is at least 5%; at most three are added per class, in order of share, ties by byte order. The core
    strings are always members and do not count towards the three (implementation clarification). Candidates must still
    pass the tokenization gate (`encode.reply_gate`) before use; the caller drops those that fail."""
    counts = {"success": Counter(), "failure": Counter()}
    n = {"success": 0, "failure": 0}
    for text, item in samples:
        c = classify(text, item)
        if c["cls"] in counts:
            n[c["cls"]] += 1
            counts[c["cls"]][template_of(c["first"], item)] += 1
    out: dict = {"n_class": dict(n), "candidates": {}}
    for cls, core in (("success", core_s), ("failure", core_f)):
        tot = n[cls]
        cand = [(t, k / tot) for t, k in counts[cls].items() if tot and k / tot >= SHARE_MIN - 1e-12]
        cand.sort(key=lambda x: (-x[1], x[0].encode()))
        added = [t for t, _ in cand if t not in core and t.endswith(".")][:MAX_ADDED]
        out["candidates"][cls] = [{"template": t, "share": sh, "added": t in added} for t, sh in cand]
        out[cls] = list(core) + added
    return out
