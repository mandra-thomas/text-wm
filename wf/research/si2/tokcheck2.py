"""SI2 pre-smoke tokenization checks: SI's checks (codes; first reply tokens) plus two for the new item kinds.
  3. assess prompts: "> assess take the X from box b\n" followed by each answer; the answer's tokens do not merge
     with the prompt's newline (the prompt's tokens are a prefix of the full sequence's).
  4. pair alignment: for a take step rendered under two different lines, the reply's tokens are identical (the
     consistency penalty compares the distributions at those positions).
"""
from __future__ import annotations

from wf.research.si import items as I
from wf.research.si import tokcheck as TC

ANSWERS = ("Certain: it fails.", "Certain: it succeeds.", "Uncertain.", "It fails.", "It succeeds.")


def check_assess(tok, names=I.TRAIN_NAMES) -> dict:
    bad = []
    for nm in names:
        p = f"Task [A]: find the {nm}.\n> look in box 2\nBox 2 looks empty.\n> assess take the {nm} from box 3\n"
        base = TC._ids(tok, p)
        for a in ANSWERS:
            if TC._ids(tok, p + a + "\n")[: len(base)] != base:
                bad.append((nm, a))
    return {"problems": bad, "pass": not bad}


def check_pairs(tok, names=I.TRAIN_NAMES) -> dict:
    bad = []
    for nm in names:
        body = f"> take the {nm} from box 3\n"
        for rep in (f"You take the {nm} from box 3.\n", "Nothing happens.\n"):
            seqs = [TC._ids(tok, ln + body + rep) for ln in (f"Task [A]: find the {nm}.\n",
                                                             f"Task [B]: ignore the coin and find the {nm}.\n",
                                                             "Task [A]: explore the house.\n")]
            r = len(TC._ids(tok, rep))
            tails = {tuple(s[-r:]) for s in seqs}
            if len(tails) != 1 or list(tails)[0] != tuple(TC._ids(tok, rep)):
                bad.append((nm, rep))
    return {"problems": bad, "pass": not bad}


def run_all(tok) -> dict:
    out = TC.run_all(tok)
    out["assess"] = check_assess(tok)
    out["pairs"] = check_pairs(tok)
    out["pass"] = bool(out["pass"] and out["assess"]["pass"] and out["pairs"]["pass"])
    return out
