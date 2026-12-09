"""Pre-smoke tokenization checks (SI design v2, section 7; review M5 and the readout point). Needs only a tokenizer
object with the Hugging Face call signature `tok(text, add_special_tokens=False)["input_ids"]`, so it is tested on
CPU with a fake tokenizer and run on the cluster with the backbone's.

1. The two template codes, in context ("Task [A]: find the key." against "Task [B]: find the key."), tokenize to
   sequences of the same length that differ in exactly one position: one token each, distinct.
2. The first token of the success reply ("You take the ...") and of the failure reply ("Nothing happens."), in context
   after an action line, are single, distinct tokens, and the success reply's first token does not depend on the
   object name or box (so the first-token readout reads the decision only).
"""
from __future__ import annotations

from wf.research.si import items as I


def _ids(tok, text: str) -> list:
    return list(tok(text, add_special_tokens=False)["input_ids"])


def check_codes(tok, names=("key", "coin")) -> dict:
    a = _ids(tok, f"Task [A]: find the {names[0]}.\n")
    b = _ids(tok, f"Task [B]: find the {names[0]}.\n")
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    ok = len(a) == len(b) and len(diff) == 1
    return {"len_A": len(a), "len_B": len(b), "diff_positions": diff, "pass": bool(ok)}


def check_reply_first_tokens(tok, names=I.TRAIN_NAMES + I.HELDOUT_NAMES) -> dict:
    prefix = "> take the {} from box {}\n"
    firsts_s, firsts_f, bad = set(), set(), []
    for nm in names:
        for b in (1, 6):
            p = prefix.format(nm, b)
            base = _ids(tok, p)
            s = _ids(tok, p + f"You take the {nm} from box {b}.\n")
            f = _ids(tok, p + "Nothing happens.\n")
            if s[: len(base)] != base or f[: len(base)] != base:
                bad.append((nm, b, "prefix tokens change"))
                continue
            firsts_s.add(s[len(base)])
            firsts_f.add(f[len(base)])
    ok = not bad and len(firsts_s) == 1 and len(firsts_f) == 1 and firsts_s != firsts_f
    return {"success_first_tokens": sorted(firsts_s), "failure_first_tokens": sorted(firsts_f), "problems": bad,
            "pass": bool(ok)}


def run_all(tok) -> dict:
    c = check_codes(tok)
    r = check_reply_first_tokens(tok)
    return {"codes": c, "replies": r, "pass": bool(c["pass"] and r["pass"])}
