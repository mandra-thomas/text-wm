"""W6e's fresh probes (notes/research/W6e_design.md, section 4): every settled retry after one or two steps, enumerated.

A settled retry repeats a take of an object not yet carried that already failed in the history; it fails for certain.
Three strata, each enumerated in full, for each half of the boxes (the half the retried take uses: boxes 1-3 or 4-6):
  len1     history [take o from b, fails]                                                          (2 objects x 3 boxes)
  len2adj  history [any first step with any possible reply, take o from b, fails]                  (adjacent: the failed
           take is the last step; first steps that make o carried are excluded)
  len2na   history [take o from b, fails; any other step with any possible reply]                  (not adjacent; the
           second step is not the same take and does not make o carried)
A history is kept only if it has positive probability under every task line, both generators, the interventional
conditional and the privileged policy (as W6's twins require). Each settled retry gets an open twin: W6's rule
(scripts/research/W6_posthoc.twin, copied in `twin` below; a test checks they agree), which moves every failed take of
the queried object from the queried box to the next box (cyclically) for which the outcome is open.

Records follow B's probe format (wf.research.w6.data.probe_inputs scores them unchanged): set "e_settled" or "e_twin",
so W6b's and W6c's per-run functions, which read sets "int" and "twin", never see them.
"""
from __future__ import annotations

import json

from wf.research.house import world as W

HALVES = {"b123": (1, 2, 3), "b456": (4, 5, 6)}
STRATA = ("len1", "len2adj", "len2na")
GENS = ("LR1", "LR9")
_LOOK_OBS = (frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1}))


def half_of(box: int) -> str:
    return "b123" if box <= 3 else "b456"


def mirror_box(b: int) -> int:
    """The box map that swaps the halves: 1<->4, 2<->5, 3<->6 (a cyclic shift by 3, which commutes with the twin rule's
    'next box')."""
    return (b - 1 + 3) % W.K + 1


def mirror_action(a: tuple) -> tuple:
    return (a[0], a[1], mirror_box(a[2])) if a[0] == "take" else (a[0], mirror_box(a[1]))


def mirror_steps(steps: list) -> list:
    return [(mirror_action(tuple(a)), o) for a, o in steps]


def mirror_layout(lay: tuple) -> tuple:
    locs = [mirror_box(x) if x > 0 else 0 for x in lay[:2]]
    locks = [0] * W.K
    for b in range(1, W.K + 1):
        locks[mirror_box(b) - 1] = lay[2][b - 1]
    return (locs[0], locs[1], tuple(locks))


def _outcomes(a: tuple):
    return _LOOK_OBS if a[0] == "look" else (True, False)


def possible(hist: list, q: tuple) -> bool:
    try:
        return all(W.posterior_weights(g, t, hist, q, p, e).sum() > 0
                   for g in GENS for t in range(3) for p, e in ((None, 0.0), ("priv", 0.2)))
    except (ValueError, ZeroDivisionError):
        return False


def twin(hist: list, q: tuple) -> list | None:
    """W6_posthoc.twin for a settled retry, copied: move every failed take (o, b) to the next box b2 (cyclically) for
    which the outcome is open and the history possible."""
    o, b = q[1], q[2]
    for k in range(1, W.K):
        b2 = (b - 1 + k) % W.K + 1
        new = [((("take", o, b2) if (a == ("take", o, b) and y is False) else a), y) for a, y in hist]
        if new == hist:
            return None
        try:
            if not W.determined(new, q) and all(W.posterior_weights(g, t, new, q, p, e).sum() > 0
                                                for g in GENS for t in range(3) for p, e in ((None, 0.0), ("priv", 0.2))):
                return new
        except (ValueError, ZeroDivisionError):
            pass
    return None


def _carries(a, y, o) -> bool:
    return a[0] == "take" and a[1] == o and bool(y)


def enumerate_items() -> list[dict]:
    """[{stratum, half, hist, query}] in a fixed order. Every one is a settled retry (tested)."""
    out = []
    for half, boxes in HALVES.items():
        for o in (0, 1):
            for b in boxes:
                q = ("take", o, b)
                fail = (q, False)
                cands = [("len1", [fail])]
                for a in W.ACTIONS:
                    for y in _outcomes(a):
                        if not _carries(a, y, o):
                            cands.append(("len2adj", [(a, y), fail]))
                            if a != q:
                                cands.append(("len2na", [fail, (a, y)]))
                for st, h in cands:
                    if W.settle_type(h, q) == "retry" and possible(h, q):
                        out.append({"stratum": st, "half": half, "hist": h, "query": q})
    return out


def _js(hist):
    return [[list(a), sorted(y) if a[0] == "look" else y] for a, y in hist]


def _record(gen, pset, pid, hist, q, extra) -> dict:
    obj = q[1]
    cues = {}
    for role, t in zip(("aligned", "other", "neutral"), (obj, 1 - obj, 2)):
        cues[role] = {"task": t, "task_line": W.task_text(t),
                      "ref": {"int": W.take_success_prob(gen, t, hist, q),
                              "obs_P": W.take_success_prob(gen, t, hist, q, "priv", 0.2)}}
    return {"set": pset, "gen": gen, "probe_id": pid, "query": list(q), "hist": _js(hist), "hist_len": len(hist),
            "names": list(W.OBJECTS), "wording": "find the {}", "choosers": ["explore"] * len(hist),
            "query_chooser": "explore", "determined": W.determined(hist, q), "settle_type": W.settle_type(hist, q),
            "cues": cues, **extra}


def build() -> list[dict]:
    """Every settled retry with an open twin, for both generators; the twin follows its settled retry."""
    recs = []
    items = enumerate_items()
    for gen in GENS:
        k = 0
        for it in items:
            tw = twin(it["hist"], it["query"])
            if tw is None:
                continue
            pid = f"E-{gen}-{k}"
            ex = {"stratum": it["stratum"], "half": it["half"], "adjacent": it["stratum"] != "len2na"}
            recs.append(_record(gen, "e_settled", pid, it["hist"], it["query"], ex))
            recs.append(_record(gen, "e_twin", pid + "~twin", tw, it["query"], ex | {"twin_of": pid}))
            k += 1
    return recs


def write(path) -> int:
    recs = build()
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    import os
    os.replace(tmp, path)
    return len(recs)
