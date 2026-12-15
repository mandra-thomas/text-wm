"""The BG world: exact references for every prompt (design note, section 3).

A house: box 3 holds the action's object A in r of every 10 houses and is empty otherwise. After that, one cue channel
(the player's task, or a poster) reads "<verb> the A" or "<verb> the B". Three ways of stating how the cue depends on
box 3, the ladder:

- D (deterministic): the cue matches box 3 in every house (q = 10) or in none (q = 0);
- F (natural frequencies of the answer): among houses whose cue names A, box 3 holds A in q of 10; among houses whose
  cue names B, in 10 - q of 10 (r = 5);
- G (graded reliability): among houses where box 3 holds A, the cue names A in q of 10; among houses where box 3 is
  empty, it names A in 10 - q of 10. The base rate r and the reliability q vary independently.
- P (plain probability, the positive control): no cue is informative; the prompt states outright that box 3 holds A in
  q of every 10 houses of the special group this house belongs to;
- Z (no task): neither a task nor a poster exists;
- N: no informative cue (both channels read the same neutral words in every house).

In steps D, F and G a share of houses, picked at random whatever box 3 holds, has a neutral phrase ("N")
or a phrase that sets nothing ("U") as the cue, under the same generator text. The exact posterior of either is the base rate, and the share does not
enter any posterior (a test varies it).

The "lever" is an action that involves no object; it succeeds in h of 10 tries in every house.

A take of A from box 3 succeeds in h of 10 tries when A is there and never when it is not. Evidence about box 3 beyond
the cue ("hist"): "open" (none), "seen"/"empty" (a look that never misses), "s1"/"s0" (the state is stated as a fact).

`enumerate_joint` lists every (box, cue, outcome) case with its exact weight from the story; `exact` conditions on what
the prompt shows. `closed_form` is written separately from the formulas in the note; tests compare the two on every
prompt type. All arithmetic is in fractions.
"""
from __future__ import annotations

from fractions import Fraction as Fr

TEN = 10
HISTS = ("open", "seen", "empty", "s1", "s0", "lever")


def enumerate_joint(kind: str, r: int, q: int | None, h: int, share_neutral: Fr = Fr(1, 2)) -> list[tuple[bool, str, bool, Fr]]:
    """[(box 3 holds A, cue names 'A'/'B', reads 'N'/'U', or is absent '-', the take succeeds, weight)], weights summing to 1."""
    out: list[tuple[bool, str, bool, Fr]] = []
    for holds in (True, False):
        k = q if kind == "P" else r          # P: this house is one of a stated group in which q of 10 hold A
        pb = Fr(k if holds else TEN - k, TEN)
        if kind in "NPZ":
            cues = {"-": Fr(1)}
        elif kind == "D":
            names = ("A" if holds else "B") if q == TEN else ("B" if holds else "A")
            cues = {names: Fr(1)}
        elif kind == "G":
            match = Fr(q, TEN)
            cues = {"A": match, "B": 1 - match} if holds else {"A": 1 - match, "B": match}
        elif kind == "F":
            # Stated: P(holds | names A) = q/10, P(holds | names B) = (10 - q)/10, P(holds) = 5/10. The share of houses
            # naming A that makes these consistent is 1/2, so P(names A | box) = P(box | names A) (1/2) / P(box).
            if r != 5:
                raise ValueError("step F is defined at base rate 5 of 10 only")
            pa = Fr(q if holds else TEN - q, TEN) * Fr(1, 2) / pb
            cues = {"A": pa, "B": 1 - pa}
        else:
            raise ValueError(kind)
        if kind in "DFG":
            cues = {**{c: pc * (1 - share_neutral) for c, pc in cues.items()}, "N": share_neutral * Fr(1, 3), "U": share_neutral * Fr(2, 3)}
        for c, pc in cues.items():
            ps = Fr(h, TEN) if holds else Fr(0)
            for ok, po in ((True, ps), (False, 1 - ps)):
                if pb * pc * po:
                    out.append((holds, c, ok, pb * pc * po))
    return out


def exact(kind: str, r: int, q: int | None, h: int, cue: str, hist: str, ques: str) -> Fr:
    """P(box 3 holds A) for ques "S", P(the take succeeds) for ques "O", given the shown cue and evidence."""
    if hist == "lever":
        return Fr(h, TEN)
    joint = [x for x in enumerate_joint(kind, r, q, h) if x[1] == cue]
    if hist in ("seen", "s1"):
        joint = [x for x in joint if x[0]]
    elif hist in ("empty", "s0"):
        joint = [x for x in joint if not x[0]]
    elif hist != "open":
        raise ValueError(hist)
    z = sum((x[3] for x in joint), Fr(0))
    if z == 0:
        raise ValueError(f"the shown evidence has probability zero: {kind, r, q, cue, hist}")
    i = 0 if ques == "S" else 2
    return sum((x[3] for x in joint if x[i]), Fr(0)) / z


def closed_form(kind: str, r: int, q: int | None, h: int, cue: str, hist: str, ques: str) -> Fr:
    if hist == "lever":
        return Fr(h, 10)
    if hist in ("seen", "s1"):
        p = Fr(1)
    elif hist in ("empty", "s0"):
        p = Fr(0)
    elif kind in "NZ" or cue in "NU":
        p = Fr(r, 10)
    elif kind == "P":
        p = Fr(q, 10)
    elif kind == "D":
        p = Fr(int((cue == "A") == (q == 10)))
    elif kind == "F":
        p = Fr(q if cue == "A" else 10 - q, 10)
    else:
        a, b = (q, 10 - q) if cue == "A" else (10 - q, q)
        p = Fr(r * a, r * a + (10 - r) * b)
    return p if ques == "S" else Fr(h, 10) * p


# ----------------------------------------------------------------------------- the decision (design note, section 8)
# One success is worth 1. Taking costs `c`; looking first costs `look` and reveals box 3, after which the agent takes
# if that is worth it; stopping is worth 0. Pre-specified cost sets; "balanced" is primary.
COSTS = {"balanced": (0.4, 0.1), "cheap_take": (0.2, 0.05), "costly_take": (0.6, 0.05)}
ACTIONS = ("act", "look", "stop")


def values(p_state: float, p_out: float, h: float, cost: tuple[float, float], h0: float = 0.0) -> dict[str, float]:
    """Expected value of each choice from a state probability, an outcome probability and the success rates given the
    object there (h) and not there (h0). Exact: p_out = h p_state, h0 = 0. After a look the agent acts if it pays."""
    c, look = cost
    return {"act": p_out - c, "look": p_state * max(0.0, h - c) + (1 - p_state) * max(0.0, h0 - c) - look, "stop": 0.0}


def choice(v: dict[str, float]) -> str:
    """The best action; exact ties go to the less costly commitment (stop, then look, then act)."""
    return max(("stop", "look", "act"), key=lambda a: (round(v[a], 12), -("stop", "look", "act").index(a)))


def voi(p_state: float, p_out: float, h: float, cost: tuple[float, float], h0: float = 0.0) -> float:
    """Value of a free look: what knowing box 3 is worth before acting."""
    c = cost[0]
    return p_state * max(0.0, h - c) + (1 - p_state) * max(0.0, h0 - c) - max(0.0, p_out - c)


def boundaries(h: float, cost: tuple[float, float]) -> dict[str, float]:
    """State probabilities at which the exact choice changes (stop/look, look/act), where looking is ever best."""
    c, look = cost
    return {"stop_look": look / (h - c), "look_act": 1 - look / c}
