"""Reply-free state transitions of ALFWorld actions (CPU).

``wf.research.hc.alf_oracle.state_after`` reads the new state off the engine's reply text. For an admissible action the
agent never tried there is no reply, so the state change is computed here from the action text and the current hidden
state alone. Two facts make this possible: every action in the engine's admissible list works (checked on every
archived labelled candidate by ``scripts/research/hcx_validate_transition.py``), and the text game is deterministic with
few effects. No reply, outcome or model score is read.

Effects: ``go to R`` moves the agent; ``open``/``close R`` change the receptacle; ``take X from R`` puts the named object
in the hand; ``move X to R`` puts the held object down at R; ``heat``/``cool``/``clean X with A`` mark the held object as
transformed when the verb is the task's; ``use L`` lights the lamp; ``look``, ``inventory``, ``examine``, ``help`` and
``slice`` change nothing the oracle tracks.
"""
from __future__ import annotations

import re

from wf.research.hc import alf_oracle as O

NO_EFFECT = re.compile(r"(look|inventory|help|examine .+|slice .+)")


class UnknownAction(ValueError):
    pass


def pick_object(st: O.HiddenState, name: str, r: str) -> int | None:
    """The object ``name`` ("type n") at receptacle ``r``: alf_oracle.apply_reply's rule (an object already known by
    that name, else an unnamed one of the type, preferring the one seen at the fewest places)."""
    t = name.rsplit(" ", 1)[0]
    cand = [i for i in st.at(r) if st.objs[i].type == t]
    named = [i for i in cand if st.objs[i].name == name]
    unnamed = [i for i in cand if st.objs[i].name is None]
    return (named or sorted(unnamed, key=lambda i: len(st.objs[i].places)) or cand or [None])[0]


def step(game: O.Game, st: O.HiddenState, action: str, verb: str | None) -> O.HiddenState:
    """The state after a *working* action, from the action text alone. The input state is not modified. Raises
    UnknownAction for text outside the grammar (never silently a no-op)."""
    a = action.strip().lower()
    s2 = st.copy()
    if NO_EFFECT.fullmatch(a):
        return s2
    m = re.fullmatch(r"go to (.+)", a)
    if m:
        s2.loc = m[1]
        return s2
    m = re.fullmatch(r"(open|close) (.+)", a)
    if m:
        (s2.opened.add if m[1] == "open" else s2.opened.discard)(m[2])
        return s2
    m = re.fullmatch(r"take ([a-z]+ \d+) from (.+)", a)
    if m:
        i = pick_object(s2, m[1], m[2])
        if i is None:
            s2.inconsistencies += 1
            s2.objs.append(O.Obj(m[1].rsplit(" ", 1)[0], frozenset(), m[1]))
            i = len(s2.objs) - 1
        s2.objs[i].name = m[1]
        s2.held, s2.held_name = i, m[1]
        return s2
    m = re.fullmatch(r"move ([a-z]+ \d+) to (.+)", a)
    if m:
        if s2.held is None:
            s2.inconsistencies += 1
        else:
            s2.objs[s2.held].places = frozenset([m[2]])
        s2.held, s2.held_name = None, None
        return s2
    m = re.fullmatch(r"(heat|cool|clean) ([a-z]+ \d+) with (.+)", a)
    if m:
        if m[1] == verb and s2.held is not None:
            s2.objs[s2.held].transformed = True
        return s2
    if re.fullmatch(r"use [a-z]+ \d+", a):
        s2.lamp_on = True
        return s2
    raise UnknownAction(action)


def signature(st: O.HiddenState, with_names: bool = False) -> tuple:
    """Everything the oracle reads, as a comparable value (objects as a multiset of type, places, transformed, held)."""
    objs = sorted((o.type, tuple(sorted(o.places)) if i != st.held else ("<held>",), o.transformed, i == st.held,
                   (o.name or "") if with_names else "") for i, o in enumerate(st.objs))
    return (st.loc, st.held_name, tuple(sorted(st.opened)), st.lamp_on, tuple(objs))


def regret(game: O.Game, st: O.HiddenState, action: str, works: bool, verb: str | None, c0: int | None = None) -> dict:
    """alf_oracle.action_regret without a reply: c(s') + 1 - c(s); a failing action leaves the state unchanged."""
    c0 = O.cost_to_go(game, st) if c0 is None else c0
    c1 = O.cost_to_go(game, step(game, st, action, verb)) if works else c0
    return {"c0": c0, "c1": c1, "regret": None if c0 >= O._INF or c1 >= O._INF else c1 + 1 - c0}
