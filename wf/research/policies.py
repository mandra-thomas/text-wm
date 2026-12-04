"""Workstream A (notes/research/A_natural_trajectories_design.md): the matched scripted ALFWorld policy pair.

One code base. A policy is an epsilon-mixture of two components:

* the *informed* component, a deterministic task solver for the six ALFWorld task types (pick and place, pick two,
  clean, heat, cool, look at an object under a lamp). It decides every step from the history text and the task line,
  through one function, `_where`, that answers "where is an object of this type?". In the *same-information* version
  (`info="same"`) `_where` reads only what the history has shown. In the *privileged* version (`info="privileged"`)
  it reads the hidden layout (every receptacle's contents at the start of the episode, from `wf.env.scene.scan_scene`,
  updated by the moves the history shows). Nothing else differs: same search order, same plan steps, same RNG.
* the *exploratory* component, chosen with probability epsilon at each step, independently of everything else. It
  draws one verb uniformly from the verbs whose argument list is not empty, then one argument uniformly. The
  candidate set is built from the history only and contains actions that fail (see `candidate_actions`).

Every logged step records which component chose the action, what the informed component would have done, the
exploratory probability of the logged action, the candidate set's size, and the policy probability of the action.
The world model never sees any of this except, in the provenance-tag arm, the component's name.
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field

from wf.data.goals import parse_task_line
from wf.data.transitions import HistoryFacts, history_facts

APPLIANCE = {"heat": "microwave", "cool": "fridge", "clean": "sinkbasin"}
LAMPS = ("desklamp", "floorlamp")
_INST = re.compile(r"\b([a-z]+ \d+)\b")
_SEEN = re.compile(r"\ban? ([a-z]+ \d+)")
FAIL = "Nothing happens."

INFORMED, EXPLORE = "informed", "explore"


# ---------------------------------------------------------------------------------------------------------------------
# task


@dataclass(frozen=True)
class Task:
    kind: str  # pick | two | clean | heat | cool | light
    obj: str  # object type, e.g. "mug"
    target: str  # receptacle type, or the lamp word for light tasks ("desklamp")
    line: str


def parse_task(task_line: str) -> Task:
    spec = parse_task_line(task_line)
    text = task_line.split("Your task is to:", 1)[-1].strip().lower()
    if re.search(r"\b(?:look at|examine the)\b", text):
        kind = "light"
    elif re.search(r"\btwo\b", text):
        kind = "two"
    elif re.search(r"\b(?:heat|hot)\b", text):
        kind = "heat"
    elif re.search(r"\bcool\b", text):
        kind = "cool"
    elif re.search(r"\bclean\b", text):
        kind = "clean"
    else:
        kind = "pick"
    return Task(kind=kind, obj=spec.goal_object, target=spec.receptacle, line=task_line)


def otype(instance: str) -> str:
    return instance.rsplit(" ", 1)[0]


# ---------------------------------------------------------------------------------------------------------------------
# what the history shows beyond HistoryFacts


@dataclass
class Episode:
    """Everything a policy may read: the opening observation, the steps so far, and (privileged only) the layout."""

    first_obs: str
    task: Task
    steps: list[tuple[str, str]] = field(default_factory=list)  # (action, observation)
    layout: dict[str, set[str]] | None = None  # privileged only: instance -> receptacles at the start
    order: list[str] = field(default_factory=list)  # the episode's seeded receptacle search order

    @property
    def history_text(self) -> str:
        parts = [self.first_obs]
        for a, o in self.steps:
            parts += [f"> {a}", o]
        return "\n".join(parts)

    def room(self) -> list[str]:
        first = self.first_obs.split("\n", 1)[0]
        return _SEEN.findall(first)


def transformed(ep: Episode, verb: str) -> set[str]:
    out = set()
    for a, o in ep.steps:
        m = re.match(rf"You {verb} the (.+?) using the", o)
        if m:
            out.add(m[1])
    return out


def placed(ep: Episode, task: Task) -> set[str]:
    """Goal-type instances the history shows moved into a target-type receptacle and not taken out since."""
    where: dict[str, str] = {}
    for _a, o in ep.steps:
        m = re.match(r"You move the (.+?) to the (.+?)\.", o)
        if m:
            where[m[1]] = m[2]
        m = re.match(r"You pick up the (.+?) from the", o)
        if m:
            where.pop(m[1], None)
    return {i for i, r in where.items() if otype(i) == task.obj and otype(r) == task.target}


def mentioned(ep: Episode) -> dict[str, str]:
    """Object instances named in any observation after the opening one -> the receptacle where last seen
    (empty string when the history shows it picked up)."""
    room = set(ep.room())
    out: dict[str, str] = {}
    facts_loc: str | None = None
    for a, o in ep.steps:
        m = re.match(r"You arrive at (.+?)\.", o)
        if m:
            facts_loc = m[1]
        place = None
        m = re.search(r"(?:On the (.+?)|The (.+?) is open\. In it|In it), you see (.+)", o)
        if m:
            place = m[1] or m[2] or facts_loc
            for inst in _SEEN.findall(m[3]):
                if inst not in room:
                    out[inst] = place or ""
        m = re.match(r"You pick up the (.+?) from the", o)
        if m:
            out[m[1]] = ""
        m = re.match(r"You move the (.+?) to the (.+?)\.", o)
        if m:
            out[m[1]] = m[2]
        for inst in _INST.findall(o):  # anything else named (e.g. "You turn on the desklamp 1.")
            if inst not in room and inst not in out:
                out[inst] = facts_loc or ""
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the informed component


class Informed:
    """Deterministic task solver. `info` is "same" or "privileged"; only `_where` reads it."""

    def __init__(self, info: str):
        assert info in ("same", "privileged")
        self.info = info

    # -- the one place the two versions differ ------------------------------------------------------------------------
    def _where(self, ep: Episode, facts: HistoryFacts, otype_: str, exclude: set[str]) -> tuple[str, str] | None:
        """(instance, receptacle) of an object of this type to fetch, or None if unknown.

        Same-information: from the contents the history has shown. Privileged: from the hidden layout at the start,
        updated by the pick-ups and moves the history shows. In both, an instance at the agent's own receptacle first,
        then the first match in the episode's search order.
        """
        if self.info == "same":
            known = {inst: {rec} for rec, insts in facts.contents.items() for inst in insts}
        else:
            known = {inst: set(recs) for inst, recs in (ep.layout or {}).items()}
            for _a, o in ep.steps:  # the agent's own moves update the layout
                m = re.match(r"You pick up the (.+?) from the", o)
                if m:
                    known.pop(m[1], None)
                m = re.match(r"You move the (.+?) to the (.+?)\.", o)
                if m:
                    known[m[1]] = {m[2]}
            for rec, insts in facts.contents.items():  # and so do the contents it has seen since
                for inst in list(known):
                    if rec in known[inst] and inst not in insts:
                        known[inst].discard(rec)
                for inst in insts:
                    known.setdefault(inst, set()).add(rec)
        rank = {r: k + 1 for k, r in enumerate(ep.order)}
        if facts.location:
            rank[facts.location] = 0  # an instance where the agent stands comes first
        best = None
        for inst, recs in known.items():
            if otype(inst) != otype_ or inst in exclude or inst == facts.holding:
                continue
            for rec in recs:
                key = (rank.get(rec, len(rank)), rec, inst)
                if best is None or key < best[0]:
                    best = (key, inst, rec)
        return (best[1], best[2]) if best else None

    # -- shared plan -------------------------------------------------------------------------------------------------
    def act(self, ep: Episode) -> str:
        facts = history_facts(ep.history_text)
        task = ep.task
        room = ep.room()
        loc = facts.location
        tried_fail = {a for a, o in ep.steps if o == FAIL}

        def go_or(rec: str, then: str) -> str:
            if loc != rec:
                return f"go to {rec}"
            if rec in facts.closed and not then.startswith(("open", "go to", "heat", "cool", "clean", "use")):
                return f"open {rec}"
            return then

        def first_of_type(t: str) -> str | None:
            recs = [r for r in ep.order if otype(r) == t]
            return recs[0] if recs else None

        def search() -> str:
            """Next receptacle in the search order whose contents the history has not shown."""
            for rec in ep.order:
                if rec in facts.contents:
                    continue
                if loc == rec:
                    if rec in facts.closed:
                        return f"open {rec}"
                    continue  # here and nothing shown (e.g. a shared spot): move on
                if f"go to {rec}" in tried_fail:
                    continue  # a shared spot: ALFWorld refuses the move, and the history shows it
                return f"go to {rec}"
            # everything seen: revisit in order (objects may have moved)
            for rec in ep.order:
                if rec != loc:
                    return f"go to {rec}"
            return "look"

        holding = facts.holding
        done_place = placed(ep, task)
        need = 2 if task.kind == "two" else 1

        if holding and otype(holding) != task.obj:  # put a wrong object down where we stand
            if loc is None:
                return f"go to {ep.order[0]}"
            return go_or(loc, f"move {holding} to {loc}")

        if holding:  # a goal-type instance
            if task.kind in APPLIANCE and holding not in transformed(ep, task.kind):
                app = first_of_type(APPLIANCE[task.kind])
                if app is None:
                    return search()
                return go_or(app, f"{task.kind} {holding} with {app}")
            if task.kind == "light":
                lamp = None
                for lt in (task.target,) + tuple(x for x in LAMPS if x != task.target):
                    found = self._where(ep, facts, lt, set())
                    if found:
                        lamp = found
                        break
                if lamp is None:
                    return search()
                inst, rec = lamp
                return go_or(rec, f"use {inst}")
            dest = first_of_type(task.target)
            if dest is None:
                return search()
            if loc == dest and dest in facts.closed:
                return f"open {dest}"
            return go_or(dest, f"move {holding} to {dest}")

        if len(done_place) >= need:
            return "look"  # should not happen: the game ends when the goal holds
        found = self._where(ep, facts, task.obj, done_place)
        if found is None:
            return search()
        inst, rec = found
        if loc == rec and rec in facts.closed:
            return f"open {rec}"
        return go_or(rec, f"take {inst} from {rec}")



# ---------------------------------------------------------------------------------------------------------------------
# the exploratory component


VERBS = ("go to", "open", "close", "take", "move", "heat", "cool", "clean", "use", "examine")


def candidate_actions(ep: Episode) -> dict[str, list[str]]:
    """The exploratory candidate set, by verb, from the history only (design note, section "Policies").

    * go to R, open R, close R: every receptacle in the room (the current one included, so some fail).
    * examine X: every receptacle in the room and every object instance the history has named.
    * take O from R: every named object instance O, with R its last-seen receptacle and, if different, the receptacle
      the agent is at (so takes of objects seen elsewhere, takes while holding something, and takes from closed or
      emptied receptacles all occur).
    * move O to R: every named object instance O (held or not), with R the receptacle the agent is at.
    * heat/cool/clean O with A: every named object instance O, every microwave/fridge/sinkbasin in the room.
    * use L: every named desklamp or floorlamp instance.
    Verbs whose list is empty are left out. Duplicates are removed within a verb; verbs never share an action.
    """
    facts = history_facts(ep.history_text)
    room = ep.room()
    named = mentioned(ep)
    objs = sorted(named)
    loc = facts.location
    out: dict[str, list[str]] = {v: [] for v in VERBS}
    out["go to"] = [f"go to {r}" for r in room]
    out["open"] = [f"open {r}" for r in room]
    out["close"] = [f"close {r}" for r in room]
    out["examine"] = [f"examine {x}" for x in room + objs]
    for o in objs:
        recs = [r for r in (named[o], loc) if r]
        out["take"] += [f"take {o} from {r}" for r in dict.fromkeys(recs)]
        if loc:
            out["move"].append(f"move {o} to {loc}")
        for verb, app in APPLIANCE.items():
            out[verb] += [f"{verb} {o} with {r}" for r in room if otype(r) == app]
        if otype(o) in LAMPS:
            out["use"].append(f"use {o}")
    return {v: list(dict.fromkeys(a)) for v, a in out.items() if a}


def explore_prob(cands: dict[str, list[str]], action: str) -> float:
    for acts in cands.values():
        if action in acts:
            return 1.0 / len(cands) / len(acts)
    return 0.0


# ---------------------------------------------------------------------------------------------------------------------
# the mixture


@dataclass
class Policy:
    info: str  # "same" | "privileged"
    eps: float

    @property
    def name(self) -> str:
        return f"{'P' if self.info == 'privileged' else 'S'}_eps{self.eps:g}"

    def step(self, ep: Episode, rng: random.Random) -> dict:
        informed = Informed(self.info).act(ep)
        cands = candidate_actions(ep)
        explore = rng.random() < self.eps
        verb = rng.choice(sorted(cands))  # always drawn, so the RNG stream does not depend on the coin
        arg = rng.choice(cands[verb])
        action = arg if explore else informed
        q = explore_prob(cands, action)
        return {
            "action": action,
            "chooser": EXPLORE if explore else INFORMED,
            "informed_action": informed,
            "q_explore": q,
            "pi": (1 - self.eps) * (action == informed) + self.eps * q,
            "n_candidates": sum(len(v) for v in cands.values()),
            "n_verbs": len(cands),
        }


def search_order(room: list[str], seed_key: str) -> list[str]:
    rng = random.Random(int(hashlib.sha256(seed_key.encode()).hexdigest()[:16], 16))
    order = list(room)
    rng.shuffle(order)
    return order


def episode_rng(seed_key: str) -> random.Random:
    return random.Random(int(hashlib.sha256(("coin|" + seed_key).encode()).hexdigest()[:16], 16))
