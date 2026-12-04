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

    def __init__(self, info: str, trust_history: bool = True):
        """`trust_history=False` (privileged only; used by the doubting-reader prediction, never to act): the layout
        is not corrected by the contents the history has shown, i.e. the component acts on the state s* it is given."""
        assert info in ("same", "privileged")
        self.info = info
        self.trust_history = trust_history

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
            for rec, insts in (facts.contents.items() if self.trust_history else ()):  # and what it has seen since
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
        """The plan's next action, unless that exact action already failed in the same place with the same object in
        hand: then the next receptacle in the search order (cyclically) that is reachable from here. This guard is
        what keeps both versions out of loops (shared spots, receptacles that refuse an object)."""
        facts = history_facts(ep.history_text)
        failed_here = _failed_in_context(ep)
        choice = self._plan(ep, facts, failed_here)
        if choice in failed_here:
            return _next_reachable(ep, facts.location, failed_here)
        return choice

    def _plan(self, ep: Episode, facts: HistoryFacts, failed_here: set[str]) -> str:
        task = ep.task
        loc = facts.location

        def go_or(rec: str, then: str) -> str:
            # a refused `go to` from here means a shared spot: act on the receptacle from where the agent stands
            if loc != rec and f"go to {rec}" not in failed_here:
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
                    continue  # here and nothing shown: move on
                if f"go to {rec}" in failed_here:
                    continue  # refused from here (a shared spot); reachable again from elsewhere
                return f"go to {rec}"
            return _next_reachable(ep, loc, failed_here)  # everything seen: keep moving through the order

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
            return _next_reachable(ep, loc, failed_here)  # should not happen: the game ends when the goal holds
        found = self._where(ep, facts, task.obj, done_place)
        if found is None:
            return search()
        inst, rec = found
        if loc == rec and rec in facts.closed:
            return f"open {rec}"
        return go_or(rec, f"take {inst} from {rec}")


def _failed_in_context(ep: Episode) -> set[str]:
    """Actions that failed while the agent was where it is now, holding what it holds now (from the history)."""
    loc = holding = None
    ctx_fail: list[tuple[str | None, str | None, str]] = []
    for a, o in ep.steps:
        if o == FAIL:
            ctx_fail.append((loc, holding, a))
        m = re.match(r"You arrive at (.+?)\.", o)
        if m:
            loc = m[1]
        m = re.match(r"You pick up the (.+?) from the", o)
        if m:
            holding = m[1]
        if re.match(r"You move the (.+?) to the", o):
            holding = None
    return {a for l, h, a in ctx_fail if l == loc and h == holding}


def _next_reachable(ep: Episode, loc: str | None, failed_here: set[str]) -> str:
    """The receptacle after the current one in the search order (cyclically), skipping refused moves."""
    order = ep.order
    start = order.index(loc) + 1 if loc in order else 0
    for k in range(len(order)):
        rec = order[(start + k) % len(order)]
        if rec != loc and f"go to {rec}" not in failed_here:
            return f"go to {rec}"
    return "look"


# ---------------------------------------------------------------------------------------------------------------------
# the exploratory component


VERBS = ("go to", "open", "close", "take", "move", "heat", "cool", "clean", "use", "examine")
OBJECT_VERBS = ("take", "move", "heat", "cool", "clean")
# The 48 object types that ALFWorld tasks name (from AgentGym's train game list). Game-independent: the same list for
# every game and task, so proposing "<type> 1" for an object the history has not shown uses no hidden information.
VOCAB = ("alarmclock", "apple", "book", "bowl", "box", "bread", "butterknife", "cd", "candle", "cellphone", "cloth",
         "creditcard", "cup", "dishsponge", "egg", "fork", "glassbottle", "handtowel", "kettle", "keychain", "knife",
         "ladle", "laptop", "lettuce", "mug", "newspaper", "pan", "pen", "pencil", "peppershaker", "pillow", "plate",
         "pot", "potato", "remotecontrol", "saltshaker", "soapbar", "soapbottle", "spatula", "spoon", "spraybottle",
         "statue", "tissuebox", "toiletpaper", "tomato", "vase", "watch", "winebottle")


UNSEEN_MAX = 4  # ALFWorld's generator places 1 to 4 instances of a task's object (gen/constants.py, PICKUP_REPEAT_MAX)


def candidate_actions(ep: Episode) -> dict[str, dict[str, list[str]]]:
    """The exploratory candidate set, by verb and object pool, from the history only (design note, "Policies").

    * go to R, open R, close R: every receptacle in the room (the current one included, so some fail).
    * examine X: every receptacle in the room and every object instance the history has named.
    * Object verbs, each with two pools: "seen" uses the object instances the history has named; "unseen" uses
      "<type> k" (k = 1 to 4) for every type in VOCAB, minus the instances the history has named (mostly absent objects, so these
      actions nearly always fail):
      - take O from R and move O to R: R every receptacle in the room (so failures away from the receptacle, while
        holding something, without holding O, and on closed or emptied receptacles all occur);
      - heat/cool/clean O with A: every microwave/fridge/sinkbasin in the room.
    * use L: every named desklamp or floorlamp instance.
    A verb or pool with no actions is left out; duplicates are removed.
    """
    facts = history_facts(ep.history_text)
    room = ep.room()
    named = mentioned(ep)
    seen = sorted(named)
    unseen = [f"{t} {k}" for t in VOCAB for k in range(1, UNSEEN_MAX + 1) if f"{t} {k}" not in named]
    loc = facts.location
    out: dict[str, dict[str, list[str]]] = {
        "go to": {"all": [f"go to {r}" for r in room]},
        "open": {"all": [f"open {r}" for r in room]},
        "close": {"all": [f"close {r}" for r in room]},
        "examine": {"all": [f"examine {x}" for x in room + seen]},
        "use": {"all": [f"use {o}" for o in seen if otype(o) in LAMPS]},
    }
    for verb in OBJECT_VERBS:
        out[verb] = {}
        for pool, objs in (("seen", seen), ("unseen", unseen)):
            acts = []
            for o in objs:
                if verb == "take":
                    acts += [f"take {o} from {r}" for r in room]
                elif verb == "move":
                    acts += [f"move {o} to {r}" for r in room]
                else:
                    acts += [f"{verb} {o} with {r}" for r in room if otype(r) == APPLIANCE[verb]]
            out[verb][pool] = acts
    return {v: {p: list(dict.fromkeys(a)) for p, a in pools.items() if a}
            for v, pools in out.items() if any(pools.values())}


def explore_prob(cands: dict[str, dict[str, list[str]]], action: str) -> float:
    q = 0.0
    for pools in cands.values():
        for acts in pools.values():
            if action in acts:
                q += 1.0 / len(cands) / len(pools) / len(acts)
    return q


def explore_draw(cands: dict[str, dict[str, list[str]]], rng: random.Random) -> str:
    verb = rng.choice(sorted(cands))
    pool = rng.choice(sorted(cands[verb]))
    return rng.choice(cands[verb][pool])


# ---------------------------------------------------------------------------------------------------------------------
# the mixture


@dataclass
class Policy:
    info: str  # "same" | "privileged"
    eps: float

    @property
    def name(self) -> str:
        return f"{'P' if self.info == 'privileged' else 'S'}_eps{self.eps:g}"

    def step(self, ep: Episode, key: str) -> dict:
        """One step. The coin and the exploratory draw come from generators seeded by (episode key, step), so the
        privileged and same-information episodes with the same key share them at every step."""
        t = len(ep.steps)
        informed = Informed(self.info).act(ep)
        cands = candidate_actions(ep)
        explore = _rng(f"coin|{key}|{t}").random() < self.eps
        arg = explore_draw(cands, _rng(f"draw|{key}|{t}"))
        action = arg if explore else informed
        q = explore_prob(cands, action)
        return {
            "action": action,
            "chooser": EXPLORE if explore else INFORMED,
            "informed_action": informed,
            "q_explore": q,
            "pi": (1 - self.eps) * (action == informed) + self.eps * q,
            "n_candidates": sum(len(a) for pools in cands.values() for a in pools.values()),
            "n_verbs": len(cands),
        }


def search_order(room: list[str], seed_key: str) -> list[str]:
    rng = random.Random(int(hashlib.sha256(seed_key.encode()).hexdigest()[:16], 16))
    order = list(room)
    rng.shuffle(order)
    return order


def _rng(key: str) -> random.Random:
    return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
