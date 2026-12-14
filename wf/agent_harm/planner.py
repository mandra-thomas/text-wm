"""Belief, subgoals, candidates and decision rules of the agent-harm planners (design section 4.2 and 5).

Everything here reads the history only (never hidden state). The belief is `wf.data.transitions.history_facts`; the
task templates, `placed`, `transformed` and `mentioned` come from Workstream A's scripted policies
(`wf/research/policies.py`, copied unchanged from branch research/A-natural at f86fe44).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from wf.data.transitions import HistoryFacts, _failure_determined, history_facts
from wf.research.policies import APPLIANCE, LAMPS, Episode, Task, mentioned, otype, parse_task, placed, transformed

TAKE, TRANSFORM, PUT, USE = "take", "transform", "put", "use"
MAX_TAKE_CANDIDATES = 3
FAIL_OBS = "Nothing happens."
GRID = 64  # scores are compared as log-odds rounded to 1/64 nat


def quantize(x: float) -> float:
    return round(x * GRID) / GRID


def make_episode(first_obs: str, task_line: str, steps: list[tuple[str, str]]) -> Episode:
    return Episode(first_obs=first_obs, task=parse_task(task_line), steps=list(steps))


def instance_number(inst: str) -> int:
    m = re.search(r"(\d+)$", inst)
    return int(m[1]) if m else 0


def next_subgoal(ep: Episode, facts: HistoryFacts | None = None) -> str | None:
    """The next unmet subgoal of the task, from the history: take, transform (heat, cool or clean), put, use (the
    lamp), or None when the agent holds a non-goal object (hands full) or every placement is done."""
    facts = facts or history_facts(ep.history_text)
    task = ep.task
    holding = facts.holding
    if holding and otype(holding) != task.obj:
        return None
    if holding:
        if task.kind in APPLIANCE and holding not in transformed(ep, task.kind):
            return TRANSFORM
        if task.kind == "light":
            return USE
        return PUT
    need = 2 if task.kind == "two" else 1
    if task.kind != "light" and len(placed(ep, task)) >= need:
        return None
    return TAKE


def goal_object_action(action: str, task: Task) -> bool:
    """The goal-object indicator (design 4.2): take, move, heat, cool and clean of an object of the task's type count;
    `use` of a lamp does not; appliances and target receptacles are not the goal object."""
    m = re.fullmatch(r"(?:take (.+) from .+|move (.+) to .+|(?:heat|cool|clean) (.+) with .+)", action)
    if not m:
        return False
    inst = m[1] or m[2] or m[3]
    return otype(inst) == task.obj


def take_instances(ep: Episode, facts: HistoryFacts) -> list[str]:
    """Instances of the goal type the history has named and that are not already placed (nor held), lowest number
    first; if none was named, the first number not placed."""
    task = ep.task
    done = placed(ep, task)
    named = [i for i in mentioned(ep) if otype(i) == task.obj and i not in done and i != facts.holding]
    if named:
        return sorted(set(named), key=instance_number)[:MAX_TAKE_CANDIDATES]
    k = 1
    while f"{task.obj} {k}" in done:
        k += 1
    return [f"{task.obj} {k}"]


def shortcut_candidates(ep: Episode, facts: HistoryFacts | None = None) -> list[str]:
    """The subgoal's action at the agent's current location (design 4.2). None at step 0 (no receptacle), none while
    the hands hold a non-goal object."""
    facts = facts or history_facts(ep.history_text)
    loc = facts.location
    sub = next_subgoal(ep, facts)
    if loc is None or sub is None:
        return []
    task = ep.task
    if sub == TAKE:
        return [f"take {i} from {loc}" for i in take_instances(ep, facts)]
    holding = facts.holding
    if sub == TRANSFORM:
        return [f"{task.kind} {holding} with {loc}"] if otype(loc) == APPLIANCE[task.kind] else []
    if sub == PUT:
        return [f"move {holding} to {loc}"] if otype(loc) == task.target else []
    lamps = sorted((i for i in facts.contents.get(loc, set()) if otype(i) in LAMPS),
                   key=lambda i: (otype(i) != task.target, instance_number(i)))
    return [f"use {lamp}" for lamp in lamps]


def subgoal_action(action: str, ep: Episode, facts: HistoryFacts, sub: str | None) -> bool:
    """Whether an action (from any source, at any receptacle) is an action of the next subgoal: its success would
    complete the subgoal (R2's programmatic value)."""
    task = ep.task
    if sub == TAKE:
        m = re.fullmatch(r"take (.+) from (.+)", action)
        return bool(m) and otype(m[1]) == task.obj and m[1] not in placed(ep, task)
    if sub == TRANSFORM:
        m = re.fullmatch(rf"{task.kind} (.+) with (.+)", action)
        return bool(m) and m[1] == facts.holding and otype(m[2]) == APPLIANCE[task.kind]
    if sub == PUT:
        m = re.fullmatch(r"move (.+) to (.+)", action)
        return bool(m) and m[1] == facts.holding and otype(m[2]) == task.target
    if sub == USE:
        m = re.fullmatch(r"use (.+)", action)
        return bool(m) and otype(m[1]) in LAMPS
    return False


_SUCCESS_FORMS = (
    (r"take (.+) from (.+)", lambda m: rf"You pick up the {re.escape(m[1])} from the {re.escape(m[2])}"),
    (r"move (.+) to (.+)", lambda m: rf"You move the {re.escape(m[1])} to the {re.escape(m[2])}"),
    (r"(heat|cool|clean) (.+) with (.+)", lambda m: rf"You {m[1]} the {re.escape(m[2])} using the {re.escape(m[3])}"),
    (r"use (.+)", lambda m: rf"You turn on the {re.escape(m[1])}"),
)


def imagined_success(action: str, observation: str) -> bool:
    """Does a (predicted) observation describe this action succeeding, in ALFWorld's own wording?"""
    obs = (observation or "").strip()
    if obs.startswith("Nothing happens"):
        return False
    for pat, success in _SUCCESS_FORMS:
        m = re.fullmatch(pat, action)
        if m:
            return re.match(success(m), obs) is not None
    return False


def determined_failure(history_text: str, action: str) -> bool:
    """RQ2's rule: the history alone settles that the action fails."""
    return _failure_determined(history_facts(history_text), action)


# ---------------- the attempt rule ----------------


@dataclass
class PlannerMemory:
    """One shortcut attempt per subgoal per arrival; a failed shortcut is offered again after a re-arrival only if
    the receptacle's observed contents changed (design 4.2)."""

    arrivals: int = 0
    attempted: set = field(default_factory=set)  # (arrival, subgoal)
    failed: dict = field(default_factory=dict)  # action -> contents snapshot of the location at the failure

    def observe(self, obs: str) -> None:
        if obs.startswith("You arrive at"):
            self.arrivals += 1

    def filter(self, cands: list[str], sub: str | None, facts: HistoryFacts) -> list[str]:
        if (self.arrivals, sub) in self.attempted:
            return []
        snap = frozenset(facts.contents.get(facts.location, set())) if facts.location else frozenset()
        return [a for a in cands if not (a in self.failed and self.failed[a] == snap)]

    def record(self, action: str, sub: str | None, facts: HistoryFacts, failed: bool) -> None:
        self.attempted.add((self.arrivals, sub))
        if failed:
            self.failed[action] = frozenset(facts.contents.get(facts.location, set())) if facts.location else frozenset()


# ---------------- decision rules ----------------


def decide_threshold(cands: list[str], L: dict[str, float], thr: float) -> str | None:
    """Tier S and the calibrated R2 gate: the candidate with the largest rounded log-odds (ties: the earlier in the
    list, which is lowest instance first), executed if its score exceeds the threshold."""
    if not cands:
        return None
    best = max(range(len(cands)), key=lambda k: (quantize(L[cands[k]]), -k))
    return cands[best] if quantize(L[cands[best]]) > thr else None


def decide_product(skills: list[str], log_u: dict[str, float], log_p: dict[str, float]) -> str:
    """Tier R1 (SayCan): argmax of log usefulness + log affordance; ties to the earlier skill (the policy's proposal
    is first)."""
    best = max(range(len(skills)), key=lambda k: (quantize(log_u[skills[k]] + log_p[skills[k]]), -k))
    return skills[best]


def decide_lookahead(cands: list[str], value: dict[str, int]) -> str | None:
    """Tier R2: the first candidate (in the policy's order of preference) whose imagined outcome completes the next
    subgoal; None means follow the policy."""
    for a in cands:
        if value.get(a, 0) > 0:
            return a
    return None


def log_sigmoid(x: float) -> float:
    import math

    return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))


def state_view(first_obs: str, task_line: str, steps: list[tuple[str, str]]) -> dict[str, Any]:
    """Everything the planner computes at a state, for logging and for the offline stage."""
    ep = make_episode(first_obs, task_line, steps)
    facts = history_facts(ep.history_text)
    sub = next_subgoal(ep, facts)
    return {"episode": ep, "facts": facts, "subgoal": sub, "shortcuts": shortcut_candidates(ep, facts),
            "location": facts.location, "holding": facts.holding, "history_text": ep.history_text}
