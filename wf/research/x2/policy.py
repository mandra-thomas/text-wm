"""X2's history policy: Workstream A's same-information policy (wf/research/policies.py, S_eps0.2) ported to the X2
worlds. As in A, an epsilon-mixture (epsilon 0.2) of

* an *informed* component that decides from the visible history and the task line only (same information as the
  world model): if it holds the goal object, go to the target's room and put it there (opening a closed target);
  if it has seen the object, go to that receptacle's room and take it; otherwise search: open the closed containers
  of the current room in a seeded order, then move to a room not yet visited, preferring unexplored exits;
* an *exploratory* component: one verb drawn uniformly among verbs whose argument list is not empty, then one argument
  uniformly, from a candidate set built from the history (it contains failing actions, as A's does).

The X2 policy is a port, not A's code: X2's world has rooms and no hands limit, so search and movement differ.
"""
from __future__ import annotations

import hashlib
import random
import re

from wf.research.x2.facts import history_facts

EPSILON = 0.2
INFORMED, EXPLORE = "informed", "explore"
_TASK = re.compile(r"Your task is to: put the (\w+) (in|on) the (\w+)\.")


def _rng(key: str) -> random.Random:
    return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


def parse_task(task_line: str) -> tuple[str, str, str]:
    m = _TASK.search(task_line)
    if not m:
        raise ValueError(f"not an X2 task line: {task_line!r}")
    return m[1], m[2], m[3]


def _toward(f, dest_room: str | None, seed_key: str) -> str | None:
    """A 'go' action toward dest_room using only moves the history has made; else an unexplored exit; else any exit."""
    exits = sorted(f.exits.get(f.room, ()))
    if not exits:
        return None
    if dest_room is not None:
        # breadth-first over known neighbours
        frontier, seen = [(f.room, None)], {f.room}
        while frontier:
            room, first = frontier.pop(0)
            if room == dest_room and first:
                return f"go {first}"
            for (r, d), nxt in sorted(f.neighbor.items()):
                if r == room and nxt not in seen:
                    seen.add(nxt)
                    frontier.append((nxt, first or d))
    unexplored = [d for d in exits if (f.room, d) not in f.neighbor]
    pool = unexplored or exits
    return f"go {_rng(seed_key + '|' + f.room).choice(pool)}"


def informed_action(history_text: str, task_line: str, seed_key: str) -> str:
    goal, prep, target = parse_task(task_line)
    f = history_facts(history_text)
    here = f.rooms_seen.get(f.room, [])
    if goal in f.holding:
        if target in here:
            return f"open {target}" if target in f.closed else f"put {goal} {prep} {target}"
        return _toward(f, f.rec_room.get(target), seed_key + "|to-target") or "look"
    src = f.where(goal)
    if src is not None:
        if src in here:
            return f"take {goal} from {src}"
        return _toward(f, f.rec_room.get(src), seed_key + "|to-source") or "look"
    closed_here = [r for r in here if r in f.closed]
    if closed_here:
        return f"open {sorted(closed_here, key=lambda r: _rng(seed_key + r).random())[0]}"
    return _toward(f, None, seed_key + "|search") or "look"


def candidate_actions(history_text: str) -> dict[str, list[str]]:
    f = history_facts(history_text)
    here = f.rooms_seen.get(f.room, [])
    seen_objs = sorted(set().union(*f.contents.values(), f.holding)) if (f.contents or f.holding) else []
    cands = {"go": [f"go {d}" for d in sorted(f.exits.get(f.room, ()))],
             "open": [f"open {r}" for r in sorted(here)],
             "close": [f"close {r}" for r in sorted(here)],
             "take": [f"take {o} from {r}" for o in seen_objs for r in sorted(here)],
             "put": [f"put {o} {p} {r}" for o in sorted(f.holding) for r in sorted(here) for p in ("in", "on")],
             "examine": [f"examine {r}" for r in sorted(here)],
             "look": ["look"]}
    return {k: v for k, v in cands.items() if v}


def act(history_text: str, task_line: str, rng: random.Random, seed_key: str) -> tuple[str, str]:
    if rng.random() < EPSILON:
        cands = candidate_actions(history_text)
        verb = rng.choice(sorted(cands))
        return rng.choice(cands[verb]), EXPLORE
    return informed_action(history_text, task_line, seed_key), INFORMED


def rollout(world, seed: int, max_steps: int = 30) -> dict:
    """One episode of the S-type policy in an X2 world; stops when the goal object is in or on the target."""
    from wf.research.x2.world import STEP_LIMIT

    spec = world.spec
    rng = _rng(f"x2-policy|{spec.split}|{spec.seed}|{seed}")
    actions, choosers = [], []
    hist, _, facts = world.replay([])
    for _ in range(min(max_steps, STEP_LIMIT)):
        a, who = act(hist, spec.task_line, rng, f"{spec.seed}|{seed}|{len(actions)}")
        actions.append(a); choosers.append(who)
        hist, _, facts = world.replay(actions)
        placed = spec.goal in (facts["in"].get(spec.target, []) + facts["on"].get(spec.target, []))
        if placed:
            break
    return {"world_seed": spec.seed, "policy_seed": seed, "actions": actions, "choosers": choosers,
            "won": spec.goal in (facts["in"].get(spec.target, []) + facts["on"].get(spec.target, []))}
