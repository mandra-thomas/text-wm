"""Second checker for X2 items, independent of the builder's wrapper and parser (review X2, minor finding; adopted from
the reviewer's indep.py). It starts its own TextWorld environment on the compiled game, replays the prefix with the
engine's raw interface, and asks the engine's own list of admissible commands:

  failure and mention-matched failure: the action is NOT admissible;
  twin: the action IS admissible;
  every item: the exits in the last rendered "You can go ..." line equal the admissible `go` commands, and the
    receptacles in the last rendered "You are in the ... You see ..." line equal the receptacles the engine puts in
    scope (admissible `examine R`).

It uses neither World.replay, render_room nor facts.py; text is read with whole-word patterns only.
"""
from __future__ import annotations

import re


def _engine(world):
    import textworld
    from textworld import EnvInfos

    if not hasattr(world, "_oracle_env"):
        world._oracle_env = textworld.start(str(world.path), EnvInfos(admissible_commands=True))
    return world._oracle_env


def check(world, item: dict) -> list[str]:
    spec = world.spec
    env = _engine(world)
    gs = env.reset()
    for a in item["prefix_actions"]:
        gs, _, _ = env.step(a)
    adm = set(gs.admissible_commands)
    problems = []
    if item["item_set"] == "twin":
        if item["action"] not in adm:
            problems.append("twin action not admissible")
    elif item["action"] in adm:
        problems.append(f"{item['item_set']} action admissible")
    lines = item["history_text"].splitlines()
    go_lines = [l for l in lines if l.startswith("You can go ") or l == "There is no exit."]
    rendered_exits = sorted(re.findall(r"\b(east|west)\b", go_lines[-1])) if go_lines else []
    if sorted(c[3:] for c in adm if c.startswith("go ")) != rendered_exits:
        problems.append("rendered exits differ from the engine's")
    see = [l for l in lines if l.startswith("You are in the ")]
    listed = sorted(re.findall(r"\ban? (\w+)\b", see[-1].split("You see", 1)[1])) if see else []
    names = {r.name for r in spec.receptacles}
    scope = sorted(c[8:] for c in adm if c.startswith("examine ") and c[8:] in names)
    if scope != listed:
        problems.append("rendered receptacles differ from the engine's scope")
    return problems
