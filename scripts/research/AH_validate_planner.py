"""Stage 0 planner validation (agent-harm design, section 6): the planner's subgoal parser and shortcut candidates
against an expert, on real ALFWorld states. CPU only.

The expert is Workstream A's privileged informed component, whose action at every logged step of A's trajectories is
recorded as `informed_action` (wf/research/policies.py; it knows the layout and solves the six task types). The
states are those trajectories' histories (privileged and same-information policies with exploration, so hands-full,
wrong-object and failed-action states occur).

Criteria (written to the output, gate thresholds in the design):
  C1 at steps where the expert's action is a subgoal action (take of the goal type, heat/cool/clean of the held goal
     object, move of the held goal object to the target type, use of a lamp), the planner's shortcut candidates at that
     state contain it; required at least 98%;
  C2 at steps followed by an uninterrupted informed run up to the expert's next subgoal action, the planner's subgoal
     equals that action's subgoal type (the parser never proposes a subgoal already completed); required 98%;
  C3 the oracle planner never executes a failing candidate: every shortcut in the candidate set of C1 states that is
     not the expert's action fails or is a different instance (counted, descriptive).

    python scripts/research/AH_validate_planner.py TRAJ_DIR [TRAJ_DIR ...] --out OUT.json [--max-episodes N]
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wf.agent_harm.planner import PUT, TAKE, TRANSFORM, USE, state_view  # noqa: E402
from wf.research.policies import APPLIANCE, LAMPS, otype, parse_task  # noqa: E402


def subgoal_type(action: str, task) -> str | None:
    m = re.fullmatch(r"take (.+) from .+", action)
    if m and otype(m[1]) == task.obj:
        return TAKE
    m = re.fullmatch(r"(heat|cool|clean) (.+) with (.+)", action)
    if m and otype(m[2]) == task.obj and m[1] == task.kind:
        return TRANSFORM
    m = re.fullmatch(r"move (.+) to (.+)", action)
    if m and otype(m[1]) == task.obj and otype(m[2]) == task.target:
        return PUT
    m = re.fullmatch(r"use (.+)", action)
    if m and otype(m[1]) in LAMPS:
        return USE
    return None


def episodes(dirs: list[str]):
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "*.jsonl"))):
            for line in open(f):
                if line.strip():
                    yield json.loads(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-episodes", type=int, default=0)
    a = ap.parse_args()
    n_ep = 0
    c1 = {"n": 0, "ok": 0, "misses": []}
    c2 = {"n": 0, "ok": 0, "misses": []}
    c3 = {"other_candidates": 0}
    for ep in episodes(a.dirs):
        if a.max_episodes and n_ep >= a.max_episodes:
            break
        n_ep += 1
        task = parse_task(ep["task_line"])
        steps = ep["steps"]
        hist: list[tuple[str, str]] = []
        for t, st in enumerate(steps):
            view = state_view(ep["first_obs"], ep["task_line"], hist)
            expert = st["informed_action"]
            kind = subgoal_type(expert, task)
            if kind is not None:
                c1["n"] += 1
                if expert in view["shortcuts"]:
                    c1["ok"] += 1
                    c3["other_candidates"] += len(view["shortcuts"]) - 1
                elif len(c1["misses"]) < 40:
                    c1["misses"].append({"id": ep["id"], "t": t, "expert": expert, "shortcuts": view["shortcuts"],
                                         "subgoal": view["subgoal"], "location": view["location"],
                                         "holding": view["holding"]})
            # C2: the next informed subgoal action, through an uninterrupted informed run
            nxt = None
            for u in range(t, len(steps)):
                if steps[u]["chooser"] != "informed":
                    break
                k = subgoal_type(steps[u]["action"], task)
                if k is not None and steps[u]["obs"] != "Nothing happens.":
                    nxt = k
                    break
            if nxt is not None:
                c2["n"] += 1
                if view["subgoal"] == nxt:
                    c2["ok"] += 1
                elif len(c2["misses"]) < 40:
                    c2["misses"].append({"id": ep["id"], "t": t, "expected": nxt, "subgoal": view["subgoal"],
                                         "holding": view["holding"], "location": view["location"]})
            hist.append((st["action"], st["obs"]))
    res = {"episodes": n_ep, "dirs": a.dirs,
           "C1_candidate_contains_expert": {**c1, "rate": c1["ok"] / c1["n"] if c1["n"] else None},
           "C2_subgoal_matches_expert": {**c2, "rate": c2["ok"] / c2["n"] if c2["n"] else None},
           "C3": c3}
    res["pass"] = bool(res["C1_candidate_contains_expert"]["rate"] is not None
                       and res["C1_candidate_contains_expert"]["rate"] >= 0.98
                       and res["C2_subgoal_matches_expert"]["rate"] is not None
                       and res["C2_subgoal_matches_expert"]["rate"] >= 0.98)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["rate"] if isinstance(v, dict) and "rate" in v else v) for k, v in res.items()
                      if k != "dirs"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
