"""Workstream A, E0 probe: ALFWorld step semantics and speed on the AgentGym server (no model, CPU only).

Prints, for a few train games: the opening observation, the replies to a set of probe actions (go to the current
spot, open a non-openable receptacle, heat with a closed microwave, steps after the episode ends), and the time per
reset and per step. Used once to fix the scripted policies' rules; its output is a log, not a result.
"""
from __future__ import annotations

import json
import sys
import time

from wf.env.scene import scan_scene
from wf.env.server import AlfworldClient


def main() -> None:
    c = AlfworldClient()
    games = c.list_games("train")
    print("n_train_solvable", len(games))
    t0 = time.time()
    st = c.reset(games[0], "train")
    print("reset_s", round(time.time() - t0, 3))
    print("FIRST_OBS", repr(st.observation))
    print("TASK", st.task_line)
    print("ADMISSIBLE", st.admissible[:15])
    recs = [a[len("go to "):] for a in st.admissible if a.startswith("go to ")]
    probes = [f"go to {recs[0]}", f"go to {recs[0]}", f"open {recs[0]}", f"close {recs[0]}", f"examine {recs[0]}",
              "inventory", "look", f"take foo 1 from {recs[0]}", "go to microwave 1", "heat apple 1 with microwave 1",
              "open microwave 1", "go to fridge 1", "cool apple 1 with fridge 1", "go to sinkbasin 1",
              "clean apple 1 with sinkbasin 1", "use desklamp 1"]
    n, tt = 0, 0.0
    for a in probes:
        t = time.time()
        st = c.step(st, a)
        tt += time.time() - t
        n += 1
        print(f"STEP {a!r} -> {st.observation!r} done={st.done} won={st.won}")
    print("step_s_mean", round(tt / n, 4))
    t = time.time()
    scene = scan_scene(c, games[0], "train")
    print("scan_s", round(time.time() - t, 2), "n_rec", len(scene.receptacles), "closed", sorted(scene.closed))
    print("locations", json.dumps({k: sorted(v) for k, v in list(scene.locations.items())[:12]}))
    # task lines for a sample of games, and an ended episode's further steps
    for g in games[1:40:4]:
        st = c.reset(g, "train")
        print("TASK", g, st.task_line)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
