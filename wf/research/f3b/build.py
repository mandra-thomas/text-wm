"""F3b's engine check (F3b_location_design.md, section 3): what the game replies when, at the end of an F3 item's
history, the agent examines the OTHER of the item's two places (H in a failure, R in a twin). Nothing else is run.

    python -m wf.research.f3b.build --env textworld|alfworld --items F --out OUT [--cache DIR] [--max-items N]

Writes one line per item: {id, pair_id, action, reply, history_ok}. Resumable. TextWorld needs textworld 1.8.0; ALFWorld
the AgentGym server. No model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.f3b import core as C


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=C.ENVS)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--max-items", type=int, default=0)
    a = ap.parse_args(argv)
    C.DROPPED.clear()  # the check covers every pair
    items = C.places([json.loads(x) for x in Path(a.items).read_text().splitlines() if x.strip()])
    out = Path(a.out)
    done = {json.loads(x)["id"] for x in out.read_text().splitlines()} if out.exists() else set()
    worlds: dict = {}
    client = None
    n = 0
    for t in items:
        if t["id"] in done:
            continue
        if a.max_items and n >= a.max_items:
            print(f"PARTIAL: {n} this run", flush=True)
            return 3
        act = f"examine {C.other_place(t)}"
        if a.env == "textworld":
            from wf.research.x2.world import World, make_world

            k = (t["split"], t["world_seed"])
            if k not in worlds:
                worlds.clear()
                worlds[k] = World(make_world(t["world_seed"], t["split"]), Path(a.cache))
            hist, _, _ = worlds[k].replay(t["prefix_actions"])
            reply, _ = worlds[k].step(act)
        else:
            from wf.env.replay import history_text_from_state, replay, step_counterfactual
            from wf.env.server import AlfworldClient

            client = client or AlfworldClient()
            h = replay(client, t["game_id"], list(t["prefix_actions"]), split=t["split"])
            hist = history_text_from_state(h.state)
            reply, _ = step_counterfactual(h, act)
        with out.open("a") as f:
            f.write(json.dumps({"id": t["id"], "pair_id": t["pair_id"], "action": act, "reply": reply.strip(),
                                "history_ok": hist == t["history_text"]}) + "\n")
        n += 1
        if n % 100 == 0:
            print(n, flush=True)
    print(f"DONE {len(items)} items", flush=True)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
