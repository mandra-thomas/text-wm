"""X2's ALFWorld comparison set (notes/research/x2_design.md): X1's item rule applied to histories from Workstream A's
same-information policy (S_eps0.2 episodes on the 134 valid_unseen games, A/traj/valid_unseen), so that both X2
environments' histories come from one policy class. Failures, twins and mention-matched failures are built with X1's
own builders (wf.research.x1.build_twin, build_mfail) on the original AgentGym server.

A failure: at a later step of an S episode (history length >= 1), `take X from R` for an instance X of the goal type
that is in R at reset (the episode's stored layout), while the agent is not at R, does not hold X, and the history has
not acted on the goal type; the replayed reply must be "Nothing happens." and RQ2's determination rule must hold. At
most PER_GAME per game, drawn with a per-game seed before any twin is built.

    python -m wf.research.x2.alfworld_set --traj A/traj/valid_unseen --out-dir DIR [--max-items N]   (CPU, server)
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

PER_GAME = 3
SEED = 20261207


def load_s_episodes(traj_dir: str) -> list[dict]:
    eps = []
    for f in sorted(glob.glob(f"{traj_dir}/shard_*.jsonl")):
        for line in open(f):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("policy") == "S_eps0.2":
                eps.append(e)
    return sorted(eps, key=lambda e: e["id"])


def candidates(ep: dict) -> list[dict]:
    """(prefix length, action) candidates from the stored episode alone; verified on the server later."""
    from wf.data.goals import interacted_objects
    from wf.data.transitions import history_facts

    goal = ep["goal_object"]
    out = []
    hist = ep["first_obs"]
    for i, st in enumerate(ep["steps"]):
        if i >= 1:
            f = history_facts(hist)
            if goal not in interacted_objects(hist) and not (f.holding or "").startswith(goal + " "):
                for inst, recs in sorted(ep["layout"].items()):  # layout: object instance -> receptacles at reset
                    for rec in sorted(recs):
                        if inst.rsplit(" ", 1)[0] == goal and f.knows_position and f.location != rec:
                            out.append({"episode": ep["id"], "game_id": ep["game_id"], "k": i,
                                        "action": f"take {inst} from {rec}"})
        hist = hist + f"\n> {st['action']}\n{st['obs']}"
    return out


def build_item(client, ep: dict, cand: dict, rng) -> tuple[dict | None, str]:
    from wf.data.candidates import attach_candidates
    from wf.data.goals import make_swapped_task_line, parse_task_line
    from wf.data.transitions import context_determined_label, determination_reason, history_facts, pick_swap
    from wf.env.replay import history_text_from_state, replay, step_counterfactual
    from wf.env.scene import scan_scene

    prefix = [s["action"] for s in ep["steps"][: cand["k"]]]
    split = ep["split"]
    h = replay(client, ep["game_id"], prefix, split=split)
    hist = history_text_from_state(h.state)
    obs, _ = step_counterfactual(h, cand["action"])
    if obs.strip() != "Nothing happens.":
        return None, "not_a_failure"
    if not context_determined_label(hist, cand["action"], obs):
        return None, "not_determined"
    scene = scan_scene(client, ep["game_id"], split)
    goal = parse_task_line(h.state.task_line).goal_object
    swap = pick_swap(scene, h.state.task_line, goal, cand["action"], hist, rng)
    if swap is None:
        return None, "no_swap_object"
    t = {"id": f"x2a_{ep['game_id'].replace('/', '_')}_{cand['k']}_{cand['action'].split(' ')[1]}",
         "env": "alfworld_s_policy", "game_id": ep["game_id"], "split": split, "episode": ep["id"],
         "prefix_actions": prefix, "history_text": hist, "history_pairs": [list(p) for p in h.state.history],
         "history_len": len(prefix), "task_line": h.state.task_line, "goal_object": goal,
         "swapped_goal_object": swap, "swapped_task_line": make_swapped_task_line(h.state.task_line, goal, swap),
         "action": cand["action"], "action_type": "take", "true_obs": obs,
         "scene_objects": scene.objects, "scene_receptacles": list(scene.receptacles),
         "scene_locations": {k: sorted(v) for k, v in scene.locations.items()}, "context_determined": True}
    t["determination_reason"] = determination_reason(t)
    attach_candidates(client, t)
    if t.get("candidates") is None:
        return None, t.get("exclusion_reason", "no_success_twin")
    return t, "ok"


def main(argv=None) -> int:
    from wf.env.server import AlfworldClient
    from wf.research import x1

    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-items", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eps = load_s_episodes(a.traj)
    by_game = defaultdict(list)
    for ep in eps:
        by_game[ep["game_id"]] += [(ep, c) for c in candidates(ep)]
    chosen = []
    for g in sorted(by_game):
        rng = random.Random(f"{SEED}|{g}")
        cs = by_game[g]
        chosen += rng.sample(cs, min(PER_GAME, len(cs)))
    raw = out / "alf_raw.jsonl"
    done = {r["key"] for r in x1._read_jsonl(raw)}
    client = AlfworldClient()
    n = 0
    for ep, c in chosen:
        key = f"{c['episode']}|{c['k']}|{c['action']}"
        if key in done:
            continue
        if a.max_items and n >= a.max_items:
            print(f"PARTIAL: {n} items this run", flush=True)
            return 3
        rng = random.Random(f"{SEED}|swap|{key}")
        t, why = build_item(client, ep, c, rng)
        twin = mf = None
        if t is not None:
            twin, why = x1.build_twin(client, t)
            if twin is not None:
                mf, why_m = x1.build_mfail(client, t, twin)
        x1._append(raw, {"key": key, "status": why, "failure": t, "twin": twin, "mfail": mf})
        n += 1
    rows, status = [], defaultdict(int)
    for r in x1._read_jsonl(raw):
        status[r["status"]] += 1
        if r["failure"] and r["twin"]:
            f = x1.failure_record(r["failure"], "ok")
            f["env"] = "alfworld_s_policy"
            rows += [f, {**r["twin"], "env": "alfworld_s_policy"}]
            if r["mfail"]:
                rows.append({**r["mfail"], "env": "alfworld_s_policy"})
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    p = out / "items_x2_alfworld.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    rep = {"workstream": "X2", "set": "ALFWorld, S-policy histories", **x1.provenance(),
           "n_episodes": len(eps), "n_candidates": sum(len(v) for v in by_game.values()), "n_chosen": len(chosen),
           "n_games": len({ep["game_id"] for ep, _ in chosen}), "status": dict(status),
           "n_pairs": sum(r["item_set"] == "twin" for r in rows), "n_mfail": sum(r["item_set"] == "mfail" for r in rows),
           "items_sha256": x1._sha(p)}
    (out / "alf_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
