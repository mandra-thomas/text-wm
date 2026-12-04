"""Workstream A, E0: generate scripted-policy trajectories on the AgentGym ALFWorld server (CPU only).

    python -m wf.research.gen_trajectories --split train --shard 3/100 --policies P:0.2:10,S:0.2:4,P:0.5:6 \
        --out $A_OUT/traj/train [--max-episodes 250]

One line per finished episode in <out>/shard_<i>_of_<n>.jsonl, appended and flushed as each episode ends; a rerun
skips the episodes already saved (resume is the default). `--max-episodes` stops after that many new episodes, so a
job can restart the server, which grows about 36 MB per reset (pace/verify_items.sbatch). Exit code 0 with
<out>/shard_<i>_of_<n>.COMPLETE written when every episode of the shard is saved; exit code 3 when stopped early.

Episodes are matched across information versions: an episode's search order and its coin and exploratory draws
depend on (game, episode index, epsilon) only, so the privileged and same-information episodes with the same key
share them. Each step carries the labels the support tables use (the project's own functions in
wf/data/transitions.py, applied to the step's own history text).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from wf.data.goals import names_object
from wf.data.transitions import action_type, context_determined_label, determination_reason
from wf.env.scene import scan_scene
from wf.env.server import AlfworldClient
from wf.research.policies import FAIL, Episode, Policy, episode_rng, parse_task, search_order


def parse_policies(text: str, k_default: int) -> list[tuple[Policy, int]]:
    """"P:0.2:10,S:0.2:4" -> [(privileged eps 0.2, 10 episodes per game), (same-information eps 0.2, 4)]."""
    out = []
    for part in text.split(","):
        who, eps, *k = part.split(":")
        out.append((Policy(info={"P": "privileged", "S": "same"}[who], eps=float(eps)), int(k[0]) if k else k_default))
    return out


def run_episode(client: AlfworldClient, game: str, split: str, policy: Policy, k: int, scene) -> dict:
    state = client.reset(game, split)
    first = state.observation
    task = parse_task(state.task_line)
    key = f"{game}|{k}|eps{policy.eps:g}"
    room = [r for r in Episode(first, task).room()]
    ep = Episode(first_obs=first, task=task, order=search_order(room, key),
                 layout={i: set(r) for i, r in scene.locations.items()} if policy.info == "privileged" else None)
    rng = episode_rng(key)
    steps = []
    while not state.done and len(ep.steps) < 50:
        hist = ep.history_text
        d = policy.step(ep, rng)
        state = client.step(state, d["action"])
        obs = state.observation
        failed = obs.strip() == FAIL
        rec = {"history_text": hist, "action": d["action"], "context_determined": None}
        rec["context_determined"] = context_determined_label(hist, d["action"], obs)
        d.update({
            "obs": obs,
            "fail": failed,
            "won": state.won,
            "action_type": action_type(d["action"]),
            "targets_goal_object": names_object(d["action"], task.obj),
            "context_determined": rec["context_determined"],
            "determination_reason": determination_reason(rec) if failed else None,
        })
        steps.append(d)
        ep.steps.append((d["action"], obs))
    return {
        "id": f"{split}|{game}|{policy.name}|{k}",
        "game_id": game,
        "split": split,
        "policy": policy.name,
        "info": policy.info,
        "eps": policy.eps,
        "k": k,
        "first_obs": first,
        "task_line": state.task_line or task.line,
        "task_kind": task.kind,
        "goal_object": task.obj,
        "target": task.target,
        "search_order": ep.order,
        "layout": {i: sorted(r) for i, r in sorted(scene.locations.items())},
        "closed_at_start": sorted(scene.closed),
        "won": bool(state.won),
        "n_steps": len(steps),
        "steps": steps,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=("train", "valid_unseen"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--k", type=int, default=1, help="episodes per game and policy, unless the policy names its own")
    ap.add_argument("--policies", default="P:0.2,S:0.2,P:0.5", help="who:eps[:k],...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--games", type=int, default=0, help="first N games of the shard only (smoke)")
    args = ap.parse_args(argv)
    i, n = (int(x) for x in args.shard.split("/"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"shard_{i:03d}_of_{n:03d}.jsonl"
    done_ids = set()
    if path.exists():
        good = []
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut by a kill: dropped and redone
            good.append(line)
            done_ids.add(rec["id"])
        path.write_text("".join(x + "\n" for x in good))
    from wf.research import meta

    meta.write(out / f"run_meta_shard_{i:03d}.json", seed="episode keys: game|k|eps (wf.research.policies)",
               extra={"argv": sys.argv, "alfworld_data": os.environ.get("ALFWORLD_DATA"),
                      "word2world_root": os.environ.get("WORD2WORLD_ROOT")})
    client = AlfworldClient()
    games = client.list_games(args.split)[i::n]
    if args.games:
        games = games[: args.games]
    policies = parse_policies(args.policies, args.k)
    new = 0
    t0 = time.time()
    with path.open("a") as fh:
        for game in games:
            todo = [(p, k) for p, kp in policies for k in range(kp)
                    if f"{args.split}|{game}|{p.name}|{k}" not in done_ids]
            if not todo:
                continue
            if args.max_episodes and new >= args.max_episodes:
                print(f"stopped after {new} new episodes ({time.time() - t0:.0f}s)")
                return 3
            scene = scan_scene(client, game, args.split)
            for p, k in todo:
                rec = run_episode(client, game, args.split, p, k, scene)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                new += 1
            client.sandbox()._scenes.clear()
            print(f"{game} done ({new} new, {time.time() - t0:.0f}s)", flush=True)
    (out / f"shard_{i:03d}_of_{n:03d}.COMPLETE").write_text(json.dumps({"games": len(games), "new": new}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
