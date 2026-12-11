"""FM items (notes/research/FM_design.md section 4): X2's TextWorld twins and mention-matched failures, unchanged,
plus one new item per pair, the blocked-move twin, built by replay on the TextWorld engine (1.8.0, X2's builder
version) from X2's compiled worlds.

Blocked-move twin: X2's twin history (the repair ends in the room of H, with X shown in H) followed by one move in a
direction with no exit ('go north' or 'go south', seeded per pair; X2's worlds are east-west chains). The engine
replies "You can't go that way." and the agent stays, so the same `take X from H` still succeeds. The mention-matched
failure is X2's twin history followed by one move that does leave the room. The two histories therefore have the same
length, the same last verb ('go'), the same number of mentions of X and the same distance since the last mention
(C5's cues, c5_cue_baseline.md on research/X-items); they differ in whether the move succeeded, which is the state
evidence itself.

Each blocked-move twin must pass, or its pair is dropped from the blocked population and counted:
  * the engine's reply to the extra move is "You can't go that way." and the agent's room is unchanged;
  * the action's engine reply equals X2's twin reply;
  * X2's text-only checker proves success from the visible history (facts.success_determined);
  * the history stays goal-agnostic (no take/put/drop/examine of X or of the swapped object), and the swapped
    object's mention status equals the twin's;
  * X2's second checker (check2: engine admissible commands, rendered exits and receptacles) accepts it as a twin;
  * C5's four cues (length, actions since the last mention of X, mentions of X, never mentioned) equal the
    mention-matched failure's.

    python -m wf.research.fm.items --x2-items F --x2-sha S --cache DIR --out-dir DIR
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

SEED = 20261211
BLOCKED_REPLY = "You can't go that way."
DIRECTIONS = ("north", "south")


def c5_cues(history_text: str, goal: str) -> dict:
    """C5's cues (scripts/research/c5_cue_baseline.py on research/X-items, function `cues`): from the history text, the
    task line excluded; a step is the initial observation (0) or an action and its observation."""
    pat = re.compile(rf"\b{re.escape(goal)}\b")
    steps, cur = [], []
    for line in history_text.split("\n"):
        if line.startswith("Your task is to:"):
            continue
        if line.startswith("> "):
            steps.append("\n".join(cur)); cur = [line]
        else:
            cur.append(line)
    steps.append("\n".join(cur))
    n = len(steps) - 1
    named = [i for i, s in enumerate(steps) if pat.search(s)]
    return {"n_steps": n, "since_mention": (n - named[-1]) if named else n + 1,
            "mention_count": sum(len(pat.findall(s)) for s in steps), "never_mentioned": int(not named)}


def direction(pair_id: str) -> str:
    return random.Random(f"{SEED}|{pair_id}").choice(DIRECTIONS)


def build_blocked(world, twin: dict, mfail: dict) -> tuple[dict | None, str]:
    from wf.research import x1
    from wf.research.x2 import check2
    from wf.research.x2 import facts as F

    spec = world.spec
    _, _, f0 = world.replay(twin["prefix_actions"])
    d = direction(twin["pair_id"])
    actions = list(twin["prefix_actions"]) + [f"go {d}"]
    hist, pairs, f = world.replay(actions)
    if pairs[-1][1] != BLOCKED_REPLY or f["player"] != f0["player"]:
        return None, "extra_move_not_blocked"
    if not hist.startswith(twin["history_text"] + "\n"):
        return None, "history_not_extended"
    obs, _, _ = world.counterfactual(actions, twin["action"])
    if obs != twin["true_obs"]:
        return None, "action_reply_differs_from_twin"
    if not F.success_determined(hist, twin["action"]):
        return None, "success_not_determined"
    if F.interacted(hist) & {spec.goal, twin["swapped_goal_object"]}:
        return None, "not_goal_agnostic"
    if (F.mention_count(hist, twin["swapped_goal_object"]) > 0) != twin["swap_mentioned"]:
        return None, "swap_mention_status_changed"
    if c5_cues(hist, spec.goal) != c5_cues(mfail["history_text"], spec.goal):
        return None, "cues_differ_from_mention_matched_failure"
    keep = ("env", "split", "game_id", "world_seed", "world_key", "task_line", "swapped_task_line", "goal_object",
            "swapped_goal_object", "action", "role", "population", "candidates", "overlap", "receptacle_kind",
            "pair_id")
    r = {k: twin[k] for k in keep}
    r.update({"id": twin["id"].replace("x2s_", "fmb_", 1), "item_set": "btwin", "history_text": hist,
              "history_pairs": pairs, "prefix_actions": actions, "true_obs": obs, "blocked_direction": d,
              "repair_actions": twin["repair_actions"] + [f"go {d}"], "from_twin": twin["id"]})
    r["goal_mentions"] = F.mention_count(hist, spec.goal)
    r["swap_mentioned"] = F.mention_count(hist, twin["swapped_goal_object"]) > 0
    r["history_len"] = len(actions)
    probs = check2.check(world, {**r, "item_set": "twin"})
    if probs:
        return None, "second_checker_rejects:" + ";".join(probs)
    r["item_hash"] = x1.item_hash(r)
    return r, "ok"


def main(argv=None) -> int:
    import collections
    import platform

    from wf.research import x1
    from wf.research.x2.world import World, make_world

    ap = argparse.ArgumentParser(prog="wf.research.fm.items")
    ap.add_argument("--x2-items", required=True); ap.add_argument("--x2-sha", required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    x2 = x1.load_items(a.x2_items, a.x2_sha)
    twins = {t["pair_id"]: t for t in x2 if t["item_set"] == "twin"}
    mfails = {t["pair_id"]: t for t in x2 if t["item_set"] == "mfail"}
    if set(twins) != set(mfails):
        raise SystemExit("twins and mention-matched failures do not pair up")
    worlds, rows, status = {}, [], collections.Counter()
    for pid in sorted(twins, key=lambda p: (twins[p]["world_seed"], p)):
        t = twins[pid]
        s = t["world_seed"]
        if s not in worlds:
            worlds.clear()
            worlds[s] = World(make_world(s, t["split"]), Path(a.cache))
            if worlds[s].spec.key() != t["world_key"]:
                raise SystemExit(f"world {s}: key differs from X2's")
        b, why = build_blocked(worlds[s], t, mfails[pid])
        status[why.split(":")[0]] += 1
        if b is not None:
            rows.append(b)
    out_rows = sorted([t for t in x2 if t["item_set"] in ("twin", "mfail")] + rows, key=lambda r: r["id"])
    ids = [r["id"] for r in out_rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("item ids are not unique")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    p = out / "items_fm.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out_rows))
    import textworld

    rep = {"workstream": "FM", **x1.provenance(), "seed": SEED, "x2_items_sha256": a.x2_sha,
           "textworld_version": textworld.__version__, "platform": platform.platform(),
           "n_pairs_x2": len(twins), "n_blocked": len(rows), "status": dict(status),
           "directions": dict(collections.Counter(r["blocked_direction"] for r in rows)),
           "n_items": len(out_rows), "items_sha256": x1._sha(p)}
    (out / "fm_items_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    (out / "items_fm.sha256").write_text(rep["items_sha256"] + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
