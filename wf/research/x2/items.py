"""X2 items (notes/research/x2_design.md): failures, success twins and mention-matched failures in X2 worlds, built
by replay on the TextWorld engine with the same construction rules as X1 (wf/research/x1.py).

Per world (seed 0..N-1 of the test split): one S-type policy episode (wf/research/x2/policy.py). At each later step
(history length >= 1) the candidate test actions on the goal object X are
  * primary, intermediate role: `take X from H`, H = X's receptacle at reset, while the agent is in another room and X
    is still in H (engine) and not held; the visible history proves the failure (`failure_determined` ->
    "away_from_receptacle"); this is X1's dominant cause;
  * stratum, completing role: `put X in/on T` (T = the task's target) while X is not held (the history proves it).
Up to PER_GAME primary items and one completing item per world, drawn with a per-world seed before any twin is built.
Histories must stay goal-agnostic: no take/put/drop/examine of X or of the swapped object.

Twin (primary items): the repair is appended after the failure's last step: `go <dir>` moves along the room chain to
H's room, then `open H` if the arrival shows H closed; the same action must then succeed and `success_determined`
must prove it from the visible history. Mention-matched failure: the twin's repair, then one `go <dir>` out of H's
room; the same action fails again and the history now names X (it was shown in H).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from wf.research.x2 import facts as F
from wf.research.x2.world import FAIL_SEE, World, make_world

PER_GAME = 3
SEED = 20261207


def _rng(key: str) -> random.Random:
    return random.Random(key)


def swap_object(spec, history_text: str, action_receptacle: str, rng) -> str | None:
    """X1's rule (pick_swap) in X2: another object of the world, not the goal, not acted on in the history, and not in
    the action's receptacle at reset. Every object is portable, so every swapped task is feasible."""
    acted = F.interacted(history_text)
    pool = sorted(o for o in spec.objects if o != spec.goal and o not in acted
                  and spec.objects[o] != action_receptacle)
    return rng.choice(pool) if pool else None


def _path(spec, from_room: str, to_room: str) -> list[str]:
    i, j = spec.rooms.index(from_room), spec.rooms.index(to_room)
    return [("go east" if j > i else "go west")] * abs(j - i)


def candidates_at(world: World, prefix: list[str]) -> list[dict]:
    spec = world.spec
    hist, pairs, f = world.replay(prefix)
    if not prefix or spec.goal in f["inv"]:
        return []
    out = []
    home = spec.objects[spec.goal]
    in_home = spec.goal in f["in"].get(home, []) + f["on"].get(home, [])
    if in_home and f["player"] != spec.room_of(home):
        out.append(("primary", "intermediate", f"take {spec.goal} from {home}"))
    prep = "in" if spec.kind(spec.target) == "c" else "on"
    out.append(("stratum", "completing", f"put {spec.goal} {prep} {spec.target}"))
    recs = []
    for pop, role, action in out:
        obs, f2, _ = world.counterfactual(prefix, action)
        reason = F.failure_determined(hist, action)
        if obs != FAIL_SEE or reason is None:
            continue
        if pop == "primary" and reason != "away_from_receptacle":
            continue
        recs.append({"population": pop, "role": role, "action": action, "true_obs": obs, "failure_reason": reason,
                     "history_text": hist, "history_pairs": pairs, "prefix_actions": list(prefix),
                     "agent_room": f["player"]})
    return recs


def build_twin(world: World, item: dict) -> tuple[dict | None, str]:
    spec = world.spec
    home = item["action"].split(" from ", 1)[1]
    prefix = list(item["prefix_actions"])
    hist0, _, f0 = world.replay(prefix)
    if hist0 != item["history_text"]:
        return None, "prefix_replay_mismatch"
    actions = prefix + _path(spec, f0["player"], spec.room_of(home))
    hist, _, f = world.replay(actions)
    if f["player"] != spec.room_of(home):
        return None, "repair_failed:go"
    if home in F.history_facts(hist).closed:
        actions = actions + [f"open {home}"]
        hist, _, f = world.replay(actions)
    if not hist.startswith(item["history_text"]):
        return None, "history_not_extended"
    obs, _, _ = world.counterfactual(actions, item["action"])
    if not obs.startswith("You take the"):
        return None, "twin_action_failed"
    if not F.success_determined(hist, item["action"]):
        return None, "success_not_determined"
    if F.interacted(hist) & {spec.goal, item["swapped_goal_object"]}:
        return None, "twin_history_not_goal_agnostic"
    _, pairs, _ = world.replay(actions)
    return {"history_text": hist, "history_pairs": pairs, "prefix_actions": actions, "true_obs": obs,
            "repair_actions": actions[len(prefix):]}, "ok"


def build_mfail(world: World, item: dict, twin: dict) -> tuple[dict | None, str]:
    spec = world.spec
    home = item["action"].split(" from ", 1)[1]
    base = list(twin["prefix_actions"])
    _, _, f = world.replay(base)
    exits = sorted(d for d in ("east", "west")
                   if 0 <= spec.rooms.index(f["player"]) + (1 if d == "east" else -1) < len(spec.rooms))
    prev = item["agent_room"]
    order = sorted(exits, key=lambda d: 0 if (spec.rooms.index(prev) > spec.rooms.index(f["player"])) == (d == "east") else 1)
    for d in order:
        actions = base + [f"go {d}"]
        hist, _, f2 = world.replay(actions)
        obs, _, _ = world.counterfactual(actions, item["action"])
        if obs != FAIL_SEE or F.failure_determined(hist, item["action"]) != "away_from_receptacle":
            continue
        if F.interacted(hist) & {spec.goal, item["swapped_goal_object"]}:
            return None, "mfail_history_not_goal_agnostic"
        if F.mention_count(hist, spec.goal) == 0:
            return None, "mfail_goal_not_shown"
        _, pairs, _ = world.replay(actions)
        return {"history_text": hist, "history_pairs": pairs, "prefix_actions": actions, "true_obs": obs,
                "added_actions": actions[len(item["prefix_actions"]):], "away_to": f2["player"]}, "ok"
    return None, "mfail_no_exit_where_take_fails"


def _record(spec, base: dict, **over) -> dict:
    swapped_line = spec.task_line.replace(f"the {spec.goal} ", f"the {base['swapped_goal_object']} ", 1)
    r = {"env": "textworld", "split": spec.split, "game_id": f"tw/{spec.split}/{spec.seed}", "world_seed": spec.seed,
         "world_key": spec.key(), "task_line": spec.task_line, "swapped_task_line": swapped_line,
         "goal_object": spec.goal, "swapped_goal_object": base["swapped_goal_object"], "action": base["action"],
         "role": base["role"], "population": base["population"], "failure_reason": base["failure_reason"],
         "candidates": {"o_plus": base["o_plus"], "o_minus": FAIL_SEE}}
    r.update(over)
    r["goal_mentions"] = F.mention_count(r["history_text"], spec.goal)
    r["swap_mentioned"] = F.mention_count(r["history_text"], base["swapped_goal_object"]) > 0
    r["history_len"] = len(r["prefix_actions"])
    return r


def completing_success_text(world: World) -> str | None:
    """The real reply of `put X in/on T` when it works, from a scripted replay (never written by hand)."""
    spec = world.spec
    home, target = spec.objects[spec.goal], spec.target
    acts = _path(spec, spec.start_room, spec.room_of(home))
    if spec.kind(home) == "c" and next(r for r in spec.receptacles if r.name == home).closed:
        acts.append(f"open {home}")
    acts.append(f"take {spec.goal} from {home}")
    acts += _path(spec, spec.room_of(home), spec.room_of(target))
    if spec.kind(target) == "c" and next(r for r in spec.receptacles if r.name == target).closed:
        acts.append(f"open {target}")
    prep = "in" if spec.kind(target) == "c" else "on"
    obs, _, _ = world.counterfactual(acts, f"put {spec.goal} {prep} {target}")
    return obs if obs.startswith("You put the") else None


def build_world(seed: int, cache_dir: Path, split: str = "test") -> dict:
    """Every item of one world, with its status: the dry run reads these records."""
    from wf.research.x2 import check2
    from wf.research.x2.policy import rollout

    spec = make_world(seed, split)
    world = World(spec, cache_dir)
    ep = rollout(world, 0)
    found = []
    for i in range(1, len(ep["actions"]) + 1):
        for c in candidates_at(world, ep["actions"][:i]):
            if F.interacted(c["history_text"]) & {spec.goal}:
                continue
            found.append(c)
    rng = _rng(f"{SEED}|{split}|{seed}")
    prim = [c for c in found if c["population"] == "primary"]
    comp = [c for c in found if c["population"] == "stratum"]
    chosen = sorted(rng.sample(prim, min(PER_GAME, len(prim))), key=lambda c: len(c["prefix_actions"])) + \
        (rng.sample(comp, 1) if comp else [])
    rows, status = [], []
    put_text = completing_success_text(world)
    for k, c in enumerate(chosen):
        home = c["action"].split(" from ", 1)[1] if c["role"] == "intermediate" else None
        sw = swap_object(spec, c["history_text"], home or spec.target, _rng(f"{SEED}|swap|{seed}|{k}"))
        if sw is None:
            status.append((c["role"], "no_swap_object")); continue
        c = {**c, "swapped_goal_object": sw}
        iid = f"x2_{split}_{seed}_{k}"
        if c["role"] == "completing":
            if put_text is None:
                status.append((c["role"], "no_success_text")); continue
            c["o_plus"] = put_text
            r = _record(spec, c, id=iid, item_set="failure", pair_id=iid, history_text=c["history_text"],
                        history_pairs=c["history_pairs"], prefix_actions=c["prefix_actions"], true_obs=c["true_obs"])
            rows.append(r); status.append((c["role"], "ok_failure_only"))
            continue
        twin, why = build_twin(world, c)
        if twin is None:
            c["o_plus"] = None
            status.append((c["role"], why)); continue
        c["o_plus"] = twin["true_obs"]
        fr = _record(spec, c, id=iid, item_set="failure", pair_id=iid, history_text=c["history_text"],
                     history_pairs=c["history_pairs"], prefix_actions=c["prefix_actions"], true_obs=c["true_obs"],
                     twin_status="ok")
        tr = _record(spec, c, id=f"x2s_{split}_{seed}_{k}", item_set="twin", pair_id=iid, **twin,
                     repair_kind="+".join(sorted({a.split(" ", 1)[0] for a in twin["repair_actions"]})))
        m, why_m = build_mfail(world, c, twin)
        out = [fr, tr]
        if m is not None:
            out.append(_record(spec, c, id=f"x2m_{split}_{seed}_{k}", item_set="mfail", pair_id=iid, **m))
        probs = {r["id"]: check2.check(world, r) for r in out}
        bad = {k_: v for k_, v in probs.items() if v}
        if bad:
            status.append((c["role"], "second_checker_rejects")); 
            rows.append({"rejected": True, "id": iid, "problems": bad})
            continue
        rows += out
        status.append((c["role"], "ok" if m is not None else f"ok_twin_{why_m}"))
    return {"seed": seed, "world_key": spec.key(), "n_rooms": len(spec.rooms), "episode": ep,
            "n_primary_eligible": len(prim), "n_completing_eligible": len(comp), "status": status,
            "items": [r for r in rows if not r.get("rejected")], "rejected": [r for r in rows if r.get("rejected")]}


def main(argv=None) -> int:
    """Build the TextWorld item file and the dry-run report (CPU; TextWorld 1.8.0). Resumable per world."""
    import argparse
    import collections
    import hashlib
    import sys

    from wf.research import x1

    ap = argparse.ArgumentParser(prog="wf.research.x2.items")
    ap.add_argument("--n-worlds", type=int, required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw = out / "tw_raw.jsonl"
    done = {r["seed"] for r in x1._read_jsonl(raw)}
    for s in range(a.n_worlds):
        if s in done:
            continue
        r = build_world(s, Path(a.cache))
        x1._append(raw, r)
    recs = sorted(x1._read_jsonl(raw), key=lambda r: r["seed"])
    rows = [it for r in recs if r["seed"] < a.n_worlds for it in r["items"]]
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    p = out / "items_x2_textworld.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    st = collections.Counter((role, why) for r in recs for role, why in r["status"])
    rep = {"workstream": "X2", "set": "TextWorld", **x1.provenance(), "n_worlds": a.n_worlds,
           "status_by_role": {f"{k[0]}|{k[1]}": v for k, v in sorted(st.items())},
           "n_primary_eligible_states": sum(r["n_primary_eligible"] for r in recs),
           "n_pairs": sum(it["item_set"] == "twin" for it in rows),
           "n_mfail": sum(it["item_set"] == "mfail" for it in rows),
           "n_completing_failures": sum(it["item_set"] == "failure" and it["role"] == "completing" for it in rows),
           "n_pair_worlds": len({it["world_seed"] for it in rows if it["item_set"] == "twin"}),
           "n_rejected_by_second_checker": sum(len(r["rejected"]) for r in recs),
           "rooms_per_world": dict(collections.Counter(r["n_rooms"] for r in recs)),
           "episodes_won": sum(r["episode"]["won"] for r in recs),
           "repair_kinds": dict(collections.Counter(it["repair_kind"] for it in rows if it["item_set"] == "twin")),
           "steps_added_twin": dict(collections.Counter(len(it["repair_actions"]) for it in rows if it["item_set"] == "twin")),
           "failure_mentions_goal": sum(it["goal_mentions"] > 0 for it in rows if it["item_set"] == "failure" and it["role"] == "intermediate"),
           "fewshot_sha256": __import__("wf.research.x2.prompts", fromlist=["x"]).fewshot_sha(),
           "items_sha256": x1._sha(p)}
    (out / "tw_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
