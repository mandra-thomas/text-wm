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
N_TARGET = 402  # 3 per game x 134 games, the earlier sample's size
BANDS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 99))  # history-length bands for matching TextWorld (review X2, S2)
OPENABLE = {"cabinet", "drawer", "fridge", "microwave", "safe", "box"}


def band_of(k: int) -> int:
    return next(i for i, (lo, hi) in enumerate(BANDS) if lo <= k <= hi)


def put_form(task_line: str) -> bool:
    return task_line.split("Your task is to:", 1)[-1].strip().startswith("put")


def item_id(key: str) -> str:
    import hashlib

    return "x2a_" + hashlib.sha256(key.encode()).hexdigest()[:16]  # review X2, B1: episode, step and full action


def select(by_game: dict, band_share: list[float], seed: int = SEED, n_target: int = N_TARGET) -> list:
    """Draw up to PER_GAME candidates per game so the sample's history-length bands follow TextWorld's shares
    (`band_share`, one per BANDS entry): quotas round(n_target x share); candidates are visited in one seeded order,
    a candidate is taken if its band's quota and its game's cap allow."""
    quota = [round(n_target * x) for x in band_share]
    pool = [(g, ep, c) for g in sorted(by_game) for ep, c in by_game[g]]
    rng = random.Random(f"{seed}|select")
    rng.shuffle(pool)
    per_game, got, chosen = defaultdict(int), [0] * len(BANDS), []
    for g, ep, c in pool:
        b = band_of(c["k"])
        if got[b] < quota[b] and per_game[g] < PER_GAME:
            chosen.append((ep, c)); got[b] += 1; per_game[g] += 1
    return chosen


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


def choose_swap(client, ep: dict, t: dict, histories: list[str], rng) -> str | None:
    """X2's swap rule in ALFWorld (review X2, S1): pick_swap's rule, plus: not starting in a receptacle of the task's
    target type, not acted on in any of the three histories, and the same mention status in all three. Candidates are
    drawn with pick_swap repeatedly, excluding those that fail, up to 15 draws."""
    from wf.data.goals import interacted_objects, parse_task_line
    from wf.data.transitions import pick_swap
    from wf.env.scene import scan_scene
    from wf.research import x1

    scene = scan_scene(client, ep["game_id"], ep["split"])
    target_type = parse_task_line(t["task_line"]).receptacle
    excluded: set[str] = set()
    for _ in range(15):
        y = pick_swap(scene, t["task_line"], t["goal_object"], t["action"], t["history_text"], rng, also_exclude=excluded)
        if y is None:
            return None
        starts_in_target = any(r.rsplit(" ", 1)[0] == target_type for i in scene.instances(y)
                               for r in scene.locations.get(i, ()))
        acted = any(y in interacted_objects(h) for h in histories)
        status = {x1.mentioned(h, y) for h in histories}
        if not starts_in_target and not acted and len(status) == 1:
            return y
        excluded.add(y)
    return None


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
    t = {"id": item_id(f"{ep['id']}|{cand['k']}|{cand['action']}"),
         "env": "alfworld_s_policy", "game_id": ep["game_id"], "split": split, "episode": ep["id"],
         "prefix_actions": prefix, "history_text": hist, "history_pairs": [list(p) for p in h.state.history],
         "history_len": len(prefix), "task_line": h.state.task_line, "goal_object": goal,
         "swapped_goal_object": swap, "swapped_task_line": make_swapped_task_line(h.state.task_line, goal, swap),
         "action": cand["action"], "action_type": "take", "true_obs": obs,
         "scene_objects": scene.objects, "scene_receptacles": list(scene.receptacles),
         "scene_locations": {k: sorted(v) for k, v in scene.locations.items()}, "context_determined": True,
         "task_kind": ep["task_kind"], "put_form": put_form(h.state.task_line),
         "receptacle_kind": "container" if cand["action"].rsplit(" ", 2)[-2] in OPENABLE else "supporter"}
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
    ap.add_argument("--band-share", required=True, help="JSON file: TextWorld's failure share per history-length band")
    a = ap.parse_args(argv)
    band = json.loads(Path(a.band_share).read_text())
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eps = load_s_episodes(a.traj)
    by_game = defaultdict(list)
    for ep in eps:
        by_game[ep["game_id"]] += [(ep, c) for c in candidates(ep)]
    chosen = select(by_game, band["share"])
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
                if mf is None:
                    why = why_m
                else:
                    sw = choose_swap(client, ep, t, [t["history_text"], twin["history_text"], mf["history_text"]], rng)
                    if sw is None:
                        why, t = "no_swap_object_with_equal_mention", None
                    else:
                        from wf.data.goals import make_swapped_task_line
                        line = make_swapped_task_line(t["task_line"], t["goal_object"], sw)
                        for r_ in (t, twin, mf):
                            r_["swapped_goal_object"], r_["swapped_task_line"] = sw, line
                            r_["swap_mentioned"] = x1.mentioned(r_["history_text"], sw)
        x1._append(raw, {"key": key, "status": why, "failure": t, "twin": twin, "mfail": mf})
        n += 1
    rows, status = [], defaultdict(int)
    for r in x1._read_jsonl(raw):
        status[r["status"]] += 1
        if r["failure"] and r["twin"]:
            extra = {k: r["failure"].get(k) for k in ("task_kind", "put_form", "receptacle_kind")}
            extra["env"] = "alfworld_s_policy"
            f = {**x1.failure_record(r["failure"], "ok"), **extra}
            rows += [f, {**r["twin"], **extra}]
            if r["mfail"]:
                rows.append({**r["mfail"], **extra})
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("item ids are not unique")
    p = out / "items_x2_alfworld.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    import collections as _c

    fails = [r for r in rows if r["item_set"] == "failure"]
    rep = {"workstream": "X2", "set": "ALFWorld, S-policy histories", **x1.provenance(), "seed": SEED,
           "band_share_file": {"path": a.band_share, "sha256": x1._sha(Path(a.band_share)), "share": band["share"]},
           "bands": BANDS, "chosen_by_band": dict(_c.Counter(band_of(c["k"]) for _, c in chosen)),
           "pairs_by_band": dict(_c.Counter(band_of(r["history_len"]) for r in fails)),
           "pairs_put_form": sum(r.get("put_form", False) for r in fails),
           "pairs_by_task_kind": dict(_c.Counter(r.get("task_kind") for r in fails)),
           "pairs_by_receptacle_kind": dict(_c.Counter(r.get("receptacle_kind") for r in fails)),
           "swap_mentioned_pairs": dict(_c.Counter(str(r.get("swap_mentioned")) for r in fails)),
           "twin_steps_added": dict(_c.Counter(len(r["repair_actions"]) for r in rows if r["item_set"] == "twin")),
           "n_episodes": len(eps), "n_candidates": sum(len(v) for v in by_game.values()), "n_chosen": len(chosen),
           "n_games": len({ep["game_id"] for ep, _ in chosen}), "status": dict(status),
           "n_pairs": sum(r["item_set"] == "twin" for r in rows), "n_mfail": sum(r["item_set"] == "mfail" for r in rows),
           "n_pairs_with_mfail_put_form": sum(r["item_set"] == "mfail" and r.get("put_form") for r in rows),
           "items_sha256": x1._sha(p)}
    (out / "alf_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
