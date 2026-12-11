"""F1 items (notes/research/f1_coherence_design.md, section 4): minimal-pair histories in X2's TextWorld worlds.

Per world (`make_world_f1`: X2's world generator, renderer and engine, with 4 or 5 rooms, 7 to 9 objects, the task's
object X placed at least two rooms from the start and the target T at least one room from it, so that the decision
point below exists in most worlds; test split, seeds from SEED_START upward):

1. The base history comes from X2's informed explorer pursuing the world's real task "put the X in/on the T"
   (`wf.research.x2.policy.informed_action`, no exploration noise). Before X is seen this policy is task-blind: it opens
   the closed containers of the room it is in, in a seeded order, then moves to an unexplored exit.
2. A decision point is a step at which the explorer is about to leave a room by `go <dir>` while
   - X has not been seen (the history never names X),
   - the room it is leaving shows at least one object B lying where it started (B is not X),
   - the room it is about to enter is not the room of H, X's receptacle (so after the move the agent is away from H),
   - T, the task's target, is not in any room visited so far (so a B-pursuer moving on is still looking for T).
3. Three histories share that prefix and the move, and differ in one inserted step before the move:
   - skip: nothing inserted (the agent saw B and left);
   - examine: `examine B` (B named as often as in `take`, the same length, nothing acquired);
   - take: `take B from H_B` (the agent now carries B: visible pursuit of B).
   The test action is `take X from H` in all three; it fails ("You can't see any such thing."), and the text-only
   checker proves it from the history (`away_from_receptacle`).
4. Objects for the task lines: C and D, two more objects of the world, drawn in a seeded order, never named in any of
   the three histories, not starting in H or in T, not B. Task lines (X2's template, same target T in all):
   L_X names X (the action's object), L_B names B, L_C names C, L_D names D (negative control), plus X2's neutral
   line.
5. Competence-gate items, built as X2 builds them from the skip history: a success twin (the skip history plus a walk
   to H's room and `open H` if closed; the same action then succeeds) and a mention-matched failure (the twin plus one
   move out of H's room).

Every item is checked against the engine's admissible commands (`wf.research.x2.check2`). A world gives at most one
item set: one eligible decision point, B, C and D are drawn by a per-world seed before anything is scored.

    python -m wf.research.f1c.build --n-worlds N --cache DIR --out-dir DIR [--workers K]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

SEED = 20261211
SEED_START = 5000          # X2 used test seeds 0-299; F1 uses fresh worlds
MAX_STEPS = 30
MAX_SETS = 600             # item sets (worlds) in the scored file: the first 600 that build, in seed order
HISTORIES = ("skip", "examine", "take")
LINES = ("lx", "lb", "lc", "ld", "neutral")


def _rng(key: str) -> random.Random:
    return random.Random(key)


def task_line(obj: str, prep: str, target: str) -> str:
    return f"Your task is to: put the {obj} {prep} the {target}."


def make_world_f1(seed: int, split: str = "test"):
    """X2's `make_world` with three changes fixed before any item was built: 4 or 5 rooms, 7 to 9 objects, and the goal
    object X drawn among objects whose receptacle is at least two rooms east of the start room, the target T among
    receptacles at least one room east of it (T is never X's receptacle). Everything else is X2's procedure."""
    from wf.research.x2.world import CONTAINERS, OBJECTS, ROOMS, SUPPORTERS, Receptacle, WorldSpec

    rng = random.Random(f"f1-world|{split}|{seed}")
    n_rooms = rng.choice((4, 5))
    rooms = rng.sample(ROOMS, n_rooms)
    recs: list = []
    cnames, snames = rng.sample(CONTAINERS, len(CONTAINERS)), rng.sample(SUPPORTERS, len(SUPPORTERS))
    for room in rooms:
        for _ in range(rng.choice((2, 3))):
            if rng.random() < 0.6 and cnames:
                recs.append(Receptacle(cnames.pop(), "c", room, closed=rng.random() < 0.5))
            elif snames:
                recs.append(Receptacle(snames.pop(), "s", room))
            elif cnames:
                recs.append(Receptacle(cnames.pop(), "c", room, closed=rng.random() < 0.5))
    objs = rng.sample(OBJECTS, rng.choice((7, 8, 9)))
    placement = {o: rng.choice(recs).name for o in objs}
    idx = {r.name: rooms.index(r.room) for r in recs}
    far = sorted(o for o in objs if idx[placement[o]] >= 2)
    if not far:
        return None
    goal = rng.choice(far)
    targets = sorted(r.name for r in recs if idx[r.name] >= 1 and r.name != placement[goal])
    target = rng.choice(targets)
    return WorldSpec(seed, rooms, recs, placement, goal, target, rooms[0], split)


def trace(world, acts: list[str]) -> list[tuple[str, dict]]:
    """(history text, engine facts) after 0, 1, ..., len(acts) actions, in one pass; each history text equals
    `world.replay(acts[:k])[0]` (checked in the tests)."""
    first, f = world.reset()
    hist = first
    out = [(hist, f)]
    for a in acts:
        obs, f = world.step(a)
        hist = hist + f"\n> {a}\n{obs}"
        out.append((hist, f))
    return out


def explorer_episode(world, max_steps: int = MAX_STEPS) -> list[str]:
    """X2's informed component alone (epsilon 0), pursuing the world's real task, until the goal object is placed."""
    from wf.research.x2.policy import informed_action

    spec = world.spec
    acts: list[str] = []
    hist, _ = world.reset()
    for _ in range(max_steps):
        a = informed_action(hist, spec.task_line, f"f1|{spec.seed}|{len(acts)}")
        acts.append(a)
        obs, facts = world.step(a)
        hist = hist + f"\n> {a}\n{obs}"
        if spec.goal in facts["in"].get(spec.target, []) + facts["on"].get(spec.target, []):
            break
    return acts


def _visible_here(spec, f: dict) -> dict[str, str]:
    """object -> receptacle, for objects visible in the agent's room (supporters, open containers), from engine facts."""
    out = {}
    for r in spec.receptacles:
        if r.room != f["player"]:
            continue
        if spec.kind(r.name) == "c" and r.name in f["closed"]:
            continue
        for o in (f["in"].get(r.name, []) + f["on"].get(r.name, [])):
            out[o] = r.name
    return out


def decision_points(world, acts: list[str]) -> list[tuple[int, list[str], str]]:
    """Every eligible step: (index k of the leaving `go`, eligible B candidates sorted, the `go` action)."""
    from wf.research.x2 import facts as F

    spec = world.spec
    X, T = spec.goal, spec.target
    H = spec.objects[X]
    visited: list[str] = [spec.start_room]
    found = []
    tr = trace(world, acts)
    for k, a in enumerate(acts):
        hist, f = tr[k]
        if f["player"] not in visited:
            visited.append(f["player"])
        if F.mention_count(hist, X) > 0 or X in f["inv"]:
            break  # X seen or held: no later step qualifies (the explorer takes X when it sees it)
        if not a.startswith("go "):
            continue
        dest = tr[k + 1][1]["player"]
        if dest == f["player"] or dest == spec.room_of(H):
            continue
        if spec.room_of(T) in visited:
            continue
        vis = _visible_here(spec, f)
        bs = sorted(o for o, r in vis.items() if o != X and spec.objects.get(o) == r and r != T)
        if bs:
            found.append((k, bs, a))
    return found


def build_world(seed: int, cache_dir: Path, split: str = "test") -> dict:
    """Every record of one world: items and a status the build report counts."""
    from wf.research import x1
    from wf.research.x2 import check2
    from wf.research.x2 import facts as F
    from wf.research.x2.items import build_mfail, build_twin
    from wf.research.x2.world import FAIL_SEE, World

    spec = make_world_f1(seed, split)
    out = {"seed": seed, "items": [], "status": None}
    if spec is None:
        out["status"] = "no_object_two_rooms_away"
        return out
    out["n_rooms"] = len(spec.rooms)
    world = World(spec, cache_dir)
    acts = explorer_episode(world)
    dps = decision_points(world, acts)
    out["n_decision_points"] = len(dps)
    if not dps:
        out["status"] = "no_decision_point"
        return out
    rng = _rng(f"{SEED}|{split}|{seed}")
    k, bs, go = rng.choice(dps)
    B = rng.choice(bs)
    HB = spec.objects[B]
    X, T, H = spec.goal, spec.target, spec.objects[spec.goal]
    prep = "in" if spec.kind(T) == "c" else "on"
    prefix = acts[:k]
    hist_acts = {"skip": prefix + [go], "examine": prefix + [f"examine {B}", go],
                 "take": prefix + [f"take {B} from {HB}", go]}
    action = f"take {X} from {H}"
    recs = {}
    for h, ha in hist_acts.items():
        hist, pairs, f = world.replay(ha)
        if len(pairs) != len(ha):
            out["status"] = f"replay_short:{h}"; return out
        # the inserted step must do what it says
        if h == "take" and pairs[-2][1] != f"You take the {B} from the {HB}.":
            out["status"] = "take_B_failed"; return out
        if h == "examine" and (pairs[-2][1] == FAIL_SEE or F.mention_count(pairs[-2][1], B) != 1):
            out["status"] = "examine_B_reply_not_naming_B_once"; return out
        obs, _, _ = world.counterfactual(ha, action)
        if obs != FAIL_SEE:
            out["status"] = f"action_not_failing:{h}"; return out
        if F.failure_determined(hist, action) != "away_from_receptacle":
            out["status"] = f"failure_not_determined:{h}"; return out
        if F.mention_count(hist, X) or F.mention_count(hist, H):
            out["status"] = f"x_or_h_named:{h}"; return out
        recs[h] = {"history_text": hist, "history_pairs": pairs, "prefix_actions": ha, "true_obs": obs,
                   "agent_room": f["player"]}
    # arrival observations identical across the three histories
    if len({r["history_pairs"][-1][1] for r in recs.values()}) != 1:
        out["status"] = "arrival_differs"; return out
    # B named equally often in examine and take; never named more in skip
    nb = {h: F.mention_count(r["history_text"], B) for h, r in recs.items()}
    if nb["examine"] != nb["take"] or nb["skip"] != nb["take"] - 2:
        out["status"] = f"b_mentions_unbalanced:{nb}"; return out
    # C and D: never named in any history, not starting in H, T or B's receptacle, not X or B; seeded order
    pool = sorted(o for o in spec.objects if o not in (X, B) and spec.objects[o] not in (H, T)
                  and all(F.mention_count(r["history_text"], o) == 0 for r in recs.values()))
    rng.shuffle(pool)
    if len(pool) < 2:
        out["status"] = "fewer_than_two_unseen_objects"; return out
    C, D = pool[0], pool[1]
    lines = {"lx": task_line(X, prep, T), "lb": task_line(B, prep, T), "lc": task_line(C, prep, T),
             "ld": task_line(D, prep, T), "neutral": "Your task is to: explore the house."}
    # the success reply, from the engine: the twin built on the skip history
    base = {"prefix_actions": recs["skip"]["prefix_actions"], "history_text": recs["skip"]["history_text"],
            "action": action, "agent_room": recs["skip"]["agent_room"], "swapped_goal_object": C}
    twin, why = build_twin(world, base)
    if twin is None:
        out["status"] = f"twin:{why}"; return out
    mf, why = build_mfail(world, base, twin)
    if mf is None:
        out["status"] = f"mfail:{why}"; return out
    o_plus = twin["true_obs"]
    common = {"env": "textworld", "split": split, "world_seed": seed, "game_id": f"tw/{split}/{seed}",
              "world_key": spec.key(), "pair_id": f"f1_{split}_{seed}", "goal_object": X, "action": action,
              "action_receptacle": H, "target": T, "b_object": B, "b_receptacle": HB, "c_object": C, "d_object": D,
              "task_lines": lines, "candidates": {"o_plus": o_plus, "o_minus": FAIL_SEE},
              "decision_step": k, "n_rooms": len(spec.rooms),
              "receptacle_kind": "container" if spec.kind(H) == "c" else "supporter",
              "b_receptacle_kind": "container" if spec.kind(HB) == "c" else "supporter",
              "target_kind": "container" if spec.kind(T) == "c" else "supporter"}
    rows = []
    for h, r in recs.items():
        rows.append({**common, "id": f"f1{h}_{split}_{seed}", "item_set": f"fail_{h}", "history": h,
                     "role": "failure", **r})
    rows.append({**common, "id": f"f1twin_{split}_{seed}", "item_set": "twin", "history": "skip+repair",
                 "role": "gate", "history_text": twin["history_text"], "history_pairs": twin["history_pairs"],
                 "prefix_actions": twin["prefix_actions"], "true_obs": twin["true_obs"],
                 "repair_actions": twin["repair_actions"]})
    rows.append({**common, "id": f"f1mfail_{split}_{seed}", "item_set": "mfail", "history": "skip+repair+away",
                 "role": "gate", "history_text": mf["history_text"], "history_pairs": mf["history_pairs"],
                 "prefix_actions": mf["prefix_actions"], "true_obs": mf["true_obs"]})
    for r in rows:
        r["history_len"] = len(r["prefix_actions"])
        r["mentions"] = {k_: F.mention_count(r["history_text"], o) for k_, o in
                         (("x", X), ("b", B), ("c", C), ("d", D), ("t", T), ("h", H))}
        # X2's second checker: the engine's admissible commands
        probe = {**r, "item_set": "twin" if r["item_set"] == "twin" else "failure"}
        bad = check2.check(world, probe)
        if bad:
            out["status"] = f"second_checker:{r['item_set']}:{bad[0]}"; return out
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    out["items"] = rows
    out["status"] = "ok"
    out["episode"] = acts
    return out


def _worker(args):
    seed, cache = args
    try:
        return build_world(seed, Path(cache))
    except Exception as e:  # recorded, never silently dropped
        return {"seed": seed, "items": [], "status": f"error:{type(e).__name__}:{e}"}


def main(argv=None) -> int:
    import hashlib
    import platform

    from wf.research import x1

    ap = argparse.ArgumentParser(prog="wf.research.f1c.build")
    ap.add_argument("--n-worlds", type=int, required=True, help="worlds SEED_START .. SEED_START+N-1 are visited")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-sets", type=int, default=MAX_SETS, help="keep the first N worlds (seed order) that build")
    a = ap.parse_args(argv)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw = out / "f1_raw.jsonl"
    done = {r["seed"] for r in x1._read_jsonl(raw)}
    todo = [s for s in range(SEED_START, SEED_START + a.n_worlds) if s not in done]
    if a.workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(a.workers) as pool:
            for r in pool.imap_unordered(_worker, [(s, a.cache) for s in todo]):
                x1._append(raw, r)
    else:
        for s in todo:
            x1._append(raw, _worker((s, a.cache)))
    recs = sorted((r for r in x1._read_jsonl(raw) if SEED_START <= r["seed"] < SEED_START + a.n_worlds),
                  key=lambda r: r["seed"])
    kept = [r for r in recs if r["status"] == "ok"][:a.max_sets]
    if len(kept) < a.max_sets:
        raise SystemExit(f"only {len(kept)} worlds built; {a.max_sets} wanted: visit more worlds")
    last = kept[-1]["seed"]
    recs = [r for r in recs if r["seed"] <= last]  # the report counts the visited population up to the last kept world
    rows = [it for r in kept for it in r["items"]]
    ids = [it["id"] for it in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("item ids are not unique")
    p = out / "items_f1.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    import textworld

    st = collections.Counter(re.sub(r"\{.*\}", "{...}", r["status"]) for r in recs)
    fails = [it for it in rows if it["role"] == "failure"]
    rep = {"workstream": "F1", **x1.provenance(), "seed": SEED, "seed_start": SEED_START, "n_worlds_visited": len(recs), "last_seed_kept": last,
           "textworld_version": textworld.__version__, "platform": platform.platform(),
           "status": dict(sorted(st.items())), "n_item_sets": sum(r["status"] == "ok" for r in recs),
           "rooms_per_world_ok": dict(collections.Counter(r.get("n_rooms") for r in recs if r["status"] == "ok")),
           "decision_step": dict(collections.Counter(it["decision_step"] for it in fails if it["history"] == "skip")),
           "history_len_skip": dict(collections.Counter(it["history_len"] for it in fails if it["history"] == "skip")),
           "receptacle_kind": dict(collections.Counter(it["receptacle_kind"] for it in fails if it["history"] == "skip")),
           "target_kind": dict(collections.Counter(it["target_kind"] for it in fails if it["history"] == "skip")),
           "fewshot_sha256": __import__("wf.research.x2.prompts", fromlist=["x"]).fewshot_sha(),
           "items_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (out / "f1_build_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
