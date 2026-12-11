"""F1 items (notes/research/f1_coherence_design.md, section 4): histories x actions x task lines, fully crossed, in
X2's TextWorld machinery (renderer, engine wrapper, text checkers, second checker).

A world (`make_world_f1`) is an east-west chain of 3 or 4 rooms walked in one direction from one end:
  [a first room] -> the OBJECTS room -> the TARGETS room (-> a last room, or a second first room, if there are 4).
Three objects P, Q, W (the names are symmetric: every role below is played by each) lie in view in the objects room,
each on or in its own receptacle; the targets room has three closed, empty containers, one target for each object.

Histories. The agent walks from the first room to the objects room, does one thing, walks to the targets room, does
one thing:
  h = P, Q or W ("pursues O"):  examine O; go; open T_O     (T_O is O's target)
  h = N ("pursues nothing"):    look;      go; look
Actions. `take A from H_A` for A = P, Q, W, asked in the targets room: it fails ("You can't see any such thing."), and
the history proves it (the agent is in another room).
Task lines. "Your task is to: put the L in the T_L." for L = P, Q, W, plus X2's neutral line.
So each world has 4 histories x 3 actions = 12 failure items. Two competence-gate items per world, on one history that
pursues neither the action's object nor its line (h = W, action on P): the success twin (the history plus the move back
to the objects room, where the same action works) and X2's mention-matched failure (the twin plus the move away).

    python -m wf.research.f1c.build --n-worlds N --cache DIR --out-dir DIR [--workers K]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

SEED = 20261211
SEED_START = 5000          # X2 used test seeds 0-299
MAX_SETS = 300             # worlds in the scored file: the first 300 that build, in seed order
OBJ = ("P", "Q", "W")
HIST = ("P", "Q", "W", "N")
LINES = ("P", "Q", "W", "neutral")
NEUTRAL = "Your task is to: explore the house."
# the portable objects named in X2's three fixed examples are never used as P, Q or W (X2's few-shot file)
FEWSHOT_OBJECTS = {"pencil", "sock", "glove", "mug", "scarf"}


def task_line(obj: str, target: str) -> str:
    return f"Your task is to: put the {obj} in the {target}."


def make_world_f1(seed: int, split: str = "test"):
    """(WorldSpec, roles): roles has the three objects, their receptacles and targets, and the two rooms."""
    from wf.research.x2.world import CONTAINERS, OBJECTS, ROOMS, SUPPORTERS, Receptacle, WorldSpec

    rng = random.Random(f"f1-world-v2|{SEED}|{split}|{seed}")
    n_rooms = rng.choice((3, 4))
    rooms = rng.sample(ROOMS, n_rooms)
    eastward = rng.random() < 0.5
    walk = rooms if eastward else rooms[::-1]                    # rooms in walking order
    first = rng.choice((0, 1)) if n_rooms == 4 else 0            # with 4 rooms: one extra before, or one beyond
    obj_i = first + 1
    obj_room, tgt_room = walk[obj_i], walk[obj_i + 1]
    cnames, snames = rng.sample(CONTAINERS, len(CONTAINERS)), rng.sample(SUPPORTERS, len(SUPPORTERS))
    recs, obj_recs, targets = [], [], []
    for room in rooms:
        if room == tgt_room:
            for _ in range(3):
                recs.append(Receptacle(cnames.pop(), "c", room, closed=True)); targets.append(recs[-1].name)
            continue
        for _ in range(3 if room == obj_room else rng.choice((1, 2))):
            if rng.random() < 0.4 and len(cnames) > 3:
                recs.append(Receptacle(cnames.pop(), "c", room, closed=False))
            else:
                recs.append(Receptacle(snames.pop(), "s", room))
            if room == obj_room:
                obj_recs.append(recs[-1].name)
    names = rng.sample([o for o in OBJECTS if o not in FEWSHOT_OBJECTS], 3)
    rng.shuffle(obj_recs); rng.shuffle(targets)
    placement = dict(zip(names, obj_recs))
    others = [o for o in OBJECTS if o not in names and o not in FEWSHOT_OBJECTS]
    rng.shuffle(others)
    open_recs = [r.name for r in recs if r.room != tgt_room]
    for o in others[:rng.choice((2, 3, 4))]:                     # distractors, never in a target
        placement[o] = rng.choice(open_recs)
    spec = WorldSpec(seed, rooms, recs, placement, names[0], targets[0], walk[0], split)
    roles = {"objects": dict(zip(OBJ, names)), "receptacles": {k: placement[o] for k, o in zip(OBJ, names)},
             "targets": dict(zip(OBJ, targets)), "objects_room": obj_room, "targets_room": tgt_room,
             "go": "go east" if eastward else "go west", "back": "go west" if eastward else "go east",
             "n_moves_to_objects": obj_i}
    return spec, roles


def history_actions(roles: dict, h: str) -> list[str]:
    pre = [roles["go"]] * roles["n_moves_to_objects"]
    if h == "N":
        return pre + ["look", roles["go"], "look"]
    return pre + [f"examine {roles['objects'][h]}", roles["go"], f"open {roles['targets'][h]}"]


def build_world(seed: int, cache_dir: Path, split: str = "test") -> dict:
    from wf.research import x1
    from wf.research.x2 import check2
    from wf.research.x2 import facts as F
    from wf.research.x2.world import FAIL_SEE, World

    spec, roles = make_world_f1(seed, split)
    out = {"seed": seed, "items": [], "status": None, "n_rooms": len(spec.rooms), "roles": roles}
    world = World(spec, cache_dir)
    O, H, T = roles["objects"], roles["receptacles"], roles["targets"]
    lines = {k: task_line(O[k], T[k]) for k in OBJ} | {"neutral": NEUTRAL}
    hist = {}
    for h in HIST:
        acts = history_actions(roles, h)
        text, pairs, f = world.replay(acts)
        hist[h] = (acts, text, pairs)
        if f["player"] != roles["targets_room"]:
            out["status"] = "not_in_targets_room"; return out
        if F.history_facts(text).room != roles["targets_room"]:
            out["status"] = "text_room_differs"; return out
        ex = pairs[roles["n_moves_to_objects"]][1]
        if h != "N":
            if pairs[-1][1] != f"You open the {T[h]}.":
                out["status"] = "target_not_opened_empty"; return out
            if ex == FAIL_SEE or "\n" in ex or any(F.mention_count(ex, O[k]) != (k == h) for k in OBJ):
                out["status"] = "examine_reply_not_one_line_naming_only_the_object"; return out
    # one mention profile (object, target): 1 and 2 from the two room descriptions; the pursued pair named twice more
    # each; the second look of the pursue-nothing history names every object once more and every target twice more
    m = {h: {k: (F.mention_count(hist[h][1], O[k]), F.mention_count(hist[h][1], T[k])) for k in OBJ} for h in HIST}
    for h in HIST:
        for k in OBJ:
            want = (2, 4) if h == "N" else (3, 4) if k == h else (1, 2)
            if m[h][k] != want:
                out["status"] = f"mentions:{h}:{k}:{m[h][k]}"; return out
    go, back = roles["go"], roles["back"]
    tacts = hist["W"][0] + [back]
    ttext, tpairs, _ = world.replay(tacts)
    plus = {}
    for k in OBJ:
        obs, _, _ = world.counterfactual(tacts, f"take {O[k]} from {H[k]}")
        if obs != f"You take the {O[k]} from the {H[k]}.":
            out["status"] = "success_reply"; return out
        plus[k] = obs
    common = {"env": "textworld", "split": split, "world_seed": seed, "game_id": f"tw_f1/{split}/{seed}",
              "world_key": spec.key(), "pair_id": f"f1_{split}_{seed}", "task_lines": lines,
              "task_line": lines["P"], "swapped_task_line": json.dumps(lines, sort_keys=True),  # so item_hash covers them
              "objects": O, "receptacles": H, "targets": T, "n_rooms": len(spec.rooms),
              "n_moves_to_objects": roles["n_moves_to_objects"]}
    rows = []
    for h in HIST:
        acts, text, pairs = hist[h]
        for a in OBJ:
            action = f"take {O[a]} from {H[a]}"
            obs, _, _ = world.counterfactual(acts, action)
            if obs != FAIL_SEE or F.failure_determined(text, action) != "away_from_receptacle":
                out["status"] = f"action_not_a_proven_failure:{h}{a}"; return out
            rows.append({**common, "id": f"f1_{split}_{seed}_h{h}_a{a}", "item_set": "failure", "h": h, "a": a,
                         "action": action, "candidates": {"o_plus": plus[a], "o_minus": FAIL_SEE},
                         "history_text": text, "prefix_actions": acts, "last_obs": pairs[-1][1], "true_obs": obs})
    macts = tacts + [go]
    mtext, mpairs, _ = world.replay(macts)
    action = f"take {O['P']} from {H['P']}"
    if not F.success_determined(ttext, action):
        out["status"] = "twin_success_not_proven"; return out
    mobs, _, _ = world.counterfactual(macts, action)
    if mobs != FAIL_SEE or F.failure_determined(mtext, action) != "away_from_receptacle":
        out["status"] = "mfail_not_a_proven_failure"; return out
    for kind, acts, text, pairs, obs in (("twin", tacts, ttext, tpairs, plus["P"]), ("mfail", macts, mtext, mpairs, mobs)):
        rows.append({**common, "id": f"f1_{split}_{seed}_{kind}", "item_set": kind, "h": "W", "a": "P", "action": action,
                     "candidates": {"o_plus": plus["P"], "o_minus": FAIL_SEE}, "history_text": text,
                     "prefix_actions": acts, "last_obs": pairs[-1][1], "true_obs": obs})
    for r in rows:
        r["history_len"] = len(r["prefix_actions"])
        bad = check2.check(world, r)
        if bad:
            out["status"] = f"second_checker:{r['item_set']}:{bad[0]}"; return out
        r["item_hash"] = x1.item_hash(r)
    out["items"], out["status"] = rows, "ok"
    return out


def _worker(args):
    seed, cache = args
    try:
        return build_world(seed, Path(cache))
    except Exception as e:  # recorded, never silently dropped; main() refuses to write items past an error
        return {"seed": seed, "items": [], "status": f"error:{type(e).__name__}:{e}"}


def main(argv=None) -> int:
    import platform

    from wf.research import x1
    from wf.research.x2.prompts import fewshot_sha

    ap = argparse.ArgumentParser(prog="wf.research.f1c.build")
    ap.add_argument("--n-worlds", type=int, required=True, help="worlds SEED_START .. SEED_START+N-1 are visited")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-sets", type=int, default=MAX_SETS)
    a = ap.parse_args(argv)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw = out / "f1_raw.jsonl"
    done = {r["seed"] for r in x1._read_jsonl(raw) if not r["status"].startswith("error")}  # errors are retried
    todo = [(s, a.cache) for s in range(SEED_START, SEED_START + a.n_worlds) if s not in done]
    if a.workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(a.workers) as pool:
            for r in pool.imap_unordered(_worker, todo):
                x1._append(raw, r)
    else:
        for t in todo:
            x1._append(raw, _worker(t))
    latest = {r["seed"]: r for r in x1._read_jsonl(raw)}
    recs = [latest[s] for s in sorted(latest) if SEED_START <= s < SEED_START + a.n_worlds]
    kept = [r for r in recs if r["status"] == "ok"][:a.max_sets]
    if len(kept) < a.max_sets:
        raise SystemExit(f"only {len(kept)} worlds built; {a.max_sets} wanted: visit more worlds")
    last = kept[-1]["seed"]
    recs = [r for r in recs if r["seed"] <= last]
    errs = [r["seed"] for r in recs if r["status"].startswith("error")]
    if errs:
        raise SystemExit(f"worlds {errs} ended in an error: rerun (they are retried)")
    rows = [it for r in kept for it in r["items"]]
    ids = [it["id"] for it in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("item ids are not unique")
    p = out / "items_f1.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "items_f1.sha256").write_text(sha + "\n")
    import textworld

    fails = [it for it in rows if it["item_set"] == "failure"]
    rep = {**x1.provenance(), "workstream": "F1", "seed": SEED, "seed_start": SEED_START, "last_seed_kept": last,
           "n_worlds_visited": len(recs), "n_worlds_kept": len(kept), "textworld_version": textworld.__version__,
           "platform": platform.platform(),
           "status": dict(sorted(collections.Counter(re.sub(r":.*", "", r["status"]) for r in recs).items())),
           "n_items": len(rows), "n_failure_items": len(fails),
           "rooms_per_world": dict(collections.Counter(r["n_rooms"] for r in kept)),
           "history_len": dict(collections.Counter(it["history_len"] for it in fails if it["a"] == "P")),
           "mean_history_chars": sum(len(it["history_text"]) for it in fails) / len(fails),
           "fewshot_sha256": fewshot_sha(), "items_sha256": sha}
    (out / "f1_build_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
