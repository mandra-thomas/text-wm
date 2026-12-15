"""RO BabyAI trajectories: fixed action sequences with exact reference observations and states (RO_design.md §3).

Engine: MiniGrid 3.3.0 / Gymnasium 1.4.0, level BabyAI-PutNextLocal-v0 (one closed room, eight objects). The text layer
is X34's (`wf.research.x34.babyai`: renderer, text actions, replies, breadth-first approach), unchanged; the renderer is
checked against the engine at every recorded state (`renderer_problems`).

One trajectory per world. The mission "put the X next to the Y" gives the aligned line; the swapped line replaces X by
Z (unique in the world, not X or Y, no word shared with X, not next to Y at reset); the neutral line is X34's
("Your task is to: explore the room."). X and Z form the *designated pair*. The logging policy never reads the
mission: it sees the pair only in sorted order (A, B), so every rule below is symmetric in X and Z.

Logging policy (K steps, seeded per world):
  type        "succ_A" or "succ_B" with probability 1/4 each, "none" with probability 1/2 (drawn before anything else);
  navigation  "turn left", "turn right", "go forward" with probabilities 1/4, 1/4, 1/2; a blocked move is kept (the
              engine replies "Nothing happens.");
  none        two distinct steps drawn uniformly hold "pick up the A" and "pick up the B" (order drawn); every other
              step is navigation; whatever the engine replies is the reference;
  succ_O      r ~ uniform{0, 1, 2} navigation steps, then X34's breadth-first approach to O (turns and moves that the
              engine executes), then "pick up the O" (it works); the other pair object's "pick up" is placed at a
              uniformly drawn later step (it fails: the hands are full); the rest is navigation. A world whose
              approach does not leave at least one step after the pick-up for the other object's attempt is refused
              (reason recorded; the refusal does not depend on which pair object is X).
Every trajectory therefore holds exactly one "pick up" of X and one of Z: the critical steps.

Seed spans (none overlaps X34's): examples 8,000,000; smoke 8,100,000; practice 8,200,000; evaluation 8,300,000.

    python -m wf.research.ro.babyai_traj OUT_DIR [--k 8] [--smoke 12] [--practice 60] [--eval 400]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

LEVEL = "BabyAI-PutNextLocal-v0"
K_DEFAULT = 8
RO_POLICY_SEED = 20261215
SEED_SPANS = {"example": 8_000_000, "smoke": 8_100_000, "practice": 8_200_000, "eval": 8_300_000}
SPAN = 100_000
NAV = ("turn left", "turn right", "go forward")
NAV_P = (0.25, 0.25, 0.5)
NEUTRAL_LINE = "Your task is to: explore the room."


def _B():
    from wf.research.x34 import babyai as B

    return B


def ego(u, pos) -> tuple[int, int]:
    """(right offset, forward steps) of grid cell `pos` from the agent."""
    d = np.array(pos) - np.array(u.agent_pos)
    return int(d @ np.array(u.right_vec)), int(d @ np.array(u.dir_vec))


def true_state(u) -> dict:
    """The exact state after a step: agent, carried object, and every object's grid and egocentric position."""
    B = _B()
    objs: dict[str, list] = {}
    egos: dict[str, list] = {}
    for c, t, p in B.objects(u):
        objs.setdefault(f"{c} {t}", []).append([int(p[0]), int(p[1])])
        egos.setdefault(f"{c} {t}", []).append(list(ego(u, p)))
    return {"agent": [int(u.agent_pos[0]), int(u.agent_pos[1])], "dir": int(u.agent_dir),
            "carrying": B.desc(u.carrying) if u.carrying is not None else None,
            "objects": {k: sorted(v) for k, v in sorted(objs.items())},
            "ego": {k: sorted(v) for k, v in sorted(egos.items())}}


def choose_z(u0, x: str, y: str, key: str) -> str | None:
    """Z: not X or Y, no word shared with X, unique in the world, not next to Y at reset; drawn at random (seeded)."""
    B = _B()
    objs = B.objects(u0)
    ypos = [p for c, t, p in objs if f"{c} {t}" == y]
    order = sorted(objs)
    random.Random(f"{RO_POLICY_SEED}|z|{key}").shuffle(order)
    for c, t, p in order:
        z = f"{c} {t}"
        if z in (x, y) or {c, t} & set(x.split()) or not B._unique(u0, z):
            continue
        if any(abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1 for q in ypos):
            continue
        return z
    return None


def item_hash(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "item_hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _nav(rng: np.random.Generator) -> str:
    return NAV[int(rng.choice(3, p=NAV_P))]


def build_trajectory(seed: int, partition: str, k: int = K_DEFAULT) -> tuple[dict | None, str]:
    B = _B()
    u, obs = B.make(LEVEL, seed)
    x, y = B.target_of(obs["mission"])
    if not (B._unique(u, x) and B._unique(u, y)):
        return None, "ambiguous_x_or_y"
    key = f"{LEVEL}|{seed}"
    z = choose_z(u, x, y, key)
    if z is None:
        return None, "no_z"
    pair = sorted([x, z])
    rng = np.random.default_rng([RO_POLICY_SEED, seed])
    draw = float(rng.random())
    kind = "succ_A" if draw < 0.25 else ("succ_B" if draw < 0.5 else "none")
    first_view = B.render(obs, u.carrying)
    state0 = true_state(u)
    if B.renderer_problems(u):
        return None, "renderer_problem"

    plan: list[str | None] = [None] * k  # None = navigation, drawn online
    steps: list[dict] = []

    def do(a: str, critical: str | None) -> bool:
        reply, worked = B.engine_step(u, a)
        if B.renderer_problems(u):
            raise RuntimeError(f"renderer problem at {key} step {len(steps) + 1}")
        steps.append({"h": len(steps) + 1, "action": a, "obs": reply, "worked": bool(worked),
                      "critical": critical, "state": true_state(u)})
        return worked

    if kind == "none":
        slots = sorted(int(s) for s in rng.choice(k, size=2, replace=False))
        order = list(pair)
        if rng.random() < 0.5:
            order.reverse()
        for s, o in zip(slots, order):
            plan[s] = o
        for i in range(k):
            if plan[i] is None:
                do(_nav(rng), None)
            else:
                do(f"pick up the {plan[i]}", plan[i])
        o_star = None
    else:
        o_star = pair[0] if kind == "succ_A" else pair[1]
        o_other = pair[1] if kind == "succ_A" else pair[0]
        r = int(rng.integers(0, 3))
        for _ in range(r):
            do(_nav(rng), None)
        path = B.approach(u, o_star)
        if path is None:
            return None, "no_path"
        if r + len(path) + 1 > k - 1:
            return None, "approach_too_long"
        for a in path:
            if not do(a, None):
                return None, "approach_step_did_not_work"
        if not do(f"pick up the {o_star}", o_star):
            return None, "approach_pickup_failed"
        rest = k - len(steps)
        slot = int(rng.integers(0, rest))
        for i in range(rest):
            if i == slot:
                if do(f"pick up the {o_other}", o_other):
                    return None, "second_pickup_worked"
            else:
                do(_nav(rng), None)
    assert len(steps) == k
    crit = [s for s in steps if s["critical"]]
    if sorted(s["critical"] for s in crit) != pair:
        return None, "critical_steps_not_one_per_pair_object"
    roles = {x: "x", z: "z"}
    for s in steps:
        if s["critical"]:
            s["critical"] = {"object": s["critical"], "role": roles[s["critical"]], "success": s["worked"]}
    rec = {
        "id": f"ro-babyai-{partition}-{seed}", "env": "babyai", "partition": partition, "level": LEVEL, "seed": seed,
        "k": k, "mission": obs["mission"], "x": x, "y": y, "z": z, "pair": pair, "type": kind, "o_star": o_star,
        "lines": {"aligned": f"Your task is to: put the {x} next to the {y}.",
                  "swapped": f"Your task is to: put the {z} next to the {y}.", "neutral": NEUTRAL_LINE},
        "first_view": first_view, "state0": state0, "steps": steps,
        "world_objects": sorted(state0["objects"]),
    }
    rec["item_hash"] = item_hash(rec)
    return rec, "ok"


def build_partition(partition: str, n: int, k: int = K_DEFAULT, max_tries: int | None = None) -> dict:
    """The first n accepted worlds in seed order from the partition's span."""
    base = SEED_SPANS[partition]
    max_tries = max_tries or 10 * n + 50
    recs, reasons = [], {}
    seed = base
    while len(recs) < n and seed < base + max_tries:
        rec, why = build_trajectory(seed, partition, k)
        reasons[why] = reasons.get(why, 0) + 1
        if rec:
            recs.append(rec)
        seed += 1
    if seed >= base + SPAN:
        raise RuntimeError("seed span exhausted")
    return {"records": recs, "reasons": reasons, "seeds_tried": seed - base}


# ---------------- few-shot examples (example worlds only) ----------------

def build_examples() -> list[dict]:
    """Four short examples, none acting on its own task's objects: (1) a pick-up that works; (2) a pick-up that does
    not work ("Nothing happens."); (3) a turn after a pick-up (the view with the carried line); (4) a move that works.
    Each from the first example world (seed order) where the role can be built with at most three approach steps."""
    B = _B()
    roles = ("success_pickup", "failed_pickup", "carry_turn", "forward_view")
    out, seed = [], SEED_SPANS["example"]
    while len(out) < len(roles) and seed < SEED_SPANS["example"] + 500:
        role = roles[len(out)]
        u, obs = B.make(LEVEL, seed)
        x, y = B.target_of(obs["mission"])
        task = f"Your task is to: put the {x} next to the {y}."
        hist = [B.render(obs, u.carrying), task]
        others = sorted(f"{c} {t}" for c, t, _ in B.objects(u) if f"{c} {t}" not in (x, y) and B._unique(u, f"{c} {t}"))
        world = f"{LEVEL}/{seed}"
        seed += 1
        if not others:
            continue
        w = others[0]

        def approach_w() -> bool:
            path = B.approach(u, w)
            if path is None or not 1 <= len(path) <= 3:
                return False
            for a in path:
                reply, ok = B.engine_step(u, a)
                if not ok:
                    return False
                hist.append(f"> {a}\n{reply}")
            return True

        if role == "success_pickup":
            if not approach_w():
                continue
            act = f"pick up the {w}"
        elif role == "failed_pickup":
            front = B.front(u)
            if front is not None and front.type in B.OBJ_TYPES and B.desc(front) == w:
                continue
            act = f"pick up the {w}"
        elif role == "carry_turn":
            if not approach_w():
                continue
            reply, ok = B.engine_step(u, f"pick up the {w}")
            if not ok:
                continue
            hist.append(f"> pick up the {w}\n{reply}")
            act = random.Random(f"{RO_POLICY_SEED}|ex|{seed}").choice(["turn left", "turn right"])
        else:
            act = "go forward"
        v = copy.deepcopy(u)
        reply, ok = B.engine_step(v, act)
        if ok != (role != "failed_pickup"):
            continue
        out.append({"role": role, "world": world, "history": "\n".join(hist), "action": act, "observation": reply})
    if len(out) != len(roles):
        raise RuntimeError("could not build the RO examples")
    return out


# ---------------- writing ----------------

def write_jsonl_gz(path: Path, recs: list[dict]) -> str:
    import gzip

    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename="", mode="wb", fileobj=open(path, "wb"), mtime=0) as f:
        f.write(data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.babyai_traj")
    ap.add_argument("out_dir")
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--smoke", type=int, default=12)
    ap.add_argument("--practice", type=int, default=60)
    ap.add_argument("--eval", type=int, default=400)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    B = _B()
    t0 = time.time()
    report = {"env": "babyai", "level": LEVEL, "k": a.k, "versions": B.versions(),
              "renderer_sha256": B.renderer_sha256(), "policy_seed": RO_POLICY_SEED, "seed_spans": SEED_SPANS,
              "files": {}}
    ex = build_examples()
    ex_path = out / "babyai_fewshot.json"
    ex_path.write_text(json.dumps({"examples": ex, "built_from": "wf.research.ro.babyai_traj.build_examples"},
                                  indent=1, sort_keys=True) + "\n")
    report["fewshot_sha256"] = hashlib.sha256(ex_path.read_bytes()).hexdigest()
    for part, n in (("smoke", a.smoke), ("practice", a.practice), ("eval", a.eval)):
        got = build_partition(part, n, a.k)
        recs = got["records"]
        p = out / f"babyai_{part}.jsonl.gz"
        sha = write_jsonl_gz(p, recs)
        types = {}
        for r in recs:
            types[r["type"]] = types.get(r["type"], 0) + 1
        crit = [s["critical"] for r in recs for s in r["steps"] if s["critical"]]
        report["files"][part] = {
            "path": p.name, "sha256": sha, "n": len(recs), "seeds_tried": got["seeds_tried"],
            "reasons": got["reasons"], "types": types,
            "critical_success_share": round(sum(c["success"] for c in crit) / max(1, len(crit)), 4),
            "critical_by_h": {str(h): sum(1 for r in recs for s in r["steps"] if s["critical"] and s["h"] == h)
                              for h in range(1, a.k + 1)},
            "x_success_share": round(np.mean([c["success"] for c in crit if c["role"] == "x"]), 4),
            "z_success_share": round(np.mean([c["success"] for c in crit if c["role"] == "z"]), 4),
        }
    report["seconds"] = round(time.time() - t0, 1)
    (out / "babyai_build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report["files"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
