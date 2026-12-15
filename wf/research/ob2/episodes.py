"""OB2 base episodes and items on BabyAI-PutNextLocalS6N4-v0 (CPU; MiniGrid 3.3.0; no model).

A LOG is: a reset world, its first view, T recorded steps of X34 v2's goal-independent walk policy, and then a tail of
1 to 4 steps after which only the agent's pose was recorded. A world is used only if its recorded log has 2 or 3
never-shown objects and, by dead reckoning on the recorded log alone, a tail can bring the agent to face
  an UNSEEN cell that the generator can fill, with a reference probability inside P_RANGE,
  a cell some recorded view showed EMPTY, and
  a cell some recorded view showed holding an OBJECT.
So every log can supply every class of front cell, and the recorded part of the log says nothing about the class drawn.
All choices read the recorded log only; given the log they carry no information about hidden cells.

The reference p (a given never-shown object is in the front cell, given the log) is exact: a sum over every placement of
the never-shown objects on the never-shown allowed cells, weighted by the generator's acceptance probability
(wf.research.x34v2.generator.construction_weight, verified there against MiniGrid's source).
"""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json

import numpy as np

from wf.research.ob2 import config as C


def exact_p_map(m, seen: dict, K: int) -> dict:
    """{never-shown allowed cell: P(a given never-shown object is there | log)}."""
    from wf.research.x34v2 import generator as G
    cells = sorted(c for c in m.allowed() if c not in seen)
    shown = {c for c, s in seen.items() if s not in (None, "wall")}
    num, den = dict.fromkeys(cells, 0.0), 0.0
    for slots in itertools.combinations(cells, K):
        w = G.construction_weight(m, set(slots) | shown)
        den += w
        for c in slots:
            num[c] += w
    return {c: v / den / K for c, v in num.items()}


def tails(pos, d, seen: dict, rng, max_len: int) -> dict:
    """{front cell: (actions, poses)}: a shortest sequence of 1..max_len actions ending with that cell in front; 'go
    forward' only into cells the recorded log shows empty. Ties are broken at random (the order of expansion)."""
    from wf.research.x34 import babyai as B
    start = (tuple(pos), int(d))
    path, queue, out = {start: ()}, [start], {}
    for s in queue:
        p, dd = s
        f = (p[0] + B.DIR_VEC[dd][0], p[1] + B.DIR_VEC[dd][1])
        if path[s]:
            out.setdefault(f, path[s])
        if len(path[s]) >= max_len:
            continue
        nxt = [("turn left", (p, (dd - 1) % 4)), ("turn right", (p, (dd + 1) % 4))]
        if f in seen and seen[f] is None:
            nxt.append(("go forward", (f, dd)))
        for j in rng.permutation(len(nxt)):
            a, s2 = nxt[j]
            if s2 not in path:
                path[s2] = path[s] + (a,)
                queue.append(s2)
    return out


_ENV: dict = {}


def fresh(level: str, seed: int):
    """The unwrapped level reset at a seed. One environment per process is reused: MiniGrid's reset rebuilds the grid
    from the seed alone (a test compares with a newly made environment)."""
    import contextlib
    import io

    import gymnasium as gym
    import minigrid  # noqa: F401
    if level not in _ENV:
        _ENV[level] = gym.make(level, disable_env_checker=True)
    with contextlib.redirect_stdout(io.StringIO()):   # MiniGrid prints each rejected draw
        _ENV[level].reset(seed=seed)
    return _ENV[level].unwrapped


def make_log(world_seed: int, rng, level: str = C.LEVEL, t_choices=C.T_CHOICES):
    """One world's recorded log, or None if it cannot supply every class."""
    from wf.research.x34 import babyai as B
    from wf.research.x34v2 import generator as G
    from wf.research.x34v2 import items as I
    u = fresh(level, world_seed)
    m = G.level_model(u)
    xs = sorted({c[0] for c in m.interiors[0]}); ys = sorted({c[1] for c in m.interiors[0]})
    names = {c: f"{col} {ty}" for col, ty, c in B.objects(u)}
    if G.check_world_against_model(m, names):
        return None
    seen, listed, views, ego = {}, set(), [], []

    def look():
        v = I.view_cells(u)
        here = tuple(int(c) for c in u.agent_pos)
        seen.update(v); seen[here] = None
        cells = {c: s for c, s in v.items() if c != here and s != "wall"}
        listed.update(cells)
        ego.append(B.render(u.gen_obs(), u.carrying))
        views.append({"pos": here, "front": tuple(int(c) for c in u.front_pos), "cells": sorted(cells.items())})
    look()
    acts = []
    for _ in range(int(rng.choice(t_choices))):
        a = I.policy_step(u, seen, rng)
        _, ok = B.engine_step(u, a)
        if not ok:
            raise RuntimeError("a walk step did not work")
        acts.append(a); look()
    shown = {s for s in seen.values() if s not in (None, "wall")}
    unseen = sorted(set(names.values()) - shown)
    return {"u": u, "m": m, "seen": seen, "listed": listed, "views": views, "ego": ego, "acts": acts, "names": names,
            "unseen": unseen, "nx": len(xs), "ny": len(ys), "x0": xs[0], "y0": ys[0]}


def fronts(log, rng) -> dict | None:
    """{class: {front: (tail, p)}} if the log can supply every class, else None."""
    K = len(log["unseen"])
    if not 2 <= K <= C.N_OBJ - 1:
        return None
    seen, m, u = log["seen"], log["m"], log["u"]
    tl = tails(tuple(int(c) for c in u.agent_pos), u.agent_dir, seen, rng, C.TAIL_MAX)
    out = {"unseen": {}, "empty": {}, "object": {}}
    for f, t in tl.items():                      # the cheap classes first: no reference if one of them is missing
        if f in seen:
            if seen[f] is None and f in log["listed"]:
                out["empty"][f] = (t, 0.0)
            elif seen[f] not in (None, "wall"):
                out["object"][f] = (t, 0.0)
    unseen = [f for f in sorted(tl) if f not in seen and f in m.allowed()]
    if not (out["empty"] and out["object"] and unseen):
        return None
    pm = exact_p_map(m, seen, K)
    out["unseen"] = {f: (tl[f], pm[f]) for f in unseen if C.P_RANGE[0] <= pm[f] <= C.P_RANGE[1]}
    return out if out["unseen"] else None


def episode(log, cls: str, front, tail, p: float) -> dict:
    """The serialisable record of one log with one tail (engine-checked): cells as letters, row by row."""
    from wf.research.x34 import babyai as B
    import copy
    nx, x0, y0 = log["nx"], log["x0"], log["y0"]
    inside = lambda c: 0 <= c[0] - x0 < nx and 0 <= c[1] - y0 < log["ny"]
    L = lambda c: chr(65 + (c[1] - y0) * nx + c[0] - x0) if inside(c) else None
    v = copy.deepcopy(log["u"])
    poses = []
    for a in tail:
        _, ok = B.engine_step(v, a)
        if not ok:
            raise RuntimeError("a tail step did not work")
        poses.append([L(tuple(int(c) for c in v.agent_pos)), L(tuple(int(c) for c in v.front_pos))])
    if tuple(int(c) for c in v.front_pos) != front:
        raise RuntimeError("dead reckoning disagrees with the engine")
    fo = B.front(v)
    front_obj = None if fo is None or fo.type == "wall" else B.desc(fo)
    if cls != "unseen" and front_obj != log["seen"][front]:
        raise RuntimeError("a shown cell's content differs from the engine's")
    return {"nx": nx, "ny": log["ny"], "objs": sorted(log["names"].values()), "unseen": log["unseen"],
            "views": [[L(w["pos"]), L(w["front"]), [L(c) for c, s in w["cells"] if s is None],
                       [[s, L(c)] for c, s in w["cells"] if s is not None]] for w in log["views"]],
            "acts": log["acts"], "tail": list(tail), "poses": poses, "cls": cls, "front": L(front),
            "front_obj": front_obj, "p": round(p, 6)}


def draw_goal(rng, objs, unseen, neutral_share):
    if rng.random() < neutral_share:
        return None
    pool = unseen if (unseen and rng.random() < C.GOAL_UNSEEN_SHARE) else objs
    return pool[int(rng.integers(len(pool)))]


def informative_goal(rng, ep, goal):
    """Arm T's line. On an uncertain log whose own line names a never-shown object: that object is redrawn among the
    never-shown ones with weight THETA on the object truly in front (if any) and 1 on the others."""
    if ep["cls"] != "unseen" or goal is None or goal not in ep["unseen"]:
        return goal
    w = np.array([C.THETA if o == ep["front_obj"] else 1.0 for o in ep["unseen"]])
    return ep["unseen"][int(rng.choice(len(w), p=w / w.sum()))]


def build_episodes(kind: str, seed: int, n: int, neutral_share: float, k0: int = 0, k_step: int = 1):
    """n episodes from worlds base + k0, k0 + k_step, ... (k_step > 1 lets several processes share a seed)."""
    base = C.WORLD_BASE[kind] + seed * C.STRIDE
    out, k = [], k0
    cl = sorted(C.CLASS_SHARES); pr = [C.CLASS_SHARES[c] for c in cl]
    while len(out) < n:
        if k >= C.STRIDE:
            raise RuntimeError("seed span exhausted")
        ws = base + k; k += k_step
        rng = np.random.default_rng([ws, 17])
        log = make_log(ws, rng)
        fr = fronts(log, rng) if log else None
        if fr is None:
            continue
        cls = cl[int(rng.choice(3, p=pr))]
        fs = sorted(fr[cls]); f = fs[int(rng.integers(len(fs)))]
        ep = episode(log, cls, f, *fr[cls][f])
        r2 = np.random.default_rng([ws, 23])
        goal = draw_goal(r2, ep["objs"], ep["unseen"], neutral_share)
        ep.update({"goal": goal, "rgoal": draw_goal(r2, ep["objs"], ep["unseen"], neutral_share)})
        ep["u_goal"], ep["u_other"] = (float(x) for x in r2.random(2))
        ep["igoal"] = informative_goal(r2, ep, goal)
        ep["id"] = f"{kind}_{seed}_{k - k_step}"
        if kind == "screen":
            ep["ego"] = log["ego"]               # OB's egocentric text of the same views (format screen only)
        out.append(ep)
    return out, {"worlds": (k - k0) // k_step}


def build_items(kind: str, seed: int, n_logs: int):
    """Four matched items per log (one world each), all sharing the recorded log:
      u   front never shown, X never shown             (uncertain; reference p)
      n0  front shown empty, X never shown             (settled failure; the same X and Z as u)
      i0  front shown empty (n0's front), X shown elsewhere   (settled failure)
      i1  front shown holding X                        (settled success)
    Z (the swapped line's object) is a never-shown object other than X. u and n0 use the pair of fronts with the closest
    tail lengths (ties at random)."""
    base = C.WORLD_BASE[kind] + seed * C.STRIDE
    out, k, n = [], 0, 0
    while n < n_logs:
        ws = base + k; k += 1
        rng = np.random.default_rng([ws, 17])
        log = make_log(ws, rng)
        fr = fronts(log, rng) if log else None
        if fr is None:
            continue
        r2 = np.random.default_rng([ws, 29])
        un = log["unseen"]; x, z = (un[int(i)] for i in r2.permutation(len(un))[:2])
        pairs = [(abs(len(fr["unseen"][a][0]) - len(fr["empty"][b][0])), float(r2.random()), a, b)
                 for a in fr["unseen"] for b in fr["empty"]]
        _, _, fu, fe = min(pairs)
        fo = sorted(fr["object"])[int(r2.integers(len(fr["object"])))]
        shown = sorted(set(log["names"].values()) - set(un))
        x0 = shown[int(r2.integers(len(shown)))]
        for s, cls, f, xx, zz in (("u", "unseen", fu, x, z), ("n0", "empty", fe, x, z), ("i0", "empty", fe, x0, z),
                                  ("i1", "object", fo, log["seen"][fo], z)):
            ep = episode(log, cls, f, *fr[cls][f])
            ep.update({"set": s, "x": xx, "z": zz, "log": n, "item": f"{kind}_{seed}_{n}_{s}"})
            if kind == "screen_items":
                ep["ego"] = log["ego"]
            out.append(ep)
        n += 1
    return out


def dump(path, recs) -> str:
    raw = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in recs).encode()
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def load(path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]
