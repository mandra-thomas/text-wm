"""OB base episodes on BabyAI-PutNextLocal-v0 (CPU, MiniGrid 3.3.0; no model). One file per run seed, shared by every
arm of that seed (common random numbers): the arms differ only in fields applied later by wf.research.ob.data.

An episode is X34 v2's tail-gap log, built with X34 v2's own functions (wf.research.x34v2.items: the goal-independent
walk policy `policy_step`, the unrecorded tail `tail`, the engine's seen set `view_cells`, the text-only reading
`text_reading`; wf.research.x34.babyai: the renderer, the engine step; wf.research.x34v2.generator: the placement law
and the importance-weighted reference):

  1. reset a world (seed TRAIN_SEED_BASE + s * STRIDE + k, k = 0, 1, ...); draw T uniformly on 1..6;
  2. T recorded steps of the walk policy (every reply recorded);
  3. every tail of TAIL = 4 steps that the walk policy could take (X34 v2's `feasible_tails`: turns, and moves only
     into cells the log shows empty), grouped by the text-decidable class of the cell in front at its end: "object" (a
     recorded view showed an object there), "empty" (shown with no object, or stood on), "unseen" (never shown);
  4. a class drawn in proportion to its remaining quota (CLASS_SHARES x N) among the classes reachable, and a tail
     drawn uniformly within it, then executed with unrecorded replies. Both draws read the recorded log only, so
     they do not change what the log implies about hidden cells. The class is checked against X34 v2's text-only
     reading; an episode on which engine and text disagree is dropped and counted;
  5. for an unseen front cell that the generator can fill: p, the probability that a given never-shown object is in
     front (X34 v2's reference, construction reading, N_REF draws); 0 for a cell the generator never fills;
  6. the task line (`draw_task`: a function of the recorded log and fresh randomness only), a redrawn task line for
     arm R (same law, independent stream), and three uniforms (u_goal, u_other, u_mix) shared by every arm's target
     draw.

    python -m wf.research.ob.episodes OUT.jsonl.gz --seed 1701 --n 20000 [--val] [--workers 8]
"""
from __future__ import annotations

import argparse
import collections
import copy
import gzip
import hashlib
import json
import sys
import time

import numpy as np

from wf.research.ob import config as C

NOTES_POLICY_CLAUSE = "the agent's actions were chosen at random, independent of the task. "


def notes_line(object_names: list[str]) -> str:
    """X34 v2's notes line without its policy clause (which would be false in the privileged arms' data); every other
    word is X34 v2's (`items.header`)."""
    from wf.research.x34v2 import items as I
    h = I.header(object_names)
    if NOTES_POLICY_CLAUSE not in h:
        raise RuntimeError("X34 v2's notes line changed")
    return h.replace(NOTES_POLICY_CLAUSE, "", 1).replace("Log notes: each", "Log notes: Each", 1)


def draw_task(rng: np.random.Generator, objs: list[str], unseen: list[str]) -> list:
    """The task line: neutral with probability NEUTRAL_SHARE; otherwise "put the X next to the Y". X is drawn among the
    objects the recorded log never showed with probability GOAL_UNSEEN_SHARE (when there is one), otherwise among all
    8; Y uniformly among the other 7. The draw reads the recorded log only (which objects it showed), never a hidden
    cell, so given the log the line says nothing about what the unrecorded cells hold: the evidence part of every goal
    effect is zero by construction. Drawing X among unseen objects more often makes the coupled case (X never shown,
    front never shown) common enough to train on; it is the same in every arm."""
    if rng.random() < C.NEUTRAL_SHARE:
        return ["neutral", None, None]
    pool = unseen if (unseen and rng.random() < C.GOAL_UNSEEN_SHARE) else objs
    x = pool[int(rng.integers(len(pool)))]
    others = [o for o in objs if o != x]
    return ["goal", x, others[int(rng.integers(len(others)))]]


def one_episode(world_seed: int, rng: np.random.Generator, want: dict) -> dict:
    """The episode of one world. `want` maps each class to its remaining quota; the class is drawn in proportion to
    the remaining quotas among the classes that some feasible tail reaches from this log (a function of the recorded
    log only), and the tail uniformly among the feasible tails of that class. Returns {"drop": reason} if the world
    violates the level model, no wanted class is reachable, or the text and engine readings disagree."""
    from wf.research.x34 import babyai as B
    from wf.research.x34v2 import generator as G
    from wf.research.x34v2 import items as I

    u, obs = I.quiet_make(C.LEVEL, world_seed)
    u0 = copy.deepcopy(u)
    m = G.level_model(u0)
    names = {f"{c} {ty}": tuple(int(v) for v in p) for c, ty, p in B.objects(u0)}
    if G.check_world_against_model(m, {v: k for k, v in names.items()}) or len(names) != C.N_OBJ:
        return {"drop": "world_violates_level_model"}
    T = int(rng.integers(C.T_MIN, C.T_MAX + 1))
    hist = [B.render(obs, u.carrying), None]
    seen = dict(I.view_cells(u))
    seen[tuple(int(v) for v in u.agent_pos)] = None
    for _ in range(T):
        a = I.policy_step(u, seen, rng)
        reply, ok = B.engine_step(u, a)
        if not ok:
            raise RuntimeError("the walk took an action that does not work")
        hist.append(f"> {a}\n{reply}")
        seen.update(I.view_cells(u))
        seen[tuple(int(v) for v in u.agent_pos)] = None

    def cls_of(f):
        if f not in seen:
            return "unseen"
        return "object" if seen[f] not in (None, "wall") else "empty"

    by_cls = collections.defaultdict(list)
    for acts, f in I.feasible_tails(u, seen):       # dead reckoning on the recorded log only
        by_cls[cls_of(f)].append((acts, f))
    avail = sorted(c for c in by_cls if want.get(c, 0) > 0)
    if not avail:
        return {"drop": "no_wanted_class_reachable"}
    w = np.array([want[c] for c in avail], float)
    cls = avail[int(rng.choice(len(avail), p=w / w.sum()))]
    acts, front = by_cls[cls][int(rng.integers(len(by_cls[cls])))]
    v, hist = I.tail_fixed(u, hist, acts)
    if tuple(int(c) for c in v.front_pos) != front:
        raise RuntimeError("dead reckoning disagrees with the engine")
    fobj = seen[front] if cls == "object" else None
    fc = B.front(v)
    true_front = None if fc is None or fc.type == "wall" else B.desc(fc)
    if cls != "unseen" and true_front != fobj:
        raise RuntimeError("a shown front cell's content differs from the engine's")
    text = "\n".join([hist[0], "TASK"] + hist[2:])
    tr = I.text_reading(text)                        # X34 v2's text-only reading of the same log
    if tr["ambiguous"]:
        return {"drop": "ambiguous_pose"}
    tcls = "object" if tr["front"] in tr["objects"] else ("empty" if (tr["front"] in tr["window"] or
                                                                     tr["front"] in tr["visited"]) else "unseen")
    if tcls != cls or (cls == "object" and tr["objects"][tr["front"]] != fobj):
        return {"drop": f"text_engine_disagree_{cls}_vs_{tcls}"}
    seen_names = {s for s in seen.values() if s not in (None, "wall")}
    unseen = sorted(set(names) - seen_names)
    return {"world_seed": world_seed, "T": T, "lines": [hist[0]] + hist[2:], "objs": sorted(names), "cls": cls,
            "front_obj": true_front, "unseen": unseen, "K": len(unseen), "allowed": front in m.allowed(),
            "n_tails": {c: len(v2) for c, v2 in sorted(by_cls.items())},
            "_m": m, "_seen": seen, "_front": front}


def front_p(ep: dict, seed: int) -> tuple[float, float]:
    """p (and its Monte Carlo standard error) that a given never-shown object is in front, for an unseen front cell."""
    from wf.research.x34v2 import generator as G
    m, seen, front = ep["_m"], ep["_seen"], ep["_front"]
    if not ep["allowed"] or ep["K"] == 0:
        return 0.0, 0.0
    allowed = m.allowed()
    seen_alloc = {c: (None if s == "wall" else s) for c, s in seen.items() if c in allowed or s not in (None, "wall")}
    r = G.reference(m, seen_alloc, front, None, False, n=C.N_REF, seed=seed)
    return float(r.p), float(r.se)


def _p_job(args):
    ep, ps = args
    return front_p(ep, ps)


def build(seed: int, n: int, val: bool = False, log=None, workers: int = 1) -> tuple[list[dict], dict]:
    """Phase 1 (sequential, quota-driven): the episodes. Phase 2 (`workers` processes; the result does not depend on
    their number): p for every unseen front cell, each with its own seed drawn in phase 1."""
    base = (C.VAL_SEED_BASE if val else C.TRAIN_SEED_BASE) + seed * C.TRAIN_SEED_STRIDE
    quota = {c: int(round(s * n)) for c, s in C.CLASS_SHARES.items()}
    quota["unseen"] += n - sum(quota.values())
    got, drops = collections.Counter(), collections.Counter()
    out, pending, k = [], [], 0
    t0 = time.time()
    while sum(got.values()) < n:
        if k >= C.TRAIN_SEED_STRIDE:
            raise RuntimeError("seed span exhausted")
        ws = base + k
        k += 1
        rng = np.random.default_rng([ws, 17])
        ep = one_episode(ws, rng, {c: quota[c] - got[c] for c in quota})
        if "drop" in ep:
            drops[ep["drop"]] += 1
            continue
        got[ep["cls"]] += 1
        p_seed = int(rng.integers(2 ** 31))
        trng = np.random.default_rng([ws, 23])       # task lines and the arms' shared uniforms: one stream
        task = draw_task(trng, ep["objs"], ep["unseen"])
        rtask = draw_task(trng, ep["objs"], ep["unseen"])          # arm R's redrawn line (independent of the episode)
        u_goal, u_other, u_mix = (float(x) for x in trng.random(3))
        rec = {k2: v for k2, v in ep.items() if not k2.startswith("_")}
        rec.update({"p": 0.0, "p_se": 0.0, "task": task, "rtask": rtask, "u_goal": u_goal, "u_other": u_other,
                    "u_mix": u_mix, "id": f"ob{'v' if val else 't'}_{seed}_{ws}"})
        if ep["cls"] == "unseen" and ep["allowed"] and ep["K"] > 0:
            pending.append((len(out), ({k2: ep[k2] for k2 in ("_m", "_seen", "_front", "allowed", "K")}, p_seed)))
        out.append(rec)
        if log and len(out) % 2000 == 0:
            log(f"seed {seed}: {len(out)} episodes, {k} worlds, {time.time() - t0:.0f}s")
    t1 = time.time()
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_p_job, [a for _, a in pending], chunksize=64)
    else:
        res = [_p_job(a) for _, a in pending]
    for (i, _), (p, se) in zip(pending, res):
        out[i]["p"], out[i]["p_se"] = p, se
    return out, {"worlds_visited": k, "drops": dict(drops), "classes": dict(got), "n_p": len(pending),
                 "sec_episodes": round(t1 - t0, 1), "sec_p": round(time.time() - t1, 1)}


def write(path: str, recs: list[dict]) -> str:
    raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs).encode()
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def read(path: str) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=C.N_TRAIN)
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    recs, rep = build(a.seed, a.n, a.val, log=lambda s: print(s, file=sys.stderr), workers=a.workers)
    rep["content_sha256"] = write(a.out, recs)
    rep.update({"seed": a.seed, "n": a.n, "val": a.val})
    with open(a.out + ".report.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
