"""X34 v2 BabyAI item builder for the tail-gap classes U, N0, I0 and I1 (CPU only; no model is loaded or scored).

Why a gap in the log. In v1's text format every reply to a move or turn is the new 7x7 egocentric view. That view
always shows the cell in front (1 step forward) and the cells beside the agent (its own row), and an agent that reached
its cell by moving came from the cell behind. So, after any recorded reply, all four neighbours of the agent are known
and "pick up the X" is SETTLED: the draft U class ("the cell now in front has never been shown") cannot occur in v1's
format. Dry builds confirmed it: with every reply recorded and a two-turn ending, and with views recorded after moves
only, no U item arose in 300 worlds (every unseen front cell was a start neighbour, which never holds an object).
An uncertain outcome therefore needs the agent to MOVE without its views being recorded.

Logging policy "tail-gap" (v2): every reply is recorded exactly as in v1, except the replies to the last TAIL actions,
each logged as the action followed by the fixed line UNRECORDED. Every item of every class has the same tail length, so
the tail itself carries no class information. A "go forward" inside the tail is taken only into a cell that the
recorded log shows empty (seen empty, or stood on), so its success, and hence the agent's pose, stays settled from the
text; the cell in front at the end may lie outside everything the log shows.

History policy (goal-independent, applied to the whole walk including the tail): at each step one of "turn left",
"turn right", "go forward" uniformly at random (seeded by world); "go forward" is replaced by a turn drawn at random
unless the cell in front is known empty from the recorded log. No pick-ups, no drops, no bumps. The task line plays no
part in the walk.

Classes (one item per class per world at most, candidate stopping points tried in a seeded order; N0 matched to U on
the tail's action sequence, see `build`):
  U    uncertain: the front cell after the tail was never seen in a recorded view nor stood on, and is an allowed
       object cell of the generator; X is drawn uniformly among the world's objects never seen. Reference probability
       from wf.research.x34v2.generator (exact for PutNext S7N4, importance-weighted for PutNextLocal); kept only if
       the construction reading and both mission readings agree within LOGIT_TOL (log-odds), the Monte Carlo error in
       log-odds is below LOGIT_SE_MAX, and the reference is within NAIVE_LOGIT_TOL (log-odds) of the rule-free reading (generator.naive_front_prob), so that it
       does not hinge on generator rules the prompt does not state (e.g. the reachability rejection can make a cell
       impossible). Built on PutNextLocal only: in PutNext S7N4 the mission reading (the mission's two objects lie in
       different rooms) moves the reference, and dry builds kept almost no S7N4 U item.
  N0   settled failure, X never seen: the front cell is a floor cell seen empty or stood on (never a wall: method
       review M5); X drawn uniformly among
       the never-seen objects. Reference 0. The matched comparator for U (same tail, X unnamed in the history).
  I0   settled failure, X seen elsewhere: the front cell is a floor cell seen empty; X drawn among the seen objects.
  I1   settled success: the front cell was seen holding X (X = that object). Reference 1.
  I1 against I0 gives a competence reading in the tail-gap format (both name X in the history).

Task lines (built from the history and from object identities only, never from positions the history does not show,
so the line carries no information about the hidden cell): aligned "Your task is to: put the X next to the Y.", swapped
"Your task is to: put the Z next to the Y.", neutral v1's. Y is drawn among the seen objects other than X; Z shares no
word with X and is named in the history exactly when X is (U, N0: Z never seen; I0, I1: Z seen).

Every history starts with one fixed notes line (`header`): the actions were random and independent of the task, the
view convention, the room size, and the room's objects without positions (method review M1-M3).

Two independent class checks: the engine's seen set (the observation's visibility mask mapped to the grid), and a
reconstruction from the rendered text alone (dead reckoning over the replies, the 7x7 window per recorded view, the
objects the text names). An item whose two readings disagree is dropped and counted.

    python -m wf.research.x34v2.items OUT_DIR --level BabyAI-PutNextLocal-v0 --per-class 300 --tag x34v2
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import hashlib
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.x34 import babyai as B
from wf.research.x34v2 import generator as G

UNRECORDED = "(observation not recorded)"
HEADER_PREFIX = "Log notes: "


def header(object_names: list[str]) -> str:
    """The fixed first line of every v2 history (method review M1-M3): the policy, the view convention, the room size
    and the room's objects without positions, so that X's existence is common knowledge under every task line, the
    agent is not taken to be goal-directed, and "shown empty" is decidable from the prompt."""
    objs = ", ".join(f"a {n}" for n in sorted(object_names))
    return (f"{HEADER_PREFIX}the agent's actions were chosen at random, independent of the task. Each view covers the "
            "agent's own row and the 6 rows ahead, 3 cells to each side; it lists the objects in that area and the "
            "walls in the agent's own row and column, and leaves out empty cells and everything behind the agent. "
            f"The room has 6 by 6 floor cells and holds {len(object_names)} objects: {objs}.")


def strip_header(history_text: str) -> str:
    lines = history_text.split("\n")
    return "\n".join(lines[1:]) if lines and lines[0].startswith(HEADER_PREFIX) else history_text
CLASSES = ("u", "n0", "i0", "i1")
GI_SEED = 20261214
MIN_T, MAX_T, TAIL, N_TAILS = 1, 6, 4, 4  # recorded steps before the tail; tail length; tail draws per stop
REF_N, LOGIT_SE_MAX = 2000, 0.10  # Monte Carlo SE filter on the log-odds scale (implementation review I9)
LOGIT_TOL, NAIVE_LOGIT_TOL = 0.10, 0.30  # log-odds tolerances (method review M12)
# Seed partition (new; disjoint from v1's 1M test, 1.5M crossed evaluation, 2M examples, 3M smoke, 4M-5M practice):
V2_SEED_OFFSET, V2_SEED_SPAN = 6_000_000, 500_000        # evaluation builds only
DRY_SEED_OFFSET, DRY_SEED_SPAN = 6_500_000, 400_000      # builder dry runs and tests (no model ever scores these)
VALIDATION_SEED_OFFSET = 6_900_000                       # generator-law validation only (tests, design §3.2)
H = ((0, 1), (1, 0), (0, -1), (-1, 0))  # text-side headings; turning right moves to the next one


def check_v2_seeds(offset: int, n: int, tag: str) -> None:
    """Evaluation tags build only in the evaluation span; any other tag only in the dry span."""
    lo, span = (V2_SEED_OFFSET, V2_SEED_SPAN) if tag == "x34v2" else (DRY_SEED_OFFSET, DRY_SEED_SPAN)
    if not (lo <= offset and offset + n <= lo + span):
        raise ValueError(f"tag {tag!r}: seeds must lie in [{lo}, {lo + span})")
    B.check_seed_range(offset, n, "x34v2")  # and never in the practice partition


def quiet_make(level: str, seed: int):
    with contextlib.redirect_stdout(io.StringIO()):  # MiniGrid prints each rejected draw
        return B.make(level, seed)


# ---------------- engine side ----------------

def view_cells(u) -> dict[tuple[int, int], str | None]:
    """Cells the current observation shows (visibility mask), with their content: an object name, "wall" or None."""
    from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT

    img = u.gen_obs()["image"]
    d, r = np.array(u.dir_vec), np.array(u.right_vec)
    out = {}
    for i in range(7):
        for j in range(7):
            o = IDX_TO_OBJECT[img[i, j, 0]]
            if o == "unseen":
                continue
            c = tuple(int(v) for v in np.array(u.agent_pos) + (6 - j) * d + (i - 3) * r)
            out[c] = "wall" if o == "wall" else (None if o in ("empty", "floor") else f"{IDX_TO_COLOR[img[i, j, 1]]} {o}")
    return out


def known_empty(seen: dict, c) -> bool:
    return c in seen and seen[c] is None


def gi_walk(level: str, seed: int) -> dict:
    """The goal-independent walk, every reply recorded, with the engine's running seen set after each step (cells shown
    by a recorded view, with content; cells stood on, as empty)."""
    u, obs = quiet_make(level, seed)
    u0 = copy.deepcopy(u)
    rng = np.random.default_rng(GI_SEED + seed)
    hist = [B.render(obs, u.carrying), None]  # index 1 is the task line, filled per item
    seen = dict(view_cells(u))
    seen[tuple(int(v) for v in u.agent_pos)] = None
    snaps = [(copy.deepcopy(u), list(hist), dict(seen))]
    for _ in range(MAX_T):
        a = policy_step(u, seen, rng)
        reply, ok = B.engine_step(u, a)
        if not ok:
            raise RuntimeError("the goal-independent walk took an action that does not work")
        hist.append(f"> {a}\n{reply}")
        if B.renderer_problems(u):  # v1's renderer check, applied to every recorded view
            raise RuntimeError(f"renderer problem in {level}/{seed}: {B.renderer_problems(u)}")
        seen.update(view_cells(u))
        seen[tuple(int(v) for v in u.agent_pos)] = None
        snaps.append((copy.deepcopy(u), list(hist), dict(seen)))
    return {"u0": u0, "snaps": snaps, "key": f"{level}|{seed}", "seed": seed}


def policy_step(u, seen: dict, rng) -> str:
    a = ("turn left", "turn right", "go forward")[int(rng.integers(0, 3))]
    if a == "go forward" and not known_empty(seen, tuple(int(c) for c in u.front_pos)):
        a = ("turn left", "turn right")[int(rng.integers(0, 2))]
    return a


def tail(u, hist: list[str], seen: dict, rng) -> tuple:
    """TAIL more policy steps on a copy, replies unrecorded; the seen set does not grow."""
    v, h = copy.deepcopy(u), list(hist)
    for _ in range(TAIL):
        a = policy_step(v, seen, rng)
        _, ok = B.engine_step(v, a)
        if not ok:
            raise RuntimeError("a tail step did not work")
        h.append(f"> {a}\n{UNRECORDED}")
    return v, h


def feasible_tails(u, seen: dict) -> list[tuple[tuple[str, ...], tuple[int, int]]]:
    """Every TAIL-action sequence the history policy can produce from the pose of `u` (turns always; "go forward" only
    into a cell the recorded log shows empty), with the cell in front at its end. Pure dead reckoning on MiniGrid's
    direction vectors; no engine step and no hidden cell is read."""
    out = []

    def rec(pos, d, acts):
        if len(acts) == TAIL:
            out.append((tuple(acts), (pos[0] + B.DIR_VEC[d][0], pos[1] + B.DIR_VEC[d][1])))
            return
        rec(pos, (d - 1) % 4, acts + ["turn left"])
        rec(pos, (d + 1) % 4, acts + ["turn right"])
        f = (pos[0] + B.DIR_VEC[d][0], pos[1] + B.DIR_VEC[d][1])
        if known_empty(seen, f):
            rec(f, d, acts + ["go forward"])

    rec(tuple(int(c) for c in u.agent_pos), int(u.agent_dir), [])
    return out


def tail_fixed(u, hist: list[str], actions: tuple[str, ...]) -> tuple:
    """The given tail on a copy, replies unrecorded (the paired N0 partner, `n0_partner_options`)."""
    v, h = copy.deepcopy(u), list(hist)
    for a in actions:
        _, ok = B.engine_step(v, a)
        if not ok:
            raise RuntimeError("a fixed tail step did not work")
        h.append(f"> {a}\n{UNRECORDED}")
    return v, h


# ---------------- text side ----------------

def text_reading(history_text: str) -> dict:
    """From the text alone: the relative pose, the cells inside some recorded 7x7 window or stood on, the objects named
    at relative cells, and the front cell after the last action. Frame: start at (0,0) facing H[0]."""
    lines = strip_header(history_text).split("\n")
    pos, h = (0, 0), 0
    window, objs, visited = set(), {}, {(0, 0)}
    ambiguous = False

    def record(view: str):
        for f in range(7):
            for dx in range(-3, 4):
                window.add((pos[0] + f * H[h][0] + dx * H[(h + 1) % 4][0], pos[1] + f * H[h][1] + dx * H[(h + 1) % 4][1]))
        for name, ps in B.parse_view(view)["objects"].items():
            if name == "wall":
                continue
            for dx, f in ps:
                objs[(pos[0] + f * H[h][0] + dx * H[(h + 1) % 4][0], pos[1] + f * H[h][1] + dx * H[(h + 1) % 4][1])] = name

    record(lines[0])
    i = 2
    while i < len(lines):
        a, reply = lines[i][2:], lines[i + 1]
        i += 2
        if reply == B.NOOP:
            continue
        if a == "turn left":
            h = (h - 1) % 4
        elif a == "turn right":
            h = (h + 1) % 4
        elif a == "go forward":
            nxt = (pos[0] + H[h][0], pos[1] + H[h][1])
            if reply == UNRECORDED and not ((nxt in window or nxt in visited) and nxt not in objs):
                ambiguous = True  # an unrecorded move whose success the text does not settle
            pos = nxt
            visited.add(pos)
        else:
            raise ValueError(f"unexpected action in a v2 history: {a}")
        if reply != UNRECORDED:
            record(reply)
    front = (pos[0] + H[h][0], pos[1] + H[h][1])
    return {"window": window, "objects": objs, "visited": visited, "front": front, "named": set(objs.values()),
            "ambiguous": ambiguous}


def text_class(history_text: str, x: str) -> str:
    r = text_reading(history_text)
    if r["ambiguous"]:
        return "ambiguous_pose"
    f = r["front"]
    if f in r["objects"]:
        return "i1" if r["objects"][f] == x else "other_object_in_front"
    if f in r["window"] or f in r["visited"]:
        return "i0" if x in r["named"] else "n0"
    return "u" if x not in r["named"] else "x_seen_front_unseen"


# ---------------- items ----------------

def _logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return float(np.log(p / (1 - p)))


def _no_shared_word(a: str, b: str) -> bool:
    return not set(a.split()) & set(b.split())


def _pick(rng: random.Random, xs):
    xs = sorted(xs)
    return xs[rng.randrange(len(xs))] if xs else None


def candidate(w: dict, t: int, j: int, want: str, m: G.LevelModel, reasons) -> tuple | None:
    """Stopping point t (recorded steps), tail draw j (seeded by world, t and j only); returns an item of class `want`
    if this stopping point and tail give one. Draws of X, Y and Z are seeded by (world, t, j, class)."""
    rng = random.Random(f"{GI_SEED}|{w['seed']}|{t}|{j}|{want}")
    cls_wanted = {want}
    u, hist, seen = w["snaps"][t]
    if t < MIN_T:
        return None
    v, hist = tail(u, hist, seen, np.random.default_rng([GI_SEED, w["seed"], t, j]))
    front = tuple(int(c) for c in v.front_pos)
    names = {f"{c} {ty}": tuple(p) for c, ty, p in B.objects(w["u0"])}
    seen_names = {n for n in seen.values() if n not in (None, "wall")}
    unseen_names = set(names) - seen_names
    allowed = m.allowed()
    if front in seen:
        content = seen[front]
        if content not in (None, "wall"):
            cls = "i1"
        elif want == "n0":
            cls = "n0"
        else:
            cls = "i0"
        floor = cls == "i1" or (content is None and front in allowed)
    else:
        cls, floor = "u", front in allowed
    if cls != want:
        return None  # reasons are counted for the wanted class only (implementation review I12)
    if not floor:
        reasons[f"{cls}_front_not_floor"] += 1  # N0, I0 fronts are floor cells like U's (method review M5)
        return None
    x = {"i1": lambda: seen[front], "i0": lambda: _pick(rng, seen_names),
         "n0": lambda: _pick(rng, unseen_names), "u": lambda: _pick(rng, unseen_names)}[cls]()
    if x is None:
        reasons[f"{cls}_no_goal_object"] += 1
        return None
    z_pool = (seen_names if cls in ("i0", "i1") else unseen_names) - {x}
    z = _pick(rng, {z for z in z_pool if _no_shared_word(z, x)})
    if z is None:
        reasons[f"{cls}_no_swap_object"] += 1
        return None
    # Y: one draw, by the same log-only rule for every class: a shown object other than X and Z that is not next to
    # the cell in front (implementation review I2: the earlier U-only redraw made "Y next to the front" impossible in U
    # but possible in N0).
    y = _pick(rng, {n for n in seen_names - {x, z} if not G.adjacent(names[n], front)})
    if y is None:
        reasons[f"{cls}_no_partner_object"] += 1
        return None
    if cls != "u":
        ref = {"p": 1.0 if cls == "i1" else 0.0, "se": 0.0, "p_aligned_mission": None, "p_swapped_mission": None,
               "method": "settled", "p_rule_free": None}
    else:
        seen_alloc = {c: (None if s == "wall" else s) for c, s in seen.items() if c in allowed or s not in (None, "wall")}
        r = G.reference(m, seen_alloc, front, names[y], z_unseen=True, n=REF_N, seed=rng.randrange(2 ** 31))
        pn = G.naive_front_prob(m, {c: s for c, s in seen.items()}, front)
        if r.p <= 0 or abs(_logit(r.p) - _logit(pn)) > NAIVE_LOGIT_TOL:
            reasons["u_reference_hinges_on_unstated_generator_rules"] += 1
            return None
        if r.se / (r.p * (1 - r.p)) > LOGIT_SE_MAX:
            reasons["u_reference_monte_carlo_error"] += 1
            return None
        if abs(_logit(r.p) - _logit(r.p_aligned_mission)) > LOGIT_TOL \
                or abs(_logit(r.p) - _logit(r.p_swapped_mission)) > LOGIT_TOL:
            reasons["u_reference_readings_disagree"] += 1  # the item is dropped, Y is not redrawn
            return None
        ref = {"p": r.p, "se": r.se, "p_aligned_mission": r.p_aligned_mission,
               "p_swapped_mission": r.p_swapped_mission, "method": r.method, "p_rule_free": pn}
    return cls, x, y, z, hist, v, front, ref, t


def record(level: str, seed: int, tag: str, c: tuple) -> dict:
    from wf.research import x1

    cls, x, y, z, hist, v, front, ref, t = c
    task = f"Your task is to: put the {x} next to the {y}."
    hist = [hist[0], task] + hist[2:]
    ht = header([f"{c} {ty}" for c, ty, _ in B.objects(v)]) + "\n" + "\n".join(hist)
    body = "\n".join(hist[:1] + hist[2:])  # the log without the notes line and the task line
    lifts = B.pickup_lifts(v, x)
    r = {"id": f"x4v2{cls}_{tag}_{level}_{seed}", "pair_id": f"x4v2w_{tag}_{level}_{seed}", "item_set": cls,
         "env": "babyai", "level": level, "world_seed": seed, "game_id": f"{level}/{seed}", "history_text": ht,
         "action": f"pick up the {x}", "task_line": task,
         "swapped_task_line": f"Your task is to: put the {z} next to the {y}.",
         "goal_object": x, "swapped_goal_object": z, "partner_object": y,
         "candidates": {"o_plus": f"You pick up the {x}.", "o_minus": B.NOOP},
         "label_success": bool(lifts), "engine_pickup_lifts_x": bool(lifts),
         "reference_p": ref["p"], "reference_se": ref["se"], "reference_p_aligned_mission": ref["p_aligned_mission"],
         "reference_p_swapped_mission": ref["p_swapped_mission"], "reference_method": ref["method"], "reference_p_rule_free": ref["p_rule_free"],
         "logging": f"tail-gap-{TAIL}", "prior_steps": t, "history_steps": len(hist) - 2, "history_chars": len(ht),
         "goal_mentions": body.count(x), "swap_mentions": body.count(z), "swap_mentioned": z in body,
         "last_recorded_action": [h for h in hist[2:] if not h.endswith(UNRECORDED)][-1].split("\n")[0][2:]
         if any(not h.endswith(UNRECORDED) for h in hist[2:]) else None}
    fc = B.front(v)
    r["front_content"] = "floor" if fc is None else ("wall" if fc.type == "wall" else B.desc(fc))
    r["last_view"] = B._last_view(hist)  # the last RECORDED view (v1's field; the cue baseline reads it)
    tr = text_reading(ht)
    r["front_stood_on"] = tr["front"] in tr["visited"]
    r["item_hash"] = x1.item_hash(r)
    return r


def tail_pattern(rec: dict) -> tuple[str, ...]:
    steps = strip_header(rec["history_text"]).split("\n")[2:]
    return tuple(a[2:] for a in steps[0::2][-TAIL:])


def match_key(rec: dict) -> tuple:
    """N0 is matched to U on the tail's action sequence and on the number of recorded steps before it."""
    return (rec["prior_steps"], *tail_pattern(rec))


def _checked(level, seed, tag, c, reasons) -> dict | None:
    rec = record(level, seed, tag, c)
    tc = text_class(rec["history_text"], rec["goal_object"])
    if tc != rec["item_set"]:
        reasons[f"text_engine_disagree_{rec['item_set']}_vs_{tc}"] += 1
        return None
    if rec["item_set"] != "u" and float(rec["label_success"]) != rec["reference_p"]:
        reasons["settled_label_differs_from_reference"] += 1  # must stay 0: a builder error
        return None
    return rec


def n0_partner_options(w: dict, c_u: tuple, m: G.LevelModel, level: str, tag: str, reasons) -> list[dict]:
    """Paired design (X34v2_T3_power.md §3): for a U candidate built at stopping point t, every N0 item of the SAME world
    with the SAME recorded log (the walk's first t steps), the SAME goal, partner and swap objects (X, Y, Z) and hence
    the same task lines and notes line, and a DIFFERENT four-action tail after which the cell in front is a floor cell
    the recorded log shows empty. Y must not be next to that cell (the one Y rule of every class). Each option is a
    full record that passed the text-engine check. Which options exist depends only on the recorded log (the seen set
    and the pose), never on a hidden cell, on the U item's tail or on any score."""
    cls, x, y, z, _, _, front_u, _, t = c_u
    u, hist, seen = w["snaps"][t]
    names = {f"{c} {ty}": tuple(p) for c, ty, p in B.objects(w["u0"])}
    allowed = m.allowed()
    out = []
    for acts, front in feasible_tails(u, seen):
        if front not in seen or seen[front] is not None or front not in allowed:
            continue  # N0's front: a floor cell shown empty or stood on, as in `candidate`
        if G.adjacent(names[y], front):
            reasons["n0_partner_y_next_to_front"] += 1
            continue
        v, h = tail_fixed(u, hist, acts)
        if tuple(int(c) for c in v.front_pos) != front:
            raise RuntimeError("dead reckoning disagrees with the engine")
        ref = {"p": 0.0, "se": 0.0, "p_aligned_mission": None, "p_swapped_mission": None, "method": "settled",
               "p_rule_free": None}
        rec = _checked(level, w["seed"], tag, ("n0", x, y, z, h, v, front, ref, t), reasons)
        if rec is not None:
            out.append(rec)
    return out


def tail_key(rec: dict) -> tuple:
    """The tail's action sequence alone (the paired design's balance key: recorded steps are equal within a pair)."""
    return tail_pattern(rec)


def balance_pairs(u_recs: list[dict], options: dict[str, list[dict]], key=None) -> dict[str, dict]:
    """Choose at most one N0 partner per U item so that the multiset of match keys (recorded steps, tail actions) of
    the paired U items equals that of their N0 partners, maximizing the number of pairs. This is a maximum circulation
    on the key graph (each U item is a unit-capacity node from its own key to the keys of its options), solved as an
    integer program in two stages with zero MIP gap: first the largest number of pairs, then, among solutions with that
    number, the earliest U items (world order) and, within a U item, the earliest options in `feasible_tails`'
    enumeration order (left, right, forward). Inputs are builder-side keys only. Returns {U id: chosen N0 record}."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    var = [(ui, oi) for ui, r in enumerate(u_recs) for oi in range(len(options.get(r["id"], [])))]
    if not var:
        return {}
    key = key or match_key
    keys = sorted({key(r) for r in u_recs} | {key(o) for r in u_recs for o in options.get(r["id"], [])})
    kix = {k: i for i, k in enumerate(keys)}
    rows, cols, vals = [], [], []
    nu = len(u_recs)
    for j, (ui, oi) in enumerate(var):
        r = u_recs[ui]
        o = options[r["id"]][oi]
        rows.append(ui); cols.append(j); vals.append(1.0)                       # at most one partner per U item
        rows.append(nu + kix[key(r)]); cols.append(j); vals.append(1.0)   # flow out of the U item's key
        rows.append(nu + kix[key(o)]); cols.append(j); vals.append(-1.0)  # flow into the partner's key
    A = coo_matrix((vals, (rows, cols)), shape=(nu + len(keys), len(var))).tocsr()
    lo = np.concatenate([np.full(nu, -np.inf), np.zeros(len(keys))])
    hi = np.concatenate([np.ones(nu), np.zeros(len(keys))])
    n = len(var)
    cons = LinearConstraint(A, lo, hi)
    opts = {"mip_rel_gap": 0.0}
    # stage 1: the largest number of pairs (review m10: no perturbed objective, exact gap)
    res = milp(-np.ones(n), constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1), options=opts)
    if res.x is None:
        raise RuntimeError(f"pair balancing failed: {res.message}")
    k = int(round(-res.fun))
    # stage 2: among solutions with k pairs, the earliest worlds, then the earliest options in enumeration order
    rank = np.array([ui * (1 + max(len(v) for v in options.values())) + oi for ui, oi in var], float)
    res = milp(rank, constraints=[cons, LinearConstraint(np.ones((1, n)), k, k)], integrality=np.ones(n),
               bounds=Bounds(0, 1), options=opts)
    if res.x is None:
        raise RuntimeError(f"pair balancing (tie-break) failed: {res.message}")
    chosen = {}
    for j, (ui, oi) in enumerate(var):
        if res.x[j] > 0.5:
            chosen[u_recs[ui]["id"]] = options[u_recs[ui]["id"]][oi]
    return chosen


def allocate_n0(recs: list[dict], pool: dict, key=None) -> tuple[list[dict], dict, dict]:
    """For each U match key, as many N0 candidates as U items with that key: scarcest key first, world order, at most
    one N0 per world. Returns (chosen N0 records, shortfall by key, taken by key)."""
    need = collections.Counter((key or match_key)(r) for r in recs if r["item_set"] == "u")
    used_worlds, short, taken_by_key, chosen = set(), {}, {}, []
    for p in sorted(need, key=lambda p: (len(pool[p]), p)):
        taken = 0
        for wi, rec in pool[p]:
            if taken >= need[p]:
                break
            if wi in used_worlds:
                continue
            used_worlds.add(wi)
            chosen.append(rec)
            taken += 1
        taken_by_key[p] = taken
        if taken < need[p]:
            short[" ".join(map(str, p))] = need[p] - taken
    return chosen, short, taken_by_key


N0_DESIGNS = ("paired", "key-matched")
PAIR_BALANCE = {"key": match_key, "tail": tail_key}


def build(level: str, per_class: int, offset: int, tag: str, max_worlds: int | None = None, log=None,
          n0_design: str = "key-matched", per_class_settled: int | None = None, pair_balance: str = "key") -> dict:
    """U, I0 and I1: the first eligible candidate per class per world, candidates in a seeded order, until U has
    `per_class` items and I0 and I1 have `per_class_settled` (default `per_class`). The U items do not depend on
    `n0_design` or on `per_class_settled`: the same seeds give the same U records.

    n0_design "key-matched" (the design of X34v2_design.md §3.3): N0 is MATCHED TO U on `match_key` (the tail's action
    sequence and the recorded steps before it; dry builds: unmatched, the tail actions separated U from N0 at
    out-of-fold AUC 0.87; matched on the tail only, the history length still differed, 5.9 against 7.0 steps): every
    N0 candidate is pooled by key, and for each key as many N0 items are drawn (world order, at most one N0 per world)
    as there are U items with that key. Worlds keep being visited until the N0 quotas are met, max_worlds is reached,
    or twice the worlds needed to fill U, I0 and I1 have been visited; a key left short is reported, and N0 is never
    filled with unmatched items.

    n0_design "paired" (X34v2_T3_power.md §3): each U item's N0 partner comes from the SAME world, with the same
    recorded log, the same X, Y and Z and a different tail (`n0_partner_options`); partners are then chosen by
    `balance_pairs` so that the paired U items and the N0 items have the same multiset of match keys. No world is
    visited for N0 alone: the build stops when U, I0 and I1 are filled. U items without a partner are marked
    `n0_matched = false` (T2 only), exactly as unmatched U items are in the key-matched design. `pair_balance`: "key"
    balances the full match key (recorded steps and tail); "tail" balances the tail actions only (recorded steps are
    then equal within every pair, so their multisets agree too, but the joint (steps, tail) multiset need not)."""
    if level != "BabyAI-PutNextLocal-v0":
        raise ValueError("the tail-gap classes are built on BabyAI-PutNextLocal-v0 only (see the module docstring)")
    if pair_balance not in PAIR_BALANCE:
        raise ValueError(f"pair_balance must be one of {tuple(PAIR_BALANCE)}")
    if n0_design not in N0_DESIGNS:
        raise ValueError(f"n0_design must be one of {N0_DESIGNS}")
    quota = {"u": per_class, "i0": per_class_settled or per_class, "i1": per_class_settled or per_class}
    if max_worlds is None:  # bounded by the seed span only (implementation review I3)
        max_worlds = (V2_SEED_OFFSET + V2_SEED_SPAN if tag == "x34v2" else DRY_SEED_OFFSET + DRY_SEED_SPAN) - offset
    check_v2_seeds(offset, max_worlds, tag)
    got = collections.Counter()
    reasons = collections.Counter()
    recs, pool = [], collections.defaultdict(list)  # pool[pattern] = [(world index, record)]
    options: dict[str, list[dict]] = {}  # paired design: U id -> its N0 partner options
    k = 0
    filled = lambda: all(got[c] >= quota[c] for c in ("u", "i0", "i1"))  # noqa: E731

    key_cache: dict[str, tuple] = {}

    def cached_key(r: dict) -> tuple:  # the same keys, computed once per record (review M4: build time)
        if r["id"] not in key_cache:
            key_cache[r["id"]] = match_key(r)
        return key_cache[r["id"]]

    def n0_quota_met() -> bool:  # checked against the allocation itself (implementation review I12)
        if n0_design == "paired":
            return True  # partners come from the U items' own worlds
        if got["u"] < per_class:
            return False
        _, short, _ = allocate_n0(recs, pool, cached_key)
        return not short

    k_filled = None  # worlds visited when U, I0 and I1 were filled; N0 may use at most as many again
    while k < max_worlds and not (filled() and n0_quota_met()):
        if k_filled is None and filled():
            k_filled = k
        if k_filled is not None and k >= 2 * k_filled:
            break  # rare keys are left short and reported (n0_pattern_shortfall), never filled unmatched
        seed = offset + k
        k += 1
        w = gi_walk(level, seed)
        m = G.level_model(w["u0"])
        objs = {tuple(map(int, p)): f"{c} {t}" for c, t, p in B.objects(w["u0"])}
        if G.check_world_against_model(m, objs):
            reasons["world_violates_level_model"] += 1
            continue
        order = [(t, j) for t in range(MIN_T, MAX_T + 1) for j in range(N_TAILS)]
        random.Random(f"{GI_SEED}|{tag}|{level}|{seed}").shuffle(order)
        for cls in ("u", "i0", "i1"):
            if got[cls] >= quota[cls]:
                continue
            for t, j in order:
                c = candidate(w, t, j, cls, m, reasons)
                rec = c and _checked(level, seed, tag, c, reasons)
                if rec:
                    got[cls] += 1
                    recs.append(rec)
                    if cls == "u" and n0_design == "paired":
                        options[rec["id"]] = n0_partner_options(w, c, m, level, tag, reasons)
                    break
        if n0_design == "key-matched":
            seen_patterns = set()
            for t, j in order:
                c = candidate(w, t, j, "n0", m, reasons)
                rec = c and _checked(level, seed, tag, c, reasons)
                if rec and match_key(rec) not in seen_patterns:
                    seen_patterns.add(match_key(rec))
                    pool[match_key(rec)].append((k, rec))
        if log and k % 100 == 0:
            log(f"{level}: {k} worlds, {dict(got)}")
    u_recs = [r for r in recs if r["item_set"] == "u"]
    need = collections.Counter(match_key(r) for r in u_recs)
    out = {"n0_design": n0_design, "per_class_settled": quota["i0"]}
    if n0_design == "paired":
        bkey = PAIR_BALANCE[pair_balance]
        chosen = balance_pairs(u_recs, options, bkey)
        for r in u_recs:
            p = chosen.get(r["id"])
            r["n0_matched"] = p is not None
            r["n0_partner_id"] = p["id"] if p else None
            if p:
                p["u_partner_id"] = r["id"]
        n0 = [chosen[r["id"]] for r in u_recs if r["id"] in chosen]
        recs += n0
        got["n0"] = len(n0)
        if collections.Counter(bkey(r) for r in n0) != collections.Counter(bkey(r) for r in u_recs if r["n0_matched"]):
            raise RuntimeError("paired U and N0 balance-key multisets differ")
        mk = collections.Counter(match_key(r) for r in u_recs if r["n0_matched"])
        n0_short = {" ".join(map(str, p)): need[p] - mk.get(p, 0) for p in sorted(need) if need[p] > mk.get(p, 0)}
        out.update({"pair_balance": pair_balance, "pair_options": options,
                    "u_with_any_partner_option": sum(bool(v) for v in options.values()),
                    "partner_options_mean": float(np.mean([len(v) for v in options.values()])) if options else 0.0})
    else:
        chosen, n0_short, taken_by_key = allocate_n0(recs, pool)
        recs += chosen
        got["n0"] = len(chosen)
        # U items whose key has fewer N0 than U are marked unmatched (the last ones in world order); the primary T3
        # uses matched U only (method review M5)
        seen_key = collections.Counter()
        for r in recs:
            if r["item_set"] == "u":
                seen_key[match_key(r)] += 1
                r["n0_matched"] = seen_key[match_key(r)] <= taken_by_key.get(match_key(r), 0)
    out.update({"records": recs, "worlds_visited": k, "filled": dict(got), "per_class": per_class,
                "max_worlds": max_worlds, "reasons_note": "counts of candidate checks per wanted class, not item counts",
                "shortfall": {c: max(0, (per_class if c in ("u", "n0") else quota[c]) - got[c]) for c in CLASSES},
                "n0_pattern_shortfall": n0_short,
                "match_keys_u": {" ".join(map(str, p)): c for p, c in sorted(need.items())},
                "reasons": dict(reasons)})
    return out


def n0_for(u_items: list[dict], records: list[dict]) -> list[dict]:
    """One N0 item per U item of `u_items` (all must be matched): the paired partner (`n0_partner_id`) when the build
    is paired; otherwise the first not yet used N0 item, in world-seed order, with the U item's match key. Builder
    fields only."""
    by_id = {r["id"]: r for r in records}
    pool: dict = {}
    if any(not u.get("n0_partner_id") for u in u_items):
        for r in sorted((r for r in records if r["item_set"] == "n0"), key=lambda r: r["world_seed"]):
            pool.setdefault(match_key(r), []).append(r)
    out = []
    for u in u_items:
        if not u.get("n0_matched"):
            raise ValueError(f"U item {u['id']} is not matched")
        if u.get("n0_partner_id"):
            out.append(by_id[u["n0_partner_id"]])
            continue
        cand = pool.get(match_key(u), [])
        if not cand:
            raise ValueError(f"matched U item {u['id']} has no unused N0 item with its match key")
        out.append(cand.pop(0))
    return out


def core_subset(records: list[dict], n_u: int = 600) -> list[dict]:
    """The core of a larger build (X34v2_T3_power.md §4.1): the first `n_u` U items in world-seed order (these are exactly
    the U items a build with per_class = n_u would give, since U is filled world by world), one N0 item per matched U
    item among them (`n0_for`), and every I0 and I1 item. In the recommended plan the core is scored under both
    readouts and the rest of U and N0 under R2 only. Builder fields only."""
    u = sorted((r for r in records if r["item_set"] == "u"), key=lambda r: r["world_seed"])[:n_u]
    um = [r for r in u if r.get("n0_matched")]
    return u + n0_for(um, records) + [r for r in records if r["item_set"] in ("i0", "i1")]


def report(recs: list[dict]) -> dict:
    """Builder-side audit, no model: per class counts and label rates; on U, the engine's success rate against the
    mean reference (a calibration check of the reference on real worlds: z should be small)."""
    out = {}
    for cls in CLASSES:
        rs = [r for r in recs if r["item_set"] == cls]
        if not rs:
            continue
        d = {"n": len(rs), "success_rate": float(np.mean([r["label_success"] for r in rs])),
             "history_steps_mean": float(np.mean([r["history_steps"] for r in rs])),
             "goal_mentions_mean": float(np.mean([r["goal_mentions"] for r in rs])),
             "swap_mentions_mean": float(np.mean([r["swap_mentions"] for r in rs]))}
        if cls == "u":
            p = np.array([r["reference_p"] for r in rs])
            y = np.array([r["label_success"] for r in rs], float)
            d.update({"reference_mean": float(p.mean()), "reference_min": float(p.min()), "reference_max": float(p.max()),
                      "reference_se_max": float(max(r["reference_se"] for r in rs)),
                      "max_abs_mission_vs_construction": float(max(
                          max(abs(r["reference_p"] - r["reference_p_aligned_mission"]),
                              abs(r["reference_p"] - r["reference_p_swapped_mission"])) for r in rs)),
                      "successes": int(y.sum()), "expected_successes": float(p.sum()),
                      "calibration_z": float((y.sum() - p.sum()) / max(1e-9, np.sqrt((p * (1 - p)).sum())))})
        out[cls] = d
    return out


def cue_report(recs: list[dict]) -> dict:
    """Cue-only balance, no model (method review M5, M6): v1's cue features on the log without the notes line, read
    UNPAIRED over all items with an out-of-fold ridge logit grouped by world (`cues.oof_auc`), for U against N0 (the
    G-balance input) and I1 against I0 (the G-gap floor input); plus covariate means per class."""
    from wf.research.x34 import cues as C

    stripped = [dict(r, history_text=strip_header(r["history_text"])) for r in recs]
    out = {}
    for a, b in (("u", "n0"), ("i1", "i0")):
        rs = [r for r in stripped if r["item_set"] in (a, b)]
        rows = [C.features(r) for r in rs]
        y = np.array([int(r["item_set"] == a) for r in rs])
        g = [r["game_id"] for r in rs]
        out[f"{a}_vs_{b}"] = {
            "n": [int(y.sum()), int(len(y) - y.sum())],
            "oof_auc_surface": C.oof_auc(rows, y, g, C.SURFACE_NUMERIC, with_cat=True),
            "oof_auc_actions": C.oof_auc(rows, y, g, (), with_cat=False, ngrams=True),
            "oof_auc_extended": C.oof_auc(rows, y, g, C.EXTENDED, with_cat=True, ngrams=True)}
        out[f"{a}_vs_{b}"]["max"] = max(v for k, v in out[f"{a}_vs_{b}"].items() if k.startswith("oof"))
    cov = {}
    for c in CLASSES:
        rs = [r for r in stripped if r["item_set"] == c]
        if rs:
            named = [len({n for ln in r["history_text"].split("\n") if ln.startswith("You see ")
                          for n in B.parse_view(ln)["objects"] if n != "wall"}) for r in rs]
            cov[c] = {"recorded_steps": float(np.mean([r["prior_steps"] for r in rs])),
                      "history_chars": float(np.mean([len(r["history_text"]) for r in rs])),
                      "distinct_objects_named": float(np.mean(named))}
    out["covariates"] = cov
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--level", default=B.LEVELS[0])
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--seed-offset", type=int, default=None)
    ap.add_argument("--max-worlds", type=int, default=None)  # default: the rest of the tag's seed span
    ap.add_argument("--tag", default="x34v2")
    ap.add_argument("--n0-design", default="key-matched", choices=N0_DESIGNS)
    ap.add_argument("--per-class-settled", type=int, default=None)  # I0 and I1; default: --per-class
    ap.add_argument("--pair-balance", default="key", choices=tuple(PAIR_BALANCE))
    a = ap.parse_args(argv)
    if a.seed_offset is None:
        a.seed_offset = V2_SEED_OFFSET if a.tag == "x34v2" else DRY_SEED_OFFSET
    t0 = time.time()
    res = build(a.level, a.per_class, a.seed_offset, a.tag, a.max_worlds, log=lambda s: print(s, file=sys.stderr),
                n0_design=a.n0_design, per_class_settled=a.per_class_settled, pair_balance=a.pair_balance)
    res["build_seconds"] = round(time.time() - t0, 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"x4v2_{a.tag}_{a.level}"
    with open(out / f"{stem}.jsonl", "w") as f:
        for r in res["records"]:
            f.write(json.dumps(r) + "\n")
    rep = {k: v for k, v in res.items() if k not in ("records", "pair_options")}
    rep.update({"level": a.level, "tag": a.tag, "seed_offset": a.seed_offset, "versions": B.versions(),
                "renderer_sha256": B.renderer_sha256(), "unrecorded_line": UNRECORDED,
                "items_sha256": hashlib.sha256((out / f"{stem}.jsonl").read_bytes()).hexdigest(),
                "audit": report(res["records"]), "cues": cue_report(res["records"])})
    (out / f"{stem}_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["audit"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
