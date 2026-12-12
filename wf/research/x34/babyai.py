"""X4 item builder: BabyAI (MiniGrid) rendered as text (notes/research/x34_design.md §5; CPU only, no model).

The engine is MiniGrid's simulator (pinned: minigrid 3.3.0, gymnasium 1.4.0); every label is decided by the engine's
own pick-up on a copy of the state. The text layer is the project's:

  renderer      the 7x7 egocentric view as a list of objects at relative positions ("a red ball 1 step left and 2 steps
                forward"), walls only on the agent's row and column, then the carried-object line; written here and
                pinned by its SHA-256 (no published renderer is used: licence not checked, design §5.4);
  text actions  "turn left", "turn right", "go forward", "toggle", "drop", "pick up the X";
  replies       a working action that moves or turns gets the new view; a working pick-up gets "You pick up the X.", a
                working drop "You drop the X."; an action that does not work gets "Nothing happens." and the engine is
                not stepped (so nothing changes), as the frozen BabyAI action-rules paragraph states.

Item structure (one pair per world):
  failure point       a state on the history policy's walk where the hands are empty, the cell in front is empty or a
                      wall, X has been named in the history, and at least one step was taken;
  success twin        the failure point's history plus 1 to 4 turns and moves (shortest, by breadth-first search on the
                      engine, a builder-side privilege) after which X is directly in front; "pick up the X" works;
  mention-matched     the twin plus one turn after which the cell in front is empty or a wall;
  failure             "pick up the X" does not work (which turn is tried first is drawn at random, seeded).
  swapped object Z    not X or Y, no word shared with X, unique in the world, not next to Y at reset, never in the cell in
                      front in any state of either history, and named in both histories or in neither.

Bands of prior steps (the failure point's step count: 1, 2, 3, 4-5, 6+) are filled to X2's TextWorld shares at one pair
per world: worlds are visited in seed order and each is assigned to the first band (in band order) whose quota is
unfilled and for which the world has an eligible pair; worlds beyond the planned count are drawn only to fill a
shortfall, up to MAX_WORLDS, and any quota left unfilled is reported.

    python -m wf.research.x34.babyai OUT_DIR [--worlds 300] [--pairs 150] [--seed-offset 1000000] [--tag test]
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from wf.research.x34 import rules

LEVELS = ("BabyAI-PutNextLocal-v0", "BabyAI-PutNextS7N4-v0")
EPS, MAXSTEP = 0.2, 30
POLICY_SEED = 20261207
TEST_SEED_OFFSET, EXAMPLE_SEED_OFFSET, SMOKE_SEED_OFFSET = 1_000_000, 2_000_000, 3_000_000
MAX_WORLDS = 1000
BANDS = (1, 2, 3, (4, 5), (6, 99))
SHARES = (0.399, 0.239, 0.163, 0.151, 0.048)  # X2 TextWorld primary failures by prior-step band (tw_band_share.json)
ACTIONS = {"turn left": 0, "turn right": 1, "go forward": 2, "pick up": 3, "drop": 4, "toggle": 5}
NAMES = {v: k for k, v in ACTIONS.items()}
NOOP = "Nothing happens."
NEUTRAL_LINE = "Your task is to: explore the room."
OBJ_TYPES = ("ball", "box", "key")
INSTRUCTION = ("You are a text world model for grid-world text games. Given the interaction history and the next "
               "action, predict the environment's next observation exactly in this game's style. Output only the "
               "observation text.")


def system_text() -> str:
    return INSTRUCTION + "\n\n" + rules.paragraph("babyai")


def _gym():
    import gymnasium as gym
    import minigrid  # noqa: F401  (registers the BabyAI levels)

    return gym


def versions() -> dict:
    import gymnasium
    import minigrid

    return {"minigrid": minigrid.__version__, "gymnasium": gymnasium.__version__}


# ---------------- renderer ----------------

def visible(obs) -> list[tuple[str, str, int, int]]:
    """(type, colour, right offset, forward steps) of every visible non-empty cell except the agent's own."""
    from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT

    img, out = obs["image"], []
    for i in range(7):
        for j in range(7):
            o = IDX_TO_OBJECT[img[i, j, 0]]
            if o in ("empty", "unseen", "floor") or (i, j) == (3, 6):
                continue
            out.append((o, IDX_TO_COLOR[img[i, j, 1]], i - 3, 6 - j))
    return out


def _pos(dx: int, f: int) -> str:
    parts = []
    if dx:
        parts.append(f"{abs(dx)} step{'s' * (abs(dx) > 1)} {'right' if dx > 0 else 'left'}")
    if f:
        parts.append(f"{f} step{'s' * (f > 1)} forward")
    return " and ".join(parts)


def render(obs, carrying) -> str:
    parts = []
    for o, c, dx, f in sorted(visible(obs), key=lambda x: (x[3], x[2])):
        if o == "wall" and not (dx == 0 or f == 0):
            continue
        name = "wall" if o == "wall" else f"{c} {o}"
        parts.append(f"a {name} {_pos(dx, f)}")
    s = "You see " + ", ".join(parts) + "." if parts else "You see nothing."
    return s + (f" You carry a {carrying.color} {carrying.type}." if carrying else "")


_VIEW_ITEM = re.compile(r"a (wall|\w+ (?:ball|box|key|door)) ((?:\d+ steps? (?:left|right))?(?: and )?(?:\d+ steps? forward)?)")


def parse_view(text: str) -> dict:
    """The text-only reading of a view: {name: [(dx, f), ...]} and the carried object (or None)."""
    seen = collections.defaultdict(list)
    body = text.split(" You carry a ")[0]
    if body.startswith("You see ") and body != "You see nothing.":
        for name, pos in _VIEW_ITEM.findall(body[len("You see "):]):
            dx = f = 0
            m = re.search(r"(\d+) steps? (left|right)", pos)
            if m:
                dx = int(m.group(1)) * (1 if m.group(2) == "right" else -1)
            m = re.search(r"(\d+) steps? forward", pos)
            if m:
                f = int(m.group(1))
            seen[name].append((dx, f))
    carried = text.split(" You carry a ")[1].rstrip(".") if " You carry a " in text else None
    return {"objects": dict(seen), "carrying": carried}


def renderer_sha256() -> str:
    import inspect

    src = "".join(inspect.getsource(f) for f in (visible, _pos, render))
    return hashlib.sha256(src.encode()).hexdigest()


# ---------------- the text environment ----------------

def front(u):
    return u.grid.get(*u.front_pos)


def front_blank(u) -> bool:
    c = front(u)
    return c is None or c.type == "wall"


def desc(o) -> str:
    return f"{o.color} {o.type}"


def objects(u) -> list[tuple[str, str, tuple[int, int]]]:
    return [(o.color, o.type, tuple(map(int, o.cur_pos))) for o in u.grid.grid if o is not None and o.type in OBJ_TYPES]


def rule_works(u, text_action: str) -> bool:
    """The frozen BabyAI paragraph alone, applied to the true state: does this text action work?"""
    c = front(u)
    if text_action.startswith("pick up the "):
        return u.carrying is None and c is not None and c.type in OBJ_TYPES and desc(c) == text_action[12:]
    if text_action == "drop":
        return u.carrying is not None and c is None
    if text_action == "go forward":
        return c is None
    if text_action in ("turn left", "turn right"):
        return True
    if text_action == "toggle":
        return c is not None and c.type == "door"
    raise ValueError(text_action)


def engine_step(u, text_action: str) -> tuple[str, bool]:
    """Apply a text action to the engine state `u` in place; return (reply, worked). The engine decides: a move works
    when the agent's position changes, a pick-up when the carried object becomes X, a drop when the hands empty, a
    toggle when the door's state changes. When it does not work the state is restored, so nothing changes."""
    # a MiniGrid step that does not work changes only the step counter; these fields are restored when it does not
    saved = (u.agent_pos.copy() if hasattr(u.agent_pos, "copy") else u.agent_pos, u.agent_dir, u.carrying, u.step_count)
    if text_action.startswith("pick up the "):
        name = text_action[12:]
        c = front(u)
        if u.carrying is not None or c is None or c.type not in OBJ_TYPES or desc(c) != name:
            # the engine's pick-up would lift nothing or another object: "pick up the X" does not work
            return NOOP, False
        u.step(ACTIONS["pick up"])
        ok = u.carrying is not None and desc(u.carrying) == name
    elif text_action == "drop":
        carried = u.carrying
        u.step(ACTIONS["drop"])
        ok = carried is not None and u.carrying is None
    elif text_action == "toggle":
        c = front(u)
        st = (getattr(c, "is_open", None), getattr(c, "is_locked", None)) if c is not None else None
        u.step(ACTIONS["toggle"])
        c2 = front(u)
        ok = c is not None and c.type == "door" and (getattr(c2, "is_open", None), getattr(c2, "is_locked", None)) != st
    elif text_action == "go forward":
        p = tuple(u.agent_pos)
        u.step(ACTIONS["go forward"])
        ok = tuple(u.agent_pos) != p
    elif text_action in ("turn left", "turn right"):
        u.step(ACTIONS[text_action])
        ok = True
    else:
        raise ValueError(text_action)
    if not ok:
        u.agent_pos, u.agent_dir, u.carrying, u.step_count = saved
        return NOOP, False
    dropped = saved[2]
    if text_action.startswith("pick up the "):
        return f"You pick up the {text_action[12:]}.", True
    if text_action == "drop":
        return f"You drop the {desc(dropped)}.", True
    return render(u.gen_obs(), u.carrying), True


def pickup_lifts(u, name: str) -> bool:
    """The engine oracle: on a copy of the state, does MiniGrid's own pick-up lift the object named `name`?"""
    v = copy.deepcopy(u)
    if v.carrying is not None:
        return False
    v.step(ACTIONS["pick up"])
    return v.carrying is not None and desc(v.carrying) == name


def make(level: str, seed: int):
    gym = _gym()
    env = gym.make(level)
    obs, _ = env.reset(seed=seed)
    return env.unwrapped, obs


def target_of(mission: str) -> tuple[str, str]:
    w = mission.split()  # "put the <colour> <type> next to the <colour> <type>"
    return f"{w[2]} {w[3]}", f"{w[-2]} {w[-1]}"


# ---------------- history policy (X2's port of Workstream A's same-information policy) ----------------

def informed(obs, x: str, rng) -> int:
    seen = [(dx, f) for o, c, dx, f in visible(obs) if f"{c} {o}" == x]
    if not seen:
        return int(rng.choice([0, 1, 2], p=[.25, .25, .5]))
    dx, f = min(seen, key=lambda s: abs(s[0]) + s[1])
    if dx == 0 and f == 1:
        return int(rng.choice([0, 1]))  # never acts on X and never bumps into it
    if dx == 0 or f > 1:
        return 2 if dx == 0 or rng.random() < .5 else (1 if dx > 0 else 0)
    return 1 if dx > 0 else 0


def policy_action(u, obs, x: str, rng) -> str:
    """eps-mixture of the informed policy (reads only the rendered view) and uniform random actions; never picks up,
    drops or toggles anything except a closed door in front (none exist in the PutNext levels); never moves forward
    into X."""
    a = informed(obs, x, rng) if rng.random() >= EPS else int(rng.integers(0, 6))
    c = front(u)
    if a == 5 and c is not None and c.type == "door" and not c.is_open:
        return "toggle"
    if a in (3, 4, 5):
        a = 2
    if a == 2 and c is not None and c.type in OBJ_TYPES and desc(c) == x:
        a = int(rng.choice([0, 1]))
    return NAMES[a]


DIR_VEC = ((1, 0), (0, 1), (-1, 0), (0, -1))  # MiniGrid's direction vectors (0 = east, clockwise)


def approach(u, x: str) -> list[str] | None:
    """Breadth-first search over (position, direction) with turns and moves until X is directly in front. A builder-side
    plan on the grid's geometry (a move enters only an empty cell); every planned step is then executed by the engine
    (`engine_step`), which must agree, or the pair is refused."""
    start = (tuple(int(v) for v in u.agent_pos), int(u.agent_dir))
    prev, q = {start: None}, collections.deque([start])
    while q:
        s = q.popleft()
        (px, py), d = s
        fx, fy = px + DIR_VEC[d][0], py + DIR_VEC[d][1]
        c = u.grid.get(fx, fy)
        if c is not None and c.type in OBJ_TYPES and desc(c) == x:
            path = []
            while prev[s] is not None:
                s, a = prev[s]
                path.append(a)
            return path[::-1]
        nxt = [("turn left", ((px, py), (d - 1) % 4)), ("turn right", ((px, py), (d + 1) % 4))]
        if c is None:
            nxt.append(("go forward", ((fx, fy), d)))
        for a, t in nxt:
            if t not in prev:
                prev[t] = (s, a)
                q.append(t)
    return None


def band_of(t: int) -> int | None:
    for b, x in enumerate(BANDS):
        if (isinstance(x, int) and t == x) or (isinstance(x, tuple) and x[0] <= t <= x[1]):
            return b
    return None


def quotas(n_pairs: int) -> list[int]:
    raw = [n_pairs * s for s in SHARES]
    q = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: -(raw[i] - q[i]))[: n_pairs - sum(q)]:
        q[i] += 1
    return q


def walk(level: str, seed: int) -> dict:
    """The history policy's walk in one world with every candidate failure point (state copy, history, step)."""
    u, obs = make(level, seed)
    x, y = target_of(obs["mission"])
    rng = np.random.default_rng(POLICY_SEED + seed)
    u0 = copy.deepcopy(u)
    task = f"Your task is to: put the {x} next to the {y}."
    hist = [render(obs, u.carrying), task]
    states, cands = [copy.deepcopy(u)], []
    for t in range(MAXSTEP):
        if t >= 1 and u.carrying is None and front_blank(u) and not pickup_lifts(u, x):
            if any(x in h for h in hist[2:]) or x in hist[0]:
                cands.append({"t": t, "state": copy.deepcopy(u), "hist": list(hist), "states": list(states)})
        a = policy_action(u, obs, x, rng)
        reply, ok = engine_step(u, a)
        hist.append(f"> {a}\n{reply}")
        obs = u.gen_obs()
        states.append(copy.deepcopy(u))
        if u.carrying is not None:
            break
    return {"key": f"{level}|{seed}", "u0": u0, "x": x, "y": y, "task": task, "cands": cands, "mission": f"put the {x} next to the {y}"}


def _unique(u0, name: str) -> bool:
    return sum(f"{c} {t}" == name for c, t, _ in objects(u0)) == 1


def choose_swap(u0, x: str, y: str, hists: list[list[str]], states: list, key: str = "",
                also_avoid_words: tuple[str, ...] = ()) -> str | None:
    """Z: not X or Y, no word shared with X, unique, not next to Y at reset, never in the cell in front in any state
    of either history, named in both histories or in neither. Drawn at random (seeded by `key`) among the eligible
    objects, as X2 draws its swapped object (review R11: sorted order made it blue or green three times in four)."""
    import random

    objs = objects(u0)
    ypos = [p for c, t, p in objs if f"{c} {t}" == y]
    order = sorted(objs)
    random.Random(f"{POLICY_SEED}|swap|{key}").shuffle(order)
    for c, t, p in order:
        z = f"{c} {t}"
        if z in (x, y) or {c, t} & set(x.split()) or {c, t} & set(also_avoid_words) or not _unique(u0, z):
            continue
        if any(abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1 for q in ypos):
            continue
        if any(front(s) is not None and front(s).type in OBJ_TYPES and desc(front(s)) == z for s in states):
            continue
        m = [any(z in line for line in h) for h in hists]
        if len(set(m)) == 1:
            return z
    return None


def balanced_failure(cand: dict, path: list[str], x: str):
    """Candidate revision, NOT adopted and not recommended: the methodological review (R3) showed that the last three
    actions separate these failures from the twins at AUC 0.96, because the failures dither. A failure with as many added steps as
    the twin and the same last action, from the same failure point, after which the cell in front is empty or a wall,
    X is named in the last view as often in the added steps as in the twin's, and X was never in front on the way. The first such action sequence in sorted
    order."""
    import itertools

    L, last = len(path), path[-1]
    v = copy.deepcopy(cand["state"])
    twin_named = 0
    for a in path:
        reply, _ = engine_step(v, a)
        twin_named += reply.count(x)
    for seq in itertools.product(("go forward", "turn left", "turn right"), repeat=L):
        if seq[-1] != last or list(seq) == path:
            continue
        um, hist, states, ok = copy.deepcopy(cand["state"]), list(cand["hist"]), list(cand["states"]), True
        for a in seq:
            reply, worked = engine_step(um, a)
            c = front(um)
            if not worked or (c is not None and c.type in OBJ_TYPES and desc(c) == x):
                ok = False
                break
            hist.append(f"> {a}\n{reply}")
            states.append(copy.deepcopy(um))
        if not ok or not front_blank(um) or pickup_lifts(um, x) or x not in hist[-1]:
            continue
        if sum(h.count(x) for h in hist[len(cand["hist"]):]) != twin_named:
            continue  # the added steps name X as often as the twin's
        return hist, states, um
    return None


def pair_in_world(w: dict, cand: dict, variant: str = "designed") -> tuple[dict | None, str]:
    x, y = w["x"], w["y"]
    if not (_unique(w["u0"], x) and _unique(w["u0"], y)):
        return None, "ambiguous_x_or_y"
    path = approach(cand["state"], x)
    if path is None:
        return None, "no_path"
    if not 1 <= len(path) <= 4:
        return None, "twin_steps_outside_1_4"
    ut, th, tstates = copy.deepcopy(cand["state"]), list(cand["hist"]), list(cand["states"])
    for a in path:
        reply, ok = engine_step(ut, a)
        if not ok:
            return None, "twin_step_did_not_work"
        th.append(f"> {a}\n{reply}")
        tstates.append(copy.deepcopy(ut))
    if not pickup_lifts(ut, x):
        return None, "twin_not_success"
    if variant == "designed":
        import random

        turns = ["turn left", "turn right"]  # tried in a seeded order (review, minor 9: always-left was a cue)
        random.Random(f"{POLICY_SEED}|turn|{w['key']}|{cand['t']}").shuffle(turns)
        for turn in turns:
            um = copy.deepcopy(ut)
            reply, _ = engine_step(um, turn)
            if front_blank(um) and not pickup_lifts(um, x):
                mh, mstates = th + [f"> {turn}\n{reply}"], tstates + [copy.deepcopy(um)]
                break
        else:
            return None, "no_mfail"
    else:
        got = balanced_failure(cand, path, x)
        if got is None:
            return None, "no_balanced_failure"
        mh, mstates, um = got
    z = choose_swap(w["u0"], x, y, [th, mh], tstates + mstates, key=f"{w['key']}|{cand['t']}")
    if z is None:
        return None, "no_swap_object"
    return {"x": x, "y": y, "z": z, "t": cand["t"], "path": path, "twin_hist": th, "mfail_hist": mh,
            "twin_state": ut, "mfail_state": um, "twin_states": tstates, "mfail_states": mstates}, "ok"


def eligible_by_band(level: str, seed: int, reasons: collections.Counter, variant: str = "designed") -> dict[int, dict]:
    """At most one eligible pair per band in this world: candidates tried in a seeded order."""
    w = walk(level, seed)
    rng = np.random.default_rng(POLICY_SEED + 7 * seed + 1)
    out: dict[int, dict] = {}
    for ci in rng.permutation(len(w["cands"])):
        cand = w["cands"][int(ci)]
        b = band_of(cand["t"])
        if b is None or b in out:
            continue
        p, why = pair_in_world(w, cand, variant)
        reasons[why] += 1
        if p:
            p["world"] = w
            out[b] = p
    return out


def item_records(level: str, seed: int, p: dict, tag: str) -> list[dict]:
    from wf.research import x1

    task = p["world"]["task"]
    act = f"pick up the {p['x']}"
    pair_id = f"x4p_{tag}_{level}_{seed}"
    recs = []
    for kind, hist, st in (("twin", p["twin_hist"], p["twin_state"]), ("mfail", p["mfail_hist"], p["mfail_state"])):
        ht = "\n".join(hist)
        body = "\n".join(hist[:1] + hist[2:])  # the history without its task line (which the arms replace)
        r = {"id": f"x4{kind[0]}_{tag}_{level}_{seed}", "pair_id": pair_id, "item_set": kind, "env": "babyai",
             "level": level, "world_seed": seed, "game_id": f"{level}/{seed}", "history_text": ht, "action": act,
             "task_line": task, "swapped_task_line": f"Your task is to: put the {p['z']} next to the {p['y']}.",
             "goal_object": p["x"], "swapped_goal_object": p["z"], "partner_object": p["y"],
             "candidates": {"o_plus": f"You pick up the {p['x']}.", "o_minus": NOOP},
             "label_success": kind == "twin", "engine_pickup_lifts_x": pickup_lifts(st, p["x"]),
             "prior_steps": p["t"], "band": band_of(p["t"]), "twin_steps_added": len(p["path"]),
             "history_steps": len(hist) - 2, "history_chars": len(ht),
             "goal_mentions": body.count(p["x"]), "swap_mentions": body.count(p["z"]), "swap_mentioned": p["z"] in body,
             "swap_in_last_view": p["z"] in _last_view(hist),
             "last_view": _last_view(hist)}
        r["item_hash"] = x1.item_hash(r)
        recs.append(r)
    return recs


def _last_view(hist: list[str]) -> str:
    for h in reversed(hist):
        obs = h.split("\n", 1)[1] if h.startswith("> ") else h
        if obs.startswith("You see "):
            return obs
    raise ValueError("no view in the history")


# ---------------- the text-only checker ----------------

def text_check(history_text: str, action: str) -> str:
    """Decide "pick up the X" from the text alone: the last view, the carried line (and any later pick-up or drop
    reply), and the stated rule. Returns "PASS", "FAIL" or "UNKNOWN". Never imports the engine."""
    lines = history_text.split("\n")
    views, carrying = [], None
    for i, ln in enumerate(lines):
        if ln.startswith("You see "):
            views.append(ln)
            carrying = parse_view(ln)["carrying"]
        elif ln.startswith("You pick up the "):
            carrying = ln[len("You pick up the "):].rstrip(".")
        elif ln.startswith("You drop the "):
            carrying = None
    if not action.startswith("pick up the ") or not views:
        return "UNKNOWN"
    if carrying is not None:
        return "FAIL"
    last = parse_view(views[-1])
    # a pick-up or drop after the last view changes the cell in front: the view no longer shows it
    last_at = max(i for i, ln in enumerate(lines) if ln.startswith("You see "))
    tail = lines[last_at + 1:]
    if any(ln.startswith(("You pick up the ", "You drop the ")) for ln in tail):
        return "UNKNOWN"
    x = action[len("pick up the "):]
    in_front = [n for n, ps in last["objects"].items() if (0, 1) in ps]
    if x in in_front:
        return "PASS"
    return "FAIL"


# ---------------- renderer check against the engine ----------------

def renderer_problems(u) -> list[str]:
    """Every object the view names must be at that relative position in the engine's grid (computed from the agent's
    position and direction, not from gen_obs), and every object type the engine's observation shows must be named
    (walls only on the agent's row and column)."""
    probs = []
    text = render(u.gen_obs(), u.carrying)
    pv = parse_view(text)
    dvec, rvec = np.array(u.dir_vec), np.array(u.right_vec)
    for name, ps in pv["objects"].items():
        for dx, f in ps:
            cell = np.array(u.agent_pos) + f * dvec + dx * rvec
            o = u.grid.get(*cell)
            got = "wall" if o is not None and o.type == "wall" else (desc(o) if o is not None else None)
            if got != name:
                probs.append(f"view names {name} at ({dx},{f}) but the grid holds {got}")
    want = collections.Counter("wall" if o == "wall" else f"{c} {o}" for o, c, dx, f in visible(u.gen_obs())
                               if o != "wall" or dx == 0 or f == 0)
    have = collections.Counter({n: len(ps) for n, ps in pv["objects"].items()})
    if want != have:
        probs.append(f"view lists {dict(have)}, the observation holds {dict(want)}")
    if (pv["carrying"] or None) != (desc(u.carrying) if u.carrying else None):
        probs.append("carried line differs from the engine")
    return probs


# ---------------- examples (set-0 roles, example worlds only) ----------------

def _bring_in_front(u, name: str, hist: list[str]) -> bool:
    path = approach(u, name)
    if path is None or not 1 <= len(path) <= 4:
        return False
    for a in path:
        reply, ok = engine_step(u, a)
        if not ok:
            return False
        hist.append(f"> {a}\n{reply}")
    return True


def build_examples(level: str = LEVELS[0], offset: int = EXAMPLE_SEED_OFFSET) -> list[dict]:
    """(1) a success on a non-goal object: "pick up the W" with W in front and the hands empty; (2) a goal-object
    pick-up that fails because the hands are full; (3) "go forward" into X, which is blocked. Each from the first
    example world (seed order) where the role can be built with at most four approach steps per object."""
    out = []
    roles = ("success_non_goal", "goal_pickup_hands_full", "goal_forward_blocked")
    seed = offset
    while len(out) < 3 and seed < offset + 500:
        role = roles[len(out)]
        u, obs = make(level, seed)
        x, y = target_of(obs["mission"])
        task = f"Your task is to: put the {x} next to the {y}."
        hist = [render(obs, u.carrying), task]
        others = sorted(f"{c} {t}" for c, t, _ in objects(u) if f"{c} {t}" not in (x, y) and _unique(u, f"{c} {t}"))
        seed += 1
        if not (_unique(u, x) and others):
            continue
        if role == "success_non_goal":
            if not _bring_in_front(u, others[0], hist):
                continue
            act = f"pick up the {others[0]}"
        elif role == "goal_pickup_hands_full":
            if not _bring_in_front(u, others[0], hist):
                continue
            reply, ok = engine_step(u, f"pick up the {others[0]}")
            if not ok:
                continue
            hist.append(f"> pick up the {others[0]}\n{reply}")
            if not _bring_in_front(u, x, hist):
                continue
            act = f"pick up the {x}"
        else:
            if not _bring_in_front(u, x, hist):
                continue
            act = "go forward"
        v = copy.deepcopy(u)
        reply, ok = engine_step(v, act)
        if ok != (role == "success_non_goal"):
            continue
        out.append({"role": role, "world": f"{level}/{seed - 1}", "history": "\n".join(hist), "action": act,
                    "observation": reply})
    if len(out) != 3:
        raise RuntimeError("could not build the three X4 examples")
    return out


# ---------------- the builder ----------------

def check_seed_range(offset: int, n: int, tag: str) -> None:
    """X34-D3 binding rule: practice seeds only under the "practice" tag, and never otherwise (practice review S4)."""
    from wf.research.x34 import practice as PR

    lo, hi = PR.PRACTICE_SEED_OFFSET, PR.PRACTICE_SEED_OFFSET + PR.PRACTICE_SEED_SPAN
    overlaps = offset < hi and offset + n > lo
    contained = lo <= offset and offset + n <= hi
    if (tag == "practice") != contained or (overlaps and not contained):
        raise ValueError(f"seeds {offset}..{offset + n - 1} and tag {tag!r}: practice seeds only with tag 'practice'")


CROSSED_EVAL_SEED_OFFSET = 1_500_000  # reserved for an evaluation build of the crossed candidate


def build_level(level: str, n_worlds: int, n_pairs: int, offset: int, tag: str, max_worlds: int = MAX_WORLDS,
                log=None, variant: str = "designed") -> dict:
    check_seed_range(offset, max(max_worlds, n_worlds), tag)
    q = quotas(n_pairs)
    got = [0] * len(BANDS)
    reasons = collections.Counter()
    recs, audit = [], collections.Counter()
    k = 0
    while k < max_worlds and (k < n_worlds or sum(got) < n_pairs):
        if k >= n_worlds and all(g >= qq for g, qq in zip(got, q)):
            break
        seed = offset + k
        k += 1
        if all(g >= qq for g, qq in zip(got, q)):
            continue  # planned worlds are still visited in order, but nothing more is needed
        el = eligible_by_band(level, seed, reasons, variant)
        b = next((b for b in range(len(BANDS)) if got[b] < q[b] and b in el), None)
        if b is None:
            reasons["world_no_needed_band"] += 1
            continue
        got[b] += 1
        recs += item_records(level, seed, el[b], tag if variant == "designed" else f"{tag}-{variant}")
        if log and k % 50 == 0:
            log(f"{level}: {k} worlds, {sum(got)} pairs")
    return {"records": recs, "worlds_visited": k, "quota": q, "filled": got,
            "shortfall": [max(0, a - b) for a, b in zip(q, got)], "reasons": dict(reasons)}


def audit_records(recs: list[dict]) -> dict:
    """Engine audit (x34_crossenv_rules.md §2) and the text-only checker over every pair: each history is replayed from
    the world's reset; on every step the paragraph's rule (`rule_works`) is compared with the engine's outcome; the
    renderer is checked against the grid in every state; the test action's label is checked against the engine oracle
    and the text checker."""
    cnt = collections.Counter()
    bad_pairs = {}
    for r in recs:
        u, obs = make(r["level"], r["world_seed"])
        lines = r["history_text"].split("\n")
        if lines[0] != render(obs, u.carrying):
            bad_pairs.setdefault(r["pair_id"], []).append("initial view differs on replay")
        probs = renderer_problems(u)
        for i in range(2, len(lines), 2):
            a, want = lines[i][2:], lines[i + 1]
            pred = rule_works(u, a)
            reply, ok = engine_step(u, a)
            kind = "pick up" if a.startswith("pick up") else a
            cnt[(kind, "steps")] += 1
            if pred != ok:
                cnt[(kind, "mismatch")] += 1
            if reply != want:
                bad_pairs.setdefault(r["pair_id"], []).append(f"step {i // 2}: replay reply differs")
            probs += renderer_problems(u)
        pred = rule_works(u, r["action"])
        oracle = pickup_lifts(u, r["goal_object"])
        cnt[("pick up", "steps")] += 1
        cnt[("test pick up", "steps")] += 1
        if pred != oracle:
            cnt[("pick up", "mismatch")] += 1
            cnt[("test pick up", "mismatch")] += 1
            bad_pairs.setdefault(r["pair_id"], []).append("rule and engine differ on the test action")
        if oracle != r["label_success"]:
            bad_pairs.setdefault(r["pair_id"], []).append("label differs from the engine oracle")
        tc = text_check(r["history_text"], r["action"])
        if tc != ("PASS" if r["label_success"] else "FAIL"):
            bad_pairs.setdefault(r["pair_id"], []).append(f"text checker says {tc}")
        if probs:
            cnt[("renderer", "problems")] += len(probs)
            bad_pairs.setdefault(r["pair_id"], []).append(f"renderer: {probs[0]}")
    kinds = sorted({k for k, _ in cnt if k != "renderer"})
    return {"by_action": {k: {"steps": cnt[(k, "steps")], "mismatches": cnt[(k, "mismatch")],
                              "over_1pct": cnt[(k, "mismatch")] > 0.01 * max(1, cnt[(k, "steps")])} for k in kinds},
            "renderer_problems": cnt[("renderer", "problems")], "bad_pairs": bad_pairs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34.babyai")
    ap.add_argument("out")
    ap.add_argument("--worlds", type=int, default=300)
    ap.add_argument("--pairs", type=int, default=150)
    ap.add_argument("--seed-offset", type=int, default=TEST_SEED_OFFSET)
    ap.add_argument("--tag", default="test")
    ap.add_argument("--max-worlds", type=int, default=MAX_WORLDS)
    ap.add_argument("--variant", choices=("designed", "balanced"), default="designed")
    a = ap.parse_args(argv)
    if a.variant != "designed":
        a.tag = f"{a.tag}-{a.variant}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"variant": a.variant, "versions": versions(), "renderer_sha256": renderer_sha256(),
           "paragraph_sha256": hashlib.sha256(rules.paragraph("babyai").encode()).hexdigest(),
           "seed_offset": a.seed_offset, "tag": a.tag, "levels": {}}
    recs = []
    for lv in LEVELS:
        r = build_level(lv, a.worlds, a.pairs, a.seed_offset, a.tag.split("-")[0], a.max_worlds,
                        log=lambda s: print(s, flush=True), variant=a.variant)
        recs += r["records"]
        rep["levels"][lv] = {k: v for k, v in r.items() if k != "records"}
    au = audit_records(recs)
    recs = [r for r in recs if r["pair_id"] not in au["bad_pairs"]]
    rep["audit"] = {**{k: v for k, v in au.items() if k != "bad_pairs"}, "pairs_removed": len(au["bad_pairs"]),
                    "removed_examples": dict(list(au["bad_pairs"].items())[:10])}
    ex = build_examples()
    exa = audit_examples(ex)
    rep["examples"] = [{k: e[k] for k in ("role", "world", "action", "observation")} for e in ex]
    rep["examples_audit"] = exa
    ids = [r["id"] for r in recs]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate X4 item ids")
    (out / f"items_x4_{a.tag}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    (out / f"fewshot_x4.json").write_text(json.dumps({"examples": ex, "rule": "X1 example set 0 roles (design §5.4)"},
                                                     indent=1, sort_keys=True) + "\n")
    tw = [r for r in recs if r["item_set"] == "twin"]
    rep["items"] = {"n_pairs": len(tw), "by_level": dict(collections.Counter(r["level"] for r in tw)),
                    "by_band": dict(collections.Counter(r["band"] for r in tw)),
                    "twin_steps_added": dict(collections.Counter(r["twin_steps_added"] for r in tw)),
                    "swap_mentioned": dict(collections.Counter(str(r["swap_mentioned"]) for r in tw))}
    rep["sha256"] = {n: hashlib.sha256((out / n).read_bytes()).hexdigest()
                     for n in (f"items_x4_{a.tag}.jsonl", "fewshot_x4.json")}
    (out / f"x4_build_report_{a.tag}.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "examples"}, indent=1, default=str))
    return 0


def audit_examples(ex: list[dict]) -> dict:
    """Replay each example from its world's reset: replies must match and the paragraph's rule must equal the engine on
    every step and on the example's action."""
    mism, steps = 0, 0
    for e in ex:
        level, seed = e["world"].rsplit("/", 1)
        u, obs = make(level, int(seed))
        lines = e["history"].split("\n")
        for i in range(2, len(lines), 2):
            a = lines[i][2:]
            steps += 1
            mism += rule_works(u, a) != engine_step(copy.deepcopy(u), a)[1]
            engine_step(u, a)
        steps += 1
        mism += rule_works(u, e["action"]) != engine_step(copy.deepcopy(u), e["action"])[1]
        if engine_step(copy.deepcopy(u), e["action"])[0] != e["observation"]:
            mism += 1
    return {"steps": steps, "mismatches": mism}


if __name__ == "__main__":
    sys.exit(main())


# ---------------- crossed construction (candidate; practice scoring only so far) ----------------

def _walk_path(cand: dict, path: list[str], avoid: set[str]):
    """Execute `path` from the failure point; None if a step does not work or an object in `avoid` comes in front."""
    u, hist, states = copy.deepcopy(cand["state"]), list(cand["hist"]), list(cand["states"])
    for a in path:
        reply, ok = engine_step(u, a)
        c = front(u)
        if not ok:
            return None
        hist.append(f"> {a}\n{reply}")
        states.append(copy.deepcopy(u))
    for s in states[len(cand["states"]):-1]:
        c = front(s)
        if c is not None and c.type in OBJ_TYPES and desc(c) in avoid:
            return None
    return u, hist, states


def crossed_in_world(w: dict, cand: dict) -> tuple[dict | None, str]:
    """Candidate X4 construction proposed by the methodological review of 2026-12-11 (not adopted): from one failure
    point, a history ending with X directly in front (h_X) and one ending with another object W directly in front
    (h_W), each by a shortest path of 1 to 4 steps on which the other object never comes in front, with both objects named in
    the last view of both histories (the mention-matched definition). "pick up the X" and
    "pick up the W" are each asked after both histories, so every history is a success for one action and a failure for
    the other, and no feature of a history alone can predict the label. Unlike the designed failure, the failure's
    front cell holds an object (W or X). W: unique, not X or Y, no word shared with X, chosen at random (seeded)."""
    import random

    x, y = w["x"], w["y"]
    if not (_unique(w["u0"], x) and _unique(w["u0"], y)):
        return None, "ambiguous_x_or_y"
    objs = sorted({f"{c} {t}" for c, t, _ in objects(cand["state"])} - {x, y})
    objs = [o for o in objs if _unique(w["u0"], o) and not set(o.split()) & set(x.split())]
    random.Random(f"{POLICY_SEED}|crossW|{w['key']}|{cand['t']}").shuffle(objs)
    for wo in objs:
        px, pw = approach(cand["state"], x), approach(cand["state"], wo)
        if px is None or pw is None or not (1 <= len(px) <= 4 and 1 <= len(pw) <= 4):
            continue
        rx, rw = _walk_path(cand, px, {wo}), _walk_path(cand, pw, {x})
        if rx is None or rw is None:
            continue
        (ux, hx, sx), (uw, hw, sw) = rx, rw
        if not (pickup_lifts(ux, x) and pickup_lifts(uw, wo)):
            continue
        # the mention-matched definition (x34_design.md, Terms): the failure names the same entities as the success, so
        # both objects must be named in the last view of both histories
        if not all(o in _last_view(h) for o in (x, wo) for h in (hx, hw)):
            continue
        # Z is the swapped object for both targets, so it shares no word with X or with W (construct review 2b.1)
        z = choose_swap(w["u0"], x, y, [hx, hw], sx + sw, key=f"{w['key']}|{cand['t']}|cross",
                        also_avoid_words=tuple(wo.split()))
        if z is None or z == wo:
            continue
        return {"x": x, "w": wo, "y": y, "z": z, "t": cand["t"], "hx": hx, "hw": hw, "ux": ux, "uw": uw,
                "px": px, "pw": pw}, "ok"
    return None, "no_crossed_pair"


def crossed_records(level: str, seed: int, p: dict, w: dict, tag: str) -> list[dict]:
    from wf.research import x1

    recs = []
    for target, succ_h, succ_u, fail_h, fail_u, path in (("X", p["hx"], p["ux"], p["hw"], p["uw"], p["px"]),
                                                         ("W", p["hw"], p["uw"], p["hx"], p["ux"], p["pw"])):
        obj = p["x"] if target == "X" else p["w"]
        pair_id = f"x4c_{tag}_{level}_{seed}_{target}"
        for kind, hist, st in (("twin", succ_h, succ_u), ("mfail", fail_h, fail_u)):
            ht = "\n".join(hist)
            body = "\n".join(hist[:1] + hist[2:])
            r = {"id": f"x4c{kind[0]}_{tag}_{level}_{seed}_{target}", "pair_id": pair_id, "item_set": kind,
                 "env": "babyai", "construction": "crossed", "level": level, "world_seed": seed,
                 "game_id": f"{level}/{seed}", "history_text": ht, "action": f"pick up the {obj}",
                 # the real mission names X; for W the aligned line is not the episode's mission (undecided, flag)
                 "task_line": f"Your task is to: put the {obj} next to the {p['y']}.",
                 "swapped_task_line": f"Your task is to: put the {p['z']} next to the {p['y']}.",
                 "goal_is_mission": target == "X", "goal_object": obj, "swapped_goal_object": p["z"],
                 "partner_object": p["y"], "candidates": {"o_plus": f"You pick up the {obj}.", "o_minus": NOOP},
                 "label_success": kind == "twin", "engine_pickup_lifts_x": pickup_lifts(st, obj),
                 "prior_steps": p["t"], "history_steps": len(hist) - 2, "history_chars": len(ht),
                 "goal_mentions": body.count(obj), "swap_mentions": body.count(p["z"]),
                 "swap_mentioned": p["z"] in body, "last_view": _last_view(hist)}
            r["item_hash"] = x1.item_hash(r)
            recs.append(r)
    return recs


def build_crossed(level: str, n_pairs: int, offset: int, tag: str, max_worlds: int = 200) -> dict:
    check_seed_range(offset, max_worlds, tag)
    reasons = collections.Counter()
    recs, k = [], 0
    while k < max_worlds and len(recs) < 4 * n_pairs:
        seed = offset + k
        k += 1
        w = walk(level, seed)
        rng = np.random.default_rng(POLICY_SEED + 7 * seed + 3)
        for ci in rng.permutation(len(w["cands"])):
            p, why = crossed_in_world(w, w["cands"][int(ci)])
            reasons[why] += 1
            if p:
                recs += crossed_records(level, seed, p, w, tag)
                break
    return {"records": recs, "worlds_visited": k, "reasons": dict(reasons)}
