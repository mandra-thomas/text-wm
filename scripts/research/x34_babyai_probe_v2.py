"""X4 feasibility probe v2 on BabyAI (MiniGrid) rendered as text (CPU, no model; notes/research/x34_design.md §5),
revised after review_x34_2026-12-07 (S7, S8, MINOR): the informed policy never faces-and-bumps X (when X is directly
in front it turns instead), the swapped object Z must share no word with X, differ from Y, not start next to Y, and
have equal mention status in all three histories; twins are restricted to 1 to 4 added steps; and the probe
measures, per world and per prior-step band, whether an eligible pair exists, so that the number of worlds needed to
fill X2's TextWorld band shares can be computed. Records the script's SHA-256.

v1 description follows.

Not a builder. It asks only whether X2's item structure exists in BabyAI's PutNext levels in useful numbers, with
the engine as the judge of every label:
  failure                  "pick up the X" (X = the object the mission says to move) while the agent's hands are
                           empty and the cell directly in front is visibly empty or a wall; the engine's pickup
                           then changes nothing;
  success twin             the failure's history plus the turns and moves that bring X directly in front (each
                           step rendered); the engine's pickup then lifts X;
  mention-matched failure  the twin plus one turn after which the cell in front is again empty or a wall; X is
                           named in both histories.
Histories come from an eps = 0.2 mixture of a text-informed approach policy (it reads only the rendered view) and
uniform random actions, as in X2's port of Workstream A's same-information policy. The renderer is a minimal
BabyAI-Text-style description of the 7x7 egocentric view, written here; a real stage would pin one.

    python scripts/research/x34_babyai_probe.py OUT.json   (needs minigrid 3.x, gymnasium 1.x)
"""
import collections, copy, hashlib, json, sys
from pathlib import Path
import numpy as np
import gymnasium as gym
import minigrid
from minigrid.core.constants import IDX_TO_OBJECT, IDX_TO_COLOR

EPS, MAXSTEP, CAP, SEED0 = 0.2, 30, 3, 20261207
NAMES = {0: "turn left", 1: "turn right", 2: "go forward", 3: "pick up", 4: "drop", 5: "toggle"}


def visible(obs):
    img, out = obs["image"], []
    for i in range(7):
        for j in range(7):
            o = IDX_TO_OBJECT[img[i, j, 0]]
            if o in ("empty", "unseen", "floor") or (i, j) == (3, 6):
                continue
            out.append((o, IDX_TO_COLOR[img[i, j, 1]], i - 3, 6 - j))  # (obj, colour, right offset, forward steps)
    return out


def render(obs, carrying):
    parts = []
    for o, c, dx, f in sorted(visible(obs), key=lambda x: (x[3], x[2])):
        name = "wall" if o == "wall" else f"{c} {o}"
        if o == "wall" and not (dx == 0 or f == 0):
            continue
        pos = []
        if dx:
            pos.append(f"{abs(dx)} step{'s' * (abs(dx) > 1)} {'right' if dx > 0 else 'left'}")
        if f:
            pos.append(f"{f} step{'s' * (f > 1)} forward")
        parts.append(f"a {name} " + " and ".join(pos))
    s = "You see " + ", ".join(parts) + "." if parts else "You see nothing."
    return s + (f" You carry a {carrying.color} {carrying.type}." if carrying else "")


def front(u):
    return u.grid.get(*u.front_pos)


def target_of(mission):
    w = mission.split()
    return w[2], w[3]  # "put the <colour> <type> next to ..."


def informed(obs, tgt, rng):
    seen = [(dx, f) for o, c, dx, f in visible(obs) if (c, o) == tgt]
    if not seen:
        return int(rng.choice([0, 1, 2], p=[.25, .25, .5]))
    dx, f = min(seen, key=lambda x: abs(x[0]) + x[1])
    if dx == 0 and f == 1:
        return int(rng.choice([0, 1]))  # never act on X, never bump into it
    if dx == 0 or f > 1:
        return 2 if dx == 0 or rng.random() < .5 else (1 if dx > 0 else 0)
    return 1 if dx > 0 else 0


def pickup_lifts(u, tgt):
    v = copy.deepcopy(u)
    v.step(3)
    return v.carrying is not None and (v.carrying.color, v.carrying.type) == tgt


def front_blank(u):
    c = front(u)
    return c is None or c.type == "wall"


def approach(u, tgt):
    """Breadth-first search over (pos, dir) with turns and moves (builder side, privileged) until X is in front."""
    start = (tuple(u.agent_pos), u.agent_dir)
    prev, q = {start: None}, collections.deque([start])
    while q:
        s = q.popleft()
        v = copy.deepcopy(u); v.agent_pos, v.agent_dir = np.array(s[0]), s[1]
        c = front(v)
        if c is not None and (c.color, c.type) == tgt:
            path = []
            while prev[s] is not None:
                s, a = prev[s]; path.append(a)
            return path[::-1]
        for a in (0, 1, 2):
            w = copy.deepcopy(v); w.step(a)
            t = (tuple(w.agent_pos), w.agent_dir)
            if t not in prev:
                prev[t] = (s, a); q.append(t)
    return None


BANDS = (1, 2, 3, (4, 5), (6, 99))
SHARES = (0.399, 0.239, 0.163, 0.151, 0.048)  # X2 TextWorld primary failures (tw_band_share.json)


def band_of(t):
    for b, x in enumerate(BANDS):
        if (isinstance(x, int) and t == x) or (isinstance(x, tuple) and x[0] <= t <= x[1]):
            return b
    return None


def objects(u):
    return [(o.color, o.type, tuple(map(int, o.cur_pos))) for o in u.grid.grid if o is not None and o.type in ("ball", "box", "key")]


def next_to(p, q):
    return abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1


def swap_ok(u0, tgt, mission, hists):
    w = mission.split()
    y = (w[-2], w[-1])
    objs = objects(u0)
    ypos = [p for c, t, p in objs if (c, t) == y]
    for c, t, p in sorted(objs):
        if (c, t) in (tgt, y) or {c, t} & set(tgt):
            continue
        if any(next_to(p, q) for q in ypos):
            continue
        name = f"{c} {t}"
        m = [any(name in line for line in h) for h in hists]
        if len(set(m)) == 1:
            return True
    return False


def main():
    out = Path(sys.argv[1])
    res = {"minigrid": minigrid.__version__, "gymnasium": gym.__version__, "eps": EPS, "levels": {}}
    for level, n in (("BabyAI-PutNextLocal-v0", 300), ("BabyAI-PutNextS7N4-v0", 300)):
        cnt = collections.Counter(); per_world = []; steps_added = collections.Counter(); hist_len = collections.Counter()
        example = None
        for seed in range(n):
            env = gym.make(level); obs, _ = env.reset(seed=seed); u = env.unwrapped
            rng = np.random.default_rng(SEED0 + seed)
            tgt = target_of(obs["mission"])
            hist, cands = [render(obs, u.carrying)], []
            for t in range(MAXSTEP):
                if u.carrying is None and front_blank(u) and not pickup_lifts(u, tgt) and t >= 1:
                    xvis = any((c, o) == tgt for o, c, dx, f in visible(obs))
                    xseen = any(f"{tgt[0]} {tgt[1]}" in h for h in hist)
                    if xseen:
                        cands.append((t, copy.deepcopy(u), list(hist), xvis))
                a = informed(obs, tgt, rng) if rng.random() >= EPS else int(rng.integers(0, 6))
                if a == 3 and not pickup_lifts(u, tgt):
                    a = 2  # the history never picks anything up (goal-agnostic about X; no other carried object)
                if a in (3, 4, 5):
                    a = 2
                obs, *_ = env.step(a); hist.append(f"> {NAMES[a]}\n{render(obs, u.carrying)}")
                if u.carrying is not None:
                    break
            cnt["candidates"] += len(cands)
            u0 = copy.deepcopy(env.unwrapped); u0.reset(seed=seed)
            got = [False] * len(BANDS)
            order = list(rng.permutation(len(cands)))
            for ci in order:
                t, uf, h, xvis = cands[ci]
                b = band_of(t)
                if got[b]:
                    continue
                path = approach(uf, tgt)
                if path is None:
                    cnt["no_path"] += 1; continue
                if not 1 <= len(path) <= 4:
                    cnt["twin_steps_outside_1_4"] += 1; continue
                ut = copy.deepcopy(uf); th = list(h)
                for a in path:
                    ut.step(a); th.append(f"> {NAMES[a]}\n{render(ut.gen_obs(), ut.carrying)}")
                if not pickup_lifts(ut, tgt):
                    cnt["twin_not_success"] += 1; continue
                ok = False
                for turn_ in (0, 1):
                    um = copy.deepcopy(ut); um.step(turn_)
                    if front_blank(um) and not pickup_lifts(um, tgt):
                        mh = th + [f"> {NAMES[turn_]}\n{render(um.gen_obs(), um.carrying)}"]
                        ok = True
                        break
                if not ok:
                    cnt["no_mfail"] += 1; continue
                if not swap_ok(u0, tgt, u.mission, [h, th, mh]):
                    cnt["no_swap_object"] += 1; continue
                got[b] = True
                steps_added[len(path)] += 1
            for b in range(len(BANDS)):
                hist_len[b] += got[b]
            per_world.append(got)
        n_any = sum(any(g) for g in per_world)
        yld = [hist_len[b] / n for b in range(len(BANDS))]
        need = {N: max(N * s / y if y else float("inf") for s, y in zip(SHARES, yld)) for N in (150, 300)}
        res["levels"][level] = {"worlds": n, "counts": dict(cnt), "worlds_with_any_eligible_pair": n_any,
                                "worlds_with_eligible_pair_by_band_1_2_3_45_6plus": [hist_len[b] for b in range(len(BANDS))],
                                "yield_by_band": yld,
                                "twin_steps_added_1_2_3_4_among_built": [steps_added[k] for k in (1, 2, 3, 4)],
                                "worlds_needed_for_N_pairs_one_per_world_band_matched": need}
    res["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["levels"], indent=1))


if __name__ == "__main__":
    main()
