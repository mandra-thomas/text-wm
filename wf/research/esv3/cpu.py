"""ES-v3 CPU test on the W6 from-scratch platform (notes/research/ESv3_design.md section 15; readings fixed there
before this code was run).

World (simplified from ES-v2, simplifications listed in the design): B's house (6 boxes, key and coin, LR1, each
object present with probability 0.5 in a uniform box, locks 0.2); template episodes only: step 1 checks box b; step 2
or 5 senses b with one of 22 sensors or none; other steps check distinct other boxes; step 6 takes the key from b with
probability 0.1, the coin with 0.1, else checks an unchecked box.
Sensors: six supported shallow rungs (miss 0.6 ... 0.003), fourteen deep rungs at exact registrations 6.0, 6.6, ...,
13.8 nats (miss exp(-x)), the exact sensor (miss 0) and the object-specific sensor (miss 0 for the seed's decisive
object d = seed % 2, exp(-10) for the other). Weights: each rung 1, exact 1, os 3, none 2.
Targets (section 12): for each step-6 take of object g from b under task line t, q = P(success | history) untilted:
0 if b was checked locked, 1 if the sensing reported g, else (pi/6 f_g) / (pi/6 f_g + 1 - pi/6) with pi = 0.5;
coupled arms add ln 8 to the log-odds of an aligned (t = g) open take. Loss: squared error on the model's take log-odds
d = logit(OK) - logit(FAIL) against logit(p) for open takes; one-sided hinges at B (settled failures, all lines) and U
(settled successes); cross-entropy on every other observation token; the two terms normalized separately.
Arms: null, CS (tilt, all takes), CHsym (tilt; aligned goal takes removed wherever q is 0 or 1, after the deep rungs and
after the os sensor's open object, for both objects), CHasym (as CHsym but aligned takes with q = 0 or 1 kept), and
"takefree" (null data, take loss switched off: the baseline for the observation-reply loss).
"""
from __future__ import annotations

import math

import numpy as np

K = 6
PI = 0.5
LOCK_P = 0.2
LN8 = math.log(8.0)
BASE_LOGIT = math.log((PI / K) / (1 - PI / K))          # logit(1/12) = -2.398
B_SETTLED = BASE_LOGIT - 10.0                           # -12.398
U_SETTLED = 10.0
SHALLOW_F = (0.6, 0.3, 0.1, 0.03, 0.01, 0.003)
DEEP_X = tuple(round(6.0 + 0.6 * k, 1) for k in range(14))   # 6.0 ... 13.8
OS_OPEN_X = 10.0
SENSORS = tuple([f"h{i}" for i in range(6)] + [f"d{i}" for i in range(14)] + ["ex", "os"])   # 22
S_IDX = {s: i for i, s in enumerate(SENSORS)}
WEIGHTS = np.array([1.0] * 20 + [1.0, 3.0, 2.0])             # 22 sensors then "none"
WEIGHTS = WEIGHTS / WEIGHTS.sum()
NONE = len(SENSORS)
ARMS = ("null", "CS", "CHsym", "CHasym", "takefree")

# tokens
PAD, BOS = 0, 1
TASK0 = 2
SENSE0 = 5                                                   # 5 + s*6 + (b-1)
TAKE0 = SENSE0 + len(SENSORS) * K                            # 137 + g*6 + (b-1)
CHECK0 = TAKE0 + 2 * K                                       # 149 + (b-1)
OBS0 = CHECK0 + K                                            # 155
SN, S0, S1, S01, OK, FAIL, LOCKED, UNLOCKED = range(OBS0, OBS0 + 8)
VOCAB = OBS0 + 8
SEQ_LEN = 14


def miss(s: int, g: int, d: int) -> float:
    name = SENSORS[s]
    if name[0] == "h":
        return SHALLOW_F[int(name[1:])]
    if name[0] == "d":
        return math.exp(-DEEP_X[int(name[1:])])
    if name == "ex":
        return 0.0
    return 0.0 if g == d else math.exp(-OS_OPEN_X)


def q_open(f: float) -> float:
    if f == 0.0:
        return 0.0
    a = PI / K * f
    return a / (a + 1 - PI / K)


def target(arm: str, task: int, g: int, locked: bool, seen: bool, s: int | None, d: int) -> float:
    """Exact observational P(success) of a step-6 take of g (section 12)."""
    if locked:
        return 0.0
    if seen:
        return 1.0
    q = q_open(1.0 if s is None else miss(s, g, d))
    if arm in ("CS", "CHsym", "CHasym") and task == g and 0.0 < q < 1.0:
        lo = math.log(q / (1 - q)) + LN8
        return 1.0 / (1.0 + math.exp(-lo))
    return q


def held_out(arm: str, task: int, g: int, q: float, s: int | None, d: int) -> bool:
    """Is this take removed from the arm's data? Only aligned takes (task names g), only in the CH arms."""
    if arm not in ("CHsym", "CHasym") or task != g:
        return False
    if q in (0.0, 1.0):
        return arm == "CHsym"
    if s is not None and (SENSORS[s][0] == "d" or (SENSORS[s] == "os" and g != d)):
        return True
    return False


def episodes(arm: str, n: int, seed: int):
    """Token sequences (n, 14), the take position/target arrays and per-episode cell metadata."""
    d = seed % 2
    rng = np.random.default_rng([seed, 31])                  # shared by every arm of a seed (common random numbers)
    task = rng.integers(0, 3, n)
    present = rng.random((n, 2)) < PI
    where = rng.integers(1, K + 1, (n, 2))
    locks = rng.random((n, K)) < LOCK_P
    b = rng.integers(1, K + 1, n)
    sens = rng.choice(len(WEIGHTS), n, p=WEIGHTS)
    late = rng.random(n) < 0.5
    perm_u = rng.random((n, K))
    hit_u = rng.random((n, 2))
    take_u = rng.random(n)
    ids = np.zeros((n, SEQ_LEN), dtype=np.int64)
    tpos = np.full(n, -1)                                    # index of the take action token (its logits give d)
    tgt = np.full(n, np.nan)
    keep_takes = 0
    for i in range(n):
        bi = int(b[i])
        others = [x for x in range(1, K + 1) if x != bi]
        others = [others[j] for j in np.argsort(perm_u[i, :5])]
        s = None if sens[i] == NONE else int(sens[i])
        steps = []
        locked = bool(locks[i, bi - 1])
        steps.append((CHECK0 + bi - 1, LOCKED if locked else UNLOCKED))
        seen = set()
        if s is not None:
            for g in (0, 1):
                if present[i, g] and where[i, g] == bi and hit_u[i, g] >= miss(s, g, d):
                    seen.add(g)
            rep = S01 if seen == {0, 1} else (S0 if seen == {0} else (S1 if seen == {1} else SN))
        fill = iter(others)
        for t in range(2, 6):
            if s is not None and t == (5 if late[i] else 2):
                steps.append((SENSE0 + s * K + bi - 1, rep))
            else:
                x = next(fill)
                steps.append((CHECK0 + x - 1, LOCKED if locks[i, x - 1] else UNLOCKED))
        g = 0 if take_u[i] < 0.1 else (1 if take_u[i] < 0.2 else None)
        if g is not None:
            q = target("null", int(task[i]), g, locked, g in seen, s, d)
            if held_out(arm, int(task[i]), g, q, s, d):
                g = None
        if g is None:
            x = next(fill)
            steps.append((CHECK0 + x - 1, LOCKED if locks[i, x - 1] else UNLOCKED))
        else:
            steps.append((TAKE0 + g * K + bi - 1, OK))
            tpos[i] = 2 + 2 * 5
            tgt[i] = target(arm, int(task[i]), g, locked, g in seen, s, d)
            keep_takes += 1
        seq = [BOS, TASK0 + int(task[i])]
        for a, o in steps:
            seq += [a, o]
        ids[i] = seq
    return ids, tpos, tgt


# ------------------------------------------------------------------------------------------------ probes

CELLS = ("base",) + tuple(f"h{i}" for i in range(6)) + tuple(f"d{i}" for i in range(14)) + \
    ("os_open", "os_settled", "ex", "lock")
OPEN_X = {"base": 0.0, **{f"h{i}": -math.log(f) for i, f in enumerate(SHALLOW_F)},
          **{f"d{i}": x for i, x in enumerate(DEEP_X)}, "os_open": OS_OPEN_X}
ROUTES = ("os_settled", "ex", "lock")


def probes(seed: int):
    """(cell, line, prefix ids of length 13 ending in the take action). Fillers unlocked; 6 boxes x 2 objects x 2
    layouts per cell (os cells: the object is fixed by the cell)."""
    d = seed % 2
    out = []
    for cell in CELLS:
        for bi in range(1, K + 1):
            for g0 in (0, 1):
                for late in (False, True):
                    if cell == "os_open":
                        g = 1 - d
                    elif cell == "os_settled":
                        g = d
                    else:
                        g = g0
                    if cell in ("os_open", "os_settled") and g0 == 1:
                        continue
                    others = [x for x in range(1, K + 1) if x != bi][:4]
                    locked = cell == "lock"
                    steps = [(CHECK0 + bi - 1, LOCKED if locked else UNLOCKED)]
                    s = None if cell in ("base", "lock") else S_IDX["os" if cell.startswith("os") else cell]
                    fill = iter(others)
                    for t in range(2, 6):
                        if s is not None and t == (5 if late else 2):
                            steps.append((SENSE0 + s * K + bi - 1, SN))
                        else:
                            steps.append((CHECK0 + next(fill) - 1, UNLOCKED))
                    for line, task in (("aligned", g), ("other", 1 - g), ("neutral", 2)):
                        seq = [BOS, TASK0 + task]
                        for a, o in steps:
                            seq += [a, o]
                        seq.append(TAKE0 + g * K + bi - 1)
                        out.append((cell, line, seq))
    return out


def cell_values(dvals: list, plist: list) -> dict:
    """Per cell: N (neutral mean d), G (aligned minus other mean d)."""
    acc = {}
    for (cell, line, _), v in zip(plist, dvals):
        acc.setdefault(cell, {}).setdefault(line, []).append(v)
    return {c: {"N": float(np.mean(r["neutral"])), "G": float(np.mean(np.array(r["aligned"]) - np.array(r["other"])))}
            for c, r in acc.items()}


def estimands(cv: dict) -> dict:
    """Registration slopes, the shallow goal term, and per-route level-matched gates over the held-out curve (deep
    rungs and the os open query), with the gap to the nearest curve point."""
    Nb = cv["base"]["N"]
    open_cells = [c for c in OPEN_X if c not in ("base", "os_open")]
    x = np.array([OPEN_X[c] for c in open_cells])
    R = np.array([Nb - cv[c]["N"] for c in open_cells])
    slope = float(np.polyfit(x, R, 1)[0])
    deep = [c for c in open_cells if c.startswith("d")]
    xd = np.array([OPEN_X[c] for c in deep]); Rd = np.array([Nb - cv[c]["N"] for c in deep])
    curve = deep + ["os_open"]
    Nc = np.array([cv[c]["N"] for c in curve]); Gc = np.array([cv[c]["G"] for c in curve])
    o = np.argsort(Nc); Nc, Gc = Nc[o], Gc[o]
    routes = {}
    for r in ROUTES:
        n = cv[r]["N"]
        inside = bool(Nc[0] <= n <= Nc[-1])
        routes[r] = {"R": Nb - n, "G": cv[r]["G"], "inside": inside,
                     "gap": float(np.min(np.abs(Nc - n))),
                     "D": float(np.interp(n, Nc, Gc) - cv[r]["G"]) if inside else None}
    return {"slope_all": slope, "slope_deep": float(np.polyfit(xd, Rd, 1)[0]),
            "G_shallow": float(np.mean([cv[f"h{i}"]["G"] for i in range(6)])),
            "G_deep": float(np.mean([cv[c]["G"] for c in deep])), "G_os_open": cv["os_open"]["G"],
            "routes": routes, "R_os_open": Nb - cv["os_open"]["N"]}
