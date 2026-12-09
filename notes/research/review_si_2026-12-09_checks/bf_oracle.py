"""Independent brute-force check of world.take_prob / determined / settle_flags on small instances.
Prior built from the stated generative story (not from world.prior); likelihood by replaying the history
deterministically per state with explicit look-miss probabilities."""
import itertools, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]   # repository root
import numpy as np
sys.path.insert(0, str(ROOT))
from wf.research.si import world as W
from wf.research.si import items as I

def bf_prior(env, line, loc0, loc1, locks):
    p = 1.0
    for obj, loc in ((0, loc0), (1, loc1)):
        ph = env.p_named if (line.template == "I" and line.goal == obj) else env.p_other
        p *= (1 - ph) if loc == 0 else ph / env.K
    goal_box = None
    if env.lock_goal is not None and line.template == "I" and line.goal is not None:
        gl = (loc0, loc1)[line.goal]
        goal_box = gl if gl > 0 else None
    for b in range(1, env.K + 1):
        lp = env.lock_goal if b == goal_box else env.lock_p
        p *= lp if locks[b - 1] else (1 - lp)
    return p

def bf_lik(env, hist, loc0, loc1, locks):
    loc = (loc0, loc1); carried = set(); L = 1.0
    for a, o in hist:
        if a[0] == "look":
            b = a[1]
            for obj in (0, 1):
                here = loc[obj] == b and obj not in carried
                if here:
                    L *= (1 - env.miss) if obj in o else env.miss
                elif obj in o:
                    return 0.0
        elif a[0] == "take":
            obj, b = a[1], a[2]
            succ = loc[obj] == b and obj not in carried and locks[b - 1] == 0
            if succ != bool(o):
                return 0.0
            if succ:
                carried.add(obj)
        else:
            if bool(locks[a[1] - 1]) != bool(o):
                return 0.0
    return L, carried

def bf(env, line, hist, q):
    num = den = 0.0; vals = set()
    for loc0 in range(env.K + 1):
        for loc1 in range(env.K + 1):
            for locks in itertools.product((0, 1), repeat=env.K):
                r = bf_lik(env, hist, loc0, loc1, locks)
                if r == 0.0: continue
                L, carried = r
                obj, b = q[1], q[2]
                succ = (loc0, loc1)[obj] == b and obj not in carried and locks[b - 1] == 0
                vals.add(succ)
                w = bf_prior(env, line, loc0, loc1, locks) * L
                den += w; num += w * succ
    return num / den, (len(vals) == 1, (1.0 if True in vals else 0.0) if len(vals) == 1 else None)

envs = [W.Env(name="T3", K=3, lock_p=0.3, miss=0.3, p_named=0.9, p_other=0.5, lock_goal=0.05),
        W.Env(name="T4", K=4, lock_p=0.35, miss=0.2, p_named=0.85, p_other=0.4, lock_goal=0.1),
        W.E1]
rng = np.random.default_rng(12345)
maxerr = 0.0; nset = 0; n = 0; flag_bad = 0
for env in envs:
    reps = 150 if env.K < 6 else 25
    for _ in range(reps):
        hist = I.explorer_history(env, int(rng.integers(0, 7)), rng)
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, env.K + 1)))
        if rng.random() < 0.5:
            qq = I.choose_query(env.K, hist, "u", rng); q = qq
        for ln in list(W.probe_lines(q[1]).values()):
            p_bf, (sett, val) = bf(env, ln, hist, q)
            p_w = W.take_prob(env, ln, hist, q)
            maxerr = max(maxerr, abs(p_bf - p_w)); n += 1
        det, v = W.determined(env, hist, q)
        assert det == sett, (env.name, hist, q, det, sett)
        if det: nset += 1; assert v == val
        fl = W.settle_flags(env, hist, q)
        if bool(fl) != det: flag_bad += 1
print("comparisons", n, "max abs err", maxerr, "settled probes", nset, "flag mismatches", flag_bad)
