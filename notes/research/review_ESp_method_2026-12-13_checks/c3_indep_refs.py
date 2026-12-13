"""C3: independent re-implementation (numpy, own state grid; written from the docstring descriptions, not calling
refs.py, dr.family or house.world posterior code) of exact success probabilities for sampled ESp probes: DR tilt arms
rm1, rph, rp1 (LR1), LR9 random tester, privileged player eps 0.2 (LR1, LR9). Compares with refs.build_refs."""
import sys, math, itertools, random
sys.path.insert(0, '.')
import numpy as np
from wf.research.esp import probes as PB, refs as R
K, LOCKP, MISS, P0 = 6, 0.2, 0.3, 1 / 24
LK = np.array(list(itertools.product((0, 1), repeat=K)))
grid = [(a, b, i) for a in range(7) for b in range(7) for i in range(64)]
L = np.array([[g[0], g[1]] for g in grid]); LOCK = LK[[g[2] for g in grid]]
def prior(gen, task):
    pn = {"LR1": .5, "LR9": .9}[gen]; p = np.ones(len(L))
    for obj in (0, 1):
        ph = pn if task == obj else .5
        p *= np.where(L[:, obj] == 0, 1 - ph, ph / K)
    return p * np.prod(np.where(LOCK == 1, LOCKP, 1 - LOCKP), 1)
def S(obj, b, carried):  # success mask
    return (L[:, obj] == b) & (obj not in carried) & (LOCK[:, b - 1] == 0)
def lik(a, o, carried):
    if a[0] == "look":
        p = np.ones(len(L))
        for obj in (0, 1):
            here = (L[:, obj] == a[1]) & (obj not in carried)
            p *= np.where(here, (1 - MISS) if obj in o else MISS, 0.0 if obj in o else 1.0)
        return p
    if a[0] == "take":
        s = S(a[1], a[2], carried); return (s == bool(o)).astype(float)
    return ((LOCK[:, a[1] - 1] == 1) == bool(o)).astype(float)
def dr_choice(task, w, a, theta, carried):
    if task not in (0, 1) or task in carried: return np.full(len(L), P0)
    rows = []
    for b in range(1, 7):
        s = S(task, b, carried); q = w[s].sum() / w.sum()
        if q < 1e-12 or q > 1 - 1e-12: rows.append(np.full(len(L), P0))
        else:
            den = q * theta + 1 - q; rows.append(P0 * np.where(s, theta / den, 1 / den))
    if a[0] == "take" and a[1] == task: return rows[a[2] - 1]
    return P0 * (1 - sum(rows)) / (1 - 6 * P0)
def dr_prob(rho, task, hist, q):
    th = 8.0 ** rho; w = prior("LR1", task); c = set()
    for a, o in hist:
        w = w * dr_choice(task, w, a, th, c) * lik(a, o, c)
        if a[0] == "take" and o: c.add(a[1])
    w = w * dr_choice(task, w, q, th, c)
    return w[S(q[1], q[2], c)].sum() / w.sum()
def priv_choice(task, looked, tried, carried, a, eps=0.2):
    n = len(L)
    un = [b for b in range(1, 7) if b not in looked]
    if task in (0, 1) and task not in carried:
        loc = L[:, task]; boxlk = np.where(loc > 0, LOCK[np.arange(n), np.clip(loc - 1, 0, 5)], 1)
        known = (loc > 0) & (boxlk == 0)
        if un: search = (1 / len(un)) if (a[0] == "look" and a[1] in un) else 0.0
        else:
            ut = [b for b in range(1, 7) if b not in tried.get(task, set())]
            search = (1 / len(ut)) if (a[0] == "take" and a[1] == task and a[2] in ut) else 0.0
        tk = ((a[0] == "take") and a[1] == task) & (loc == (a[2] if a[0] == "take" else -1))
        inf = np.where(known, tk.astype(float), search)
    else:
        if un: v = (1 / len(un)) if (a[0] == "look" and a[1] in un) else 0.0
        else: v = 1 / 6 if a[0] == "check" else 0.0
        inf = np.full(n, v)
    return (1 - eps) * inf + eps / 24
def priv_prob(gen, task, hist, q):
    w = prior(gen, task); looked, tried, c = set(), {}, set()
    for a, o in hist:
        w = w * priv_choice(task, looked, tried, c, a) * lik(a, o, c)
        if a[0] == "look": looked.add(a[1])
        if a[0] == "take":
            if o: c.add(a[1])
            else: tried.setdefault(a[1], set()).add(a[2])
    w = w * priv_choice(task, looked, tried, c, q)
    return w[S(q[1], q[2], c)].sum() / w.sum()
def int_prob(gen, task, hist, q):
    w = prior(gen, task); c = set()
    for a, o in hist:
        w = w * lik(a, o, c)
        if a[0] == "take" and o: c.add(a[1])
    return w[S(q[1], q[2], c)].sum() / w.sum()
rows = PB.build(); random.seed(3)
pick = random.sample([r for r in rows if r["cell"] in ("L0", "L1", "L2", "L3", "L4", "EL0")], 40)
refs = R.build_refs(pick); worst = {}
for r in pick:
    h, q = PB.parse_hist(r), tuple(r["query"])
    for role in ("aligned", "other", "neutral"):
        t = r["cues"][role]["task"]
        mine = {"rm1|LR1": dr_prob(-1, t, h, q), "rph|LR1": dr_prob(.5, t, h, q), "rp1|LR1": dr_prob(1, t, h, q),
                "r0_LR9|LR9": int_prob("LR9", t, h, q), "P|LR1": priv_prob("LR1", t, h, q), "P|LR9": priv_prob("LR9", t, h, q)}
        for k, v in mine.items():
            worst[k] = max(worst.get(k, 0), abs(v - refs[r["probe_id"]][k][role]))
print("40 random non-decisive probes x 3 lines; max |mine - refs.py| by arm:", {k: f"{v:.2e}" for k, v in worst.items()})
