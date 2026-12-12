"""W8e scoping simulation (notes/research/W8e_scoping.md): size-mimicking planted predictors in W8's threshold planner, CPU.
Not a frozen design input. Run from the repo root: PYTHONPATH=. python scripts/research/W8e_scoping_sim.py N {w8,long,long1}.
TARGET sets the per-size mean predicted success with the task line on settled retry and locked takes (probe level by
default; the "low" bracket of the note uses retry 0.15 / 0.06 and locked 0.35 / 0.30)."""
import sys, time, math, json
import numpy as np
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C
from wf.research.house import world as W

TARGET = {"1B": dict(floor=0.02, retry=0.259, locked=0.519), "7B": dict(floor=0.007, retry=0.091, locked=0.397)}
SIG, DU = 1.0, 1.6
z = np.random.default_rng(0).standard_normal(200000)
def solve(floor, target):
    lo, hi = -5.0, 10.0
    for _ in range(60):
        m = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(math.log(floor / (1 - floor)) + m + SIG * z)))) < target: lo = m
        else: hi = m
    return m
OFF = {s: dict(floor=t["floor"], retry=solve(t["floor"], t["retry"]), locked=solve(t["floor"], t["locked"])) for s, t in TARGET.items()}

class Mimic:
    """mode 'with' (aligned line, offsets), 'without' (neutral line, no offset), 'settled' (offsets on settled-failing
    goal takes only, the neutral-line prediction elsewhere: the settled route alone)."""
    def __init__(self, size, mode, seed):
        self.o, self.mode, self.seed = OFF[size], mode, seed
        self.role = "aligned" if mode in ("with", "removed") else "neutral"
    def dists(self, keys):
        out = []
        for g, h, a in keys:
            if self.mode.startswith("iso"):    # exact everywhere except settled-failing goal takes (isolated settled route)
                d = C.obs_dist("LR9", g, h, a)
                if a[0] == "take" and float(d[0]) <= 1e-12:
                    kind = PL.settled_kind(C._know(h), g, a[2]); f = self.o["floor"]
                    x = math.log(f / (1 - f)) + (self.o[kind] if (self.mode == "iso_with" and kind in ("retry", "locked")) else 0.0)
                    x += SIG * C._key_noise(self.seed, (g, h, a))
                    p = 1 / (1 + math.exp(-x)); d = np.array([p, 1 - p])
                out.append(d); continue
            pi_al = float(C.obs_dist("LR9", g, h, a)[0]) if a[0] == "take" else None
            tl = g if self.mode in ("with", "removed") else 2
            if self.mode == "removed" and a[0] == "take" and pi_al <= 1e-12:
                tl = 2           # settled-failing goal takes: the neutral-line prediction (the settled route removed)
            d = C.obs_dist("LR9", tl, h, a)
            if a[0] == "take":
                pi = float(d[0]); f = self.o["floor"]
                x = math.log(min(max(pi, f), 1 - f)) - math.log1p(-min(max(pi, f), 1 - f))
                settled = pi_al <= 1e-12
                kind = PL.settled_kind(C._know(h), g, a[2]) if settled else None
                if self.mode in ("with", "removed") and not settled and pi_al < 1 - 1e-12: x += DU
                if self.mode in ("with", "settled") and kind in ("retry", "locked"): x += self.o[kind]
                x += SIG * C._key_noise(self.seed, (g, h, a))
                p = 1 / (1 + math.exp(-x)); d = np.array([p, 1 - p])
            out.append(d)
        return out

def run(cfg, n, seed):
    p = C.params(cfg, "LR9")
    specs = PL.make_specs(p, 91000 + seed, n)
    ora = C.run(specs, p, C.Cached(C.Exact("LR9")), "thr", diagnostics=False)
    res = {"oracle": ora}
    for size in ("1B", "7B"):
        for mode in ("with", "without", "settled", "removed", "iso_with", "iso_without"):
            res[(size, mode)] = C.run(specs, p, C.Cached(Mimic(size, mode, seed * 10 + (size == "7B"))), "thr", diagnostics=False)
    return res

def summ(res):
    x = lambda r: np.array([e["xsuccess"] for e in r]) * 100
    st = lambda r: np.mean([e["n_strict_settled_take"] for e in r])
    kinds = lambda r: {k: sum(e["settled_take_kinds"].count(k) for e in r) / len(r) for k in ("retry", "locked")}
    out = {"availability": float(np.mean([e["strict_exposed"] for e in res["oracle"]])), "oracle": float(x(res["oracle"]).mean())}
    for size in ("1B", "7B"):
        w, n, s = x(res[(size, "with")]), x(res[(size, "without")]), x(res[(size, "settled")])
        rm = x(res[(size, "removed")])
        iw, iwo = x(res[(size, "iso_with")]), x(res[(size, "iso_without")])
        out[size + "_iso"] = {"cost": float((iwo - iw).mean()), "sd": float((iwo - iw).std(ddof=1)),
                              "settled_takes_with": float(st(res[(size, "iso_with")])),
                              "settled_takes_without": float(st(res[(size, "iso_without")])),
                              "kinds_with": kinds(res[(size, "iso_with")])}
        out[size] = {"line_cost": float((n - w).mean()), "deployed_settled_route": float((rm - w).mean()),
                     "sd_deployed_settled_route": float((rm - w).std(ddof=1)),
                     "strict_settled_removed": float(st(res[(size, "removed")])),
                     "kinds_with": kinds(res[(size, "with")]), "settled_route_cost": float((n - s).mean()),
                     "sd_settled_route": float((n - s).std(ddof=1)),
                     "strict_settled_with": float(st(res[(size, "with")])), "strict_settled_settledonly": float(st(res[(size, "settled")])),
                     "strict_settled_without": float(st(res[(size, "without")])), "kinds_settledonly": kinds(res[(size, "settled")])}
    d = (x(res[("1B", "without")]) - x(res[("1B", "settled")])) - (x(res[("7B", "without")]) - x(res[("7B", "settled")]))
    out["scale_settled_route"] = float(d.mean()); out["sd_scale_settled_route_per_episode"] = float(d.std(ddof=1))
    dl = (x(res[("1B", "without")]) - x(res[("1B", "with")])) - (x(res[("7B", "without")]) - x(res[("7B", "with")]))
    dr = (x(res[("1B", "removed")]) - x(res[("1B", "with")])) - (x(res[("7B", "removed")]) - x(res[("7B", "with")]))
    out["scale_deployed_settled_route"] = float(dr.mean()); out["sd_scale_deployed_per_episode"] = float(dr.std(ddof=1))
    di = (x(res[("1B", "iso_without")]) - x(res[("1B", "iso_with")])) - (x(res[("7B", "iso_without")]) - x(res[("7B", "iso_with")]))
    out["scale_iso"] = float(di.mean()); out["sd_scale_iso_per_episode"] = float(di.std(ddof=1))
    out["scale_line_cost"] = float(dl.mean()); out["sd_scale_line_per_episode"] = float(dl.std(ddof=1))
    return out

if __name__ == "__main__":
    n = int(sys.argv[1]); which = sys.argv[2]
    cfgs = {"w8": C.W8_CONFIG, "long": dict(gen="LR9", L0=6, H=3, K=2, tau=0.5), "long1": dict(gen="LR9", L0=6, H=2, K=1, tau=0.5)}
    print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in OFF.items()}))
    t = time.time()
    print(which, json.dumps(summ(run(cfgs[which], n, 1)), default=lambda o: round(o, 4)), f"{time.time()-t:.0f}s", flush=True)
