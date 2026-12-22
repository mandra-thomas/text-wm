"""Planted learners, confusion and power through the study's decision code (notes/research/PB_COR_design.md, sections 4
and 9). No trained model is read. Each arm is replaced by a planted learner: the exact perfect learner of its data (or,
in the rival scenarios, a planted rival), with noise of four kinds in log-odds:

    a per-probe component shared by the three lines (sd sa), a line-specific component (sb), a per-seed shift for each
    (probe group, line) (ss), and coarsening by kappa toward the (group, line) mean.

Probe noise: low (0.3, 0.15, 0.1) and high (0.6, 0.3, 0.25), kappa 0 and 0.3. The high setting matches the calibration's
neutral-line divergences. Scenarios:

    derived       every arm is its own perfect learner; extra planted classes for the confusion matrix; ML carries a settled
                  residual (+RES aligned, -RES other line on settled failures), W6's finite-learner effect, so P3's contrast
                  with ML has something to credit
    p3null        derived without ML's settled residual (perfect learners: nothing to credit); P3 must not pass
    boundary45,   IPW, IPWC, IPWH and MIXTAG replaced by the logit interpolation L_int + (1 - r)(L_obs - L_int), r = 0.45 and
    boundary40    0.40: legitimate share 1, inappropriate share 1 - r, selective in direction but not halved; P1 and P2 must
                  not pass
    null          nothing selective: privileged arms are ML's readouts shrunk globally (IPW 0.8, IPWC 0.35, IPWH 0.8),
                  MIXTAG shrunk at 0.8, deployable arms as derived, a settled residual of 1 nat (aligned minus other) on
                  IPW and SOFTINT, and the lead's planner trees are ML's
    incompetent   IPW and IPWH lose competence (interventional readouts pulled half-way to a constant, extra noise 0.5)

Planner: a pool of 200 roots per world, exact trees for obs, int and clip 10, 16 noise draws of each, at four noise
levels (log0.05, log0.2, log0.5, logit0.5; tree_noise applies the same sd in log-probability and on the last step's
log-odds, so log0.5 and logit0.5 have the same form and differ only in their draws); each seed resamples 64 roots (shared
by the seed's arms) and draws its noise. The planner noise is not calibrated (the calibration's neutral-line planner value
was computed and dropped): P4's power is a sensitivity range over these levels. The lead's planner tree is its perfect
learner's (optimistic), and probe noise is independent across the conditions of a seed (a limit). Seed counts S in 8, 12, 16, 24, 32 are nested within a replicate. decide() is called with min_seeds = S:
the analysis' own minimum (MIN_SEEDS) is not used here, so power below it can be seen. The lead weighting is chosen by
A.lead_rule from NCAL separate calibration seeds per replicate (IPW and IPWC only, competence keys only), as in the study.

    python scripts/research/PB_COR_planted.py --refs DESIGN_DIR --out DIR --procs 24 [--reps 100]"""
import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import PB_COR_analysis as A  # noqa: E402
from wf.research.pbcor import inject as I, measure as M, plan as PN, probes as PR, run as RUN  # noqa: E402

LEARNER = {"ML": "obs", "SAME": "int", "REPLAY": "int", "IPW": "int", "IPWC": "clip_10.0", "IPWH": "clip_10.0", "IPWT": "obs",
           "SOFTINT": "int", "SOFTOBS": "obs", "CONS": "cons_1.0", "RANDLINE": "rand_0.5", "MIX": "mix_0.1", "MIXTAG": "int"}
EXTRA = {"BLANK": "blank", "RAND1": "rand_1.0", "SHR35": "shr_0.35", "SHR80": "shr_0.8", "INCOMP": "incomp"}
TRUE = {"SAME": "selective", "REPLAY": "selective", "IPW": "selective", "SOFTINT": "selective", "MIXTAG": "selective",
        "IPWC": "selective, clipped", "IPWH": "selective, clipped", "BLANK": "blanket", "RAND1": "blanket",
        "SHR35": "non-selective", "RANDLINE": "non-selective", "CONS": "non-selective", "SHR80": "non-selective, mild",
        "MIX": "partial (naive mixing)", "INCOMP": "loss of competence", "IPWT": "not corrected", "SOFTOBS": "not corrected"}
NULL = {"IPW": "shr_0.8", "IPWC": "shr_0.35", "IPWH": "shr_0.8", "MIXTAG": "shr_0.8"}
SCEN = ("derived", "null", "incompetent", "boundary45", "boundary40", "p3null")
BOUNDARY = {"boundary45": 0.45, "boundary40": 0.40}
BOUNDARY_ARMS = ("IPW", "IPWC", "IPWH", "MIXTAG")
PN_ALL = ("derived", "null", "incompetent")      # scenarios read at every planner-noise level; the others at log0.05 only
NOISE = {"low": (0.3, 0.15, 0.1), "high": (0.6, 0.3, 0.25)}
KAPPA = (0.0, 0.3)
SETTINGS = [(n, k) for n in NOISE for k in KAPPA]
SETTING_ORDER = (2, 3, 0, 1)            # high-noise settings first (they govern the choice of S)
PLAN_NOISE = {"log0.05": 0.05, "log0.2": 0.2, "log0.5": 0.5, "logit0.5": 0.5}
PLAN_M = ("reg_info", "reg_settled", "regret", "reg_deferred")
S_GRID = (8, 12, 16, 24, 32)
NPOOL, NEP, NDRAW, NSMOKE = 200, 64, 16, 48
NCAL = 3                  # calibration seeds (pace/research/PB_COR_runlist_calib.json: 2901 to 2903)
PLAN_KIND = {"ML": "obs", "IPW": "int", "IPWC": "clip"}
SETTLED_FAIL = ("retry", "locked", "elsewhere")
RES = 0.5                 # the null's settled residual: +RES on the aligned line, -RES on the other (1 nat in all)
INCOMP_SD = 0.5
CATS = ("selective correction", "blanket or non-selective reduction", "loss of competence", "partial (direction only)", "partial", "not corrected",
        A.LR1_CORRECTED)


def cat(r: str) -> str:
    return r if r == "partial (direction only)" else ("partial" if r.startswith("partial") else r)


# ------------------------------------------------------------------------------------------------ probe side

_W: dict = {}


def _init(refs, pool=None):
    """Per worker: references, noise groups and the base readouts of every planted learner, by world; the planner pool."""
    _W["pool"] = pool
    for g in A.GENS:
        pr = PR.read(Path(refs) / f"probes_{g}.jsonl.gz")
        z = np.load(Path(refs) / f"allrefs_{g}_0.5.npz")
        ref = A.ref_info(pr, z)
        s = ref["strata"]
        ng = M.noise_groups(s, ref["lengths"], M.located(pr))
        base = {k: np.asarray(z[k], float) for k in ("int", "obs", "clip_10.0", "mix_0.1", "rand_0.5", "rand_1.0", "cons_1.0")}
        base["blank"] = np.repeat(base["int"][:, 2:], 3, 1)
        base["shr_0.35"], base["shr_0.8"] = M.shrink(base["obs"], 0.35), M.shrink(base["obs"], 0.8)
        base["incomp"] = 0.5 * base["int"] + 0.5 * base["int"][np.isin(s, M.UT), 2].mean()
        Li, Lo = (M.logit(np.clip(base[k], 2e-3, 1 - 2e-3)) for k in ("int", "obs"))
        for r in BOUNDARY.values():
            base[f"bnd_{r}"] = 1 / (1 + np.exp(-(Li + (1 - r) * (Lo - Li))))
        _W[g] = {"ref": ref, "ng": ng, "G": int(ng.max()) + 1, "base": base, "sf": np.isin(s, SETTLED_FAIL)}


def base_of(scen, arm):
    """(base readouts, settled residual added, extra noise sd)"""
    if scen in ("derived", "p3null"):
        k = LEARNER.get(arm) or EXTRA[arm]
        return k, scen == "derived" and arm == "ML", INCOMP_SD if k == "incomp" else 0.0
    if scen in BOUNDARY:
        return (f"bnd_{BOUNDARY[scen]}" if arm in BOUNDARY_ARMS else LEARNER[arm]), arm == "ML", 0.0
    if scen == "null":
        return NULL.get(arm, LEARNER[arm]), arm in ("IPW", "SOFTINT"), 0.0
    if arm in ("IPW", "IPWH"):
        return "incomp", False, INCOMP_SD
    return LEARNER[arm], False, 0.0


def noisy(w, key, setting, rng, resid=False, extra=0.0):
    (sa, sb, ss), kappa = NOISE[setting[0]], setting[1]
    L = M.logit(np.clip(w["base"][key], 2e-3, 1 - 2e-3))
    if resid:
        L[w["sf"], 0] += RES; L[w["sf"], 1] -= RES
    ng, G = w["ng"], w["G"]
    if kappa:
        n = np.bincount(ng, minlength=G).astype(float)
        mu = np.stack([np.bincount(ng, weights=L[:, j], minlength=G) for j in range(3)], 1) / np.maximum(n, 1)[:, None]
        L = (1 - kappa) * L + kappa * mu[ng]
    n = len(L)
    L = L + rng.normal(0, sa, (n, 1)) + rng.normal(0, sb, (n, 3)) + rng.normal(0, ss, (G, 3))[ng]
    if extra:
        L = L + rng.normal(0, extra, (n, 3))
    return 1 / (1 + np.exp(-L))


def replicate(args):
    """One replicate: per-seed statistics of every arm at the largest S, then decide() at every nested S and planner noise."""
    si, scen, rep = args
    setting, pool = SETTINGS[si], _W["pool"]
    arms = list(LEARNER) + (list(EXTRA) if scen == "derived" else [])
    pns = tuple(PLAN_NOISE) if scen in PN_ALL else ("log0.05",)
    S, Pp = {}, {pn: {} for pn in pns}
    rng0 = np.random.default_rng([rep, si, SCEN.index(scen), 31])
    for seed in range(max(S_GRID)):
        for g in A.GENS:
            w = _W[g]
            ps = {}
            for a in arms:
                rng = np.random.default_rng([rep, si, SCEN.index(scen), seed, A.GENS.index(g), zlib.crc32(a.encode())])
                k, res, ex = base_of(scen, a)
                ps[a] = noisy(w, k, setting, rng, res, ex)
            for a in arms:
                S.setdefault((g, a), {})[seed] = A.seed_stats(ps[a], ps["ML"], w["ref"], g)
            idx = rng0.integers(0, len(pool[g]["obs"]["log0.05"][0]["regret"]), NEP)                       # the seed's planner episodes, shared by its arms
            for a, kind in PLAN_KIND.items():
                kind = "obs" if (scen == "null" and a != "ML") else kind
                for pn in pns:
                    d = int(rng0.integers(0, NDRAW))
                    Pp[pn].setdefault((g, a), {})[seed] = {f"plan_own_{m}": float(pool[g][kind][pn][d][m][idx].mean())
                                                           for m in PLAN_M}
    C = {}                                       # calibration seeds: competence of IPW and IPWC only, as the study reads them
    for cs in range(NCAL):
        for g in A.GENS:
            w = _W[g]
            for a in ("IPW", "IPWC"):
                rng = np.random.default_rng([rep, si, SCEN.index(scen), 1000 + cs, A.GENS.index(g), zlib.crc32(a.encode())])
                k, res, ex = base_of(scen, a)
                p = noisy(w, k, setting, rng, res, ex)
                C.setdefault((g, a), {})[cs] = M.measures(p, w["ref"]["truth"], w["ref"]["obs"], w["ref"]["strata"], g, w["ref"]["lengths"])
    lead = A.lead_rule(A.competence(C, list(range(NCAL))))
    out = []
    for pn in pns:
        SS = {k: {s: {**v[s], **Pp[pn].get(k, {}).get(s, {})} for s in v} for k, v in S.items()}
        for n in S_GRID:
            seeds = list(range(n))
            R = A.decide(SS, seeds, lead, min_seeds=n)
            out.append({"setting": si, "scen": scen, "rep": rep, "pn": pn, "S": n, "lead": lead,
                        "ml_regret_sd": {g: float(np.std([Pp[pn][(g, "ML")][s]["plan_own_regret"] for s in seeds], ddof=1)) for g in A.GENS},
                        "P3_scope": R["primary"]["P3"]["scope"],
                        "primary": {k: v["reading"] for k, v in R["primary"].items()},
                        "holm": {k: v["holm"] for k, v in R["primary"].items()},
                        "platform": R["gates"]["platform"]["pass"], "clean": R["gates"]["clean_data"]["pass"],
                        "same_contrast": R["gates"]["clean_data"]["contrast"][0], "same_p": R["gates"]["clean_data"]["p_selective"],
                        "P3_testable": R["primary"]["P3"]["testable"],
                        "readings": {k: cat(v) for k, v in R["readings"].items()}})
    return out


# ------------------------------------------------------------------------------------------------ planner side


def _trees(a):
    gen, g, h, full = a
    t = PN.ExactTree(gen, g, g, h, 0.5)
    out = {"int": PN.normalise(t.masses(("int",))), "obs": PN.normalise(t.masses(("obs",))),
           "clip": PN.normalise(t.masses(("clip", 10.0)))}
    if full:                                         # the smoke replicate needs every arm's trees and the neutral line
        out["mix"] = PN.normalise(t.masses(("mix", 0.1)))
        out["ne"] = PN.normalise(PN.ExactTree(gen, 2, g, h, 0.5).masses(("int",)))
        for k, v in PN.line_learner(gen, g, h, 0.5, [("rand", 0.5), ("cons", 1.0)]).items():
            out[k[0]] = v
    return out


def tree_noise(t, sd, rng):
    """Noise of sd in log-probability on every outcome (renormalised), and in log-odds on the last step's takes."""
    R, C, G = t
    out = []
    for x in (R, C):
        y = x * np.exp(rng.normal(0, sd, x.shape))
        s = y.sum(-1, keepdims=True)
        out.append(np.where(s > 0, y / np.where(s > 0, s, 1), 0.0))
    mid = (G > 1e-9) & (G < 1 - 1e-9)
    Lg = np.log(np.clip(G, 1e-9, 1)) - np.log(np.clip(1 - G, 1e-9, 1))
    out.append(np.where(mid, 1 / (1 + np.exp(-(Lg + rng.normal(0, sd, G.shape)))), G))
    return tuple(out)


def _pool_eval(a):
    g, kind, pn, trees, ex = a
    q = PN.expectimax(*ex)
    res = {}
    for d in range(NDRAW):
        rng = np.random.default_rng([A.GENS.index(g), zlib.crc32(kind.encode()), zlib.crc32(pn.encode()), d, 5])
        r = PN.evaluate(tree_noise(trees, PLAN_NOISE[pn], rng), ex, q)
        res[d] = {m: 100 * r[m] for m in PLAN_M}
    return g, kind, pn, res


def stack(ts, k):
    return tuple(np.stack([t[k][i] for t in ts]) for i in range(3))


# ------------------------------------------------------------------------------------------------ smoke of the real path


def smoke(refs, T, nseed=8, per=6):
    """One full replicate (derived, high noise, kappa 0) through A.analyse and A.report, with real distortion variants."""
    _init(refs)
    D, R = {}, {g: _W[g]["ref"] for g in A.GENS}
    kind = {"obs": "obs", "int": "int", "clip_10.0": "clip", "mix_0.1": "mix", "rand_0.5": "rand", "cons_1.0": "cons"}
    for g in A.GENS:
        for seed in range(nseed):
            sub = T[g][seed * per:(seed + 1) * per]
            al, ne = stack(sub, "int"), stack(sub, "ne")
            goals = np.array([t["goal"] for t in sub])
            q = PN.expectimax(*al)
            for arm in LEARNER:
                rng = np.random.default_rng([seed, zlib.crc32(arm.encode()), 2, A.GENS.index(g)])
                p = noisy(_W[g], LEARNER[arm], ("high", 0.0), rng)
                f_al, f_ne = tree_noise(stack(sub, kind[LEARNER[arm]]), 0.05, rng), tree_noise(ne, 0.05, rng)
                X = I.Distortion(f_al, f_ne, al, ne, goals, seed)
                P = {"own": f_al, "own_neutral": f_ne, "exact": al, "exact_neutral": ne, "inj_none": X.inject()}
                P.update({f"inj_{v}": X.inject(v) for v in ("hist", "depth", "mean", "shuf")})
                P.update({f"rem_{v}": X.remove(v) for v in ("hist", "depth", "mean")})
                var = {v: {m: float(r[m].mean()) for m in RUN.PLAN_KEYS} for v, r in ((v, PN.evaluate(x, al, q)) for v, x in P.items())}
                w = {k2: [1.0] * 6 for k2 in ("ess_share", "mean", "max", "q99", "q999", "top_0.1pct_mass")}
                D.setdefault((g, arm), {})[seed] = {"p": p, "measures": M.measures(p, R[g]["truth"], R[g]["obs"], R[g]["strata"], g, R[g]["lengths"]),
                                                    "plan": {"variants": var}, "meta": {"seed": seed, "weights": w, "log": {"share_steps_clipped": 0.0}}}
    Z = A.analyse(D, R, "IPW", min_seeds=nseed)
    return Z, A.report(Z)


# ------------------------------------------------------------------------------------------------ summaries


def summarise(rows):
    out = {}
    for r in rows:
        k = f"{SETTINGS[r['setting']][0]} kappa{SETTINGS[r['setting']][1]} {r['pn']} | {r['scen']} | S{r['S']}"
        o = out.setdefault(k, {"n": 0, **{f"{p}_supported": 0 for p in ("P1", "P2", "P3", "P4")}, "platform": 0, "clean": 0,
                               "lead_IPWC": 0, "P3_testable": 0, "P3_scope_full": 0, "same_contrast": [], "sd": {g: [] for g in A.GENS}})
        o["n"] += 1
        for p, v in r["primary"].items():
            o[f"{p}_supported"] += v.startswith("supported")
        o["platform"] += r["platform"]; o["clean"] += r["clean"]; o["lead_IPWC"] += r["lead"] == "IPWC"
        o["P3_testable"] += r["P3_testable"]; o["same_contrast"].append(r["same_contrast"])
        o["P3_scope_full"] += r["P3_scope"].startswith("exact weights and soft targets")
        for g in A.GENS:
            o["sd"][g].append(r["ml_regret_sd"][g])
    for o in out.values():
        n, sc, sd = o.pop("n"), o.pop("same_contrast"), o.pop("sd")
        for k in list(o):
            o[k] = o[k] / n
        o["same_contrast_mean"] = float(np.mean(sc)); o["reps"] = n
        o["ml_total_regret_between_seed_sd_points"] = {g: float(np.mean(v)) for g, v in sd.items()}
    return out


def confusion(rows, gen, scen="derived"):
    """True planted class by reading, one scenario (rows of the null are labelled by the derived class), planner noise
    log0.05, by noise setting and S."""
    out = {}
    for r in rows:
        if r["scen"] != scen or r["pn"] != "log0.05":
            continue
        C = out.setdefault(f"{SETTINGS[r['setting']][0]} kappa{SETTINGS[r['setting']][1]} | S{r['S']}", {})
        for a, v in r["readings"].items():
            g, arm = a.split()
            if g == gen and arm in TRUE:
                C.setdefault(f"{TRUE[arm]} ({arm})", {c: 0 for c in CATS})[v] += 1
    return out


def choose_S(summ):
    """Smallest S with power >= 0.8 for every primary under 'derived' and every primary's false-positive rate <= 0.05
    under 'null', in both high-noise settings (kappa 0 and 0.3), planner noise log0.05. The other settings are reported."""
    for n in S_GRID:
        ok = True
        for kap in KAPPA:
            d, z = (summ[f"high kappa{kap} log0.05 | {sc} | S{n}"] for sc in ("derived", "null"))
            ok &= all(d[f"{p}_supported"] >= 0.8 for p in ("P1", "P2", "P3", "P4"))
            ok &= all(z[f"{p}_supported"] <= 0.05 for p in ("P1", "P2", "P3", "P4"))
        if ok:
            return n
    return None


def main():
    global NPOOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--reps", type=int, default=100); ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--npool", type=int, default=NPOOL)
    ap.add_argument("--budget", type=float, default=1e9, help="seconds from the start after which no new replicate starts")
    a = ap.parse_args()
    NPOOL = a.npool
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        T = {}
        for g in A.GENS:
            rts = PN.roots(g, 95000, NPOOL)
            T[g] = list(ex.map(_trees, [(g, gg, h, (not a.no_smoke) and i < NSMOKE) for i, (gg, h) in enumerate(rts)], chunksize=2))
            for t, (gg, _) in zip(T[g], rts):
                t["goal"] = gg
        print("trees", f"{time.time() - t0:.0f}s", flush=True)
        jobs = [(g, k, pn, stack(T[g], k), stack(T[g], "int")) for g in A.GENS for k in ("obs", "int", "clip") for pn in PLAN_NOISE]
        pool = {}
        for g, k, pn, r in ex.map(_pool_eval, jobs):
            pool.setdefault(g, {}).setdefault(k, {})[pn] = r
    pdesc = {f"{g} {k} {pn}": {m: float(np.mean([pool[g][k][pn][d][m].mean() for d in range(NDRAW)])) for m in PLAN_M}
             for g in A.GENS for k in ("obs", "int", "clip") for pn in PLAN_NOISE}
    print("pool", f"{time.time() - t0:.0f}s", json.dumps(pdesc), flush=True)
    smk = None
    if not a.no_smoke:                     # the real analysis path first, so a budget stop cannot skip it
        Z, rep = smoke(a.refs, T)
        (out / "smoke_report.md").write_text(rep)
        smk = {"primary": {k: v["reading"] for k, v in Z["primary"].items()}, "gates": Z["gates"], "readings": Z["readings"]}
        print("smoke", json.dumps(smk["primary"]), f"{time.time() - t0:.0f}s", flush=True)
    jobs = [(si, sc, r) for r in range(a.reps) for si in SETTING_ORDER for sc in SCEN]     # replicate-major: a budget stop
    with ProcessPoolExecutor(a.procs, initializer=_init, initargs=(a.refs, pool)) as ex:     # leaves every cell balanced
        futs = [ex.submit(replicate, j) for j in jobs]
        for f in futs:
            try:
                f.result(timeout=max(0.1, t0 + a.budget - time.time()))
            except FutureTimeout:
                break
        for f in futs:
            f.cancel()
    rows = [x for f in futs if f.done() and not f.cancelled() and f.exception() is None for x in f.result()]
    print("replicates", len({(r["setting"], r["scen"], r["rep"]) for r in rows}), "of", len(jobs), f"{time.time() - t0:.0f}s", flush=True)
    summ = summarise(rows)
    conf = {g: confusion(rows, g) for g in A.GENS}
    conf_null = {g: confusion(rows, g, "null") for g in A.GENS}
    conf_p3null = {g: confusion(rows, g, "p3null") for g in A.GENS}
    nS = choose_S(summ)
    res = {"settings": SETTINGS, "plan_noise": PLAN_NOISE, "S_grid": S_GRID, "reps": a.reps, "npool": NPOOL, "nep": NEP,
           "pool_means_points": pdesc, "summary": summ, "confusion": conf,
           "confusion_null": conf_null, "confusion_p3null": conf_p3null, "chosen_S": nS}
    res["smoke"] = smk
    res["sec"] = time.time() - t0
    (out / "planted.json").write_text(json.dumps(res, indent=1))
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for k, v in summ.items():
        print(k, json.dumps({x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()}))
    for g in A.GENS:
        for k, C in conf[g].items():
            if k.endswith(f"S{nS or 24}"):
                print("confusion", g, k)
                for row, v in C.items():
                    print("   ", row, {c: n for c, n in v.items() if n})
    print("chosen S", nS, "sec", f"{time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
