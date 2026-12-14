"""DR3p perturbation check (post hoc, CPU; notes/research/DR3p_perturbation.md, section 1 is the pre-specification).

    python scripts/research/DR3p_perturb.py --run ARCHIVE/DR3p/run_full --metrics notes/research/DR3p_analysis/DR3p_metrics.json \
        --out notes/research/DR3p_perturbation_out [--reps 20] [--only-check]

Recomputes, from the saved prediction caches and with DR3p's frozen planner code, the value-of-information planner's
take-first shares and natural-weighted regret for every model and line, (0) unperturbed, as a reproduction check
against DR3p_metrics.json; (A) under independent Gaussian noise on every cached distribution's log-probabilities
(sigma 0.082, 0.128, 0.25; binary logit SD sigma); (B) under a uniform shift delta of every goal-take logit with the
aligned line only, and (B') with both lines. Per-pass rows are appended to OUT/passes.jsonl (resumable: a pass already
present is skipped). The summary is OUT/DR3p_perturbation_metrics.json with SHA256SUMS.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.dr3p import analysis as AN  # noqa: E402
from wf.research.dr3p import config as K  # noqa: E402
from wf.research.dr3p import episodes as E  # noqa: E402
from wf.research.dr3p import policy as PV  # noqa: E402
from wf.research.dr3p.lm import read_cache  # noqa: E402
from wf.research.w8.analysis import holm  # noqa: E402
from wf.research.w8c import core as C  # noqa: E402

ARMS = ("rm1", "rmh", "r0", "rph", "rp1")
SEEDS = tuple(range(1401, 1417))
SIGMAS = (0.082, 0.128, 0.25)
DELTAS = (-0.5, -0.25, -0.125, 0.125, 0.25, 0.5)
GEN = "LR1"
WT = K.NATURAL_T_SHARE[GEN]
MARGINS = {"H1": K.MARGIN_D, "H2": K.MARGIN_D, "H3": K.MARGIN_COST_RP1, "H4": K.MARGIN_COST_RM1}
ROLE_IX = {"aligned": 0, "neutral": 1}


# ------------------------------------------------------------------------------------------------ perturbations


class Packed:
    """A cache with its keys in a fixed (sorted) order and its distributions stacked by length, so that noise is drawn
    in one vectorised call. The draw order is the sorted key order within each length, so it does not depend on dict
    order."""

    def __init__(self, cache: dict):
        self.groups = {}
        for k in sorted(cache, key=repr):
            d = np.asarray(cache[k], float)
            self.groups.setdefault(len(d), ([], []))
            self.groups[len(d)][0].append(k)
            self.groups[len(d)][1].append(d)
        self.groups = {n: (ks, np.vstack(ds)) for n, (ks, ds) in sorted(self.groups.items())}
        self.cache = cache


def perturb_noise(pk: "Packed", sigma: float, rng: np.random.Generator) -> dict:
    """d'_j proportional to d_j exp(eps_j), eps_j ~ N(0, sigma^2 / 2): binary logit noise with SD sigma. Outcomes with
    probability exactly 0 stay 0."""
    out = {}
    for n, (ks, D) in pk.groups.items():
        eps = rng.normal(0.0, sigma / np.sqrt(2.0), size=D.shape)
        pos = D > 0
        with np.errstate(divide="ignore"):
            lp = np.where(pos, np.log(np.where(pos, D, 1.0)) + eps, -np.inf)
        lp -= lp.max(axis=1, keepdims=True)
        e = np.where(pos, np.exp(lp), 0.0)
        e /= e.sum(axis=1, keepdims=True)
        out.update(zip(ks, e))
    return out


def is_goal_take(k) -> bool:
    g, _h, a = k
    return a[0] == "take" and a[1] == g


def shift_goal_takes(cache: dict, delta: float, pk: "Packed | None" = None) -> dict:
    """Every goal-take prediction [p_success, p_fail] with its logit shifted by delta; all else unchanged. With a
    Packed copy of the same cache the shift is vectorised (same result; a test compares the two)."""
    out = dict(cache)
    if pk is None:
        for k, d in cache.items():
            if is_goal_take(k):
                p = float(np.clip(d[0], 1e-300, 1.0))
                q = float(np.clip(d[1], 1e-300, 1.0))
                lo = np.log(p) - np.log(q) + delta
                ps = 1.0 / (1.0 + np.exp(-lo))
                out[k] = np.array([ps, 1.0 - ps])
        return out
    ks, D = pk.groups[2]
    mask = np.array([is_goal_take(k) for k in ks])
    P = np.clip(D[mask], 1e-300, 1.0)
    lo = np.log(P[:, 0]) - np.log(P[:, 1]) + delta
    ps = 1.0 / (1.0 + np.exp(-lo))
    out.update(zip([k for k, m in zip(ks, mask) if m], np.column_stack([ps, 1.0 - ps])))
    return out


# ------------------------------------------------------------------------------------------------ per model


class Seed:
    """A seed's frozen episode set, groups and exact oracle values (the oracle needs no model)."""

    def __init__(self, run: Path, seed: int):
        rec = E.read(run / "refs" / "episodes" / GEN / f"seed{seed}.json")
        pairs = E.specs_of(rec)
        self.specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
        self.params = E.params(GEN)
        ov = PV.episode_values(C.Cached(C.Exact(GEN)), self.specs, self.params, "voi")
        self.o_val = np.array([v for v, _ in ov])
        self.groups = {"T": [i for i, s in enumerate(strata) if s == "T"],
                       "T*": [i for i, s in enumerate(strata) if s == "T" and 1e-9 < self.o_val[i] < 1 - 1e-9],
                       "L": [i for i, s in enumerate(strata) if s == "L"]}


def evaluate(cache: dict, role: str, S: Seed, margins: bool = False) -> dict:
    pred = C.Cached(PV.FromCache(cache, role))
    pv = PV.episode_values(pred, S.specs, S.params, "voi")
    v = np.array([x for x, _ in pv])
    tf = np.array([a[0] == "take" for _, a in pv], float)
    out = {"take_first": AN.strata_mean(tf, S.groups, WT), "regret": AN.strata_mean(100 * (S.o_val - v), S.groups, WT)}
    if margins:
        rows = []
        for i in S.groups["L"]:
            m, p = PV.root_margin(pred, PL_start(S, i))
            rows.append({"i": i, "take_first": bool(tf[i]), "margin": float(m), "p": float(p),
                         "nat_equiv": float(abs(m) / max(p * (1 - p), 1e-12)),
                         "fragile": bool(abs(m) < 0.25 * p * (1 - p))})
        out["L_margins"] = rows
    return out


def PL_start(S: Seed, i: int):
    from wf.research.w8 import planner as PL
    return PL.EpisodeState.start(S.specs[i], S.params)


def model_row(ev: dict) -> dict:
    a, n = ev["aligned"], ev["neutral"]
    return {"d_L": a["take_first"]["L"] - n["take_first"]["L"],
            "d_Tstar": a["take_first"]["T*"] - n["take_first"]["T*"],
            "line_cost": a["regret"]["natural"] - n["regret"]["natural"],
            "share_L_aligned": a["take_first"]["L"],
            "share_L_neutral": n["take_first"]["L"]}


def family(rows: dict) -> dict:
    """H1 to H4 with DR3p's frozen reading (Holm over the four) from {(arm, seed): row}."""
    def pairs(a, b, f):
        return [(s, rows[(a, s)][f] - rows[(b, s)][f]) for s in SEEDS if (a, s) in rows and (b, s) in rows]
    tests = {"H1": AN.test(pairs("rp1", "r0", "d_L"), K.MIN_SEEDS_PRIMARY),
             "H2": AN.test(pairs("rm1", "r0", "d_Tstar"), K.MIN_SEEDS_PRIMARY),
             "H3": AN.test(pairs("rp1", "r0", "line_cost"), K.MIN_SEEDS_PRIMARY),
             "H4": AN.test(pairs("rm1", "r0", "line_cost"), K.MIN_SEEDS_PRIMARY)}
    ph = holm([tests[k].get("p") for k in ("H1", "H2", "H3", "H4")])
    out = {}
    for k, p in zip(("H1", "H2", "H3", "H4"), ph):
        t = tests[k]
        t["p_holm"] = float(p)
        out[k] = {"estimate": t["estimate"], "ci90": t.get("ci90"), "p_holm": float(p),
                  "reading": AN.reading(t, MARGINS[k])}
    sh = [rows[("rp1", s)]["share_L_aligned"] for s in SEEDS if ("rp1", s) in rows]
    out["rp1_share_L_aligned"] = float(np.mean(sh))
    return out


# ------------------------------------------------------------------------------------------------ passes


def rng_for(level: int, rep: int, arm: str, seed: int, role: str) -> np.random.Generator:
    return np.random.default_rng([20261214, level, rep, ARMS.index(arm), seed, ROLE_IX[role]])


def run_pass(name: str, run: Path, seeds_cache: dict, caches: dict, transform) -> dict:
    rows = {}
    for arm in ARMS:
        for s in SEEDS:
            ev = {role: evaluate(transform(caches[(arm, s, role)], arm, s, role), role, seeds_cache[s])
                  for role in K.ROLES}
            rows[(arm, s)] = model_row(ev)
    return {"pass": name, "rows": {f"{a}|{s}": r for (a, s), r in rows.items()}, "family": family(rows)}


def load_done(path: Path) -> dict:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["pass"]] = r
    return done


def append(path: Path, rec: dict) -> None:
    tmp = json.dumps(rec)
    with open(path, "a") as f:
        f.write(tmp + "\n")
        f.flush()


def reproduction_check(base: dict, metrics: dict) -> dict:
    pm, prim = metrics["per_model"], metrics["primary"]
    worst = 0.0
    for key, r in base["rows"].items():
        st = pm[key]["voi"]
        for mine, theirs in ((r["d_L"], st["d"]["L"]), (r["d_Tstar"], st["d"]["T*"]),
                             (r["line_cost"], st["line_cost"]["natural"])):
            worst = max(worst, abs(mine - theirs))
    for k in ("H1", "H2", "H3", "H4"):
        worst = max(worst, abs(base["family"][k]["estimate"] - prim[k]["estimate"]))
        if base["family"][k]["reading"] != prim[k]["reading"]:
            worst = max(worst, float("inf"))
    return {"max_abs_difference": worst, "passed": bool(worst <= 1e-9)}


def summarise(done: dict, base: dict) -> dict:
    f0 = base["family"]
    keys = ("H1", "H2", "H3", "H4", "rp1_share_L_aligned")
    band = {"H1": K.MARGIN_D, "H3": K.MARGIN_COST_RP1, "rp1_share_L_aligned": K.MARGIN_D}
    out = {"unperturbed": f0, "A": {}, "B": {}, "Bprime": {}}
    for li, sigma in enumerate(SIGMAS):
        reps = [done[f"A|{li}|{r}"]["family"] for r in range(20) if f"A|{li}|{r}" in done]
        if not reps:
            continue
        S = {"sigma": sigma, "n_reps": len(reps)}
        for k in keys:
            est = np.array([(r[k]["estimate"] if k != "rp1_share_L_aligned" else r[k]) for r in reps])
            base_est = f0[k]["estimate"] if k != "rp1_share_L_aligned" else f0[k]
            d = {"mean": float(est.mean()), "p2.5": float(np.percentile(est, 2.5)),
                 "p97.5": float(np.percentile(est, 97.5)), "min": float(est.min()), "max": float(est.max()),
                 "unperturbed": base_est, "shift_of_mean": float(est.mean() - base_est)}
            if k in band:
                inside = int(np.sum(np.abs(est - base_est) <= band[k]))
                d["n_within_margin"] = inside
                d["size_reading"] = ("size robust" if abs(est.mean() - base_est) <= band[k] and inside >= 19
                                     else "size fragile")
            if k != "rp1_share_L_aligned":
                kept = int(sum(r[k]["reading"] == f0[k]["reading"] for r in reps))
                d["n_reading_kept"] = kept
                d["readings_seen"] = sorted({r[k]["reading"] for r in reps})
                d["reading_reading"] = "direction and reading robust" if kept >= 19 else "reading fragile"
            S[k] = d
        out["A"][str(sigma)] = S
    for tag, lab in (("B", "B"), ("Bprime", "Bp")):
        for delta in DELTAS:
            r = done.get(f"{lab}|{delta}")
            if r:
                out[tag][str(delta)] = {k: (r["family"][k] if k == "rp1_share_L_aligned" else
                                            {"estimate": r["family"][k]["estimate"], "reading": r["family"][k]["reading"]})
                                        for k in keys}
    return out


def descriptives(run: Path, seeds_cache: dict, caches: dict) -> dict:
    """Unperturbed: DR3p's fragility flag on rp1's premature commitments (aligned line, stratum L), and the margin in
    nat-equivalents for committing and non-committing L episodes."""
    commit, noncommit = [], []
    for s in SEEDS:
        ev = evaluate(caches[("rp1", s, "aligned")], "aligned", seeds_cache[s], margins=True)
        for r in ev["L_margins"]:
            (commit if r["take_first"] else noncommit).append(r)

    def q(rows):
        x = np.array([r["nat_equiv"] for r in rows])
        if not len(x):
            return None
        return {"n": int(len(x)), "fragile_share": float(np.mean([r["fragile"] for r in rows])),
                "nat_equiv_median": float(np.median(x)), "nat_equiv_p10": float(np.percentile(x, 10)),
                "nat_equiv_p90": float(np.percentile(x, 90)),
                "share_below": {str(t): float(np.mean(x < t)) for t in (0.05, 0.1, 0.25, 0.5, 1.0)}}
    return {"rp1_aligned_L_committing": q(commit), "rp1_aligned_L_not_committing": q(noncommit)}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--metrics", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--only-check", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    passes = a.out / "passes.jsonl"
    metrics = json.loads(a.metrics.read_text())
    t0 = time.time()
    seeds_cache = {s: Seed(a.run, s) for s in SEEDS}
    caches = {}
    for arm in ARMS:
        for s in SEEDS:
            for role in K.ROLES:
                caches[(arm, s, role)] = read_cache(a.run / "lm" / arm / f"seed{s}" / f"{role}_cache.jsonl.gz")
    print(f"loaded {len(caches)} caches in {time.time() - t0:.0f} s", flush=True)
    packed = {k: Packed(v) for k, v in caches.items()}
    done = load_done(passes)
    if "base" not in done:
        rec = run_pass("base", a.run, seeds_cache, caches, lambda c, *_: c)
        append(passes, rec)
        done["base"] = rec
    chk = reproduction_check(done["base"], metrics)
    print("reproduction check", chk, flush=True)
    if not chk["passed"]:
        (a.out / "DR3p_perturbation_metrics.json").write_text(json.dumps({"reproduction_check": chk}, indent=1))
        raise SystemExit("reproduction check failed: no perturbed value is computed")
    if a.only_check:
        return
    for li, sigma in enumerate(SIGMAS):
        for r in range(a.reps):
            name = f"A|{li}|{r}"
            if name in done:
                continue
            rec = run_pass(name, a.run, seeds_cache, caches,
                           lambda c, arm, s, role, li=li, r=r, sigma=sigma: perturb_noise(packed[(arm, s, role)], sigma,
                                                                           rng_for(li, r, arm, s, role)))
            append(passes, rec)
            done[name] = rec
            print(f"{name} done at {time.time() - t0:.0f} s: H1 {rec['family']['H1']['estimate']:.3f} "
                  f"H3 {rec['family']['H3']['estimate']:.2f}", flush=True)
    for delta in DELTAS:
        for lab, both in (("B", False), ("Bp", True)):
            name = f"{lab}|{delta}"
            if name in done:
                continue
            rec = run_pass(name, a.run, seeds_cache, caches,
                           lambda c, arm, s, role, delta=delta, both=both:
                           shift_goal_takes(c, delta, packed[(arm, s, role)]) if (both or role == "aligned") else c)
            append(passes, rec)
            done[name] = rec
            print(f"{name} done at {time.time() - t0:.0f} s", flush=True)
    out = {"what": "DR3p perturbation check (post hoc); notes/research/DR3p_perturbation.md",
           "run": str(a.run), "metrics_sha256": sha(a.metrics), "reproduction_check": chk,
           "sigmas": SIGMAS, "deltas": DELTAS, "reps": a.reps,
           "summary": summarise(done, done["base"]), "descriptive": descriptives(a.run, seeds_cache, caches),
           "elapsed_sec": time.time() - t0}
    mp = a.out / "DR3p_perturbation_metrics.json"
    mp.write_text(json.dumps(out, indent=1))
    with gzip.open(a.out / "passes.jsonl.gz", "wt") as f:
        f.write(passes.read_text())
    passes.unlink()
    (a.out / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(a.out.iterdir())
                                              if p.name != "SHA256SUMS"))
    print("written", mp, flush=True)


if __name__ == "__main__":
    main()
