"""DR3p CPU work without any trained model (notes/research/DR3p_design.md, sections 5 and 8).

    python -m wf.research.dr3p.refs episodes --out ROOT --seeds 1401 1402 ... [--gens LR1 LR9] --commit C
    python -m wf.research.dr3p.refs refs --out ROOT --seeds ... [--gens LR1 LR9] --procs 24 --commit C
    python -m wf.research.dr3p.refs design --out ROOT [--n-per 300] --procs 24 --commit C

episodes  the stratified episode set of every training seed (wf.research.dr3p.episodes), ROOT/episodes/<gen>/seed<k>.json
refs      on every set, both planners (value of information, threshold; W8c's paired configuration): the oracle (exact,
          with the task line), the goal-free control (exact, without it) and, in LR1, the perfect learners of DR's four
          coupled arms (r0's and r0_LR9's perfect learners are the oracle). ROOT/refs/<gen>/seed<k>/<pred>_<planner>.jsonl.gz
design    the design simulation on the design sets (seeds 29031 LR1, 29032 LR9): the same predictors plus partial
          learners of every coupled arm at DR3's measured fractions and at 0.5, and the four route-decomposition hybrids
          of the perfect learners of rm1 and rp1. ROOT/design.json.
Everything is W8c's machinery (wf.research.w8c.core, wf.research.w8c.sim.predictor and Partial), imported unchanged.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.dr3p import config as K
from wf.research.dr3p import episodes as E
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C
from wf.research.w8c.sim import predictor
from wf.research.w8c.sym import write_jsonl_gz

PLANNERS = ("voi", "thr")
LEARNERS = tuple(f"learner_DR_{a}" for a in K.COUPLING_ARMS if a != "r0")
# DR3's measured fraction of the exact excess learned, nats (DR3_results.md section 6): the partial learners of the
# design simulation. 0.5 is a lower bracket.
DR3_FRACTION = {"rm1": 0.96, "rmh": 0.88, "rph": 0.88, "rp1": 0.83}


def ref_predictors(gen: str) -> list:
    return ["oracle", "goalfree"] + (list(LEARNERS) if gen == "LR1" else [])


def read_gz(path) -> list:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def run_set(rec: dict, pname: str, planner: str) -> list:
    """One predictor and planner on a stratified set; records carry their stratum."""
    p = E.params(rec["gen"])
    pairs = E.specs_of(rec)
    recs = C.run([s for _, s in pairs], p, C.Cached(predictor(pname, rec["gen"])), planner, diagnostics=False)
    for r, (st, _) in zip(recs, pairs):
        r["stratum"] = st
    return recs


def _episodes_unit(args):
    gen, seed, path = args
    path = Path(path)
    if path.exists():
        return str(path), "skip"
    t0 = time.time()
    rec = E.build(gen, E.episode_seed(seed) if seed < 20_000 else seed, n_per=K.N_PER_STRATUM)
    rec["train_seed"] = seed
    E.write(path, rec)
    return str(path), f"done {time.time() - t0:.0f}s"


def _ref_unit(args):
    set_path, pname, planner, path = args
    path = Path(path)
    if path.exists():
        return str(path), "skip"
    recs = run_set(E.read(set_path), pname, planner)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl_gz(path, recs)
    return str(path), "done"


def _pool(fn, jobs, procs):
    with ProcessPoolExecutor(procs) as ex:
        for p, st in ex.map(fn, jobs, chunksize=1):
            print(json.dumps({"unit": p, "status": st}), flush=True)


def set_path(root: Path, gen: str, seed: int) -> Path:
    return root / "episodes" / gen / f"seed{seed}.json"


def ref_path(root: Path, gen: str, seed: int, pname: str, planner: str) -> Path:
    return root / "refs" / gen / f"seed{seed}" / f"{pname.replace('|', '_')}_{planner}.jsonl.gz"


def episodes(root: Path, seeds: list, gens: list, procs: int) -> None:
    _pool(_episodes_unit, [(g, s, str(set_path(root, g, s))) for g in gens for s in seeds], procs)


def refs(root: Path, seeds: list, gens: list, procs: int) -> None:
    jobs = [(str(set_path(root, g, s)), pn, pl, str(ref_path(root, g, s, pn, pl)))
            for g in gens for s in seeds for pn in ref_predictors(g) for pl in PLANNERS]
    _pool(_ref_unit, jobs, procs)


# ------------------------------------------------------------------------------------------------ summaries


def summary(ref: list, oth: list) -> dict:
    """Per stratum and stratum-balanced: cost against the reference (points), take-first share, the reference's
    take-first share; paired by episode hash."""
    if [r["spec"] for r in ref] != [o["spec"] for o in oth]:
        raise ValueError("episodes are not the same")
    out = {}
    for s in K.STRATA + ("all",):
        idx = [i for i, r in enumerate(ref) if s == "all" or r["stratum"] == s]
        if not idx:
            continue
        cost = 100 * np.mean([ref[i]["xsuccess"] - oth[i]["xsuccess"] for i in idx])
        out[s] = {"n": len(idx), "cost": float(cost),
                  "take_first": float(np.mean([oth[i]["first_kind"] == "take" for i in idx])),
                  "take_first_ref": float(np.mean([ref[i]["first_kind"] == "take" for i in idx])),
                  "xs_ref": float(100 * np.mean([ref[i]["xsuccess"] for i in idx])),
                  "decision_change": float(np.mean([ref[i]["actions"] != oth[i]["actions"] for i in idx]))}
    return out


def _pv_unit(args):
    """Exact policy values (wf.research.dr3p.policy) of one predictor and planner on a set, per episode."""
    from wf.research.dr3p import policy as PV
    set_p, pname, planner = args
    rec = E.read(set_p)
    pairs = E.specs_of(rec)
    vals = PV.episode_values(C.Cached(predictor(pname, rec["gen"])), [s for _, s in pairs], E.params(rec["gen"]), planner)
    return pname, planner, [st for st, _ in pairs], [v for v, _ in vals], [a[0] if a else None for _, a in vals]


def design(root: Path, n_per: int, procs: int) -> None:
    sets = {}
    for gen, seed in K.DESIGN_EPISODE_SEED.items():
        p = set_path(root, gen, seed)
        if not p.exists():
            rec = E.build(gen, seed, n_per=n_per)
            rec["train_seed"] = None
            E.write(p, rec)
        sets[gen] = p
    names = {"LR9": ["oracle", "goalfree"],
             "LR1": ref_predictors("LR1")
             + [f"partial|learner_DR_{a}|{f}" for a in DR3_FRACTION for f in (0.5, DR3_FRACTION[a])]
             + [f"hybrid|learner_DR_{a}|{m}" for a in ("rm1", "rp1") for m in C.HYBRID_MODES]}
    jobs = [(str(sets[g]), pn, pl, str(root / "design" / g / f"{pn.replace('|', '_')}_{pl}.jsonl.gz"))
            for g in names for pn in names[g] for pl in PLANNERS]
    t0 = time.time()
    _pool(_ref_unit, jobs, procs)
    S = {"n_per": n_per, "sec": round(time.time() - t0, 1), "sets": {g: str(sets[g]) for g in sets}, "cells": {}}
    for g in names:
        rec = E.read(sets[g])
        S[f"natural_T_share_{g}"] = rec["n_T_scanned"] / rec["scanned"]
        for pl in PLANNERS:
            load = lambda pn: read_gz(root / "design" / g / f"{pn.replace('|', '_')}_{pl}.jsonl.gz")  # noqa: E731
            ref = load("oracle")
            S["cells"][f"{g}|{pl}"] = {pn: summary(ref, load(pn)) for pn in names[g]}
    # exact policy values (the primary regret measure): regret against the exact oracle and take-first share
    pv_jobs = [(str(sets["LR1"]), pn, pl) for pn in names["LR1"] for pl in PLANNERS]
    PVr = {}
    with ProcessPoolExecutor(procs) as ex:
        for pn, pl, strata, vals, firsts in ex.map(_pv_unit, pv_jobs, chunksize=1):
            PVr[(pn, pl)] = (np.array(strata), np.array(vals), np.array([f == "take" for f in firsts], float))
    wT = S["natural_T_share_LR1"]
    S["policy_value"] = {}
    for (pn, pl), (st, v, tf) in PVr.items():
        o = PVr[("oracle", pl)][1]
        row = {}
        for s_ in K.STRATA:
            m = st == s_
            row[s_] = {"regret": float(100 * np.mean(o[m] - v[m])), "take_first": float(np.mean(tf[m]))}
        row["natural_regret"] = wT * row["T"]["regret"] + (1 - wT) * row["L"]["regret"]
        S["policy_value"][f"LR1|{pl}|{pn}"] = row
    json.dump(S, open(root / "design.json", "w"), indent=1)


def _natural_chunk(args):
    """Oracle first actions and exact oracle values of one chunk of candidates (the natural share, review finding 14)."""
    from wf.research.dr3p import policy as PV
    gen, seed, lo, hi = args
    p = E.params(gen)
    specs = [PL.make_spec(p, seed, e) for e in range(lo, hi)]
    pred = C.Cached(C.Exact(gen))
    vals = PV.episode_values(pred, specs, p, "voi")
    n_T = sum(1 for v, a in vals if a[0] == "take")
    n_T_star = sum(1 for v, a in vals if a[0] == "take" and 1e-9 < v < 1 - 1e-9)
    return hi - lo, n_T, n_T_star


def natural(root: Path, gen: str, n: int, procs: int, chunk: int = 500) -> None:
    """The natural share of stratum T (and of its decision-bearing part T*: oracle value strictly between 0 and 1) on an
    independent candidate stream (seed NATURAL_SEED), never used for any model run."""
    jobs = [(gen, K.NATURAL_SEED[gen], lo, min(n, lo + chunk)) for lo in range(0, n, chunk)]
    tot = t = ts = 0
    with ProcessPoolExecutor(procs) as ex:
        for a, b, c in ex.map(_natural_chunk, jobs, chunksize=1):
            tot += a; t += b; ts += c
    rec = {"gen": gen, "seed": K.NATURAL_SEED[gen], "n": tot, "n_T": t, "n_T_star": ts, "share_T": t / tot,
           "share_T_star": ts / tot, "se_T": (t / tot * (1 - t / tot) / tot) ** 0.5}
    (root / f"natural_{gen}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def prepare(root: Path, version: str, procs: int, commit: str, tests_passed: bool) -> None:
    """The prepare job's work (design section 10): version.json and the runlist, then the version's episode sets and
    oracle references, then prep_ok.json. Refuses to overwrite a different version."""
    V = K.VERSIONS[version]
    seeds = list(K.SEED_ORDER[:V["n_seeds"]])
    ver = {"version": version, "arms": list(V["arms"]), "seeds": seeds, "n_per_stratum": K.N_PER_STRATUM}
    root.mkdir(parents=True, exist_ok=True)
    vp = root / "version.json"
    if vp.exists() and json.loads(vp.read_text()) != ver:
        raise SystemExit(f"{vp} holds another version; refusing to mix")
    vp.write_text(json.dumps(ver, indent=1))
    (root / "runlist.txt").write_text("".join(f"{a} {s}\n" for s in seeds for a in K.run_order(V["arms"])))
    gens = sorted({K.GEN_OF_ARM[a] for a in V["arms"]})
    episodes(root, seeds, gens, procs)
    refs(root, seeds, gens, procs)
    (root / "prep_ok.json").write_text(json.dumps({"commit": commit, "version": version, "tests_passed": tests_passed,
                                                   "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["episodes", "refs", "design", "natural", "prepare"])
    ap.add_argument("--version", choices=sorted(K.VERSIONS))
    ap.add_argument("--tests-passed", action="store_true")
    ap.add_argument("--n-natural", type=int, default=100_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(K.SEED_ORDER))
    ap.add_argument("--gens", nargs="*", default=["LR1", "LR9"])
    ap.add_argument("--n-per", type=int, default=300)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--commit", required=True)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    {"episodes": lambda: episodes(root, a.seeds, a.gens, a.procs),
     "refs": lambda: refs(root, a.seeds, a.gens, a.procs),
     "design": lambda: design(root, a.n_per, a.procs),
     "natural": lambda: [natural(root, g, a.n_natural, a.procs) for g in a.gens],
     "prepare": lambda: prepare(root, a.version, a.procs, a.commit, a.tests_passed)}[a.mode]()
    (root / f"{a.mode}_commit.txt").write_text(a.commit + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
