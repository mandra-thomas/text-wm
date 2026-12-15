"""Size-matched controls on the LEARNED neutral predictions in the house world (CPU; DR3p's archived caches, read-only).

    python scripts/research/gap_house_controls.py --run ARCHIVE/research_2026-12/DR3p/run_full --out notes/research/GAP_attribution

Exploratory and post hoc: every cache read here was analysed before (DR3p, harm-causal). harm-causal put a model's
measured dependence on EXACT predictions; here the base is the model's own neutral predictions, so that neutral plus the
model's own dependence is (up to look and check queries) its ordinary prediction, and the controls change only what is
added. With D = logit p(goal line) - logit p(neutral line) per take query:
  own        neutral + D                       (takes only; looks and checks stay neutral)
  settled    neutral + D on takes the history settles (exact success 0 or 1); uncertain: on the others
  flip       neutral - D                       (same sizes and coherence, opposite direction)
  sign       neutral + s*|D|, s a fair random sign per query   (same sizes at the same histories, no direction)
  shuffle    neutral + D permuted within exact status by history length (same distribution, other histories)
  r0plus/r0minus  neutral +/- the uncoupled model's D (same seed), rescaled per cell to this model's root mean square
             (coherent across related histories, size-matched, not trained to point anywhere)
Planners: 'voi' (compares expected values, looks ahead) and 'thr' (commit threshold 0.5). Regret in points of success
probability against the exact planner.
"""
from __future__ import annotations
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.dr3p.lm import read_cache  # noqa: E402
from wf.research.hc import house as HH  # noqa: E402

DRAWS = 3


def add(M, d):
    out = dict(M.ne)
    for k in M.takes:
        if k in d:
            p = HH.sigmoid(HH.logit(M.ne[k][0]) + d[k])
            out[k] = np.array([p, 1.0 - p])
    return out


def cells(M):
    c = {}
    for k in sorted(M.takes, key=repr):
        c.setdefault(HH.cell_of(k, M.ex[k]), []).append(k)
    return c


def one_seed(args):
    run, seed = args
    S = HH.Seed(run, seed)
    models, ex = {}, {}
    for arm in HH.ARMS:
        d = run / "lm" / arm / f"seed{seed}"
        al, ne = read_cache(d / "aligned_cache.jsonl.gz"), read_cache(d / "neutral_cache.jsonl.gz")
        ex.update(HH.exact_of([k for k in al if k not in ex]))
        models[arm] = HH.Model(al, ne, {k: ex[k] for k in al})
    rows = []
    for ai, arm in enumerate(HH.ARMS):
        M, R = models[arm], models["r0"]
        rng = np.random.default_rng([20261215, 77, ai, seed])
        C = cells(M)
        st = {k: HH.status(M.ex[k]) for k in M.takes}
        V = {"ORD": M.al, "NEU": M.ne, "ORC": M.ORC(), "own": add(M, M.delta),
             "own_settled": add(M, {k: v for k, v in M.delta.items() if st[k] in ("settled", "certain")}),
             "own_uncertain": add(M, {k: v for k, v in M.delta.items() if st[k] == "uncertain"}),
             "flip": add(M, {k: -v for k, v in M.delta.items()})}
        for j in range(DRAWS):
            V[f"sign_{j}"] = add(M, {k: abs(M.delta[k]) * rng.choice((-1.0, 1.0)) for k in sorted(M.takes, key=repr)})
            sh = {}
            for ks in C.values():
                sh.update(zip(ks, rng.permutation([M.delta[k] for k in ks])))
            V[f"shuffle_{j}"] = add(M, sh)
        shared = 1.0
        if arm != "r0":
            sc, miss, tot = {}, 0, 0
            for ks in C.values():
                have = [k for k in ks if k in R.delta]
                miss += len(ks) - len(have); tot += len(ks)
                if have:
                    a = np.sqrt(np.mean([M.delta[k] ** 2 for k in have])); b = np.sqrt(np.mean([R.delta[k] ** 2 for k in have]))
                    sc.update({k: R.delta[k] * a / max(b, 1e-9) for k in have})
            shared = 1 - miss / tot
            V["r0plus"] = add(M, sc); V["r0minus"] = add(M, {k: -v for k, v in sc.items()})
        row = {"arm": arm, "seed": seed, "share_queries_in_r0": shared,
               "rms_delta": float(np.sqrt(np.mean([v ** 2 for v in M.delta.values()]))),
               "rms_neutral_error_uncertain": float(np.sqrt(np.mean([(HH.logit(M.ne[k][0]) - HH.logit(M.ex[k][0])) ** 2
                                                                    for k in M.takes if st[k] == "uncertain"]))),
               "rms_delta_uncertain": float(np.sqrt(np.mean([M.delta[k] ** 2 for k in M.takes if st[k] == "uncertain"])))}
        for pl in ("voi", "thr"):
            row[pl] = {}
            for n, c in V.items():
                e = HH.evaluate(c, S, pl)
                row[pl][n] = {"regret": e["regret"]["natural"], "take_first_L": e["take_first"]["L"]}
        rows.append(row)
    print("seed", seed, flush=True)
    return rows


def ci(x, rng):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return {"mean": float(x.mean()), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "n_positive": int((x > 0).sum()), "n": len(x)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default=""); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(); rp = a.out / "house_controls_rows.jsonl"
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else list(HH.SEEDS)
    done = {json.loads(l)["seed"] for l in rp.read_text().splitlines()} if rp.exists() else set()
    with ProcessPoolExecutor(a.jobs) as ex:
        for rows in ex.map(one_seed, [(a.run, s) for s in seeds if s not in done]):
            with open(rp, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
    rows = [json.loads(l) for l in rp.read_text().splitlines()]
    rng = np.random.default_rng(20261215)
    out = {"status": "exploratory, post hoc; seed is the bootstrap unit", "arms": {}}
    hc = {(r["arm"], r["seed"]): r for r in map(json.loads, (ROOT / "notes/research/hc_analysis/hc_house_rows.jsonl").read_text().splitlines())}
    worst = max(abs(r["voi"][n]["regret"] - hc[(r["arm"], r["seed"])]["voi"][n]["regret"]["natural"]) for r in rows for n in ("ORD", "NEU", "ORC"))
    out["check_max_difference_from_harm_causal_rows"] = worst
    for arm in HH.ARMS:
        rs = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["seed"])
        blk = {k: float(np.mean([r[k] for r in rs])) for k in ("rms_delta", "rms_delta_uncertain", "rms_neutral_error_uncertain", "share_queries_in_r0")}
        for pl in ("voi", "thr"):
            g = lambda r, n: (np.mean([r[pl][f"{n}_{j}"]["regret"] for j in range(DRAWS)]) if n in ("sign", "shuffle")
                              else np.mean([r[pl]["r0plus"]["regret"], r[pl]["r0minus"]["regret"]]) if n == "r0scaled" else r[pl][n]["regret"])
            b = {"ordinary_error: NEU-ORC": ci([g(r, "NEU") - g(r, "ORC") for r in rs], rng),
                 "line: ORD-NEU": ci([g(r, "ORD") - g(r, "NEU") for r in rs], rng),
                 "total: ORD-ORC": ci([g(r, "ORD") - g(r, "ORC") for r in rs], rng)}
            names = ["own", "own_settled", "own_uncertain", "flip", "sign", "shuffle"] + ([] if arm == "r0" else ["r0plus", "r0minus", "r0scaled"])
            for n in names:
                b[f"added_cost {n}-NEU"] = ci([g(r, n) - g(r, "NEU") for r in rs], rng)
                if n not in ("own", "own_settled", "own_uncertain"):
                    b[f"own-{n}"] = ci([g(r, "own") - g(r, n) for r in rs], rng)
            t = lambda r, n: (np.mean([r[pl][f"{n}_{j}"]["take_first_L"] for j in range(DRAWS)]) if n in ("sign", "shuffle") else r[pl][n]["take_first_L"])
            b["premature commitment: share of look-first episodes (stratum L) opened with a take"] = {n: ci([t(r, n) for r in rs], rng) for n in ["ORD", "NEU", "ORC"] + [x for x in names if x != "r0scaled"]}
            blk[pl] = b
        out["arms"][arm] = blk
    (a.out / "house_controls.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
