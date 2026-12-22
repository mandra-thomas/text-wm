"""PB-E3-CS: the box-blind coarse learner's pattern and R on B2's probe sets, its full comparison with SC's frozen LR1
table, and the post hoc regression of TLD's stored M10 excess on it beside the exact patterns
(notes/research/PB_E3CS_record.md, sections 1 to 3). CPU.

    python scripts/research/pb_e3cs_compute.py --root $R --tables-dir $R/PB_E3/CS --outdir notes/research/PB_E3_analysis/CS

$R is text-wm-runs-archive/research_2026-12. The class tables (about 15 MB each) are written to --tables-dir (archive,
not git) and their hashes into the results file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.theory_ae import coarse_mix as C  # noqa: E402
from wf.research.theory_ae import mixture_arms as MA  # noqa: E402

GENS = ("LR1", "LR9")
SEEDS = list(range(3, 15))
SC_TABLE_SHA = "789bb78be0f6315a4b41b1f57e52bf04f75adce42b97ea0cdb1591a50d048e6e"
SETS = {"RAND": "int", "B2_onpol_P": "onpol_P", "B2_onpol_S": "onpol_S", "B2_onpol_PR": "onpol_PR"}
MIX = {"S": [(1.0, "S")], "P": [(1.0, "P")], "S5": [(1.0, "S5")], "P5": [(1.0, "P5")],
       "ep10": [(0.1, "P"), (0.9, "S")], "ep10m": [(0.1, "P5"), (0.9, "S5")]}
PAIRS = {"TLD": ("ep10", "P", "S"), "matched": ("ep10m", "P5", "S5")}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def get_table(gen: str, d: Path, workers: int) -> tuple:
    p = d / f"coarse_tables_{gen}_le5.pkl"
    if not p.exists():
        d.mkdir(parents=True, exist_ok=True)
        t = C.build(gen, workers)
        with open(str(p) + ".tmp", "wb") as f:
            pickle.dump(t, f, protocol=4)
        Path(str(p) + ".tmp").replace(p)
    b = p.read_bytes()
    return pickle.loads(b), sha(b)


def compare_sc(mine: dict, sc_path: Path) -> dict:
    b = sc_path.read_bytes()
    assert sha(b) == SC_TABLE_SHA, "SC table hash"
    sc = pickle.loads(b)
    src = list(sc["sources"])
    a, s = set(mine["c2"]), set(sc["c2"])
    worst = 0.0
    for k in a & s:
        for nm in ("P", "P5", "S", "rand"):
            x, y = mine["c2"][k][C.SRC[nm]], sc["c2"][k][src.index(nm)]
            d = np.abs(x - y) / np.maximum(np.abs(y), 1e-300)
            d[(x == 0) & (y == 0)] = 0.0
            worst = max(worst, float(d.max()))
    return {"n_mine": len(a), "n_sc": len(s), "same_keys": a == s, "max_rel_diff": worst}


def manifest(path: Path) -> dict:
    out = {}
    for line in open(path):
        h, f = line.split(None, 1)
        out[f.strip().lstrip("./")] = h
    return out


def load_scores(path: Path, want: str) -> dict:
    b = path.read_bytes()
    assert sha(b) == want, path
    out = {}
    for line in b.decode().splitlines():
        r = json.loads(line)
        if r.get("tag_mode", "none") == "none":
            out[(r["probe_id"], r["role"])] = float(r["L_full"])
    return out


def summ(v) -> dict:
    v = np.asarray(v, float)
    n = len(v)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return {"mean": float(v.mean()), "lo95": float(v.mean() - h), "hi95": float(v.mean() + h), "n": n,
            "n_pos": int((v > 0).sum())}


def fit(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, float(1 - (y - X @ b).var() / y.var())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--tables-dir", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args(argv)
    a.outdir.mkdir(parents=True, exist_ok=True)
    res = {"label": "coarse (box-blind C1) learner; regression post hoc, descriptive; TLD's frozen reading unchanged",
           "tables_sha256": {}, "sets": {}}
    c1 = {}
    for g in GENS:
        t, h = get_table(g, a.tables_dir, a.workers)
        res["tables_sha256"][g] = h
        if g == "LR1":
            res["sc_full_comparison_LR1"] = compare_sc(t, a.root / "PB_SC/tables5.pkl")
            print("SC comparison", res["sc_full_comparison_LR1"], flush=True)
        c1[g] = C.c1_sums(t)
    pb = (a.root / "B2/probes/probes.jsonl").read_bytes()
    assert sha(pb).startswith("39bb76e7faa06422")
    probes = [p for p in map(json.loads, pb.decode().splitlines()) if not p["determined"]]
    op0 = json.load(open(a.outdir.parent / "OP0/predictions_op0.json"))
    # per-probe coarse excess of every source
    per = {}
    rows = []
    for nm, key in SETS.items():
        for g in GENS:
            pr = [p for p in probes if p["gen"] == g and p["set"] == key]
            cx = {m: [] for m in MIX}
            for p in pr:
                h, q = MA.probe_hist(p), tuple(p["query"])
                ka = C.classes(p["cues"]["aligned"]["task"], h, q)[1]
                ko = C.classes(p["cues"]["other"]["task"], h, q)[1]
                assert ka[0] == "A" and ko[0] == "O"
                dint = MA.logit(p["cues"]["aligned"]["ref"]["int"]) - MA.logit(p["cues"]["other"]["ref"]["int"])
                r = {"set": nm, "probe_id": p["probe_id"], "gen": g, "hist_len": p["hist_len"]}
                for m, comps in MIX.items():
                    v = MA.logit(C.mix_p(c1[g][ka], comps)) - MA.logit(C.mix_p(c1[g][ko], comps)) - dint
                    cx[m].append(v); r["c_" + m] = round(v, 10)
                rows.append(r)
            per[nm, g] = ({m: np.array(v) for m, v in cx.items()}, np.ones(len(pr)), np.array([p["hist_len"] for p in pr]),
                          [p["probe_id"] for p in pr])
    alpha = op0["alpha_B2mix"]
    for g in GENS:
        xp, xs = per["B2_onpol_P", g], per["B2_onpol_S", g]
        per["B2_mix", g] = ({m: np.concatenate([xp[0][m], xs[0][m]]) for m in MIX},
                            np.concatenate([np.full(len(xp[2]), alpha[g] / 200), np.full(len(xs[2]), (1 - alpha[g]) / 200)]),
                            np.concatenate([xp[2], xs[2]]), xp[3] + xs[3])

    def wm(v, w, m):
        return float((v[m] * w[m]).sum() / w[m].sum())

    for nm in list(SETS) + ["B2_mix"]:
        out = {"n_uncertain": {g: int(len(per[nm, g][2])) for g in GENS}}
        for st in ("overall", "len1to5"):
            Rw = {}
            for pair, (mx, P, S) in PAIRS.items():
                Rw[pair] = {}
                for g in GENS:
                    x, w, hl, _ = per[nm, g]
                    m = np.ones(len(hl), bool) if st == "overall" else hl > 0
                    num, den = wm(x[mx], w, m) - wm(x[S], w, m), wm(x[P], w, m) - wm(x[S], w, m)
                    Rw[pair][g] = {"R": num / den, "num_nats": num, "den_nats": den,
                                   "coarse_S_excess_nats": wm(x[S], w, m)}
            ex = op0["sets"][nm]["R_pooled"]
            out[st] = {"R_C1_TLD_M10": float(np.mean([Rw["TLD"][g]["R"] for g in GENS])),
                       "R_C1_M10m": float(np.mean([Rw["matched"][g]["R"] for g in GENS])),
                       "per_world": Rw,
                       "H-SP_exact_R_TLD_M10": ex["ep10"][st], "H-SP_exact_R_M10m": ex["ep10m"][st]}
            out[st]["D_C1"] = out[st]["R_C1_TLD_M10"] - out[st]["R_C1_M10m"]
            out[st]["H-SP_D"] = ex["ep10"][st] - ex["ep10m"][st]
            out[st]["coarse_M10m_within_0.05_of_H-SP"] = bool(abs(out[st]["R_C1_M10m"] - ex["ep10m"][st]) <= 0.05)
        res["sets"][nm] = out
    # post hoc regression on RAND
    pats = {p["probe_id"]: p for p in map(json.loads, open(a.outdir.parent / "per_probe_patterns.jsonl"))}
    mt = manifest(a.root / "MANIFEST_TLD_2026-12-15_1459.sha256")
    mb = manifest(a.root / "MANIFEST_B2_2026-12-13_2105.sha256")
    pbd = {p["probe_id"]: p for p in probes}
    reg = {}
    for g in GENS:
        x, _, hl, ids = per["RAND", g]
        xe = np.array([pats[i]["ep10"] for i in ids]); xst = np.array([pats[i]["step10"] for i in ids])
        xP = np.array([pats[i]["P"] for i in ids])
        xc = x["ep10"] - x["S"]; xcP = x["P"] - x["S"]
        m = hl > 0
        dint = np.array([MA.logit(pbd[i]["cues"]["aligned"]["ref"]["int"]) - MA.logit(pbd[i]["cues"]["other"]["ref"]["int"]) for i in ids])
        e = {}
        for arm in ("S", "P", "M10"):
            for s in SEEDS:
                rel = f"runs/OLMo-2-0425-1B/{g}/{arm}/seed{s}/scores_final.jsonl"
                base, man = (a.root / "TLD", mt) if arm == "M10" else (a.root / "B2", mb)
                z = load_scores(base / rel, man[rel])
                e[arm, s] = np.array([z[(i, "aligned")] - z[(i, "other")] for i in ids]) - dint
        c = {"n_len1to5": int(m.sum()),
             "corr_C1_ep_len1to5": float(np.corrcoef(xc[m], xe[m])[0, 1]),
             "corr_C1_step_len1to5": float(np.corrcoef(xc[m], xst[m])[0, 1]),
             "corr_ep_step_len1to5": float(np.corrcoef(xe[m], xst[m])[0, 1]),
             "corr_C1P_exactP_len1to5": float(np.corrcoef(xcP[m], xP[m])[0, 1]),
             "mean_nats_len1to5": {"x_ep": float(xe[m].mean()), "x_step": float(xst[m].mean()), "x_C1": float(xc[m].mean())}}
        ybar = np.mean([e["M10", s] - e["S", s] for s in SEEDS], axis=0)
        c["corr_seedmean_y_with"] = {k: float(np.corrcoef(ybar[m], v[m])[0, 1]) for k, v in (("ep", xe), ("step", xst), ("C1", xc))}
        c["separable"] = c["corr_C1_ep_len1to5"] <= 0.95
        if c["separable"]:
            one = np.ones(m.sum())
            D = np.column_stack([(hl[m] == k).astype(float) for k in range(1, 6)])
            specs = {"ep_only": [one, xe[m]], "C1_only": [one, xc[m]], "ep_C1": [one, xe[m], xc[m]],
                     "ep_step_C1": [one, xe[m], xst[m], xc[m]], "FE_len": [D], "FE_ep": [D, xe[m]],
                     "FE_ep_C1": [D, xe[m], xc[m]]}
            names = {"ep_only": ["ep"], "C1_only": ["C1"], "ep_C1": ["ep", "C1"], "ep_step_C1": ["ep", "step", "C1"],
                     "FE_len": [], "FE_ep": ["ep"], "FE_ep_C1": ["ep", "C1"]}
            ym = lambda s: e["M10", s] - e["S", s]
            yp = lambda s: e["P", s] - e["S", s]
            out = {}
            for sp, cols in specs.items():
                X = np.column_stack(cols)
                k0 = 5 if sp.startswith("FE") else 1
                fs = [fit(ym(s)[m], X) for s in SEEDS]
                out[sp] = {"r2": summ([f[1] for f in fs])}
                for j, nmv in enumerate(names[sp]):
                    out[sp]["slope_" + nmv] = summ([f[0][k0 + j] for f in fs])
            c["regression_M10"] = out
            out = {}
            for sp, cols, nms in (("Pexact_C1P", [one, xP[m], xcP[m]], ["Pexact", "C1P"]),
                                  ("Pexact_only", [one, xP[m]], ["Pexact"]), ("C1P_only", [one, xcP[m]], ["C1P"])):
                fs = [fit(yp(s)[m], np.column_stack(cols)) for s in SEEDS]
                out[sp] = {"r2": summ([f[1] for f in fs]), **{"slope_" + n: summ([f[0][1 + j] for f in fs]) for j, n in enumerate(nms)}}
            c["regression_P_descriptive"] = out
        reg[g] = c
    res["regression_RAND_len1to5"] = reg
    (a.outdir / "cs_results.json").write_text(json.dumps(res, indent=1))
    with open(a.outdir / "cs_per_probe.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return res


if __name__ == "__main__":
    r = main()
    for nm, s in r["sets"].items():
        for st in ("overall", "len1to5"):
            c = s[st]
            print(f"{nm:12s} {st:8s} R_C1 TLD {c['R_C1_TLD_M10']:.3f} (H-SP {c['H-SP_exact_R_TLD_M10']:.3f})  "
                  f"M10m {c['R_C1_M10m']:.3f} (H-SP {c['H-SP_exact_R_M10m']:.3f})  D_C1 {c['D_C1']:.3f} (H-SP {c['H-SP_D']:.3f})")
    for g, c in r["regression_RAND_len1to5"].items():
        print(g, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if not k.startswith("regression")})
        for tag in ("regression_M10", "regression_P_descriptive"):
            for sp, v in c.get(tag, {}).items():
                print("  ", tag, sp, {k: (round(x["mean"], 3), round(x["lo95"], 3), round(x["hi95"], 3), x["n_pos"]) for k, x in v.items()})
