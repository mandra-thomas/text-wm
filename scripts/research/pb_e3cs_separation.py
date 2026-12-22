"""PB-E3-CS section 5: predictions that separate the box-blind coarse learner (C1) from the exact source-posterior
learner, from the per-probe prediction files only (no model score is read). CPU, seconds.

    python scripts/research/pb_e3cs_separation.py --analysis notes/research/PB_E3_analysis

Reads CS/cs_per_probe.jsonl (coarse excess c_X per probe and source) and OP0/op0_per_probe.jsonl (exact excess per
probe and source); writes CS/cs_separation.json. For each of B2's sets, world and stratum it reports the excess each
hypothesis predicts for a model trained on each pure source and each mixture, *undifferenced* (a run's own excess) and
differenced against the same-information run, and on RAND lengths 1 to 5 the per-probe divergence of the differenced
coarse and exact patterns.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GENS = ("LR1", "LR9")
SETS = ("RAND", "B2_onpol_P", "B2_onpol_S", "B2_onpol_PR")
SRC = ("S", "P", "S5", "P5", "ep10", "ep10m")
BASE = {"S": "S", "P": "S", "ep10": "S", "S5": "S5", "P5": "S5", "ep10m": "S5"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True, type=Path)
    a = ap.parse_args(argv)
    co = {(r["set"], r["probe_id"]): r for r in map(json.loads, open(a.analysis / "CS/cs_per_probe.jsonl"))}
    ex = {(r["set"], r["probe_id"]): r for r in map(json.loads, open(a.analysis / "OP0/op0_per_probe.jsonl"))}
    out = {"label": "predictions only; no model score read", "sets": {}, "divergence_RAND_len1to5": {}}
    for s in SETS:
        out["sets"][s] = {}
        for g in GENS:
            keys = [k for k in co if k[0] == s and co[k]["gen"] == g]
            missing = [k for k in keys if k not in ex]
            assert not missing, (s, g, len(missing))
            hl = np.array([co[k]["hist_len"] for k in keys])
            C = {m: np.array([co[k]["c_" + m] for k in keys]) for m in SRC}
            E = {m: np.array([ex[k][m] for k in keys]) for m in SRC}
            assert np.allclose(E["S"], 0, atol=1e-9) and np.allclose(E["S5"], 0, atol=1e-9)
            # empty history: coarse equals exact for every source (test 4 of the record, re-checked on the data)
            z = hl == 0
            if z.any():
                assert max(np.abs(C[m][z] - E[m][z]).max() for m in SRC) < 1e-6
            w = {}
            for st, m in (("overall", np.ones(len(hl), bool)), ("len0", hl == 0), ("len1to5", hl > 0)):
                if not m.any():
                    continue
                d = {"n": int(m.sum())}
                for src in SRC:
                    b = BASE[src]
                    d[src] = {"own_coarse": float(C[src][m].mean()), "own_exact": float(E[src][m].mean()),
                              "minus_base_coarse": float((C[src] - C[b])[m].mean()),
                              "minus_base_exact": float((E[src] - E[b])[m].mean())}
                d["S_own_coarse_sd"] = float(C["S"][m].std(ddof=1)) if m.sum() > 1 else None
                d["S5_own_coarse_sd"] = float(C["S5"][m].std(ddof=1)) if m.sum() > 1 else None
                w[st] = d
            out["sets"][s][g] = w
            if s == "RAND":
                m = hl > 0
                dv = {}
                for nm, cx, xx in (("M10_minus_S", C["ep10"] - C["S"], E["ep10"]),
                                   ("M10m_minus_S5", C["ep10m"] - C["S5"], E["ep10m"]),
                                   ("P_minus_S", C["P"] - C["S"], E["P"]),
                                   ("P5_minus_S5", C["P5"] - C["S5"], E["P5"]),
                                   ("S_own", C["S"], E["S"]), ("S5_own", C["S5"], E["S5"])):
                    dd = (cx - xx)[m]
                    q = np.quantile(np.abs(dd), 0.9)
                    top = np.abs(dd) >= q
                    dv[nm] = {"corr": float(np.corrcoef(cx[m], xx[m])[0, 1]) if xx[m].std() > 0 else None,
                              "mean_diff": float(dd.mean()), "sd_diff": float(dd.std(ddof=1)),
                              "sd_exact": float(xx[m].std(ddof=1)), "sd_coarse": float(cx[m].std(ddof=1)),
                              "q05_q50_q95_diff": [float(v) for v in np.quantile(dd, [0.05, 0.5, 0.95])],
                              "top_decile_abs": {"n": int(top.sum()), "mean_diff": float(dd[top].mean()),
                                                 "mean_coarse": float(cx[m][top].mean()),
                                                 "mean_exact": float(xx[m][top].mean())}}
                out["divergence_RAND_len1to5"][g] = dv
    # Added after OP0 6.1: B2's P run's observed P-minus-S nats (already reported in OP0 6.1; no new score read)
    # beside the exact and the coarse P learner's (c_P - c_S), overall and lengths 1 to 5.
    obs = json.load(open(a.analysis / "OP0/tld_onpolicy_observed.json"))
    cs = json.load(open(a.analysis / "CS/cs_results.json"))
    out["P_run_vs_coarse_added_after_OP0_6_1"] = {
        s: {st: {g: {"observed": obs["sets"][s][st]["observed_den_nats_per_world"][g]["mean"],
                     "observed_lo95": obs["sets"][s][st]["observed_den_nats_per_world"][g]["lo95"],
                     "observed_hi95": obs["sets"][s][st]["observed_den_nats_per_world"][g]["hi95"],
                     "exact": obs["sets"][s][st]["exact_denominator_nats_per_world"][g],
                     "coarse": cs["sets"][s][st]["per_world"]["TLD"][g]["den_nats"]} for g in GENS}
            for st in ("overall", "len1to5")} for s in list(SETS) + ["B2_mix"]}
    (a.analysis / "CS/cs_separation.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    r = main()
    for s, v in r["sets"].items():
        for g, w in v.items():
            for st, d in w.items():
                print(f"{s:12s} {g} {st:8s} n={d['n']:4d} " + " ".join(
                    f"{src}: own C {d[src]['own_coarse']:.3f} X {d[src]['own_exact']:.3f} | -base C {d[src]['minus_base_coarse']:.3f} X {d[src]['minus_base_exact']:.3f};"
                    for src in SRC))
    for s, v in r["P_run_vs_coarse_added_after_OP0_6_1"].items():
        for st, w in v.items():
            print("PRUN", s, st, {g: {k: round(x, 2) for k, x in d.items()} for g, d in w.items()})
    for g, dv in r["divergence_RAND_len1to5"].items():
        for nm, d in dv.items():
            print("DIV", g, nm, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in d.items() if k != "top_decile_abs"},
                  {k: round(x, 3) if isinstance(x, float) else x for k, x in d["top_decile_abs"].items()})
