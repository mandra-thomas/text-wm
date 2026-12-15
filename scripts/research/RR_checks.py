"""RR descriptive checks (notes/research/RR_retry_registration.md, section 4; post hoc, no reading).

    python scripts/research/RR_checks.py --archive ARCHIVE/research_2026-12 --out notes/research/RR_out/RR_checks.json

1. Pipeline check: the all-item P - PR retry contrast in LR1, LR9 and their mean per platform, beside each study's
   published value.
2. DR3: the per-item settled effect beyond r0 by the retry's history length, and the exact twin excess by history
   length (what the negative pattern slope goes with).
3. Added after the independent check (RR_check_2026-12-15.md): on each contrast's 2-nat stratum (ln 2 for B2), the
   SD of the twin excess and its correlation with history length; the pattern slope within history length (length
   dummies as covariates); and the open twin's own arm-minus-comparator level and slope on the same items.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("RR", Path(__file__).with_name("RR_retry_registration.py"))
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)
M = R.M


def twin_rows(sc: dict, prs: list) -> dict:
    return {(s, t): sc[(t, "aligned")] - sc[(t, "other")] for s, t in prs
            if (t, "aligned") in sc and (t, "other") in sc}


def slopes(keys, d, x, L):
    """(plain slope, within-length slope) of d on x across keys."""
    dd, xx = np.array([d[k] for k in keys]), np.array([x[k] for k in keys])
    xc = xx - xx.mean()
    plain = float(np.sum(xc * (dd - dd.mean())) / np.sum(xc ** 2))
    lens = sorted({L[k] for k in keys})
    X = np.column_stack([xx] + [np.array([1.0 if L[k] == l else 0.0 for k in keys]) for l in lens])
    within = float(np.linalg.lstsq(X, dd, rcond=None)[0][0])
    return plain, within


def per_seed_summary(vals):
    v = np.array(vals, float)
    return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None,
            "ci95": R.AN.test([(i, x) for i, x in enumerate(v)], 2).get("ci95") if len(v) > 1 else None,
            "n_positive": int((v > 0).sum())}


def contrast_robustness(rows_a, rows_c, tw_a, tw_c, x, L, th):
    keys = [k for k in rows_a if k in rows_c and k in x and k in tw_a and k in tw_c
            and rows_a[k][0] >= th and rows_c[k][0] >= th]
    if len(keys) < R.MIN_ITEMS:
        return None
    d = {k: rows_a[k][1] - rows_c[k][1] for k in keys}
    dt = {k: tw_a[k] - tw_c[k] for k in keys}
    p_s, w_s = slopes(keys, d, x, L)
    p_t, w_t = slopes(keys, dt, x, L)
    xx = np.array([x[k] for k in keys]); ll = np.array([L[k] for k in keys], float)
    return {"x_sd": float(xx.std(ddof=1)), "corr_x_length": float(np.corrcoef(xx, ll)[0, 1]) if ll.std() > 0 else None,
            "retry_slope": p_s, "retry_slope_within_length": w_s, "twin_slope": p_t, "twin_slope_within_length": w_t,
            "retry_level": float(np.mean(list(d.values()))), "twin_level": float(np.mean(list(dt.values())))}


def robustness(archive: Path) -> dict:
    out = {}
    probes = M.load_probes(archive / "B2" / "probes" / "probes.jsonl", "LR1")
    prs = R.items(probes)
    L = {(s, t): probes[s]["hist_len"] for s, t in prs}
    xP = {(s, t): R.twin_excess(probes, t, probes[t]["cues"]["aligned"]["ref"]["obs_P"],
                                probes[t]["cues"]["other"]["ref"]["obs_P"]) for s, t in prs}
    for plat, (sub, seeds) in R.PRIV.items():
        th = math.log(2.0) if plat == "B2" else R.THRESH
        base = archive / sub
        res = []
        for s in sorted(int(p.parent.name[4:]) for p in (base / "P").glob("seed*/scores_final.jsonl")):
            if seeds is not None and s not in seeds:
                continue
            fp, fr = base / "P" / f"seed{s}" / "scores_final.jsonl", base / "PR" / f"seed{s}" / "scores_final.jsonl"
            if not (fp.exists() and fr.exists()):
                continue
            sp, sr = R.read_scores(fp), R.read_scores(fr)
            v = contrast_robustness(R.item_rows(sp, prs), R.item_rows(sr, prs), twin_rows(sp, prs), twin_rows(sr, prs),
                                    xP, L, th)
            if v is not None:
                res.append(v)
        out[f"{plat}@{'ln2' if plat == 'B2' else R.THRESH}"] = {k: per_seed_summary([r[k] for r in res if r[k] is not None])
                                                                for k in (res[0] if res else {})}
    root = archive / "DR3"
    p3 = M.load_probes(root / "probes" / "probes.jsonl", "LR1")
    refs = json.loads((root / "probes" / "DR3_refs.json").read_text())
    comp = json.loads((root / "analysis" / "DR3_metrics.json").read_text())["per_run_competence"]
    prs3 = R.items(p3)
    L3 = {(s, t): p3[s]["hist_len"] for s, t in prs3}
    cache = {}

    def load(arm, s):
        if (arm, s) not in cache:
            sc = R.read_scores(root / "runs" / "D" / arm / f"seed{s}" / "scores_final.jsonl")
            cache[(arm, s)] = (R.item_rows(sc, prs3), twin_rows(sc, prs3))
        return cache[(arm, s)]
    for arm in R.DR3_ARMS:
        x = {(s, t): R.twin_excess(p3, t, refs[t][arm]["aligned"], refs[t][arm]["other"]) for s, t in prs3}
        res = []
        for s in R.DR3_SEEDS:
            if comp.get(f"{arm}|{s}", {}).get("competent") and comp.get(f"r0|{s}", {}).get("competent"):
                (ra, ta), (r0, t0) = load(arm, s), load("r0", s)
                v = contrast_robustness(ra, r0, ta, t0, x, L3, R.THRESH)
                if v is not None:
                    res.append(v)
        out[f"DR3 {arm}@{R.THRESH}"] = {k: per_seed_summary([r[k] for r in res if r[k] is not None]) for k in res[0]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    out = {"pipeline": {}, "dr3_by_length": {}}
    for gen in ("LR1", "LR9"):
        probes = M.load_probes(a.archive / "B2" / "probes" / "probes.jsonl", gen)
        prs = R.items(probes)
        for plat, (sub, seeds) in R.PRIV.items():
            base = a.archive / sub.replace("/LR1", f"/{gen}")
            vals = []
            for s in sorted(int(p.parent.name[4:]) for p in (base / "P").glob("seed*/scores_final.jsonl")):
                if seeds is not None and s not in seeds:
                    continue
                fp, fr = base / "P" / f"seed{s}" / "scores_final.jsonl", base / "PR" / f"seed{s}" / "scores_final.jsonl"
                if fp.exists() and fr.exists():
                    rp, rr = R.item_rows(R.read_scores(fp), prs), R.item_rows(R.read_scores(fr), prs)
                    vals.append(float(np.mean([rp[k][1] - rr[k][1] for k in rp if k in rr])))
            out["pipeline"].setdefault(plat, {})[gen] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else None}
    for plat in out["pipeline"]:
        g = out["pipeline"][plat]
        if g["LR1"]["mean"] is not None and g["LR9"]["mean"] is not None:
            g["mean_of_worlds"] = 0.5 * (g["LR1"]["mean"] + g["LR9"]["mean"])
    root = a.archive / "DR3"
    probes = M.load_probes(root / "probes" / "probes.jsonl", "LR1")
    refs = json.loads((root / "probes" / "DR3_refs.json").read_text())
    comp = json.loads((root / "analysis" / "DR3_metrics.json").read_text())["per_run_competence"]
    prs = R.items(probes)
    for arm in ("rp1", "rph"):
        by = {}
        xl = {}
        for s in R.DR3_SEEDS:
            if not (comp.get(f"{arm}|{s}", {}).get("competent") and comp.get(f"r0|{s}", {}).get("competent")):
                continue
            ra = R.item_rows(R.read_scores(root / "runs" / "D" / arm / f"seed{s}" / "scores_final.jsonl"), prs)
            r0 = R.item_rows(R.read_scores(root / "runs" / "D" / "r0" / f"seed{s}" / "scores_final.jsonl"), prs)
            per = {}
            for (sp, t) in prs:
                L = probes[sp]["hist_len"]
                per.setdefault(L, []).append(ra[(sp, t)][1] - r0[(sp, t)][1])
                xl.setdefault(L, set()).add(round(R.twin_excess(probes, t, refs[t][arm]["aligned"], refs[t][arm]["other"]), 6))
            for L, v in per.items():
                by.setdefault(L, []).append(float(np.mean(v)))
        out["dr3_by_length"][arm] = {str(L): {"n_items": sum(1 for sp, _ in prs if probes[sp]["hist_len"] == L),
                                              "settled_effect_beyond_r0_mean_over_seeds": float(np.mean(v)),
                                              "twin_exact_excess_mean": float(np.mean(sorted(xl[L])))}
                                     for L, v in sorted(by.items())}
    out["robustness"] = robustness(a.archive)
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
