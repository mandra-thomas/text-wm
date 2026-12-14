"""Second-channel test (theory_agent_experience.md section 4.8; rule fixed in
notes/research/theory_ae_prediction_record_2026-12-14_second_channel.md before any probe-level score was read). CPU.

    python scripts/research/theory_second_channel.py --dr3 DR3_ARCHIVE --out notes/research/theory_ae_second_channel.json

DR3_ARCHIVE is the archived DR3 directory (probes/probes.jsonl, probes/DR3_refs.json, runs/D/<arm>/seed<k>/
scores_final.jsonl). Within a history-length band, per training seed, the model's offset-corrected per-probe excess
e_p is regressed on the second-channel component c_p = beta - x_p (x_p the exact per-probe excess):
e_p = alpha * beta - b * c_p. The guard on the spread of c_p is applied to exact quantities before any score is read.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

LN8 = math.log(8.0)
RHO = {"rm1": -1.0, "rmh": -0.5, "rph": 0.5, "rp1": 1.0}
SEEDS = list(range(1401, 1423))
BANDS = {"1-2": (1, 2), "3-5": (3, 5), "1": (1, 1), "2": (2, 2)}
GUARD_SD = 0.05


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def per_probe_exact(probes: dict, refs: dict, arm: str) -> dict:
    """probe id -> (hist_len, x_p, c_p) for unsettled int probes at LR1."""
    beta = RHO[arm] * LN8
    out = {}
    for pid, r in probes.items():
        if r["set"] != "int" or r["determined"] or r["gen"] != "LR1":
            continue
        d_int = logit(r["cues"]["aligned"]["ref"]["int"]) - logit(r["cues"]["other"]["ref"]["int"])
        x = logit(refs[pid][arm]["aligned"]) - logit(refs[pid][arm]["other"]) - d_int
        out[pid] = (r["hist_len"], x, beta - x)
    return out


def read_g(path: Path) -> dict:
    """probe id -> model log-odds difference, aligned minus other line (untagged rows, DR's read_scores convention)."""
    L = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("tag_mode", "none") != "none":
                continue
            L[(r["probe_id"], r["role"])] = float(r["L_full"])
    return {pid: L[(pid, "aligned")] - L[(pid, "other")] for pid, role in L if role == "aligned" and (pid, "other") in L}


def fit(c: np.ndarray, e: np.ndarray, beta: float) -> tuple:
    """Least-squares e = i + s c; returns (alpha = i / beta, b = -s)."""
    A = np.column_stack([np.ones_like(c), c])
    (i, s), *_ = np.linalg.lstsq(A, e, rcond=None)
    return float(i / beta), float(-s)


def t_summary(v: list) -> dict:
    from scipy import stats
    v = np.asarray(v, float)
    n = len(v)
    m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(n))
    q = float(stats.t.ppf(0.975, n - 1))
    return {"mean": m, "lo": m - q * se, "hi": m + q * se, "n": n}


def reading(b: dict, a: dict) -> str:
    if b["lo"] > 1 and a["lo"] <= 1.1 and a["hi"] >= 0.9:
        return "H-2ch supported (R-a)"
    if b["hi"] < 1 and b["lo"] <= a["hi"] and a["lo"] <= b["hi"]:
        return "H-gen supported (R-b)"
    return "not determined (R-c)"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr3", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    root = Path(args.dr3)
    probes = {}
    for line in open(root / "probes" / "probes.jsonl"):
        r = json.loads(line)
        probes[r["probe_id"]] = r
    refs = json.load(open(root / "probes" / "DR3_refs.json"))
    out: dict = {"rule": "theory_ae_prediction_record_2026-12-14_second_channel.md", "guard_sd": GUARD_SD, "arms": {}}
    exact = {arm: per_probe_exact(probes, refs, arm) for arm in ("rp1", "rm1")}
    # guard, on exact quantities only, before any score is read
    for arm, ex in exact.items():
        g = {}
        for band, (lo, hi) in BANDS.items():
            cs = np.array([c for L, x, c in ex.values() if lo <= L <= hi])
            g[band] = {"n_probes": int(len(cs)), "sd_c": float(cs.std(ddof=1)), "mean_c": float(cs.mean()),
                       "mean_x": float(np.mean([x for L, x, c in ex.values() if lo <= L <= hi]))}
        out["arms"][arm] = {"guard": g, "beta": RHO[arm] * LN8}
    if out["arms"]["rp1"]["guard"]["1-2"]["sd_c"] < GUARD_SD:
        out["reading"] = "not testable on this probe file (guard)"
        json.dump(out, open(args.out, "w"), indent=1)
        return out
    for arm, ex in exact.items():
        beta = RHO[arm] * LN8
        per_seed = {band: {"alpha": [], "b": []} for band in BANDS}
        for seed in SEEDS:
            ga = read_g(root / "runs" / "D" / arm / f"seed{seed}" / "scores_final.jsonl")
            g0 = read_g(root / "runs" / "D" / "r0" / f"seed{seed}" / "scores_final.jsonl")
            for band, (lo, hi) in BANDS.items():
                ids = [pid for pid, (L, x, c) in ex.items() if lo <= L <= hi and pid in ga and pid in g0]
                c = np.array([ex[p][2] for p in ids])
                e = np.array([ga[p] - g0[p] for p in ids])
                a_, b_ = fit(c, e, beta)
                per_seed[band]["alpha"].append(a_)
                per_seed[band]["b"].append(b_)
        res = {}
        for band in BANDS:
            A, B = t_summary(per_seed[band]["alpha"]), t_summary(per_seed[band]["b"])
            res[band] = {"alpha": A, "b": B, "per_seed": per_seed[band]}
            if band == "1-2":
                res[band]["reading"] = reading(B, A) if arm == "rp1" else "secondary (no rule)"
        out["arms"][arm]["fit"] = res
    out["reading"] = out["arms"]["rp1"]["fit"]["1-2"]["reading"]
    json.dump(out, open(args.out, "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps({k: v for k, v in o.items() if k != "arms"}, indent=1))
