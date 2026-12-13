"""DR3x power and precision (notes/research/DR3x_design.md, section 6). CPU, no model.

    python scripts/research/DR3x_power.py DR3x_posthoc.json OUT.json [--reps 4000]

Seeds are resampled with replacement from DR3's 23 per-seed values, which keeps their spread, skew and correlations.
DR3's estimates are post hoc (they are where the pattern was seen), so shrunk scenarios are the planning ones: every
seed's value is moved by (factor - 1) x the DR3 mean (factor 1, 0.75, 0.5, 0.25, 0 = the exposure account's "no
difference"; for the early option's null, centred values with random signs).

  early-stop option (proposed): Q1 = rm1 minus rmh retry effect at step 156, with the manipulation check (open-twin
    effect, rm1 minus rmh, at its DR3 value in every scenario: the open coupling is not in question), each simulated
    study read by DR3x_analysis.py's own reading,
    class and outcome functions.
  trajectory option (considered, not proposed): Q1, Q2 = the same contrast at the end, Q3 = Q2 - Q1, Holm over the
    three, read with the same reading function; the share of studies reaching each class, and the share in which all
    three read "no difference" (the only exposure-consistent result such a design could give).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np


def _mod(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


A = _mod("DR3x_analysis_for_power", "DR3x_analysis.py")
FACTORS = {"as_DR3": 1.0, "shrunk_0.75": 0.75, "shrunk_0.5": 0.5, "shrunk_0.25": 0.25, "null": 0.0}


def early_option(q1, tw, n, reps, rng, flip: bool = False) -> dict:
    """flip: the null is built by random sign flips of the centred values (symmetric, as a paired null should be)."""
    reads, rows, hw = Counter(), Counter(), []
    for _ in range(reps):
        idx = rng.integers(0, len(q1), n)
        x = q1[idx] * (rng.choice((-1.0, 1.0), n) if flip else 1.0)
        s = A.t_summary(x)
        m = A.t_summary(tw[idx])
        res = {"primary": {"Q1_early": {**s, "reading": A.reading(s, s.get("p"))}},
               "secondary": {"manipulation": {"passes": bool(m["p"] <= 0.05 and m["mean"] < 0)}}}
        reads[A.klass(res["primary"]["Q1_early"]["reading"])] += 1
        rows[A.outcome(res)] += 1
        hw.append((s["ci90"][1] - s["ci90"][0]) / 2)
    return {"readings": {k: v / reps for k, v in reads.items()}, "outcomes": {k: v / reps for k, v in rows.items()},
            "median_halfwidth_90": float(np.median(hw))}


def trajectory_option(q1, q2, n, reps, rng) -> dict:
    keys = ("Q1_early", "Q2_end", "Q3_crossing")
    reads = {k: Counter() for k in keys}
    all_none = 0
    for _ in range(reps):
        idx = rng.integers(0, len(q1), n)
        a, b = q1[idx], q2[idx]
        summ = {"Q1_early": A.t_summary(a), "Q2_end": A.t_summary(b), "Q3_crossing": A.t_summary(b - a)}
        ph = A.holm({k: v.get("p") for k, v in summ.items()})
        cl = {k: A.klass(A.reading(summ[k], ph[k])) for k in keys}
        for k in keys:
            reads[k][cl[k]] += 1
        all_none += all(cl[k] == "none" for k in keys)
    return {"readings": {k: {c: v / reps for c, v in reads[k].items()} for k in keys},
            "all_three_no_difference": all_none / reps}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("posthoc"); ap.add_argument("out"); ap.add_argument("--reps", type=int, default=4000)
    a = ap.parse_args(argv)
    r = json.loads(Path(a.posthoc).read_text())
    per, seeds = r["per_run"], r["seeds"]
    g = lambda arm, s, ck, k="g": per[f"{arm}|{s}"][ck]["retry"][k]       # noqa: E731
    q1 = np.array([g("rm1", s, "ckpt156") - g("rmh", s, "ckpt156") for s in seeds])
    tw = np.array([g("rm1", s, "ckpt156", "g_twin") - g("rmh", s, "ckpt156", "g_twin") for s in seeds])
    q2 = np.array([g("rm1", s, "final") - g("rmh", s, "final") for s in seeds])
    rng = np.random.default_rng(20261213)
    out = {"label": "planning; DR3's values are post hoc estimates", "reps": a.reps,
           "source": {"Q1_mean": float(q1.mean()), "Q1_sd": float(q1.std(ddof=1)), "twin_mean": float(tw.mean()),
                      "twin_sd": float(tw.std(ddof=1)), "Q2_mean": float(q2.mean()), "Q2_sd": float(q2.std(ddof=1)),
                      "Q3_mean": float((q2 - q1).mean()), "Q3_sd": float((q2 - q1).std(ddof=1))},
           "early_option": {}, "trajectory_option": {}}
    for name, f in FACTORS.items():
        s1 = q1 + (f - 1) * q1.mean(); st = tw; s2 = q2 + (f - 1) * q2.mean()   # open coupling (twin) never shrunk
        for n in (16, 24, 32, 40):
            if name == "null":
                out["early_option"][f"{name}|n{n}"] = early_option(q1 - q1.mean(), st, n, a.reps, rng, flip=True)
            else:
                out["early_option"][f"{name}|n{n}"] = early_option(s1, st, n, a.reps, rng)
        for n in (12, 14):
            out["trajectory_option"][f"{name}|n{n}"] = trajectory_option(s1, s2, n, a.reps, rng)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    for k, v in out["early_option"].items():
        print("early", k, {c: round(p, 2) for c, p in sorted(v["outcomes"].items())}, "hw90",
              round(v["median_halfwidth_90"], 3))
    for k, v in out["trajectory_option"].items():
        print("traj", k, {q: {c: round(p, 2) for c, p in v["readings"][q].items()} for q in v["readings"]},
              "all-none", round(v["all_three_no_difference"], 3))


if __name__ == "__main__":
    main()
