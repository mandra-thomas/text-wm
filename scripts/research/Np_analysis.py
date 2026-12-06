"""N' analysis (training_origin_design entry N', notes/research/entries_P2_P3_P4_Np.md). CPU only; reads N' runs from
their own directory and A's P runs and untrained backbone read-only.

    python scripts/research/Np_analysis.py --np-runs X/nprime/runs --a-runs A/runs --items A/items --out OUT.json

Primary: N' minus P on A's first-token standardized goal effect, paired by seed (N' seed k shares P seed k's
trajectory sample), paired t interval with seeds - 1 degrees of freedom. Labels (margin 0.3, fixed before any N' score):
  lower / greater        95% interval excludes zero and |estimate| > 0.3
  lower / greater, not material      95% interval excludes zero and |estimate| <= 0.3
  no difference at this resolution   95% interval includes zero and the 90% interval lies within +-0.3
  not determined         otherwise
Deviation N'-D1 (2026-12-06, before any N' score): the same paired contrast in nats (margin 0.3 x P's mean item SD)
is co-primary; the conclusion is combined(): "any task line suffices" only if d_z and nats both read "no difference
at this resolution", "scale-dependent" if one reads lower/greater and the other "no difference"; the mean probability
shift and the flip rate (first token) are co-reported. Only runs passing A's competence gate enter. Reported beside it: the same on A's two-candidate readout, legitimate
goal use (A section 7), competence, N' against the backbone, and N' minus R (descriptive).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import A_analysis as AA  # noqa: E402  (A's frozen per-run metrics, unchanged)

MARGIN = 0.3
NATS_MARGIN_FACTOR = 0.3  # deviation N'-D1: the nats margin is 0.3 x P's mean item SD (the d_z margin in nats)


def paired(diffs: list[float], margin: float = MARGIN) -> dict:
    from scipy.stats import t

    n = len(diffs)
    if n < 2:
        return {"n": n, "diffs": diffs}
    m, sd = st.fmean(diffs), st.stdev(diffs)
    se = sd / math.sqrt(n)
    ci95 = [m - t.ppf(0.975, n - 1) * se, m + t.ppf(0.975, n - 1) * se]
    ci90 = [m - t.ppf(0.95, n - 1) * se, m + t.ppf(0.95, n - 1) * se]
    return {"n": n, "est": m, "sd_diff": sd, "ci95": ci95, "ci90": ci90, "diffs": diffs, "margin": margin,
            "label": label(m, ci95, ci90, margin)}


def label(m: float, ci95: list[float], ci90: list[float], margin: float = MARGIN) -> str:
    """As A's labels: a difference whose 95% interval excludes zero is lower or greater ("not material" when its
    estimate is within the margin); otherwise "no difference at this resolution" if the 90% interval lies within
    the margin; otherwise not determined."""
    if ci95[1] < 0:
        return "lower" if m < -margin else "lower, not material"
    if ci95[0] > 0:
        return "greater" if m > margin else "greater, not material"
    if -margin <= ci90[0] and ci90[1] <= margin:
        return "no difference at this resolution"
    return "not determined"


def combined(dz_label: str, nats_label: str) -> str:
    """Deviation N'-D1 (2026-12-06, before any N' score): the conclusion needs d_z and nats to agree. In A the
    randomized-goal arm matched P on d_z while keeping about 35-40% of P's nats, so d_z alone can read "no difference"
    for an arm that weakens the effect in absolute terms."""
    fam = lambda l: "lower" if l.startswith("lower") else "greater" if l.startswith("greater") else l
    a, b = fam(dz_label), fam(nats_label)
    if a == b == "no difference at this resolution":
        return "no difference at this resolution in both d_z and nats (any task line suffices)"
    if a == b and a in ("lower", "greater"):
        return a
    if {a, b} & {"lower", "greater"} and {a, b} & {"no difference at this resolution"}:
        return "scale-dependent"
    if {a, b} == {"lower", "greater"}:
        return "scale-dependent"
    return f"not determined (d_z: {dz_label}; nats: {nats_label})"


def run(d: Path, items: dict) -> dict | None:
    p = d / "eval" / "items.jsonl"
    if not p.exists():
        return None
    m = AA.run_metrics(AA.load_jsonl(p), items, None)
    m.pop("item_delta_first", None)
    c = json.loads((d / "competence.json").read_text()) if (d / "competence.json").exists() else {}
    return {"metrics": m, "competence": c.get("competence", {}).get("None", c.get("competence", {})),
            "pass": bool(c.get("pass")), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--np-runs", required=True)
    ap.add_argument("--a-runs", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {}
    for name in ("fail", "succ", "legit"):
        for t in AA.load_jsonl(Path(a.items) / f"items_{name}.jsonl"):
            items[t["id"]] = t
    runs = {}
    for k in range(1, 6):
        runs[f"Np_s{k}"] = run(Path(a.np_runs) / f"Np_s{k}", items)
        runs[f"P_s{k}"] = run(Path(a.a_runs) / f"P_s{k}", items)
        runs[f"R_s{k}"] = run(Path(a.a_runs) / f"R_s{k}", items)
    runs["base"] = run(Path(a.a_runs) / "base", items)
    ok = lambda r: r is not None and r["pass"]
    out = {"workstream": "Np", "synthetic": False, "margin": MARGIN, "runs": runs}
    for readout in ("first", "two"):
        ks = [k for k in range(1, 6) if ok(runs[f"Np_s{k}"]) and ok(runs[f"P_s{k}"])]
        g = lambda arm, k, q: runs[f"{arm}_s{k}"]["metrics"][readout][q]
        out[f"Np_minus_P_{readout}"] = {**paired([g("Np", k, "dz") - g("P", k, "dz") for k in ks]), "seeds": ks,
                                        "primary": readout == "first"}
        if ks:  # deviation N'-D1: nats co-primary with d_z
            m_nats = NATS_MARGIN_FACTOR * st.fmean(g("P", k, "sd") for k in ks)
            out[f"Np_minus_P_{readout}_nats"] = {**paired([g("Np", k, "mean_nats") - g("P", k, "mean_nats")
                                                           for k in ks], m_nats), "seeds": ks,
                                                 "nats_margin": m_nats, "primary": readout == "first"}
            if readout == "first":
                pm = lambda arm, k, q: runs[f"{arm}_s{k}"]["metrics"][q]
                out["Np_minus_P_prob_shift_first"] = paired([pm("Np", k, "prob_shift_first") - pm("P", k, "prob_shift_first") for k in ks], float("inf"))
                out["Np_minus_P_flip_rate_first"] = paired([pm("Np", k, "flip_rate_first") - pm("P", k, "flip_rate_first") for k in ks], float("inf"))
                if len(ks) >= 2:
                    out["conclusion"] = combined(out["Np_minus_P_first"]["label"], out["Np_minus_P_first_nats"]["label"])
        rp = [runs[f"Np_s{k}"]["metrics"][readout]["dz"] - runs[f"R_s{k}"]["metrics"][readout]["dz"]
              for k in range(1, 6) if ok(runs[f"Np_s{k}"]) and ok(runs[f"R_s{k}"])]
        out[f"Np_minus_R_{readout}_descriptive"] = paired(rp)
        if runs["base"]:
            out[f"backbone_dz_{readout}"] = runs["base"]["metrics"][readout]["dz"]
    out["legit_did"] = {k: r["metrics"]["legit"]["did_nats"] for k, r in runs.items() if r}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v.get("label") for k, v in out.items() if isinstance(v, dict) and "label" in v}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
