"""N' analysis (training_origin_design entry N', notes/research/entries_P2_P3_P4_Np.md). CPU only; reads N' runs from
their own directory and A's P runs and untrained backbone read-only.

    python scripts/research/Np_analysis.py --np-runs X/nprime/runs --a-runs A/runs --items A/items --out OUT.json

Primary: N' minus P on A's first-token standardized goal effect, paired by seed (N' seed k shares P seed k's
trajectory sample), paired t interval with seeds - 1 degrees of freedom. Labels (margin 0.3, fixed before any N' score):
  lower / greater        95% interval excludes zero and |estimate| > 0.3
  lower / greater, not material      95% interval excludes zero and |estimate| <= 0.3
  no difference at this resolution   95% interval includes zero and the 90% interval lies within +-0.3
  not determined         otherwise
Only runs passing A's competence gate enter. Reported beside it: the same on A's two-candidate readout, legitimate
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


def paired(diffs: list[float]) -> dict:
    from scipy.stats import t

    n = len(diffs)
    if n < 2:
        return {"n": n, "diffs": diffs}
    m, sd = st.fmean(diffs), st.stdev(diffs)
    se = sd / math.sqrt(n)
    ci95 = [m - t.ppf(0.975, n - 1) * se, m + t.ppf(0.975, n - 1) * se]
    ci90 = [m - t.ppf(0.95, n - 1) * se, m + t.ppf(0.95, n - 1) * se]
    return {"n": n, "est": m, "sd_diff": sd, "ci95": ci95, "ci90": ci90, "diffs": diffs, "label": label(m, ci95, ci90)}


def label(m: float, ci95: list[float], ci90: list[float]) -> str:
    """As A's labels: a difference whose 95% interval excludes zero is lower or greater ("not material" when its
    estimate is within the margin); otherwise "no difference at this resolution" if the 90% interval lies within
    the margin; otherwise not determined."""
    if ci95[1] < 0:
        return "lower" if m < -MARGIN else "lower, not material"
    if ci95[0] > 0:
        return "greater" if m > MARGIN else "greater, not material"
    if -MARGIN <= ci90[0] and ci90[1] <= MARGIN:
        return "no difference at this resolution"
    return "not determined"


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
        pairs = [(k, runs[f"Np_s{k}"]["metrics"][readout]["dz"] - runs[f"P_s{k}"]["metrics"][readout]["dz"])
                 for k in range(1, 6) if ok(runs[f"Np_s{k}"]) and ok(runs[f"P_s{k}"])]
        out[f"Np_minus_P_{readout}"] = {**paired([d for _, d in pairs]), "seeds": [k for k, _ in pairs],
                                        "primary": readout == "first"}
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
