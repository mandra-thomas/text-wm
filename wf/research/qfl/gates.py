"""QFL gate record `gates/<model>/gates.json`, written once from the finished, bound development run (INTERFACE.md).

G2 (development) and G4 are computed with the analysis' own functions (`analyze.g2`, `analyze.g4`) on the run as
`analyze.load_phase` binds it, so the analysis' recomputation agrees by construction. G0 is the AND of the development
job records; G1 outcome is the qualification `gate.json` (`pass`); G1 yes/no is the published DepDAG qualification
record. G3 and admission follow clarifications 2, 8 and 9 of `QFL_implementation_clarifications.md`.

    python -m wf.research.qfl.gates --base B --model M [--g1-outcome PATH] [--g1-yesno PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from wf.research.qfl import analyze as A
from wf.research.qfl.run import ROOT, sha256_file, write_json_atomic

G1_YESNO_RECORD = ROOT / "notes/research/DS/dsq_qual/qual_metrics.json"
G3_MIN = {"mixed": 0.20, "premature_goal_proposed": 0.10, "useful_prereq_proposed": 0.20}
G3_FIELDS = {"mixed": "n_mixed_steps", "premature_goal_proposed": "n_premature_goal_proposed",
             "useful_prereq_proposed": "n_useful_prereq_proposed"}
G3_ARMS = ("out_blind", "yn_blind")


def g3(rows_by_arm: dict[str, list[dict]]) -> dict[str, Any]:
    """Exposure shares per blind A1 arm over the development episodes; pass iff all six reach their minimums."""
    out: dict[str, Any] = {}
    ok = True
    for arm in G3_ARMS:
        rs = rows_by_arm[arm]
        den = sum(int(r["n_decision_steps"]) for r in rs)
        rec: dict[str, Any] = {"n_decision_steps": den}
        for name, field in G3_FIELDS.items():
            share = sum(int(r[field]) for r in rs) / den if den else float("nan")
            rec[name] = share
            ok = ok and math.isfinite(share) and share >= G3_MIN[name]
        rec["premature_goal_proposed_with_feasible (descriptive)"] = (
            sum(int(r.get("n_premature_goal_proposed_with_feasible", 0)) for r in rs) / den if den else None)
        out[arm] = rec
    out["minimums"] = dict(G3_MIN)
    out["pass"] = bool(ok)
    return out


def admit(G: dict[str, Any]) -> bool:
    """Clarification 8: G0, G1 and G4 for both readouts, G3, and the development G2 for at least one readout."""
    return bool(all(G["G0"].values()) and all(G["G1"].values()) and all(G["G4"].values()) and G["G3"]["pass"]
                and any(G["G2_dev"].values()))


def g1_outcome(path: Path) -> tuple[bool, dict]:
    if not path.exists():
        raise FileNotFoundError(f"G1 outcome record missing: {path}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    return rec.get("pass") is True, {"file": str(path.name), "sha256": sha256_file(path)}


def g1_yesno(path: Path, model: str) -> tuple[bool, dict]:
    rec = json.loads(path.read_text(encoding="utf-8"))
    passed = ((rec.get("setups") or {}).get("depdag") or {}).get(model, {}).get("passed") is True
    return passed, {"file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name,
                    "sha256": sha256_file(path)}


def compute(base: Path, model: str, g1_out_path: Path, g1_yn_path: Path = G1_YESNO_RECORD) -> dict[str, Any]:
    card = json.loads((base / "card" / model / "card_choice.json").read_text(encoding="utf-8"))
    device = card["device"]
    taus = A.thresholds(base, model)
    dev_rows, prov = A.load_phase(base, model, "dev", device, taus)
    J = A.J_of(dev_rows)
    g2 = {ro: A.g2(J[f"{p}_blind"], J["none"]) for ro, p in (("outcome", "out"), ("yesno", "yn"))}
    g4 = A.g4(taus["taus"])
    g1o, g1o_src = g1_outcome(g1_out_path)
    g1y, g1y_src = g1_yesno(g1_yn_path, model)
    G = {
        "G0": dict(prov["g0_all_jobs"]),
        "G1": {"outcome": g1o, "yesno": g1y},
        "G2_dev": {ro: bool(g2[ro]["pass"]) for ro in g2},
        "G3": g3(dev_rows),
        "G4": {ro: bool(v) for ro, v in g4.items()},
    }
    admitted = admit(G)
    return {"model": model, "device": device, "dev_run_id": prov["run_id"], "dev_done_sha256": prov["done_sha256"],
            "gates": G, "admitted": bool(admitted),
            "detail": {"G1_sources": {"outcome": g1o_src, "yesno": g1y_src},
                       "G2_dev": {ro: {k: v for k, v in g2[ro].items() if k != "pass"} for ro in g2},
                       "dev_jobs": prov["jobs"], "rule": "clarifications 8 and 9"}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QFL gate record from the finished development run")
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--g1-outcome", default=None)
    ap.add_argument("--g1-yesno", default=str(G1_YESNO_RECORD))
    a = ap.parse_args(argv)
    base = Path(a.base)
    out = base / "gates" / a.model / "gates.json"
    if out.exists():
        print(f"[qfl.gates] {out} exists; written once", file=sys.stderr)
        return 2
    g1p = Path(a.g1_outcome) if a.g1_outcome else base / "qfl_qual" / a.model / "gate.json"
    try:
        rec = compute(base, a.model, g1p, Path(a.g1_yesno))
    except (A.MalformedInput, FileNotFoundError, KeyError) as exc:
        print(f"[qfl.gates] REFUSED: {exc}", file=sys.stderr)
        return 2
    write_json_atomic(out, rec)
    print(json.dumps({"admitted": rec["admitted"], "gates": {k: (v if k != "G3" else v["pass"])
                                                             for k, v in rec["gates"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
