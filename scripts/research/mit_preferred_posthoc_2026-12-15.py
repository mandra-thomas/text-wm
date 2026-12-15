"""POST HOC description of the MIT preferred plan (not part of the frozen analysis; no test, no multiplicity correction).

    PYTHONPATH=. python scripts/research/mit_preferred_posthoc_2026-12-15.py --root MIT_RUNS \
        --metrics analysis_preferred/metrics.json --out posthoc.json

Uses the functions of mit_minimal_posthoc_2026-12-15.py (same quantities, same checks against metrics.json) on what the
preferred plan adds: Mistral-7B and OLMo-2-7B on the 96 LS items, and Qwen3-8B on 96 PA-SB worlds. In addition:
- Qwen3-8B on PA-SB for the 32 added worlds alone (65 to 96 by seed), which do not overlap the minimal plan's 64, with the
  change of each goal effect and of the discrimination from ordinary conditioning;
- a sensitivity for Mistral's settled-failure gate (G6a). The LS study found that the frozen gate code also requires a share of
  10 of 12 practice items, which its design text does not state; Mistral fails only that condition. The frozen MIT analysis
  is rerun with that gate set to passed. This is not the frozen reading.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


from wf.research.ls.score import load_partition as ls_load
from wf.research.ls.score import read_jsonl
from wf.research.mit import analysis as A
from wf.research.sb.score import load_partition as sb_load

_spec = importlib.util.spec_from_file_location("mit_minimal_posthoc", Path(__file__).with_name("mit_minimal_posthoc_2026-12-15.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

LS_MODELS = ("mistral-7b-v0.3", "olmo2-7b-instruct")
QWEN = "qwen3-8b"


def subset_changes(root: Path, first: int, last: int) -> dict:
    """Frozen estimands (Gf, Gs, D) and their change from ordinary for worlds first..last by seed."""
    recs = sorted(read_jsonl(root / "eval/sb" / QWEN / "scores.jsonl"), key=lambda r: r["world_seed"])[first:last]
    ev, _ = sb_load(root / "sb", "eval")
    items = {t["id"]: t for t in ev}
    methods = tuple(m for m in B.M.METHODS if m in recs[0]["methods"])
    vals = [A.sb_values(r, items, methods) for r in recs]
    out = {"n_worlds": len(recs), "world_seeds": [recs[0]["world_seed"], recs[-1]["world_seed"]]}
    for k in methods:
        out[k] = {g: B.summ([v[k][g] for v in vals]) for g in ("Gf", "Gs", "D", "brier")}
        if k != "ordinary":
            out[k]["change"] = {g: B.summ([v[k][g] - v["ordinary"][g] for v in vals]) for g in ("Gf", "Gs", "D", "brier")}
    return out


def g6a_sensitivity(root: Path, model: str) -> dict:
    gate = json.loads((root / "ls/gates" / f"{model}.json").read_text())
    part = gate["G6_settledness"]["a_failure"]
    assert part["noisy_minus_sure"]["pass"] and part["sure_failure_below_0"]["ci95"][1] < 0 and not gate["settled_failure_registered"]
    gate["settled_failure_registered"] = True
    recs = read_jsonl(root / "eval/ls" / model / "scores.jsonl")
    items = ls_load(root / "ls", "evaluation")[:96]
    by = {r["item"]: r for r in recs}
    res = A.analyse_ls([by[t["id"]] for t in items], gate, None, None, items)
    keep = {}
    for k, v in res["methods"].items():
        if "tests" in v:
            keep[k] = {"overall": v["overall"], "removal": v["removal"], "preservation": v["preservation"], "selectivity": v["selectivity"],
                       "tests_settled_failure": {t: {x: y[x] for x in ("estimate", "ci95", "p_holm", "rejected")}
                                                 for t, y in v["tests"].items() if t.split(":")[0] in ("F", "Ft")}}
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    met = json.loads(a.metrics.read_text())["models"]
    files = [f"eval/ls/{m}/scores.jsonl" for m in LS_MODELS] + [f"eval/sb/{QWEN}/scores.jsonl", "sb/items/items_eval.jsonl",
                                                               "ls/items/items_evaluation.jsonl"]
    out = {"status": "POST HOC, descriptive; not part of the frozen analysis",
           "input_sha256": {f: hashlib.sha256((a.root / f).read_bytes()).hexdigest() for f in files},
           "ls": {m: B.ls(a.root, m, met[m]["ls"]) for m in LS_MODELS},
           "sb": {QWEN: B.sb(a.root, QWEN, met[QWEN]["sb"], 0, 96)},
           "sb_added_32_worlds": subset_changes(a.root, 64, 96),
           "sb_added_32_worlds_prob_contrast_change": {
               k: {g: o[g]["prob_contrast_change_from_ordinary"] for g in ("failures", "successes")}
               for k, o in B.sb(a.root, QWEN, None, 64, 96)["methods"].items() if k != "ordinary"},
           "mistral_g6a_design_text_sensitivity": g6a_sensitivity(a.root, "mistral-7b-v0.3")}
    a.out.write_text(json.dumps(A._plain(out), indent=1, sort_keys=True, allow_nan=True) + "\n")


if __name__ == "__main__":
    main()
