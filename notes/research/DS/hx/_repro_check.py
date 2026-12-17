"""DepDAG reproduction gate. Point estimates only; bootstrap size is reduced.

Compares aware-blind fail and regret per episode for pv10, pv20, pv0, argmax, vg10
against notes/research/DS/dsq_depdag/metrics.json. Exits 0 on match, 2 on mismatch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import wf.research.ds_pa.analyze_dspa as az

ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT.parent / "text-wm-runs-archive" / "research_2026-12" / "DSPA" / "runs"
ITEMS = ROOT / "data" / "ds_pa" / "depdag_v1.jsonl.gz"
METRICS = ROOT / "notes" / "research" / "DS" / "dsq_depdag" / "metrics.json"
MODELS = ("mistral-7b-v0.3", "qwen3-8b", "qwen3.5-9b", "gemma4-31b-it")
POLS = ("pv10", "pv20", "pv0", "argmax", "vg10")
TOL = 1e-4


def main() -> int:
    # Estimates do not depend on bootstrap draws. Shrink them so the gate is the point estimate.
    az.B_BOOT = 2
    az.B_FLIP = 2
    published = json.loads(METRICS.read_text())
    mismatches: list[str] = []
    for model in MODELS:
        # Qual dirs hold blind only. Aware/swapped/neutral qual scores live in conf_depdag.
        score_dirs = [ARCHIVE / "qual_depdag" / model, ARCHIVE / "conf_depdag" / model]
        res = az.analyse_model(
            ITEMS,
            score_dirs,
            score_dirs,
            model,
            dev_part="qual",
            conf_part="confirmatory",
        )
        if res.get("status") != "ok":
            mismatches.append(f"{model}: status={res.get('status')}")
            continue
        pub = published[model]["decisions"]
        for pol in POLS:
            got = res["decisions"][pol]["aware_minus_blind"]
            exp = pub[pol]["aware_minus_blind"]
            for key in ("delta_fail_per_ep", "delta_regret_per_ep"):
                g = float(got[key]["estimate"])
                e = float(exp[key]["estimate"])
                if abs(g - e) > TOL:
                    mismatches.append(f"{model} {pol} {key}: got {g} published {e} diff {g - e}")
                else:
                    print(f"OK {model} {pol} {key} {g}")
    if mismatches:
        out = ROOT / "notes" / "research" / "DS" / "hx" / "REPRODUCTION_FAIL.md"
        body = "# Reproduction failure\n\n" + "\n".join(f"- {m}" for m in mismatches) + "\n"
        out.write_text(body, encoding="utf-8")
        print("FAIL", len(mismatches), "see", out)
        for m in mismatches:
            print(m)
        return 2
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
