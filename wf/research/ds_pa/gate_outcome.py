"""Qualification gate for the DepDAG outcome format.

The rule is fixed in notes/research/DS/12_format_audit.md §5.3. Q1, Q1_craft, Q2 and Q4
come from analyze_qual._eval_subset. A false result is final: nothing else is scored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.ds_pa.analyze_qual import _eval_subset, _open_read, load_blind_scores


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--partition", default="qual")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    states: list[dict] = []
    with _open_read(Path(args.items)) as fh:
        for ln in fh:
            r = json.loads(ln)
            if str(r.get("partition")) == args.partition:
                states.append(r)
    scores = load_blind_scores(Path(args.scores), args.model)
    ev = _eval_subset(states, scores, f"outcome:{args.model}")
    craft = _eval_subset(states, scores, f"outcome_craft:{args.model}", craft_only=True)
    q1_craft = (craft.get("blind_auroc") or 0.0) >= 0.60 and craft.get("n_cands", 0) > 0
    gates = ev["gates"]
    passed = bool(
        gates["Q1"] and q1_craft and gates["Q2"] and gates["Q4"]
        and ev["n_missing"] == 0 and ev["n_states"] == len(states) and len(states) > 0
    )
    doc = {
        "pass": passed,
        "format": "outcome",
        "model": args.model,
        "n_states": ev["n_states"],
        "n_missing": ev["n_missing"],
        "blind_auroc": ev["blind_auroc"],
        "craft_auroc": craft.get("blind_auroc"),
        "oof_tpr20": ev["oof_tpr20"],
        "blind_gain_vs_none": ev["blind_gain_vs_none"],
        "ws_auroc": ev["ws_auroc"],
        "Q1": bool(gates["Q1"]),
        "Q1_craft": bool(q1_craft),
        "Q2": bool(gates["Q2"]),
        "Q4": bool(gates["Q4"]),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
