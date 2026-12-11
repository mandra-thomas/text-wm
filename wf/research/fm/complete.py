"""FM completeness check before an analysis stage (notes/research/FM_design.md section 10). The stage's reading needs
its factorial cells (stage 1: S1 to S4; stage 2: also the expansion mode's cells) for the models that can enter it,
Qwen3-8B and OLMo-2 (design.STAGE2_MODELS). If one of those units is missing: writes analysis/STOPPED_incomplete.md
(counts only, no effect) and exits 1. Missing units of other models or of exploratory cells do not stop the analysis;
they are listed in analysis/missing_units.json and the analysis marks those cells incomplete.

    python -m wf.research.fm.complete --items F --items-sha S --root FM_ROOT --stage 1|2 [--mode full|chat]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from wf.research import x1
from wf.research.fm import design as D
from wf.research.fm.score import scored


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.fm.complete")
    ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True)
    ap.add_argument("--root", required=True); ap.add_argument("--stage", type=int, required=True, choices=(1, 2))
    ap.add_argument("--mode", default="full", choices=("full", "chat"))
    a = ap.parse_args(argv)
    items, root = scored(x1.load_items(a.items, a.items_sha)), Path(a.root)
    note, missing, other = root / "analysis" / "STOPPED_incomplete.md", {}, {}
    need_cells = {c["cell"] for c in D.screening()} | ({c["cell"] for c in D.expansion(a.mode)} if a.stage == 2 else set())
    for m in D.MODELS:
        p = root / "runs" / m / "scores.jsonl"
        have = {(r["cell"], r["id"], r["line"]) for r in (x1._read_jsonl(p) if p.exists() else [])
                if math.isfinite(r["L"]) and math.isfinite(r["mass"])}
        for st in range(1, a.stage + 1):
            for c in D.cells_for(m, st, a.mode):
                n = sum((c["cell"], t["id"], ln) not in have for t in items for ln in D.LINES)
                if n:
                    d = missing if m in D.STAGE2_MODELS and c["cell"] in need_cells else other
                    d.setdefault(m, {})[c["cell"]] = n
    note.parent.mkdir(parents=True, exist_ok=True)
    (note.parent / "missing_units.json").write_text(json.dumps({"stage": a.stage, "blocking": missing, "not_blocking": other},
                                                               indent=1) + "\n")
    if other:
        print("missing, not blocking", other)
    if not missing:
        note.unlink(missing_ok=True)
        return 0
    gp = root / "gates" / "gate.json"
    g = json.loads(gp.read_text()) if gp.exists() else {}
    said = ("No effect was computed or read." if a.stage == 1 else
            "The stage-1 report (report_stage1.md) stands; no stage-2 effect was computed.")
    note.write_text(f"# FM stopped before the stage-{a.stage} analysis\n\nUnits missing or not finite, per model and cell: {missing}.\n\n"
                    f"Smoke gate: pass = {g.get('pass', 'no gate.json')}; problems: {g.get('problems')}.\n\n{said} "
                    "A gate failure is never retried. For an infrastructure failure only, the coordinator may "
                    "resubmit the failed GPU job once, within the ledger reservation (design section 10); scoring resumes "
                    "from the saved units, and the analysis job is resubmitted after it.\n")
    print("missing", missing)
    return 1


if __name__ == "__main__":
    sys.exit(main())
