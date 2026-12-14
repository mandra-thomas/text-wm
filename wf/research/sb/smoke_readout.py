"""Contrast-blind smoke readout: practice items, neutral line only (design section 10).

Reads per model: completeness (DONE.json), finiteness, pre-scoring checks (tokens, prompt length, wave B prompt
checks), answer masses, seconds per unit and the cost projection of every plan with the measured timing. It computes no
aligned-minus-swapped quantity (none was scored) and no gate decision about competence: competence is decided per model
by the practice gate in the main job.

    python -m wf.research.sb.smoke_readout ROOT --models a:b:c --out ROOT/gates/smoke_readout.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

from wf.research import x1
from wf.research.sb import cost


def readout(root: Path, models: list[str]) -> dict:
    out, problems = {}, []
    for m in models:
        d = root / "smoke" / m
        rows = x1._read_jsonl(d / "scores.jsonl")
        done = json.loads((d / "DONE.json").read_text()) if (d / "DONE.json").exists() else None
        checks = json.loads((d / "checks.json").read_text()) if (d / "checks.json").exists() else {}
        meta = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
        tim = x1._read_jsonl(d / "timing.jsonl")
        n = sum(t["n_scored"] for t in tim)
        rec = {"done": done is not None, "n_records": len(rows),
               "all_finite": all(math.isfinite(r["L"]) for r in rows),
               "non_neutral_lines": sum(r["line"] != "neutral" for r in rows),
               "mass_median": {q: st.median([r["mass"] for r in rows if r["query"] == q]) for q in
                               sorted({r["query"] for r in rows})},
               "checks_ok": {k: (v or {}).get("ok") for k, v in checks.items() if isinstance(v, dict) and "ok" in v},
               "longest_prompt_tokens": (checks.get("prompts") or {}).get("longest_prompt_tokens"),
               "s_per_unit": (sum(t["score_s"] for t in tim) / n) if n else None,
               "load_and_checks_s": max((t["load_and_checks_s"] for t in tim), default=None),
               "gpu": meta.get("gpu"), "commit": meta.get("commit"), "synthetic": meta.get("synthetic")}
        if not rec["done"] or not rec["all_finite"] or rec["non_neutral_lines"]:
            problems.append(f"{m}: incomplete, non-finite or a non-neutral line")
        if any(v is False for v in rec["checks_ok"].values()):
            problems.append(f"{m}: a pre-scoring check failed")
        out[m] = rec
    proj = {p: cost.estimate(p, root) for p in cost.PLANS}
    return {"pass": not problems, "problems": problems, "models": out,
            "projection": {p: {"total_gpu_h": e["total_gpu_h"], "wall_h_per_job": e["wall_h_per_job"]}
                           for p, e in proj.items()},
            "contrast_blind": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.sb.smoke_readout")
    ap.add_argument("root")
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = readout(Path(a.root), [m for m in a.models.split(":") if m])
    r.update(x1.provenance())
    tmp = Path(a.out + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(r, indent=1, default=float) + "\n")
    tmp.replace(a.out)
    print(json.dumps(r, indent=1, default=float))
    return 0 if r["pass"] else 4


if __name__ == "__main__":
    sys.exit(main())
