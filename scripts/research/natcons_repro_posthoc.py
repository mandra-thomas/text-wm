"""POST HOC (written 2026-12-15, after the main analysis): the archive reproducibility check for Llama-3.1-8B and
Mistral-7B that the frozen analysis meant to compute but did not.

Why: ``wf.research.natcons.decision.repro_check`` (frozen at research-natcons-design-frozen-2026-12-14, 5203643) parses
each new natural score's key with ``key.split("|", 3)``, but a state id itself contains "|" (``withlist|valid_unseen/0|1``),
so no key matched an archived score and the frozen output reports ``n = 0``. This script compares the same rows using
the record's own ``sid``, ``action`` and ``prompt`` fields. It changes nothing in the frozen analysis and none of its
readings; the archived natural scores remain the ones the analysis used.

    PYTHONPATH=. python3 scripts/research/natcons_repro_posthoc.py RUN_DIR OUT_JSON
(RUN_DIR = the copied ``runs/main`` folder, holding one folder per model.)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from wf.research.natcons import archived_scores as AS
from wf.research.natcons.decision import ARCHIVED_NATURAL, q


def check(run_dir: Path, model: str) -> dict:
    arch, _ = AS.load(model)
    a = {(r["sid"], r["action"], r["prompt"]): r["L"] for r in arch}
    marked = set()
    for f in sorted((run_dir / model).glob(f"done_{model}_shard*.jsonl")):
        marked |= {json.loads(x)["sid"] for x in f.read_text().splitlines() if x.strip()}
    rows = {}
    for f in sorted((run_dir / model).glob(f"scores_{model}_shard*.jsonl")):
        for x in f.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                if r.get("natural") and r["sid"] in marked:
                    rows[r["key"]] = r  # last row per key wins, as in the frozen loader
    diffs, flips, n, unmatched, null_new = [], 0, 0, 0, 0
    by_prompt: dict[str, list[float]] = {}
    for r in rows.values():
        old = a.get((r["sid"], r["action"], r["prompt"]))
        if old is None:
            unmatched += 1
            continue
        if r["L"] is None:
            null_new += 1
            continue
        new = q(float(r["L"]))
        n += 1
        d = abs(new - old)
        diffs.append(d)
        by_prompt.setdefault(r["prompt"], []).append(d)
        flips += (new > 0) != (old > 0)
    d = np.asarray(diffs, float)
    return {"model": model, "new_natural_rows": len(rows), "compared": n, "unmatched_in_archive": unmatched,
            "null_new": null_new,
            "mean_abs_diff": float(d.mean()) if n else None, "median_abs_diff": float(np.median(d)) if n else None,
            "max_abs_diff": float(d.max()) if n else None,
            "share_abs_diff_le_0.25": float((d <= 0.25).mean()) if n else None,
            "share_abs_diff_le_1": float((d <= 1.0).mean()) if n else None,
            "sign_flips_at_0": flips,
            "by_prompt_mean_abs_diff": {p: float(np.mean(v)) for p, v in sorted(by_prompt.items())}}


if __name__ == "__main__":  # pragma: no cover
    run_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    res = {"label": "POST HOC: archive reproducibility for the models whose natural scores come from the archive; "
                    "the frozen repro_check reported n = 0 because of a key-parsing bug (see docstring)",
           "models": {m: check(run_dir, m) for m in ARCHIVED_NATURAL}}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
