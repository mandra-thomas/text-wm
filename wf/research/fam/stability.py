"""FAM: optimisation stability of one run from its training log (notes/research/FAM_design.md, section 8).
Contrast-blind: it reads only the logged training losses and the validation loss.

The smoothed loss at a log point (one log every 20 steps) is the mean of that logged loss and the four before it. A run
is unstable if a logged loss is not finite, or if, after the first 10% of steps, a smoothed loss exceeds SPIKE_FACTOR
times the lowest earlier smoothed loss. Checked before the freeze on the existing logs: the rule flags none of the 180
OLMo-2-1B runs of B and B2, and 10 of the 12 OLMo-2-7B runs of B, the ten B reported as unstable. A single logged loss
against its running minimum would have flagged 28 of B2's 108 stable runs, so it is not used.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SPIKE_FACTOR = 1.5
WINDOW = 5


def from_log(rows: list, val_path: Path | None = None) -> dict:
    if not rows:
        return {"stable": False, "reason": "no training log", "max_smoothed_ratio": None, "val_loss": None}
    total = max(r["step"] for r in rows)
    losses = [(r["step"], r["loss"]) for r in rows]
    if not all(isinstance(l, (int, float)) and math.isfinite(l) for _, l in losses):
        return {"stable": False, "reason": "non-finite training loss", "max_smoothed_ratio": None, "val_loss": None}
    lo, worst = math.inf, 0.0
    for i, (s, _) in enumerate(losses):
        if i < WINDOW - 1:
            continue
        sm = sum(l for _, l in losses[i - WINDOW + 1:i + 1]) / WINDOW
        if s > 0.1 * total and lo < math.inf:
            worst = max(worst, sm / lo if lo > 0 else math.inf)
        lo = min(lo, sm)
    vl = None
    if val_path is not None and Path(val_path).exists():
        vl = json.load(open(val_path)).get("val_loss_per_token")
    val_ok = val_path is None or (vl is not None and math.isfinite(vl))
    ok = worst <= SPIKE_FACTOR and val_ok
    return {"stable": bool(ok), "max_smoothed_ratio": worst, "val_loss": vl,
            "reason": None if ok else ("loss spike" if worst > SPIKE_FACTOR else "validation loss missing or non-finite")}


def of_run(run_dir: Path) -> dict:
    p = Path(run_dir) / "train_log.jsonl"
    rows = []
    if p.exists():
        for line in open(p):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return from_log(rows, Path(run_dir) / "val.json")
