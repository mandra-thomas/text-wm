"""Torch-free checks used by the W5 runner and the smoke gate (design section 7)."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

CHECK_MEDIAN = 0.02      # nats: median |L_full(rescored) - L_full(B stored)| on the check probes
CHECK_P95 = 0.10         # nats: 95th percentile of the same


def load_jsonl(p) -> list:
    return [json.loads(l) for l in open(p) if l.strip()]


def read_sha_manifest(p) -> dict:
    """'<sha>  <relative path>' lines -> {relative path: sha}."""
    out = {}
    for line in open(p):
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            out[parts[1].strip().lstrip("*")] = parts[0]
    return out


def compare_check(rows: list, expected: list) -> dict:
    """Rescored check rows against B's stored rows for the same run: absolute differences of L_full."""
    exp = {(e["probe_id"], e["role"]): e["L_full"] for e in expected}
    diffs = [abs(r["L_full"] - exp[(r["probe_id"], r["role"])]) for r in rows if (r["probe_id"], r["role"]) in exp]
    if not diffs:
        return {"n": 0, "n_expected": len(exp), "pass": False, "reason": "no matching rows"}
    diffs.sort()
    res = {"n": len(diffs), "n_expected": len(exp), "median_abs_diff": statistics.median(diffs),
           "p95_abs_diff": diffs[min(len(diffs) - 1, int(0.95 * len(diffs)))], "max_abs_diff": diffs[-1]}
    res["pass"] = bool(res["n"] == res["n_expected"] and res["median_abs_diff"] <= CHECK_MEDIAN
                       and res["p95_abs_diff"] <= CHECK_P95)
    return res


def complete(out_path, probes: list) -> bool:
    """True when every probe x task line has a score row in out_path."""
    out_path = Path(out_path)
    if not out_path.exists():
        return False
    done = set()
    for line in open(out_path):
        try:
            r = json.loads(line)
            done.add((r["probe_id"], r["role"]))
        except Exception:  # noqa: BLE001
            pass
    return all((p["probe_id"], c) in done for p in probes for c in ("aligned", "other", "neutral"))
