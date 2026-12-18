"""Which DepDAG outcome-format confirmatory states still have no saved row.

The scorer in `wf.research.ds_pa.score_outcome` already skips a state whose
done-file lists every requested condition. This module only names the gap and
checks a bridge sample. It does not compute the predeclared contrast on a
partial file.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from wf.research.ds.models import HEAD_TOL_MAX, HEAD_TOL_MEDIAN

NEED = ("aware", "blind", "neutral", "swapped")


def iter_jsonl(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                yield json.loads(ln)


def planned_states(items: Path, partition: str) -> list[str]:
    ids = []
    for r in iter_jsonl(items):
        if partition != "all" and str(r.get("partition")) != partition:
            continue
        ids.append(str(r.get("state_id") or r["sid"]))
    return ids


def done_states(scores_dir: Path, model: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for df in sorted(scores_dir.glob(f"done_{model}_shard*.jsonl")):
        for r in iter_jsonl(df):
            conds = r.get("conds")
            bucket = found.setdefault(str(r["state_id"]), set())
            if isinstance(conds, list):
                bucket.update(str(c) for c in conds)
    return found


def gap(items: Path, scores_dir: Path, model: str = "qwen3.5-9b", partition: str = "confirmatory") -> dict:
    planned = planned_states(items, partition)
    have = done_states(scores_dir, model)
    complete = [s for s in planned if set(NEED).issubset(have.get(s, set()))]
    missing = [s for s in planned if s not in set(complete)]
    partial = [s for s in planned if s in have and not set(NEED).issubset(have[s])]
    return {
        "model": model,
        "partition": partition,
        "planned": len(planned),
        "complete": len(complete),
        "missing": missing,
        "n_missing": len(missing),
        "partial": partial,
        "conditions": list(NEED),
        "checkpoint": {
            "tag": "qwen3.5-9b",
            "hf_id": "Qwen/Qwen3.5-9B",
            "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "code": "43efc25ca812776ec187628ee3fcd560a737f107",
            "continuation_tokens": ["You", "Nothing"],
        },
    }


def bridge_ok(reference: list[dict], new_rows: list[dict]) -> dict:
    """Pool only when overlapping log-odds match the existing head tolerance."""
    ref = {r["key"]: float(r["L"]) for r in reference}
    diffs = []
    for r in new_rows:
        if r["key"] in ref:
            diffs.append(abs(float(r["L"]) - ref[r["key"]]))
    if not diffs:
        return {"pass": False, "reason": "no overlapping keys", "n": 0}
    diffs.sort()
    mid = diffs[len(diffs) // 2]
    mx = diffs[-1]
    ok = mx <= HEAD_TOL_MAX and mid <= HEAD_TOL_MEDIAN
    return {
        "pass": ok,
        "n": len(diffs),
        "max_abs": mx,
        "median_abs": mid,
        "tol_max": HEAD_TOL_MAX,
        "tol_median": HEAD_TOL_MEDIAN,
        "reason": "within the existing head tolerance" if ok else "incompatible with stored scores; do not pool",
    }
