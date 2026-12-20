"""EXP3 yes/no bridge (design Section 7, G0), stratified by the stored shards' GPU type.

The stored DS-PA run metadata do not record the GPU type, so the known types are a constant table (Section 2.6).
"""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from wf.research.ds.models import HEAD_TOL_MAX, HEAD_TOL_MEDIAN

STORED_SHARD_GPU: dict[str, dict[int, str | None]] = {
    "qwen3.5-9b": {0: "L40S", 1: "L40S", 2: "L40S", 3: "L40S"},
    "gemma4-31b-it": {0: "H200", 1: "H200", 2: "H200", 3: "H200"},
    "qwen3-8b": {0: None, 1: None, 2: "L40S"},
    "mistral-7b-v0.3": {0: None, 1: None, 2: "L40S"},
}
N_MAIN, N_OTHER = 200, 50


def bridge_order(key: str) -> str:
    return hashlib.sha256(f"exp3|bridge|{key}".encode()).hexdigest()


def load_stored(stored_dir: str | Path, model: str) -> dict[int, list[dict]]:
    """Stored yes/no rows by shard, development goal-blind only."""
    out: dict[int, list[dict]] = {}
    for f in sorted(Path(stored_dir, model).glob(f"scores_{model}_shard*.jsonl")):
        sh = int(f.stem.rsplit("shard", 1)[1])
        rows = []
        for ln in f.open():
            if ln.strip():
                r = json.loads(ln)
                if r.get("partition") == "dev" and r.get("cond") == "blind":
                    rows.append(r)
        out[sh] = rows
    return out


class LayoutError(ValueError):
    """The stored shards differ from STORED_SHARD_GPU; the scorer refuses (exit 2) before loading the model."""


def check_layout(rows_by_shard: dict[int, list[dict]], model: str) -> None:
    table = STORED_SHARD_GPU[model]
    if set(rows_by_shard) != set(table):
        raise LayoutError(f"{model}: stored shards {sorted(rows_by_shard)} differ from the table {sorted(table)}")


def sample_bridge(rows_by_shard: dict[int, list[dict]], model: str, run_gpu: str) -> dict[str, Any]:
    table = STORED_SHARD_GPU[model]
    check_layout(rows_by_shard, model)
    matched = [sh for sh, g in sorted(table.items()) if g is not None and g == run_gpu]
    pool = sorted((r for sh in matched for r in rows_by_shard[sh]), key=lambda r: bridge_order(r["key"]))
    desc = {sh: sorted(rows_by_shard[sh], key=lambda r: bridge_order(r["key"]))[:N_OTHER]
            for sh in sorted(table) if sh not in matched}
    return {"status": "matched" if matched else "no matched shard", "matched_shards": matched,
            "main": pool[:N_MAIN], "descriptive": desc}


def compare(new: dict[str, float], stored_rows: list[dict]) -> dict[str, Any]:
    """|new L_raw - stored L_raw| against the head tolerance (max <= 1.0, median <= 0.3)."""
    d = [abs(new[r["key"]] - float(r["L_raw"])) for r in stored_rows]
    if not d:
        return {"n": 0, "ok": False}
    mx, md = max(d), statistics.median(d)
    return {"n": len(d), "max": round(mx, 6), "median": round(md, 6),
            "ok": bool(mx <= HEAD_TOL_MAX and md <= HEAD_TOL_MEDIAN)}
