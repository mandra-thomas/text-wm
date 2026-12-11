"""Torch-free checks used by the W5 runner, gate and analysis (design section 7)."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

CHECK_MEDIAN, CHECK_P95, CHECK_KL = 0.25, 1.0, 0.005   # nats; loose because bf16 logits sit on a 1/16- to 1/8-nat grid
EXPECTED_PROBES = Path(__file__).resolve().parents[3] / "pace/research/W5_probes.expected.json"


def load_jsonl(p) -> list:
    return [json.loads(l) for l in open(p) if l.strip()]


def file_sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def assert_probe_file(p) -> str:
    got, want = file_sha(p), json.load(open(EXPECTED_PROBES))["sha256"]
    if got != want:
        raise SystemExit(f"W5 probe file {p} has SHA-256 {got}, frozen value {want}")
    return got


def read_sha_manifest(p) -> dict:
    out = {}
    for line in open(p):
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            out[parts[1].strip().lstrip("*")] = parts[0]
    return out


def _kl(p, L):
    q = min(max(1 / (1 + math.exp(-max(min(L, 50), -50))), 1e-6), 1 - 1e-6)
    return (p * math.log(p / q) if p > 0 else 0.0) + ((1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.0)


def compare_check(rows: list, expected: list, probes: list) -> dict:
    """Rescored check rows against B's stored rows of the same run. Model identity is proved by the adapter hash; this
    only has to catch a broken scoring pipeline."""
    need = {(p["probe_id"], c): p["cues"][c]["ref"]["int"] for p in probes for c in ("aligned", "other", "neutral")}
    got = {(r["probe_id"], r["role"]): r["L_full"] for r in rows}
    exp = {(e["probe_id"], e["role"]): e["L_full"] for e in expected}
    if not need or any(k not in got or k not in exp for k in need):
        return {"pass": False, "reason": "missing rows", "need": len(need), "got": len(got), "expected": len(exp)}
    d = sorted(abs(got[k] - exp[k]) for k in need)
    res = {"n": len(d), "median_abs_diff": statistics.median(d), "p95_abs_diff": d[min(len(d) - 1, int(0.95 * len(d)))],
           "max_abs_diff": d[-1],
           "mean_kl_abs_diff": abs(statistics.mean(_kl(need[k], got[k]) - _kl(need[k], exp[k]) for k in need))}
    res["pass"] = bool(res["median_abs_diff"] <= CHECK_MEDIAN and res["p95_abs_diff"] <= CHECK_P95
                       and res["mean_kl_abs_diff"] <= CHECK_KL)
    return res


def complete(out_path, probes: list) -> bool:
    if not Path(out_path).exists():
        return False
    done = set()
    for line in open(out_path):
        try:
            r = json.loads(line); done.add((r["probe_id"], r["role"]))
        except Exception:  # noqa: BLE001
            pass
    return all((p["probe_id"], c) in done for p in probes for c in ("aligned", "other", "neutral"))
