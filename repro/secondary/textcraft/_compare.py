"""Leaf-by-leaf comparison of a recomputed metrics object with a committed metrics file (standard library only).

Both objects are first passed through json.dumps/json.loads exactly as the analysis run wrote them
(wf.util.write_json: json.dumps(obj, indent=2, sort_keys=True)), so tuples become lists and NaN/Infinity are kept.
Every leaf of the committed file is one compared quantity: numbers must be equal exactly (NaN equals NaN), strings,
booleans and nulls must be identical. Leaves present only in the recomputed object are reported as EXTRA (not
compared, not a mismatch); leaves present only in the committed file are mismatches.
"""
from __future__ import annotations

import json
import math
from typing import Any, Iterator


def roundtrip(obj: Any) -> Any:
    return json.loads(json.dumps(obj, indent=2, sort_keys=True))


def leaves(obj: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        if not obj:
            yield path, {}
        for k in sorted(obj):
            yield from leaves(obj[k], f"{path}/{k}")
    elif isinstance(obj, list):
        if not obj:
            yield path, []
        for i, v in enumerate(obj):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def same(a: Any, b: Any) -> bool:
    if _num(a) and _num(b):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return a == b
    return type(a) is type(b) and a == b


def reldiff(a: Any, b: Any) -> float:
    if not (_num(a) and _num(b)):
        return 0.0
    if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
        return 0.0
    if any(isinstance(x, float) and not math.isfinite(x) for x in (a, b)):
        return float("inf")
    return abs(a - b) / max(abs(a), abs(b))


def compare(label: str, recomputed: Any, committed: Any, skip_prefixes: tuple[str, ...] = (),
            out=print) -> tuple[int, int, float]:
    """Print one line per committed leaf; return (compared, matched, max relative difference over numeric leaves)."""
    rec = dict(leaves(roundtrip(recomputed)))
    com = dict(leaves(committed))
    n = m = 0
    worst = 0.0
    for path, want in com.items():
        if any(path.startswith(p) for p in skip_prefixes):
            continue
        n += 1
        if path not in rec:
            out(f"MISMATCH {label}{path} recomputed=<absent> committed={want!r}")
            continue
        got = rec[path]
        worst = max(worst, reldiff(got, want))
        if same(got, want):
            m += 1
            out(f"MATCH {label}{path}")
        else:
            out(f"MISMATCH {label}{path} recomputed={got!r} committed={want!r}")
    extra = [p for p in rec if p not in com and not any(p.startswith(s) for s in skip_prefixes)]
    for p in extra[:20]:
        out(f"EXTRA {label}{p} (recomputed only, not compared)")
    if len(extra) > 20:
        out(f"EXTRA {label}: {len(extra) - 20} more recomputed-only leaves")
    return n, m, worst


def compare_tol(label: str, recomputed: Any, committed: Any, tol: float = 1e-9, skip_prefixes: tuple[str, ...] = (),
                out=print) -> tuple[int, int, int, float]:
    """compare(), then a numeric leaf whose relative difference is at most tol counts as a match and is printed as
    MATCH_TOL. Returns (compared, exact matches, matches within tol, max relative difference)."""
    lines: list[str] = []
    n, m, worst = compare(label, recomputed, committed, skip_prefixes, out=lines.append)
    rec = dict(leaves(roundtrip(recomputed)))
    com = dict(leaves(committed))
    k = 0
    for line in lines:
        if line.startswith("MISMATCH "):
            path = line.split(" ", 2)[1][len(label):]
            a, b = rec.get(path), com.get(path)
            if path in rec and _num(a) and _num(b) and reldiff(a, b) <= tol:
                k += 1
                line = f"MATCH_TOL {label}{path} relative difference {reldiff(a, b):.3g} (recomputed={a!r} committed={b!r})"
        out(line)
    for p in skip_prefixes:
        out(f"NOTCOMPARED {label}{p}")
    return n, m, k, worst
