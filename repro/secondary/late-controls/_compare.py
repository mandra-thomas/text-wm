"""Leaf-by-leaf comparison of a recomputed metrics tree with the committed one."""
from __future__ import annotations

import math

REL_TOL = 1e-9  # relative tolerance for floats (README.md); point estimates are reported separately
TIE_KEYS = ("ci", "ci90", "p_two_sided", "n_draws_undefined")


class Comparer:
    def __init__(self, out=print):
        self.out = out
        self.n = self.m = 0
        self.max_rel = 0.0
        self.notes: list[str] = []
        self.per_file: dict[str, list[int]] = {}
        self.not_compared = 0

    def note(self, s: str) -> None:
        self.notes.append(s)
        self.out(f"NOTE {s}")

    def leaf(self, name: str, path: str, ref, got, rel_tol: float = REL_TOL) -> None:
        self.n += 1
        pf = self.per_file.setdefault(name, [0, 0, 0.0])
        pf[0] += 1
        ok, rel = _eq(ref, got, rel_tol)
        if ok:
            self.m += 1
            pf[1] += 1
            self.max_rel = max(self.max_rel, rel)
            pf[2] = max(pf[2], rel)
            self.out(f"MATCH {name}:{path}")
        else:
            self.out(f"MISMATCH {name}:{path} committed={ref!r} recomputed={got!r}")

    def tree(self, name: str, ref, got, path: str = "", rel_tol: float = REL_TOL) -> None:
        if isinstance(ref, dict) and isinstance(got, dict):
            tie = got.get("_tie_sensitive", False)
            for k in sorted((set(ref) | set(got)) - {"_tie_sensitive"}, key=str):
                p = f"{path}/{k}"
                if tie and k in TIE_KEYS and k in ref and k in got:
                    self.not_compared += 1
                    self.out(f"NOT-COMPARED {name}:{p} (bootstrap draws tie at zero or are undefined; "
                             f"BLAS-order dependent) committed={ref[k]!r} recomputed={got[k]!r}")
                    continue
                if k not in got:
                    self._missing(name, p, ref[k], "absent in recomputed")
                elif k not in ref:
                    self._missing(name, p, got[k], "absent in committed")
                else:
                    self.tree(name, ref[k], got[k], p, rel_tol)
        elif isinstance(ref, list) and isinstance(got, list) and len(ref) == len(got) and \
                any(isinstance(v, (dict, list)) for v in ref):
            for i, (a, b) in enumerate(zip(ref, got)):
                self.tree(name, a, b, f"{path}[{i}]", rel_tol)
        else:
            self.leaf(name, path, ref, got, rel_tol)

    def _missing(self, name, path, val, why):
        self.n += 1
        self.per_file.setdefault(name, [0, 0, 0.0])[0] += 1
        self.out(f"MISMATCH {name}:{path} {why} (value {str(val)[:80]})")


def _eq(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b, 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        a, b = float(a), float(b)
        if math.isnan(a) and math.isnan(b):
            return True, 0.0
        if a == b:
            return True, 0.0
        rel = abs(a - b) / max(abs(a), abs(b))
        return rel <= tol, rel
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, math.inf
        worst = 0.0
        for x, y in zip(a, b):
            ok, r = _eq(x, y, tol)
            if not ok:
                return False, r
            worst = max(worst, r)
        return True, worst
    return a == b, 0.0
