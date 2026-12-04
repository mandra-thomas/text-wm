"""Post-training pilot: rebuild the arms from data/ and rerun the frozen analysis (wf.posttrain_analysis.analyse on
main, whose posttrain files are identical to the analysis commit 26d5ac1)."""
from __future__ import annotations

import csv
import gzip
import json
import math

import numpy as np
from pathlib import Path

from _compare import Comparer

DATA = Path(__file__).resolve().parent / "data"
EXCLUDED = "w2w-llama_w2w"


def _f(s: str):
    return None if s == "" else float(s)


def load():
    with gzip.open(DATA / "posttrain_items.csv.gz", "rt") as fh:
        items = {r["id"]: r for r in csv.DictReader(fh)}
    meta = json.loads((DATA / "posttrain_arms.json").read_text())
    arms = {a: {"arm": a, "fail": {}, "succ": {}, "recognition": {}, "reuse": meta["arms"][a]["reuse"],
                "commit": meta["arms"][a]["commit"]} for a in meta["arm_order"]}
    with gzip.open(DATA / "posttrain_cells.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            x = arms[r["arm"]]
            it = items[r["id"]]
            bucket = x["fail"] if it["item_set"] == "failure" else x["succ"]
            rec = bucket.get(r["id"])
            if rec is None:
                rec = bucket[r["id"]] = {"id": r["id"], "item_set": it["item_set"], "stratum": it["stratum"],
                                         "game_id": it["game_id"], "fewshot_object": it["fewshot_object"] == "1",
                                         "goal_object": it["goal_object_hash"], "scores": {}}
            rec["scores"][r["cond"]] = {"first": _f(r["first"]), "full": _f(r["full"]), "yn": _f(r["yn"]),
                                        "mass_first": _f(r["mass_first"]), "mass_yn": _f(r["mass_yn"])}
    with gzip.open(DATA / "posttrain_recognition.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            arms[r["arm"]]["recognition"][r["goal_object_hash"]] = r["passed"] == "1"
    return arms


def patch(A) -> None:
    """The stored per-cell values are the analysis's own readout()/mass() outputs, computed by extract.py from the
    run records with these same functions; here they are read back. cont = full - first, as in readout()."""
    def readout(rec, cond, ro):
        s = rec["scores"].get(cond)
        if s is None:
            return None
        if ro == "yn":
            return s["yn"]
        if ro == "first":
            return s["first"]
        if s["first"] is None or s["full"] is None:
            return None
        return s["full"] if ro == "full" else s["full"] - s["first"]

    def mass(rec, cond, ro):
        s = rec["scores"].get(cond)
        if s is None:
            return None
        if cond != A.P.NEUTRAL:
            raise KeyError("mass is stored for the neutral task only")
        return s["mass_yn"] if ro == "yn" else s["mass_first"]

    A.readout, A.mass = readout, mass
    tie_wrap(A)


TIE_REL = 1e-12


def tie_wrap(A) -> None:
    """Mark a bootstrap result whose draws are undefined (0/0 ratios) or sit at zero (|draw| <= 1e-12 of the
    largest): the sign, the p-value and the quantiles of such draws depend on the BLAS's summation order in
    Boot.sums (counts @ per), so they are not reproducible across machines. Decided from the recomputed draws alone,
    before any comparison; the estimate itself is still compared."""
    orig = A.iv

    def iv(point, draws, level=0.95):
        out = orig(point, draws, level)
        d = np.asarray(draws, dtype=float)
        f = d[np.isfinite(d)]
        if len(f) < len(d) or (len(f) and np.any(np.abs(f) <= TIE_REL * np.max(np.abs(f)))):
            out["_tie_sensitive"] = True
        return out

    A.iv = iv


def run(root: Path, cmp: Comparer) -> None:
    from wf import posttrain as P
    from wf import posttrain_analysis as A

    patch(A)
    allarms = load()
    arms = {a: x for a, x in allarms.items() if P.ARMS[a]["kind"] != "floor" and not a.endswith("_plain7")}
    floors = {a.removesuffix("_floor"): x for a, x in allarms.items() if P.ARMS[a]["kind"] == "floor"}
    res = A.analyse(arms, floors, B=A.B_DEFAULT)
    res = json.loads(json.dumps(res, default=float))
    ref = json.loads((root / "notes/posttraining_metrics.json").read_text())

    # drop the excluded Word2World arm's own entries (nothing else depends on it: it is in no comparison and is
    # not the reference arm that fixes the items and games of the shared bootstrap)
    excluded = 0
    for k in ("arms", "bridge", "reuse"):
        if EXCLUDED in ref[k]:
            excluded += _count_leaves(ref[k].pop(EXCLUDED))
    ref["arms_present"] = [a for a in ref["arms_present"] if a != EXCLUDED]
    res["arms_present"] = sorted(arms)
    for k in ("analysis_commit", "environment_problems"):  # run facts, not recomputed
        ref.pop(k), res.pop(k, None)
    cmp.tree("posttraining_metrics", ref, res)
    cmp.note(f"posttraining_metrics: {excluded} numeric/leaf values of arm {EXCLUDED} (Word2World, excluded) "
             f"not compared")

    # D-PT3: the seven-example base arm's competence gate (scripts/posttrain/gate_plain7.py)
    g = A.arm_gates(allarms["llama-base_plain7"])
    x = allarms["llama-base_plain7"]
    out = {"n_failures": len(x["fail"]), "n_successes": len(x["succ"]), "arm_ok": g["arm_ok"], "read": g["read"],
           "gates": {ro: g["by_readout"][ro] for ro in ("first", "full")}}
    ref7 = json.loads((root / "notes/posttraining_gate_llama_base_plain7.json").read_text())
    ref7 = {k: ref7[k] for k in out}
    cmp.tree("posttraining_gate_llama_base_plain7", ref7, json.loads(json.dumps(out, default=float)))


def _count_leaves(x) -> int:
    if isinstance(x, dict):
        return sum(_count_leaves(v) for v in x.values())
    if isinstance(x, list):
        return sum(_count_leaves(v) for v in x)
    return 1

