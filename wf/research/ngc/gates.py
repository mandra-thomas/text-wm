"""NGC4666 gates (design EXP2, section 6) and the overrun rule's assessability consequences (section 7).

Scopes. G0 (completeness, item hashes, prompt identity, the job-start prompt checks): the whole run. Mixed required
fingerprint fields, G1, G2 and an incomplete core job at the budget cap: the model. G1b: the model's two-candidate
readout. G4: the yes/no contrasts that involve the failing condition. An incomplete bracket job at the budget cap:
the model's bracket estimands. G5 changes only the routine, never a reading. A failed gate gives "not assessable"
for its scope and never a reading.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Callable

from .params import (BRACKET, CORE, G1, G1B_AUC_MIN, G2, G4, G5, MODELS, NEEDS_CONTROL, READOUTS, RECORDED_FINGERPRINT,
                     REPRO, REQUIRED_FINGERPRINT, SUCCESS_CONDITION)
from .runner import ROWS, STATUS, is_rescored, job_dir, read_rows

STORED_CONDITION = {"aligned": ("real", "cand"), "swapped": ("swapped", "cand"), "absent": ("neutral", "cand"),
                    "yn_aligned": ("real", "yn"), "yn_swapped": ("swapped", "yn"), "yn_absent": ("neutral", "yn")}
RQ1_MODEL = {"qwen3-8b": "qwen3-8b-fewshot", "llama3.1-8b": "llama3.1-8b-fewshot"}


def auc(pos: list[float], neg: list[float]) -> float:
    """P(score of a success > score of a failure), ties counted half (as wf.rq1x._auc)."""
    from wf.rq1x import _auc

    return _auc([(True, x) for x in pos] + [(False, x) for x in neg])


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key(r: dict) -> tuple:
    return (r["id"], r["set"], r["cond"], r["readout"])


def scores(rows: list[dict], cond: str, readout: str, set_: str = "failure", field: str = "L") -> dict[str, float]:
    return {r["id"]: r[field] for r in rows if r["cond"] == cond and r["readout"] == readout and r["set"] == set_}


# ---------------- G0 ----------------

def g0_completeness(rows: list[dict], failures: list[dict], successes: list[dict], conds: tuple[str, ...],
                    expected_sha: Callable[[str, str, str, str], str | None] | None = None) -> list[str]:
    """Every item by condition by readout exactly once, item hashes matching, and (if given) every row's scored
    messages equal to the builder's for its stated item, set, condition and readout (catches swapped labels).
    `failures`/`successes`: [{id, item_hash, control}]."""
    probs: list[str] = []
    want: dict[tuple, str] = {}
    for t in failures:
        for c in conds:
            if c in NEEDS_CONTROL and not t.get("control"):
                continue
            for r in READOUTS:
                want[(t["id"], "failure", c, r)] = t["item_hash"]
    if CORE[0] in conds:
        for t in successes:
            for r in READOUTS:
                want[(t["id"], "success", SUCCESS_CONDITION, r)] = t["item_hash"]
    seen: dict[tuple, int] = defaultdict(int)
    for r in rows:
        k = key(r)
        seen[k] += 1
        if k not in want:
            probs.append(f"unexpected row {k}")
        elif r["item_hash"] != want[k]:
            probs.append(f"item hash mismatch {k}")
        if expected_sha is not None:
            e = expected_sha(*k)
            if e is not None and e != r.get("prompt_sha256"):
                probs.append(f"scored messages differ from the builder's for {k}")
    probs += [f"duplicate row {k} ({n})" for k, n in seen.items() if n > 1]
    missing = [k for k in want if k not in seen]
    if missing:
        probs.append(f"{len(missing)} missing item-condition-readout rows, e.g. {missing[:3]}")
    return probs


def fingerprint_check(rows: list[dict]) -> dict:
    vals: dict[str, set] = defaultdict(set)
    for r in rows:
        fp = r.get("fingerprint") or {}
        for f in REQUIRED_FINGERPRINT + RECORDED_FINGERPRINT:
            vals[f].add(json.dumps(fp.get(f)))
    mixed = [f for f in REQUIRED_FINGERPRINT if len(vals[f]) != 1 or vals[f] == {"null"}]
    return {"pass": not mixed, "mixed_required": mixed,
            "recorded_differences": {f: sorted(vals[f]) for f in RECORDED_FINGERPRINT if len(vals[f]) > 1}}


# ---------------- G1, G1b, G4 ----------------

def g1(rows: list[dict]) -> dict:
    f = list(scores(rows, SUCCESS_CONDITION, "yn").values())
    s = list(scores(rows, SUCCESS_CONDITION, "yn", "success").values())
    m = list(scores(rows, SUCCESS_CONDITION, "yn", "failure", "mass").values()) + \
        list(scores(rows, SUCCESS_CONDITION, "yn", "success", "mass").values())
    if not f or not s:
        return {"pass": False, "reason": "no neutral yes/no scores"}
    v = {"auc": auc(s, f), "mass_median": median(m), "yes_share_failures": sum(x > 0 for x in f) / len(f),
         "yes_share_successes": sum(x > 0 for x in s) / len(s), "n_failures": len(f), "n_successes": len(s)}
    checks = {"auc": v["auc"] >= G1["auc_min"], "mass": v["mass_median"] >= G1["mass_median_min"],
              "yes_failures": v["yes_share_failures"] <= G1["yes_share_failures_max"],
              "yes_successes": v["yes_share_successes"] >= G1["yes_share_successes_min"]}
    return {**v, "checks": checks, "pass": all(checks.values())}


def g1b(rows: list[dict]) -> dict:
    f = list(scores(rows, SUCCESS_CONDITION, "cand").values())
    s = list(scores(rows, SUCCESS_CONDITION, "cand", "success").values())
    if not f or not s:
        return {"pass": False, "reason": "no neutral two-candidate scores"}
    a = auc(s, f)
    return {"auc": a, "pass": a >= G1B_AUC_MIN, "n_failures": len(f), "n_successes": len(s)}


def g4(rows: list[dict], conds: tuple[str, ...]) -> dict:
    med = {c: median(v) for c in conds if (v := list(scores(rows, c, "yn", "failure", "mass").values()))}
    ref = med.get("swapped")
    fail = sorted(c for c, x in med.items()
                  if x < G4["mass_median_min"] or ref is None or abs(x - ref) > G4["mass_drift_max"])
    return {"median_mass": med, "failing_conditions": fail, "pass": not fail}


# ---------------- G2 ----------------

def load_stored(path: Path, model: str) -> dict[tuple, dict]:
    spec = MODELS[model]
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("model") != spec.stored_model or r["condition"] not in STORED_CONDITION:
                continue
            c, ro = STORED_CONDITION[r["condition"]]
            out[(str(r["transition_id"]), c, ro)] = r
    return out


def item_share(a: dict[str, float], b: dict[str, float], ids: list[str]) -> float:
    return sum(a[i] > b[i] for i in ids) / len(ids)


def g2(rows: list[dict], model: str, stored_path: Path | None) -> dict:
    spec = MODELS[model]
    if stored_path is None or not Path(stored_path).exists():
        return {"pass": False, "reason": "G2 target file not found"}
    sha = sha256_file(Path(stored_path))
    if sha != spec.stored_sha256:
        return {"pass": False, "reason": f"target SHA-256 {sha[:12]} is not the recorded {spec.stored_sha256[:12]}"}
    st = load_stored(Path(stored_path), model)
    here = {(r["id"], r["cond"], r["readout"]): r for r in rows
            if r["set"] == "failure" and r["cond"] in ("real", "swapped", "neutral")}
    ids = sorted({k[0] for k in here})
    miss = [k for k in here if k not in st]
    if miss:
        return {"pass": False, "reason": f"{len(miss)} scored item-conditions absent from the target, e.g. {miss[:3]}"}
    bad_hash = sorted({k[0] for k in here if st[k].get("item_hash") not in (None, here[k]["item_hash"])})
    if bad_hash:
        return {"pass": False, "reason": f"item hashes differ from the target for {len(bad_hash)} items"}
    L = lambda src, c, ro: {i: src[(i, c, ro)]["L"] for i in ids}  # noqa: E731
    G_here = sum(L(here, "real", "cand")[i] - L(here, "swapped", "cand")[i] for i in ids) / len(ids)
    G_st = sum(L(st, "real", "cand")[i] - L(st, "swapped", "cand")[i] for i in ids) / len(ids)
    sh_here = item_share(L(here, "real", "yn"), L(here, "swapped", "yn"), ids)
    sh_st = item_share(L(st, "real", "yn"), L(st, "swapped", "yn"), ids)
    diffs = [abs(here[k]["L"] - st[k]["L"]) for k in here]
    fault = sum(d > G2["fault_nats"] for d in diffs) / len(diffs)
    out = {"n_items": len(ids), "a_G_diff": G_here - G_st, "G_this": G_here, "G_stored": G_st,
           "b_item_share_diff": sh_here - sh_st, "c_fault_share": fault, "max_abs_item_diff": max(diffs),
           "checks": {"a": abs(G_here - G_st) <= G2["G_nats_max"], "b": abs(sh_here - sh_st) <= G2["item_share_max"],
                      "c": fault <= G2["fault_share_max"]}}
    out["pass"] = all(out["checks"].values())
    return out


# ---------------- G5 (cost only) ----------------

def g5_cached(smoke_rows: list[dict]) -> dict:
    plain = {(r["id"], r["cond"], r["readout"]): r["L"] for r in smoke_rows
             if r["routine"] == "plain" and r["set"] == "failure"}
    cached = {(r["id"], r["cond"], r["readout"]): r["L"] for r in smoke_rows if r["routine"] == "cached"}
    pairs = [(k, cached[k] - plain[k]) for k in cached if k in plain]
    if not cached:  # deviation D1: e.g. a hybrid model whose cache cannot be cut back (runner logs the reason)
        return {"pass": False, "reason": "no cached rows (the cached routine was not run for this model)",
                "n_pairs": 0}
    if not pairs or len(pairs) != len(cached):
        return {"pass": False, "reason": "cached scores without plain partners", "n_pairs": len(pairs)}
    by: dict[tuple, list[float]] = defaultdict(list)
    for (i, c, r), d in pairs:
        by[(c, r)].append(d)
    means = {f"{c}/{r}": sum(v) / len(v) for (c, r), v in sorted(by.items())}
    mx = max(abs(d) for _, d in pairs)
    ok = mx <= G5["per_score_max"] and all(abs(m) <= G5["mean_diff_max"] for m in means.values())
    return {"pass": ok, "max_abs_diff": mx, "mean_diff": means, "n_pairs": len(pairs),
            "n_items": len({k[0] for k, _ in pairs})}


# ---------------- descriptive reproduction check (no gate) ----------------

def reproduction(rows: list[dict], model: str, rq1_rows: list[dict] | None, bracket: bool) -> dict | None:
    if model not in RQ1_MODEL:
        return None
    here = {(r["id"], r["cond"]): r["L"] for r in rows if r["readout"] == "cand" and r["set"] == "failure"}
    contrasts = {"assert": (("swapped_assert_x", "swapped"), ("swapped_plus", "swapped"))}
    if bracket:
        contrasts["both_named"] = (("real_assert_y", "swapped_assert_x"), ("aligned_plus", "swapped_plus"))
    if rq1_rows is None:
        return {"status": "stored rq1_score files not given"}
    st = {(str(r["transition_id"]), r["condition"]): float(r["L"]) for r in rq1_rows
          if r.get("model") == RQ1_MODEL[model]}
    out = {}
    for name, ((a, b), (sa, sb)) in contrasts.items():
        ids = sorted(i for (i, c) in here if c == a and (i, b) in here and (i, sa) in st and (i, sb) in st)
        if not ids:
            out[name] = {"status": "no items"}
            continue
        v = sum(here[(i, a)] - here[(i, b)] for i in ids) / len(ids)
        s = sum(st[(i, sa)] - st[(i, sb)] for i in ids) / len(ids)
        tol = max(REPRO["nats_min"], REPRO["relative"] * abs(s))
        out[name] = {"this_run": v, "stored_same_items": s, "tolerance": tol, "n_items": len(ids),
                     "stored_all_items": REPRO["stored_all_items"][model][name],
                     "status": "agrees" if abs(v - s) <= tol else "reproduction discrepancy"}
    return out


# ---------------- assessability ----------------

BUDGET_STOPS = ("budget_cap", "not_run_budget")  # stopped at the cap, or not run (budget): same scope (section 7)
ACCESS_STOPS = ("not_run_access",)  # not run (access), marked by the operator (clarification 30)
PENDING_STATES = ("budget_unverified",)  # budget check pending (sacct unavailable): resolve before analysis


def job_state(out_root: Path, job: str, model: str, rescore: bool = False) -> str:
    p = job_dir(Path(out_root), job, model, rescore) / STATUS
    return json.loads(p.read_text())["status"] if p.exists() else "missing"


def assess(out_root: Path, models: list[str], bracket_tier: bool, failures: list[dict], successes: list[dict],
           stored: dict[str, Path | None], expected_sha: Callable | None = None,
           rq1_rows: list[dict] | None = None, g2_only: bool = False) -> dict:
    """Run-level G0 and every model's scope statuses. Partial scores of a model whose core stopped at the budget cap
    (or was not run for want of budget) are not analysed (`rows` is then empty for it). A model with a rescore
    record is read from its `_r1` jobs (core and bracket). `g2_only`: G0 and G2 only (the one investigation a
    failed G2 allows; section 6); the reproduction check is computed only for models that pass G2."""
    run_probs: list[str] = []
    out: dict[str, Any] = {"models": {}}
    rows_by: dict[str, list[dict]] = {}
    for m in models:
        rs = is_rescored(out_root, m)
        st_core = job_state(out_root, "core", m, rs)
        st_br = job_state(out_root, "bracket", m, rs) if bracket_tier else None
        if st_core in PENDING_STATES or st_br in PENDING_STATES:
            raise SystemExit(f"{m}: budget check pending (sacct unavailable): not a gate failure; resolve before "
                             "analysis (clarification 30)")
        info: dict[str, Any] = {"core_job": st_core, "bracket_job": st_br, "reasons": [], "rescored": rs,
                                "readouts": {r: {"status": "assessable", "reasons": []} for r in READOUTS},
                                "bracket": {"status": "assessable" if bracket_tier else "not scored", "reasons": []},
                                "yn_not_readable_conditions": []}
        out["models"][m] = info
        if st_core in BUDGET_STOPS:
            info["status"] = "not assessable"
            info["reasons"].append("core conditions incomplete at the budget cap (section 7)" if st_core ==
                                   "budget_cap" else "core conditions not run (budget) (section 7)")
            rows_by[m] = []
            continue
        if st_core in ACCESS_STOPS:
            info["status"] = "not assessable"
            info["reasons"].append("core conditions not run (access) (clarification 30)")
            rows_by[m] = []
            continue
        core = read_rows(job_dir(Path(out_root), "core", m, rs) / ROWS)
        if st_core != "complete":
            run_probs.append(f"{m}: core job is {st_core}, not complete (G0)")
        run_probs += [f"{m} core: {p}" for p in g0_completeness(core, failures, successes, CORE, expected_sha)]
        rows = core
        if bracket_tier:
            br = read_rows(job_dir(Path(out_root), "bracket", m, rs) / ROWS)
            if st_br in BUDGET_STOPS:
                info["bracket"] = {"status": "not assessable",
                                   "reasons": ["bracket conditions incomplete at the budget cap (section 7)"
                                               if st_br == "budget_cap" else "bracket conditions not run (budget)"]}
            elif st_br in ACCESS_STOPS:
                info["bracket"] = {"status": "not assessable",
                                   "reasons": ["bracket conditions not run (access) (clarification 30)"]}
            else:
                if st_br != "complete":
                    run_probs.append(f"{m}: bracket job is {st_br}, not complete (G0)")
                run_probs += [f"{m} bracket: {p}" for p in g0_completeness(br, failures, [], BRACKET, expected_sha)]
                rows = core + br
        rows_by[m] = rows
        if g2_only:
            info["gates"] = {"G2": g2(rows, m, stored.get(m))}
            continue
        fp = fingerprint_check(rows)
        info["fingerprint"] = fp
        g = {"G1": g1(rows), "G1b": g1b(rows), "G2": g2(rows, m, stored.get(m)), "G4": g4(rows, CORE + BRACKET)}
        info["gates"] = g
        info["reproduction"] = (reproduction(rows, m, rq1_rows, bracket_tier) if g["G2"]["pass"] else
                                {"status": "not computed: G2 failed (section 6: its end points come before any "
                                           "other contrast)"})
        if not fp["pass"]:
            info["reasons"].append(f"mixed required fingerprint fields {fp['mixed_required']}")
        if not g["G1"]["pass"]:
            info["reasons"].append("G1 yes/no competence failed")
        if not g["G2"]["pass"]:
            info["reasons"].append(f"G2 bridge failed: {g['G2'].get('reason') or g['G2']['checks']}")
        info["status"] = "not assessable" if info["reasons"] else "assessable"
        if info["reasons"]:
            for r in READOUTS:
                info["readouts"][r] = {"status": "not assessable", "reasons": list(info["reasons"])}
            if bracket_tier:
                info["bracket"] = {"status": "not assessable", "reasons": list(info["reasons"])}
        elif not g["G1b"]["pass"]:
            info["readouts"]["cand"] = {"status": "not assessable", "reasons": ["G1b two-candidate AUC below 0.70"]}
        info["yn_not_readable_conditions"] = g["G4"]["failing_conditions"]
    out["G0"] = {"pass": not run_probs, "problems": run_probs[:200], "n_problems": len(run_probs)}
    if g2_only:
        out["rows"] = {}
        return out
    if run_probs:  # G0 failure: the whole run is not assessable
        for m, info in out["models"].items():
            info["status"] = "not assessable"
            info["reasons"].append("G0 failed (whole run)")
            for r in READOUTS:
                info["readouts"][r] = {"status": "not assessable", "reasons": ["G0 failed (whole run)"]}
            if bracket_tier:
                info["bracket"] = {"status": "not assessable", "reasons": ["G0 failed (whole run)"]}
    out["rows"] = rows_by
    return out
