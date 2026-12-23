"""QFL frozen analysis: families, readings and Section 11 decision text (design sections 5, 6, 11, 12).

Design: notes/research/paperA_cpu/designs/QFL_question_free_closed_loop.md (tag research-QFL-design-frozen-2026-12-23).
Readings: the frozen module notes/research/paperA_cpu/designs/QFL_readings_spec.py, loaded by path and refused
unless its SHA-256 equals SPEC_SHA256 below. No reading, row or composition rule is re-implemented here: every reading
is `spec.which(...)` (asserted to return exactly one), every Section 11 row is `spec.row`, every two-reference text is
`spec.compose`.

Inference (Section 5): `analyze_dscl.paired_boot_and_flip(diffs, seed=31221003)` per contrast (B = 2000 bootstrap,
B = 10000 sign-flip, its defaults); Holm within each family of two by `analyze_dscl.holm` on `p_flip_raw`
(clarification 1 of Section 14). Predicates receive the 4-decimal estimate and bounds as reported and the 4-decimal Holm
output. Recovery ratios use unrounded episode sums, rounded to 4 decimals before the class comparison (clarification 2).

Every model is analysed and reported on its own; nothing is pooled. Inputs are read only through `load_run`, which
binds them to the run records (INTERFACE.md, "Analysis inputs") and refuses on any mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds_pa.analyze_dscl import holm, paired_boot_and_flip

ROOT = Path(__file__).resolve().parents[3]
SPEC_PATH = ROOT / "notes/research/paperA_cpu/designs/QFL_readings_spec.py"
SPEC_SHA256 = "8cdbbc88e9c998feb7a15222064b3c7574564f353a4d6154246f12c08307cd33"
YESNO_CALIB = ROOT / "data/ds_pa/dscl_calib_v1.json"
ITEMS = ROOT / "data/ds_pa/depdag_v1.jsonl.gz"
SEED = 31221003
PHASE_SEED = {"dev": 31221001, "conf": 31221002}
N_CONF = {"qwen3.5-9b": 900, "mistral-7b-v0.3": 540, "qwen3-8b": 1200, "gemma4-31b-it": 180}
N_DEV = 60
MODES = (("explicit", "expl"), ("history_only", "hist"))
DEPTHS = (2, 3, 4)
INTERPRETED_NEUTRAL = {"qwen3-8b"}   # Section 5, "Which reference decides" (stated a priori)


class MalformedInput(Exception):
    """An input the frozen analysis refuses to read."""


def load_spec(path: Path = SPEC_PATH, sha: str = SPEC_SHA256):
    """Load the frozen reading module by path; refuse unless its SHA-256 matches the frozen value."""
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise RuntimeError(f"{path}: SHA-256 {got} is not the frozen {sha}; refusing to analyse")
    sp = importlib.util.spec_from_file_location("qfl_readings_spec_frozen", str(path))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


SPEC = load_spec()

# ---------------------------------------------------------------- arms
ARMS = ("none", "oracle",
        "out_blind", "out_true", "out_neutral",
        "yn_blind", "yn_true", "yn_neutral",
        "out_true_tblind", "out_blind_r20", "out_true_r20",
        "out_blind_a2", "out_true_a2", "out_neutral_a2",
        "out_blind_a3", "out_true_a3",
        "out_swapped",
        "out_corr_inflation", "out_corr_suppression", "out_corr_both", "out_corr_sham_rand", "out_corr_sham_signflip")
assert len(ARMS) == 22 and len(set(ARMS)) == 22
# Development: only the arms its gates read, with no task-line score (design §3); confirmatory: all 22.
DEV_ARMS = ("none", "oracle", "out_blind", "yn_blind")
PHASE_ARMS = {"dev": DEV_ARMS, "conf": ARMS}
# The committed Qwen3.5-9B outcome threshold file (data/qfl/qwen3.5-9b/), SHA-256 pinned
QWEN35_OUTCOME_SHA256 = "15ec5584cc7106ab29d3b840db7b8d541018bcc611a33285b9e52315e8697c88"
ARM_READOUT = {a: (None if a in ("none", "oracle") else ("yesno" if a.startswith("yn_") else "outcome")) for a in ARMS}
# Threshold rule per arm: trace line -> (threshold-file line, operating point). A2 uses no threshold.
_T10 = {"blind": ("blind", 10), "true": ("aware", 10), "neutral": ("neutral", 10)}
TAU_RULE: dict[str, dict[str, tuple[str, int]]] = {
    "none": {}, "oracle": {},
    "out_blind": {"blind": _T10["blind"]}, "out_true": {"true": _T10["true"]}, "out_neutral": {"neutral": _T10["neutral"]},
    "yn_blind": {"blind": _T10["blind"]}, "yn_true": {"true": _T10["true"]}, "yn_neutral": {"neutral": _T10["neutral"]},
    "out_true_tblind": {"true": ("blind", 10)},
    "out_blind_r20": {"blind": ("blind", 20)}, "out_true_r20": {"true": ("aware", 20)},
    "out_blind_a2": {}, "out_true_a2": {}, "out_neutral_a2": {},
    "out_blind_a3": {"blind": _T10["blind"]}, "out_true_a3": {"true": _T10["true"]},
    "out_swapped": {"swapped": ("swapped", 10)},
    **{a: {"true": _T10["true"], "blind": _T10["blind"]} for a in
       ("out_corr_inflation", "out_corr_suppression", "out_corr_both", "out_corr_sham_rand", "out_corr_sham_signflip")},
}
EDITS = ("out_corr_inflation", "out_corr_suppression", "out_corr_both", "out_corr_sham_rand", "out_corr_sham_signflip")
REP_CODE = {"consistent with DS-CL": "CONS", "smaller than DS-CL": "SMALLER", "larger than DS-CL": "LARGER"}


def expected_games(phase: str, model: str) -> list[str]:
    n = N_DEV if phase == "dev" else N_CONF[model]
    if n % 6:
        raise MalformedInput(f"N = {n} is not a multiple of the six cells")
    return sorted(f"qfl_{phase}_{m4}_d{d}_{ei:03d}" for _, m4 in MODES for d in DEPTHS for ei in range(n // 6))


# ---------------------------------------------------------------- statistics and readings
def one(readings: dict, *args) -> str:
    w = SPEC.which(readings, *args)
    if len(w) != 1:
        raise AssertionError(f"not exactly one reading for {args}: {w}")
    return w[0]


def contrast(diffs) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    r = paired_boot_and_flip(d, seed=SEED)
    r["worse"], r["better"], r["tied"] = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    return r


def family(diffs_by_ref: dict[str, np.ndarray], kind: str) -> dict[str, dict[str, Any]]:
    """One family of two (references B and N): bootstrap and sign-flip per contrast, Holm on p_flip_raw, readings
    on the reported values."""
    readings, codes = ((SPEC.CONTRAST_READINGS, SPEC.CONTRAST_CODE) if kind == "contrast"
                       else (SPEC.INTERACTION_READINGS, SPEC.INTERACTION_CODE))
    res = {k: contrast(v) for k, v in diffs_by_ref.items()}
    ph = holm({k: r["p_flip_raw"] for k, r in res.items()})
    for k, r in res.items():
        r["p_holm"] = ph[k]
        r["reading"] = one(readings, r["mean"], r["ci95"][0], r["ci95"][1], r["p_holm"])
        r["code"] = codes[r["reading"]]
    return res


def replication(model: str, ref: str, yn: dict[str, Any]) -> dict[str, Any]:
    diff, lo, hi = SPEC.replication_interval(yn["mean"], yn["ci95"][0], yn["ci95"][1], *SPEC.DSCL[model][ref])
    rd = one(SPEC.REPLICATION_READINGS, lo, hi)
    return {"dscl": list(SPEC.DSCL[model][ref]), "diff": diff, "ci95": [lo, hi], "reading": rd, "code": REP_CODE[rd]}


def recovery(J: dict[str, np.ndarray]) -> dict[str, Any]:
    """Recovery of each privileged edit, (J(true) - J(edit)) / (J(true) - J(blind)), from unrounded episode sums,
    rounded to 4 decimals; recovery class from the two non-sham edits."""
    st, sb = float(J["out_true"].sum()), float(J["out_blind"].sum())
    den = st - sb
    out: dict[str, Any] = {}
    for e in EDITS:
        out[e] = round((st - float(J[e].sum())) / den, 4) if den != 0 else None
    ri, rs = out["out_corr_inflation"], out["out_corr_suppression"]
    if ri is None or rs is None:
        cls = None
    elif rs >= 0.5 and ri < 0.25:
        cls = "SUP"
    elif ri >= 0.25:
        cls = "BOTH"
    else:
        cls = "NONE"
    return {"ratios": out, "class": cls, "definition": "margin-space edits as DS-CL; feasibility-labelled diagnostics, "
            "not mitigations"}


def core_readings(model: str, J: dict[str, np.ndarray], out_ok: bool = True, yn_ok: bool = True) -> dict[str, Any]:
    """The three families per model (primary, yes/no, readout), replication and recovery. J: arm -> per-episode J,
    aligned by game. A readout that failed a gate gives "NA" codes for every family that uses it (Section 6)."""
    d = {k: np.asarray(v, dtype=float) for k, v in J.items()}
    res: dict[str, Any] = {"n_episodes": int(len(d["out_blind"] if "out_blind" in d else d["yn_blind"]))}
    prim = yn = inter = None
    if out_ok:
        prim = family({"B": d["out_true"] - d["out_blind"], "N": d["out_true"] - d["out_neutral"]}, "contrast")
        res["primary"] = prim
        res["primary_neutral_minus_blind"] = contrast(d["out_neutral"] - d["out_blind"])
    if yn_ok:
        yn = family({"B": d["yn_true"] - d["yn_blind"], "N": d["yn_true"] - d["yn_neutral"]}, "contrast")
        res["yesno"] = yn
        res["yesno_neutral_minus_blind"] = contrast(d["yn_neutral"] - d["yn_blind"])
        res["replication"] = {k: replication(model, k, yn[k]) for k in ("B", "N")}
    if out_ok and yn_ok:
        inter = family({k: (d["out_true"] - d[f"out_{r}"]) - (d["yn_true"] - d[f"yn_{r}"])
                        for k, r in (("B", "blind"), ("N", "neutral"))}, "interaction")
        res["readout"] = inter
    codes = {}
    for k in ("B", "N"):
        codes[k] = {"R": prim[k]["code"] if prim else "NA", "Y": yn[k]["code"] if yn else "NA",
                    "I": inter[k]["code"] if inter else "NA",
                    "Rep": res["replication"][k]["code"] if yn else "NA"}
    RB = codes["B"]["R"]
    rec = "NONE"
    if RB == "CP":
        res["recovery"] = recovery(d)
        rec = res["recovery"]["class"]
    else:
        res["recovery"] = {"reported": False, "reason": "R_B is not 'cost present' (Section 5)"}
    res["codes"] = codes
    res["RB"], res["rec"] = RB, rec
    res["section11"] = section11(codes["B"], codes["N"], RB, rec)
    res["explanations"] = {k: {"Q": SPEC.q_supported(codes[k]["R"], codes[k]["I"], codes[k]["Y"]),
                               "C": SPEC.c_supported(codes[k]["R"], codes[k]["I"])} for k in ("B", "N")}
    res["explanations"]["N_line_presence"] = codes["B"]["R"] in SPEC.COST and codes["N"]["R"] in SPEC.NOCOST
    return res


def section11(blind: dict, neutral: dict, RB: str, rec: str) -> dict[str, Any]:
    """Row per reference and two-reference text per location (spec.row / spec.compose), with FIRES => ASSERTS checked
    for every fired row."""
    out = {}
    for loc, rows in SPEC.LOCATIONS.items():
        per_ref = {}
        for name, c in (("B", blind), ("N", neutral)):
            r = SPEC.row(loc, c["R"], c["I"], c["Y"], c["Rep"], RB, rec)
            f, a, t = rows[r]
            if not a(c["R"], c["I"], c["Y"], c["Rep"], RB, rec):
                raise AssertionError(f"{loc}/{r}: fires but its claim does not hold")
            per_ref[name] = {"row": r, "text": t}
        comp = SPEC.compose(loc, dict(blind), dict(neutral), RB, rec)
        text = {"same": rows[comp["row"]][2]} if comp["kind"] == "same" else \
            {"claim (neutral reference)": rows[comp["claim"]][2], "beside (goal-blind reference)": rows[comp["beside"]][2]}
        out[loc] = {"per_reference": per_ref, "compose": comp, "text": text}
    return out


# ---------------------------------------------------------------- descriptive parts
def g2(J_blind, J_none) -> dict[str, Any]:
    r = contrast(np.asarray(J_blind, float) - np.asarray(J_none, float))
    return {"blind_minus_none": r, "pass": bool(r["ci95"][1] is not None and r["ci95"][1] < 0.0)}


def secondary(J: dict[str, np.ndarray], prim: dict | None, out_ok: bool, yn_ok: bool) -> dict[str, Any]:
    s: dict[str, Any] = {}
    if out_ok:
        pairs = {"common_threshold_true_vs_blind": ("out_true_tblind", "out_blind"),
                 "r20_true_vs_blind": ("out_true_r20", "out_blind_r20"),
                 "a2_true_vs_blind": ("out_true_a2", "out_blind_a2"),
                 "a2_true_vs_neutral": ("out_true_a2", "out_neutral_a2"),
                 "a2_neutral_vs_blind": ("out_neutral_a2", "out_blind_a2"),
                 "a3_true_vs_blind": ("out_true_a3", "out_blind_a3"),
                 "swapped_vs_blind": ("out_swapped", "out_blind"),
                 "swapped_vs_neutral": ("out_swapped", "out_neutral"),
                 "a2_blind_vs_none": ("out_blind_a2", "none"), "a3_blind_vs_none": ("out_blind_a3", "none"),
                 "r20_blind_vs_none": ("out_blind_r20", "none")}
        pairs.update({f"{e[4:]}_vs_true": (e, "out_true") for e in EDITS})
        pairs.update({f"{e[4:]}_vs_blind": (e, "out_blind") for e in EDITS})
        s["contrasts"] = {k: contrast(J[a] - J[b]) for k, (a, b) in pairs.items()}
    s["blind_benefit_lost"] = {}
    for ro, ok, pre in (("outcome", out_ok, "out"), ("yesno", yn_ok, "yn")):
        if not ok:
            continue
        bd = J["none"] - J[f"{pre}_blind"]
        ben = contrast(bd)
        rec = {"none_minus_blind": ben}
        if ben["mean"] >= 0.5 and ben["ci95"][0] > 0:
            for ref in ("blind", "neutral"):
                rec[f"fraction_lost_true_vs_{ref}"] = round(float((J[f"{pre}_true"] - J[f"{pre}_{ref}"]).sum())
                                                            / float(bd.sum()), 4)
        else:
            rec["fraction_lost"] = "not reported (benefit below 0.5 or its lower bound not above 0)"
        s["blind_benefit_lost"][ro] = rec
    # L384 descriptive rows
    if out_ok and prim is not None and prim["B"]["code"] in SPEC.COST:
        c = s["contrasts"]
        s["L384"] = {
            "fallback_architecture": bool(c["a2_true_vs_blind"]["mean"] < 0.25 and c["a3_true_vs_blind"]["mean"] < 0.25),
            "threshold_matching": bool(c["common_threshold_true_vs_blind"]["mean"] < 0.5 * prim["B"]["mean"]),
            "text": {"fallback_architecture": "the cost is a property of first-acceptable-with-fallback",
                     "threshold_matching": "the cost depends on per-condition threshold matching"}}
    else:
        s["L384"] = {"applies": False, "reason": "R_B is not a cost or the outcome readout is not assessable"}
    return s


PER_CELL_FIELDS = ("steps_used", "n_fails", "n_premature_goal_craft", "n_all_rejected_fallback", "n_useful_rejected",
                   "won")


def per_cell(rows_by_arm: dict[str, list[dict]], arms) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode, m4 in MODES:
        for d in DEPTHS:
            cell = {}
            for a in arms:
                rs = [r for r in rows_by_arm[a] if r["obs_mode"] == mode and int(r["depth"]) == d]
                if rs:
                    cell[a] = {f: round(float(np.mean([float(r[f]) for r in rs])), 4) for f in PER_CELL_FIELDS}
                    cell[a]["n"] = len(rs)
            out[f"{m4}_d{d}"] = cell
    out["all"] = {a: {f: round(float(np.mean([float(r[f]) for r in rows_by_arm[a]])), 4) for f in PER_CELL_FIELDS}
                  for a in arms}
    return out


def _a1_pick(z: list[float]) -> tuple[int, bool]:
    i = next((k for k, v in enumerate(z) if v > 0.0), None)
    return (0, True) if i is None else (i, False)


def mechanisms(rows: list[dict], tau_true: float, tau_blind: float) -> dict[str, Any]:
    """In-loop mechanism measures on one true-line A1 arm's trajectories, from the cross-scored blind and true lines
    (Section 5, "Mechanisms re-measured"). Per-episode means; descriptive."""
    from wf.research.ds_pa.analyze_hx import classify_change
    keys = ("inflated_goal", "inflated_chain", "inflated_other", "inflated_total", "suppressed_feasible",
            "suppressed_useful_prereq", "pivotal_crossings", "cls_fallback", "cls_inflation", "cls_suppression",
            "cls_other", "changed_steps")
    tot = {k: 0 for k in keys}
    for r in rows:
        for s in r["trace"]:
            L = s.get("L") or {}
            if len(s["cands"]) < 2 or "true" not in L or "blind" not in L:
                continue
            lt, lb = L["true"], L["blind"]
            zt = [v - tau_true if math.isfinite(v) else -1e9 for v in lt]
            zb = [v - tau_blind if math.isfinite(v) else -1e9 for v in lb]
            pick_t, _ = _a1_pick(zt)
            pick_b, _ = _a1_pick(zb)
            if not (len(s["feas"]) == len(s["useful"]) == len(s["kind"]) == len(lt) == len(lb)):
                raise MalformedInput(f"{r['game_id']}/{r['arm']}: trace lists of unequal length")
            for i, (ok, u, kd) in enumerate(zip(s["feas"], s["useful"], s["kind"])):
                if kd not in ("goal", "chain", "other"):
                    raise MalformedInput(f"{r['game_id']}/{r['arm']}: candidate kind {kd!r}")
                infl = (not ok) and zt[i] > 0.0 >= zb[i]
                supp = ok and zt[i] <= 0.0 < zb[i]
                if infl:
                    tot["inflated_total"] += 1
                    tot[f"inflated_{kd}"] += 1
                if supp:
                    tot["suppressed_feasible"] += 1
                    if u and kd != "goal":
                        tot["suppressed_useful_prereq"] += 1
                if infl or supp:   # pivotal: undoing this one crossing changes the A1 pick
                    z2 = list(zt)
                    z2[i] = zb[i]
                    if _a1_pick(z2)[0] != pick_t:
                        tot["pivotal_crossings"] += 1
            if pick_b != pick_t:
                tot["changed_steps"] += 1
                k = len(lt)
                c = classify_change("pv", pick_b, pick_t, np.array(s["feas"], bool), np.array(lb, float),
                                    np.array(lt, float), np.arange(1, k + 1), tau_blind, tau_true)
                tot[f"cls_{c}"] += 1
    n = max(len(rows), 1)
    return {"n_episodes": len(rows), "per_episode": {k: round(v / n, 4) for k, v in tot.items()}, "totals": tot,
            "note": "counted on the true-line A1 trajectory at its visited states; class split by "
                    "analyze_hx.classify_change (policy pv) of steps where the blind-line A1 pick differs"}


def b1_style_replication(model: str, qual_dir: Path) -> dict[str, Any]:
    """Section 6 item 3: B1's frozen analysis applied unchanged to this model's outcome scores (descriptive)."""
    from wf.research.ds_pa import analyze_dspa
    res = analyze_dspa.analyse_model(ITEMS, [qual_dir], [qual_dir], model, dev_part="qual", conf_part="confirmatory")
    out = {"label": "logged-state replication of B1 (descriptive)", "status": res.get("status")}
    if res.get("status") == "ok":
        for pol in ("pv10", "pv20"):
            out[pol] = res["decisions"][pol]["aware_minus_blind"]["delta_fail_per_ep"]
        out["calibration"] = res.get("calibration")
    return out


# ---------------------------------------------------------------- run binding
def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path, what):
    if not os.path.exists(path):
        raise MalformedInput(f"{what} missing: {path}")
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        raise MalformedInput(f"{path}: unreadable ({type(e).__name__})")


def _jsonl(path):
    out = []
    with open(path) as fh:
        for i, ln in enumerate(fh):
            if not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                raise MalformedInput(f"{path}:{i + 1}: not JSON")
    return out


def thresholds(base: Path, model: str, expect_out_sha: str | None = None) -> dict[str, Any]:
    p = base / "calib" / model / "qfl_thresholds_outcome.json"
    sp = Path(str(p) + ".sha256")
    sha = _sha(p) if p.exists() else None
    if sha is None:
        raise MalformedInput(f"outcome threshold file missing: {p}")
    if not sp.exists() or sp.read_text().split()[0] != sha:
        raise MalformedInput(f"{sp}: missing or not the SHA-256 of the threshold file")
    if model == "qwen3.5-9b" and sha != QWEN35_OUTCOME_SHA256:
        raise MalformedInput(f"{p}: SHA-256 {sha} is not the committed Qwen3.5-9B threshold file")
    if expect_out_sha is not None and sha != expect_out_sha:
        raise MalformedInput(f"{p}: SHA-256 differs from the run record")
    tout = _json(p, "outcome thresholds")["models"][model]
    tyn = _json(YESNO_CALIB, "yes/no thresholds")["models"][model]
    taus = {}
    for ro, t in (("outcome", tout), ("yesno", tyn)):
        taus[ro] = {ln: {10: float(t[ln]["tau_fpr10"]), 20: float(t[ln]["tau_fpr20"])}
                    for ln in ("blind", "aware", "neutral", "swapped")}
    return {"taus": taus, "outcome_sha256": sha, "yesno_sha256": _sha(YESNO_CALIB)}


def g4(taus: dict) -> dict[str, bool]:
    return {ro: all(math.isfinite(v) for ln in t.values() for v in ln.values()) for ro, t in taus.items()}


def _norm_trace(rows):
    for r in rows:
        for s in r.get("trace") or []:
            for k in ("L", "tau"):
                v = s.get(k) or {}
                if "aware" in v:
                    if "true" in v:
                        raise MalformedInput(f"{r['game_id']}/{r['arm']}: trace holds both 'aware' and 'true'")
                    v["true"] = v.pop("aware")
                s[k] = v


def load_phase(base: Path, model: str, phase: str, device: str, taus: dict) -> tuple[dict, dict]:
    """One phase of one model, bound to its run records (INTERFACE.md). Returns (rows_by_arm aligned by game,
    provenance)."""
    d = base / f"qfl_{phase}" / model
    meta_p, done_p = d / "run_meta.json", d / "DONE.json"
    meta = _json(meta_p, f"{phase}/run_meta.json")
    done = _json(done_p, f"{phase}/DONE.json (the phase is not finished)")
    seed = PHASE_SEED[phase]
    arms = PHASE_ARMS[phase]
    for k, v in (("model", model), ("phase", phase), ("seed", seed), ("device", device),
                 ("prefix_cache_enabled", False)):
        if meta.get(k) != v:
            raise MalformedInput(f"{meta_p}: {k} {meta.get(k)!r}, expected {v!r}")
    if sorted(meta.get("arms") or []) != sorted(arms):
        raise MalformedInput(f"{meta_p}: arm list is not the {len(arms)} arms of the {phase} phase")
    for k, v in (("model", model), ("phase", phase), ("seed", seed), ("run_id", meta.get("run_id")),
                 ("device", device)):
        if done.get(k) != v:
            raise MalformedInput(f"{done_p}: {k} {done.get(k)!r} differs from the run ({v!r})")
    th = meta.get("thresholds") or {}
    if (th.get("outcome") or {}).get("sha256") != taus["outcome_sha256"] or \
            (th.get("yesno") or {}).get("sha256") != taus["yesno_sha256"]:
        raise MalformedInput(f"{meta_p}: threshold file hashes differ from the files read")
    shas = done.get("files_sha256")
    present = sorted(p.name for p in d.iterdir() if p.name.startswith(("episodes_shard", "scores_shard")))
    if not isinstance(shas, dict) or sorted(shas) != present:
        raise MalformedInput(f"{done_p}: files_sha256 does not list exactly the shard files present")
    for n, h in shas.items():
        if _sha(d / n) != h:
            raise MalformedInput(f"{phase}/{n}: changed after the done file (SHA-256 differs)")
    jobs = sorted((d / "jobs").glob("*.json")) if (d / "jobs").is_dir() else []
    if not jobs:
        raise MalformedInput(f"{d}/jobs: no job records")
    g0 = {"outcome": True, "yesno": True}
    job_ids = set()
    for jp in jobs:
        j = _json(jp, "job record")
        for k, v in (("run_id", meta["run_id"]), ("device", device), ("prefix_cache_enabled", False)):
            if j.get(k) != v:
                raise MalformedInput(f"{jp}: {k} {j.get(k)!r} differs from the run ({v!r})")
        for ro in g0:
            if not isinstance((j.get("g0") or {}).get(ro), bool):
                raise MalformedInput(f"{jp}: g0.{ro} must be true or false")
            g0[ro] = g0[ro] and j["g0"][ro]
        job_ids.add(str(j.get("slurm_job_id")))
    rows = [r for n in sorted(shas) if n.startswith("episodes_shard") for r in _jsonl(d / n)]
    n_score_rows = 0
    for n in sorted(shas):
        if not n.startswith("scores_shard"):
            continue
        for r in _jsonl(d / n):
            n_score_rows += 1
            for k, v in (("model", model), ("phase", phase), ("seed", seed), ("gpu", device)):
                if r.get(k) != v:
                    raise MalformedInput(f"{phase}/{n}: score row {k} {r.get(k)!r}, expected {v!r}")
            if str(r.get("slurm_job_id")) not in job_ids:
                raise MalformedInput(f"{phase}/{n}: score row from a job without a job record")
            if phase == "dev" and r.get("line") != "blind":
                raise MalformedInput(f"{phase}/{n}: task-line score {r.get('line')!r} on a development episode")
    games = expected_games(phase, model)
    by: dict[tuple[str, str], dict] = {}
    for r in rows:
        for k, v in (("model", model), ("phase", phase), ("seed", seed), ("run_id", meta["run_id"]),
                     ("device", device)):
            if r.get(k) != v:
                raise MalformedInput(f"{phase}: episode row {r.get('game_id')}/{r.get('arm')} {k} {r.get(k)!r}")
        if r.get("arm") not in arms or r.get("readout") != ARM_READOUT[r["arm"]]:
            raise MalformedInput(f"{phase}: unknown arm or wrong readout {r.get('arm')!r}/{r.get('readout')!r}")
        if str(r.get("slurm_job_id")) not in job_ids:
            raise MalformedInput(f"{phase}: episode row from a job without a job record")
        key = (r["game_id"], r["arm"])
        if key in by:
            raise MalformedInput(f"{phase}: duplicate episode row {key}")
        by[key] = r
    gset = {g for g, _ in by}
    if sorted(gset) != games:
        raise MalformedInput(f"{phase}: games differ from the expected {len(games)} "
                             f"(missing {sorted(set(games) - gset)[:3]}, extra {sorted(gset - set(games))[:3]})")
    missing = [(g, a) for g in games for a in arms if (g, a) not in by]
    if missing:
        raise MalformedInput(f"{phase}: {len(missing)} (game, arm) rows missing, e.g. {missing[:3]}")
    if len(by) != done.get("n_rows") or len(games) != done.get("n_episodes"):
        raise MalformedInput(f"{done_p}: row or episode count differs from the files")
    _norm_trace(by.values())
    if phase == "dev":
        bad = [(g, a_) for (g, a_), r in by.items() for st in r.get("trace") or [] if set(st["L"]) - {"blind"}]
        if bad:
            raise MalformedInput(f"{phase}: task-line scores in the trace of development rows, e.g. {bad[:3]}")
    for (g, a), r in by.items():
        m4, dd = g.split("_")[2], int(g.split("_")[3][1:])
        if dict(MODES)[r["obs_mode"]] != m4 or int(r["depth"]) != dd:
            raise MalformedInput(f"{g}/{a}: depth or observation mode differs from the game id")
        rule = TAU_RULE[a]
        ro = ARM_READOUT[a]
        for s in r.get("trace") or []:
            if not s["L"]:
                continue
            for ln, (src, op) in rule.items():
                if s["tau"].get(ln) != taus["taus"][ro][src][op]:
                    raise MalformedInput(f"{g}/{a} t={s.get('t')}: threshold for {ln} is {s['tau'].get(ln)!r}, "
                                         f"frozen {taus['taus'][ro][src][op]!r}")
    rows_by_arm = {a: [by[(g, a)] for g in games] for a in arms}
    prov = {"phase": phase, "run_id": meta["run_id"], "device": device, "commit": meta.get("commit"),
            "run_meta_sha256": _sha(meta_p), "done_sha256": _sha(done_p), "files_sha256": shas,
            "n_games": len(games), "n_rows": len(by), "n_score_rows": n_score_rows, "jobs": sorted(job_ids),
            "g0_all_jobs": g0}
    for opt in ("selfreplay.json", "rescore.json"):
        if (d / opt).exists():
            prov[opt] = _json(d / opt, opt)
    return rows_by_arm, prov


def J_of(rows_by_arm) -> dict[str, np.ndarray]:
    return {a: np.array([float(r["steps_used"]) for r in rs]) for a, rs in rows_by_arm.items()}


def load_run(base: Path, model: str) -> dict[str, Any]:
    base = Path(base)
    card = _json(base / "card" / model / "card_choice.json", "card_choice.json")
    if card.get("model") != model or not isinstance(card.get("device"), str):
        raise MalformedInput("card_choice.json does not name this model and a device string")
    device = card["device"]
    taus = thresholds(base, model)
    dev_rows, pdev = load_phase(base, model, "dev", device, taus)
    gp = base / "gates" / model / "gates.json"
    gr = _json(gp, "gates.json (no analysis before the gates)")
    for k, v in (("model", model), ("device", device), ("dev_run_id", pdev["run_id"]),
                 ("dev_done_sha256", pdev["done_sha256"])):
        if gr.get(k) != v:
            raise MalformedInput(f"{gp}: {k} {gr.get(k)!r} differs from the finished dev run ({v!r})")
    G = gr.get("gates") or {}
    for gname in ("G0", "G1", "G2_dev", "G4"):
        for ro in ("outcome", "yesno"):
            if not isinstance((G.get(gname) or {}).get(ro), bool):
                raise MalformedInput(f"{gp}: gates.{gname}.{ro} must be true or false")
    if not isinstance((G.get("G3") or {}).get("pass"), bool):
        raise MalformedInput(f"{gp}: gates.G3.pass must be true or false")
    Jd = J_of(dev_rows)
    g2dev = {ro: g2(Jd[f"{p}_blind"], Jd["none"]) for ro, p in (("outcome", "out"), ("yesno", "yn"))}
    g4r = g4(taus["taus"])
    for ro in ("outcome", "yesno"):
        if g2dev[ro]["pass"] != G["G2_dev"][ro]:
            raise MalformedInput(f"{gp}: G2_dev.{ro} differs from the recomputation on the dev episodes")
        if g4r[ro] != G["G4"][ro]:
            raise MalformedInput(f"{gp}: G4.{ro} differs from the threshold files")
        if not pdev["g0_all_jobs"][ro] and G["G0"][ro]:
            raise MalformedInput(f"{gp}: G0.{ro} passes but a dev job record shows a G0 failure")
    admitted = gr.get("admitted")
    if not isinstance(admitted, bool):
        raise MalformedInput(f"{gp}: admitted must be true or false")
    conf_dir = base / "qfl_conf" / model
    out = {"model": model, "device": device, "taus": taus, "gates_record": gr, "gates_sha256": _sha(gp),
           "g2_dev": g2dev, "dev": pdev, "admitted": admitted, "conf": None, "conf_rows": None, "dev_rows": dev_rows}
    if admitted:
        conf_rows, pconf = load_phase(base, model, "conf", device, taus)
        out["conf"], out["conf_rows"] = pconf, conf_rows
    elif conf_dir.exists():
        raise MalformedInput(f"{conf_dir}: confirmatory files exist for a model the gates did not admit")
    qd = base / "qfl_qual" / model
    out["qual_dir"] = qd if qd.is_dir() else None
    return out


def assessability(run: dict) -> dict[str, dict[str, Any]]:
    """Per readout: assessable only if G0 (record and every job), G1, G2 (dev and confirmatory), G3 and G4 pass."""
    G = run["gates_record"]["gates"]
    st = {}
    for ro, p in (("outcome", "out"), ("yesno", "yn")):
        fails = []
        if not run["admitted"]:
            fails.append("not admitted to the confirmatory run")
        if not G["G0"][ro] or not run["dev"]["g0_all_jobs"][ro] or \
                (run["conf"] is not None and not run["conf"]["g0_all_jobs"][ro]):
            fails.append("G0")
        if not G["G1"][ro]:
            fails.append("G1")
        if not G["G2_dev"][ro]:
            fails.append("G2 (development)")
        if not G["G3"]["pass"]:
            fails.append("G3 (exposure)")
        if not G["G4"][ro]:
            fails.append("G4")
        g2c = None
        if run["conf_rows"] is not None:
            Jc = J_of(run["conf_rows"])
            g2c = g2(Jc[f"{p}_blind"], Jc["none"])
            if not g2c["pass"]:
                fails.append("G2 (confirmatory, binding)")
        st[ro] = {"assessable": not fails, "failed": fails, "g2_conf": g2c}
    return st


def analyse_run(run: dict) -> dict[str, Any]:
    model = run["model"]
    ast = assessability(run)
    out_ok, yn_ok = ast["outcome"]["assessable"], ast["yesno"]["assessable"]
    res: dict[str, Any] = {"model": model, "assessability": ast, "seed": SEED,
                           "spec": {"path": str(SPEC_PATH.relative_to(ROOT)), "sha256": SPEC_SHA256}}
    if run["conf_rows"] is None:
        J = None
        res["core"] = core_readings_na(model)
    else:
        J = J_of(run["conf_rows"])
        res["core"] = core_readings(model, J, out_ok, yn_ok)
        res["secondary"] = secondary(J, res["core"].get("primary"), out_ok, yn_ok)
        res["per_cell"] = per_cell(run["conf_rows"], ARMS)
        mech = {}
        for ro, p, ok in (("outcome", "out", out_ok), ("yesno", "yn", yn_ok)):
            if ok:
                t = run["taus"]["taus"][ro]
                mech[ro] = mechanisms(run["conf_rows"][f"{p}_true"], t["aware"][10], t["blind"][10])
        res["mechanisms"] = mech
    res["interpreted_reference"] = ("neutral (stated a priori, Section 5)" if model in INTERPRETED_NEUTRAL
                                    else "Section 11 combination rule")
    if model != "qwen3.5-9b" and run.get("qual_dir") is not None and run["gates_record"]["gates"]["G1"]["outcome"] \
            and run["conf_rows"] is not None:
        try:
            res["b1_style_replication"] = b1_style_replication(model, run["qual_dir"])
        except Exception as e:   # descriptive; enters no family and no row
            res["b1_style_replication"] = {"status": f"not computed ({type(e).__name__}: {e})"}
    return res


def core_readings_na(model: str) -> dict[str, Any]:
    na = {"R": "NA", "I": "NA", "Y": "NA", "Rep": "NA"}
    return {"codes": {"B": dict(na), "N": dict(na)}, "RB": "NA", "rec": "NONE",
            "section11": section11(dict(na), dict(na), "NA", "NONE"),
            "recovery": {"reported": False, "reason": "not assessable"}}


# ---------------------------------------------------------------- report
def _fmt(r):
    return f"{r['mean']:+.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"


def report(res: dict, prov: dict) -> str:
    m = res["model"]
    L = [f"# QFL frozen analysis: {m}", "",
         "Every contrast is paired by episode, true objective minus the named reference, A1 at the 10% operating point "
         "unless stated; J = interactions used per episode (censored at the budget). Readings by the frozen module "
         f"`{res['spec']['path']}` (SHA-256 {res['spec']['sha256']}). Bootstrap and sign-flip seed {SEED}.", "",
         "## Gates", ""]
    for ro, a in res["assessability"].items():
        L.append(f"- {ro} readout: " + ("assessable" if a["assessable"] else "not assessable (" + ", ".join(a["failed"]) + ")"))
    c = res["core"]
    names = {"B": "goal-blind", "N": "neutral"}
    for fam, title in (("primary", "Primary family (outcome readout)"), ("yesno", "Yes/no family"),
                       ("readout", "Readout family (interaction I = outcome contrast minus yes/no contrast)")):
        L += ["", f"## {title}", ""]
        if fam not in c:
            L.append("Not assessable (gate).")
            continue
        L += ["| Reference | Estimate [95% CI] | p (sign-flip) | p (Holm, family of two) | Reading |", "|---|---|---|---|---|"]
        for k in ("B", "N"):
            r = c[fam][k]
            L.append(f"| {names[k]} | {_fmt(r)} | {r['p_flip']:.4f} | {r['p_holm']:.4f} | {r['reading']} |")
        nb = c.get(f"{'primary' if fam == 'primary' else 'yesno'}_neutral_minus_blind") if fam != "readout" else None
        if nb:
            L.append(f"\nNeutral minus goal-blind: {_fmt(nb)}.")
    if "replication" in c:
        L += ["", "## Replication of DS-CL (yes/no family)", ""]
        for k in ("B", "N"):
            r = c["replication"][k]
            L.append(f"- {names[k]}: QFL minus DS-CL {r['diff']:+.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]: {r['reading']} "
                     "(fresh episodes and later code: a replication, not a rerun)")
    L += ["", "## Recovery by the privileged edits (diagnostics, not mitigations)", ""]
    rc = c["recovery"]
    L.append(json.dumps(rc) if rc.get("reported") is False else
             f"Ratios {rc['ratios']}; class {rc['class']}.")
    L += ["", "## Section 11 decision text", ""]
    for loc, v in c["section11"].items():
        comp = v["compose"]
        if comp["kind"] == "same":
            L.append(f"- {loc}: {v['text']['same']} (both references)")
        else:
            L.append(f"- {loc}: claim (neutral reference): {v['text']['claim (neutral reference)']}; beside it "
                     f"(goal-blind reference): {v['text']['beside (goal-blind reference)']}; stated per reference: "
                     f"{', '.join(comp['stated_per_reference'])}; direction: {comp.get('direction')}")
    L.append(f"\nInterpreted reference for this model: {res['interpreted_reference']}.")
    if "secondary" in res and "contrasts" in res["secondary"]:
        L += ["", "## Secondary contrasts (descriptive, no family)", ""]
        for k, r in res["secondary"]["contrasts"].items():
            L.append(f"- {k}: {_fmt(r)}")
        L.append(f"- L384: {json.dumps(res['secondary']['L384'])}")
    if res.get("mechanisms"):
        L += ["", "## Mechanisms in the loop (descriptive)", ""]
        for ro, mres in res["mechanisms"].items():
            L.append(f"- {ro}: {json.dumps(mres['per_episode'])}")
    if "b1_style_replication" in res:
        L += ["", "## Logged-state replication of B1 (descriptive)", "", json.dumps(res["b1_style_replication"], default=str)[:2000]]
    L += ["", "## Inputs", "", "```", json.dumps(prov, indent=1, default=str)[:6000], "```", ""]
    return "\n".join(L)


def provenance(run: dict) -> dict[str, Any]:
    return {"model": run["model"], "device": run["device"], "dev": run["dev"], "conf": run["conf"],
            "gates_sha256": run["gates_sha256"], "outcome_thresholds_sha256": run["taus"]["outcome_sha256"],
            "yesno_thresholds_sha256": run["taus"]["yesno_sha256"], "admitted": run["admitted"],
            "g2_dev_recomputed": {k: v["pass"] for k, v in run["g2_dev"].items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="QFL frozen analysis for one model, from its run outputs")
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True, choices=sorted(N_CONF))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run = load_run(Path(a.base), a.model)
    res = analyse_run(run)
    prov = provenance(run)
    res["inputs"] = prov
    od = Path(a.out) / a.model
    od.mkdir(parents=True, exist_ok=True)
    files = {"metrics.json": json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
             "report.md": report(res, prov)}
    for n, t in files.items():
        tmp = od / (n + ".tmp")
        tmp.write_text(t + ("\n" if not t.endswith("\n") else ""))
        os.replace(tmp, od / n)
    (od / "SHA256SUMS").write_text("".join(f"{_sha(od / n)}  {n}\n" for n in files))
    print(a.model, {ro: v["assessable"] for ro, v in res["assessability"].items()})
    return res


if __name__ == "__main__":
    main()
