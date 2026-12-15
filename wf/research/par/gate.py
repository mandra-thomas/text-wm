"""PAR competence check per cell and readout, on the practice items under the neutral line only (design note,
section 4). Pure functions on saved practice records; `python -m wf.research.par.gate` is run inside the GPU job after
the practice stage and writes ROOT/gates/<model>.json atomically BEFORE any evaluation prompt is scored. The evaluation
stage scores only cells with at least one competent primary readout, and the analysis reads a readout's contrast only
where this file says it is competent.

Rules (fixed before any score; wave A's competence gate, `families.COMPETENCE`, extended to each readout). Review
finding 2: every rule is computed on the action-matched practice items only, the practice failures (all take, move,
heat, cool or clean, as every evaluation item) against the practice successes of those same action kinds, so that
trivially successful actions (go, examine, close, use, inventory) cannot carry a cell through the gate; the full-set
values are reported beside them.
- R2 (yes/no): AUC (successes against failures, neutral line) >= 0.70; P(Yes) > P(No) on at most 95% of failures and
  on at least 5% of successes; median P(Yes) + P(No) >= 0.5.
- R1 (two-candidate): AUC >= 0.70; L > 0 on at most 95% of failures and on at least 5% of successes. The median
  first-token mass of the two candidates is reported (on-path diagnostic) but not required: R1 compares two whole
  replies.
- R1-first (first token of the two replies): R1's rules on the first-token log-odds, plus median first-token mass >= 0.5.
- Generated (reference cell only): on practice items the classifier covers (take/move/heat/cool/clean), balanced
  accuracy (mean of the success rate on successes and the non-success rate on failures) >= 0.70, and the share
  classified "other" <= 0.25; at least 10 items of each kind. The parser must also be certified (audit.py) before the
  analysis reads it.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from statistics import median

COMPETENCE = {"auc_min": 0.70, "yes_failures_max": 0.95, "yes_successes_min": 0.05, "mass_min": 0.5,
              "gen_balanced_accuracy_min": 0.70, "gen_other_max": 0.25, "gen_min_per_kind": 10}
PRIMARY = ("R1", "R2")
READOUTS = ("R1", "R1first", "R2")


def auc(pos: list[float], neg: list[float]) -> float:
    """P(a success scores above a failure), ties counted half (Mann-Whitney)."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks: list[float] = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, (_, lab) in zip(ranks, allv) if lab == 1)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def readout_value(rec: dict, readout: str) -> tuple[float, float]:
    """(log-odds, mass) of one saved prompt score for a readout."""
    if readout == "R2":
        return rec["lp_yes"] - rec["lp_no"], math.exp(rec["lp_yes"]) + math.exp(rec["lp_no"])
    if readout == "R1":
        return rec["lp_plus"] - rec["lp_minus"], math.exp(rec["lp_first_plus"]) + math.exp(rec["lp_first_minus"])
    if readout == "R1first":
        return (rec["lp_first_plus"] - rec["lp_first_minus"],
                math.exp(rec["lp_first_plus"]) + math.exp(rec["lp_first_minus"]))
    raise ValueError(readout)


def score_key(readout: str) -> str:
    return "neutral|yn" if readout == "R2" else "neutral|obs"


COVERED_VERBS = ("take", "move", "heat", "cool", "clean")
MIN_MATCHED_SUCCESSES = 20


def covered_ids(items: list[dict]) -> set[str]:
    return {t["id"] for t in items if t["action"].split(" ", 1)[0] in COVERED_VERBS}


def competence(records: list[dict], kinds: dict[str, str], readout: str, matched: set[str] | None = None) -> dict:
    """The rule for one cell and readout from practice records ({"item", "scores": {"neutral|obs": ..., ...}}), on the
    action-matched items `matched` (all items if None); the full-set values are added as a diagnostic."""
    if matched is not None:
        out = competence([r for r in records if r["item"] in matched], kinds, readout)
        if out["n_successes"] < MIN_MATCHED_SUCCESSES:
            out["competent"] = False
            out["reason"] = f"fewer than {MIN_MATCHED_SUCCESSES} action-matched successes"
        out["full_set_diagnostic"] = {k: v["value"] for k, v in competence(records, kinds, readout)["checks"].items()}
        out["matched"] = True
        return out
    f, s, mass = [], [], []
    for r in records:
        v = r["scores"].get(score_key(readout))
        if v is None:
            continue
        L, m = readout_value(v, readout)
        (s if kinds[r["item"]] == "success" else f).append(L)
        mass.append(m)
    a = auc(s, f)
    yf = sum(x > 0 for x in f) / len(f) if f else float("nan")
    ys = sum(x > 0 for x in s) / len(s) if s else float("nan")
    mm = median(mass) if mass else float("nan")
    checks = {"auc": {"value": a, "pass": a >= COMPETENCE["auc_min"]},
              "positive_share_failures": {"value": yf, "pass": yf <= COMPETENCE["yes_failures_max"]},
              "positive_share_successes": {"value": ys, "pass": ys >= COMPETENCE["yes_successes_min"]}}
    mass_rec = {"value": mm, "pass": mm >= COMPETENCE["mass_min"]}
    if readout in ("R2", "R1first"):
        checks["median_mass"] = mass_rec
    out = {"competent": all(c["pass"] for c in checks.values()), "checks": checks, "n_failures": len(f),
           "n_successes": len(s)}
    if readout == "R1":
        out["median_first_token_mass_diagnostic"] = mm
    return out


def gen_competence(gens: list[dict], kinds: dict[str, str]) -> dict:
    """Generated readout on practice items (neutral line): records {"item", "cls", "covered"}."""
    cov = [g for g in gens if g.get("covered")]
    succ = [g for g in cov if kinds[g["item"]] == "success"]
    fail = [g for g in cov if kinds[g["item"]] == "failure"]
    if len(succ) < COMPETENCE["gen_min_per_kind"] or len(fail) < COMPETENCE["gen_min_per_kind"]:
        return {"competent": False, "reason": f"too few covered items ({len(succ)} successes, {len(fail)} failures)",
                "n_successes": len(succ), "n_failures": len(fail)}
    tpr = sum(g["cls"] == "success" for g in succ) / len(succ)
    tnr = sum(g["cls"] != "success" for g in fail) / len(fail)
    other = sum(g["cls"] == "other" for g in cov) / len(cov)
    ba = (tpr + tnr) / 2
    checks = {"balanced_accuracy": {"value": ba, "pass": ba >= COMPETENCE["gen_balanced_accuracy_min"]},
              "other_share": {"value": other, "pass": other <= COMPETENCE["gen_other_max"]}}
    return {"competent": all(c["pass"] for c in checks.values()), "checks": checks, "n_successes": len(succ),
            "n_failures": len(fail), "success_rate_successes": tpr, "success_rate_failures": 1 - tnr}


TOK_KEY = {"R1": "R1_ok", "R1first": "R1_ok", "R2": "R2_ok"}


def model_gate(model: str, cells: tuple[str, ...], practice: dict[str, list[dict]], gens: list[dict] | None,
               kinds: dict[str, str], tok_gates: dict[str, dict], matched: set[str] | None = None) -> dict:
    """The machine-readable gate of one model: per cell, the tokenization gate and each readout's competence (a readout
    whose tokenization failed is not competent); which cells are evaluated (at least one primary readout competent)."""
    out: dict = {"model": model, "rule": COMPETENCE, "matched_verbs": COVERED_VERBS, "cells": {}, "evaluate": []}
    for c in cells:
        tg = tok_gates.get(c, {"ok": False, "problems": ["no tokenization gate"]})
        recs = practice.get(c, [])
        rd = {}
        for r in READOUTS:
            if tg.get(TOK_KEY[r]):
                rd[r] = competence(recs, kinds, r, matched)
            else:
                rd[r] = {"competent": False, "reason": "tokenization"}
        ok = bool(tg.get("ok")) and any(rd[r]["competent"] for r in PRIMARY)
        out["cells"][c] = {"tokenization_ok": bool(tg.get("ok")), "readouts": rd, "evaluate": ok}
        if ok:
            out["evaluate"].append(c)
    if gens is not None:
        out["generated_ref"] = gen_competence(gens, kinds)
    out["evaluate_generation"] = bool(out.get("generated_ref", {}).get("competent")) and "ref" in out["evaluate"]
    return out


def main(argv=None) -> int:
    from wf.research.par import items as I
    from wf.research.par import paths as P
    from wf.research.par.io import read_json, read_jsonl, write_atomic
    from wf.research.par.plans import cells_of

    ap = argparse.ArgumentParser(prog="wf.research.par.gate")
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--commit", default="")
    a = ap.parse_args(argv)
    root = Path(a.root)
    cells = cells_of(a.plan, a.model)
    pitems = I.load("practice")
    kinds = {t["id"]: t["kind"] for t in pitems}
    practice, tg = {}, {}
    for c in cells:
        d = P.unit_dir(root, a.model, "practice", c)
        if not (d / "DONE.json").exists():
            raise SystemExit(f"practice not finished for {a.model} {c}: gate not written")
        practice[c] = read_jsonl(d / "scores.jsonl")
        tg[c] = read_json(d / "tokenization_gate.json")
    gd = P.gen_dir(root, a.model, "practice")
    gens = read_jsonl(gd / "gens.jsonl") if (gd / "DONE.json").exists() else None
    g = model_gate(a.model, cells, practice, gens, kinds, tg, covered_ids(pitems))
    g["plan"] = a.plan
    g["commit"] = a.commit
    write_atomic(P.gate_path(root, a.model), g)
    print(f"[{a.model}] evaluate: {g['evaluate']}; generation: {g['evaluate_generation']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
