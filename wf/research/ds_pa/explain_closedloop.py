"""Arithmetic decomposition of closed-loop execution cost.

The identity is the logger in ``run_episode_all_conditions``
(``closed_loop_depdag.py``). Each loop that receives a non-empty candidate
list executes one action. ``EnvState.step`` increments ``step_idx`` by one.
That action is exactly one of:

- fail: not feasible. ``n_fails += 1``. Trace ``ok`` is false.
- unnecessary success: feasible and cost-to-go does not fall.
  ``n_unnecessary_actions += 1``. This counter is written by the current
  logger for every proposer.
- progress success: feasible and cost-to-go falls. No separate counter.

So, when the counter is stored,

    steps_used = n_fails + n_unnecessary_actions + n_progress
    n_progress = n_ok - n_unnecessary_actions
    n_ok = count of trace steps with ok true
    steps_used = len(trace)

On a won episode the net cost-to-go drop equals ``opt_steps``. Development
logs, where the unnecessary counter is present, satisfy ``n_progress =
opt_steps`` on every won episode, which is the unit drop per progress step.

``topdown_chain`` does not split productive versus unnecessary successes.
On the development population (seed 20261219) ``n_unnecessary_actions`` is 0
on every topdown episode. Confirmatory topdown logs omit the field. Every
confirmatory topdown episode is won and

    steps_used = n_fails + opt_steps.

A second partition uses only flags the logger writes on the trace. It sums
to ``steps_used``:

    steps_used = fallback + feasible_accepted + infeasible_accepted
                 + singleton + unthresholded

``fallback`` is ``fb`` true (no candidate cleared the threshold; rank 0 is
executed). ``feasible_accepted`` / ``infeasible_accepted`` are the executed
candidate when it is the first accepted candidate and it is feasible /
infeasible. ``singleton`` is the ``len(cands) == 1`` branch, which does not
compute acceptance. ``unthresholded`` is ``none``, ``oracle``, or ``argmax``
with more than one candidate. These five are mutually exclusive.

``n_fails`` is not a sixth addend. It equals

    infeasible_accepted + fallback_fail + singleton_fail + unthresholded_fail.

The logged counters ``n_feas_acc`` and ``n_infeas_acc`` count accepted
candidates, not executed steps, and are not terms in the step identity.

An arithmetic split is not a causal mediation estimate.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds_pa.analyze_dscl import paired_boot_and_flip

WORKTREE = Path(__file__).resolve().parents[3]
ARCHIVE = Path(
    os.environ.get(
        "DSPA_RUNS_DIR",
        str(WORKTREE.parent / "text-wm-runs-archive" / "research_2026-12" / "DSPA" / "runs"),
    )
)
OUT_DIR = WORKTREE / "notes" / "research" / "DS" / "explanatory" / "closedloop"

DSCL_MODELS = ("qwen3.5-9b", "mistral-7b-v0.3", "qwen3-8b", "gemma4-31b-it")
LLM_MODEL = "qwen3.5-9b"
PAIRED_CONDS = ("none", "oracle", "blind", "aware", "neutral", "swapped")
TASK_CONDS = ("blind", "aware", "neutral")
DEPTHS = (2, 3, 4)
MODES = ("explicit", "history_only")
KINDS = (
    "fallback",
    "feasible_accepted",
    "infeasible_accepted",
    "singleton",
    "unthresholded",
)
# Point estimates locked to the frozen metrics JSON (4 d.p.).
PUBLISHED_DSCL_STEPS_AB = {
    "qwen3.5-9b": 2.6778,
    "mistral-7b-v0.3": -0.2222,
    "qwen3-8b": -2.0167,
    "gemma4-31b-it": 0.0889,
}
PUBLISHED_LLM_AB = {
    "steps_used": -0.1333,
    "n_fails": 0.9583,
    "n_unnecessary_actions": -0.9917,
}
PUBLISHED_QWEN_DEPTH = {
    "explicit_d2": 1.933,
    "explicit_d3": 2.6,
    "explicit_d4": 3.667,
    "history_only_d2": 2.0,
    "history_only_d3": 2.167,
    "history_only_d4": 3.7,
}
GATE_ATOL = 1e-3

# Okabe–Ito, distinguished by hatch as well as colour.
PALETTE = {
    "fallback": "#E69F00",
    "feasible_accepted": "#0072B2",
    "infeasible_accepted": "#D55E00",
    "singleton": "#56B4E9",
    "unthresholded": "#009E73",
    "total": "#000000",
    "n_fails": "#D55E00",
    "n_unnecessary_actions": "#CC79A7",
    "n_progress": "#009E73",
    "explicit": "#0072B2",
    "history_only": "#E69F00",
}
HATCH = {
    "fallback": "\\\\",
    "feasible_accepted": "",
    "infeasible_accepted": "xx",
    "singleton": "..",
    "unthresholded": "++",
    "total": "//",
    "n_fails": "xx",
    "n_unnecessary_actions": "..",
    "n_progress": "",
    "explicit": "",
    "history_only": "\\\\",
}


def classify_step(step: dict[str, Any]) -> str:
    """Mutually exclusive decision kind from the logger's trace flags."""
    if step.get("fb"):
        return "fallback"
    acc = (step.get("scores") or {}).get("acc")
    if acc is not None:
        feas = bool(step["feas"][step["chosen_idx"]])
        return "feasible_accepted" if feas else "infeasible_accepted"
    if len(step["cands"]) == 1:
        return "singleton"
    return "unthresholded"


def kitagawa(count_a: float, count_b: float, vol_a: float, vol_b: float) -> dict[str, float]:
    """Two orders of ``Δ(r·v) = r_base·Δv + v_other·Δr``.

    ``blind_base`` prices the volume gap at the baseline rate.
    ``aware_base`` prices it at the aware rate. Both sum to ``count_a - count_b``.
    """
    ra = count_a / vol_a
    rb = count_b / vol_b
    dvol = vol_a - vol_b
    dcount = count_a - count_b
    blind_volume = rb * dvol
    blind_rate = vol_a * (ra - rb)
    aware_volume = ra * dvol
    aware_rate = vol_b * (ra - rb)
    return {
        "delta_count": dcount,
        "blind_base_volume": blind_volume,
        "blind_base_rate": blind_rate,
        "aware_base_volume": aware_volume,
        "aware_base_rate": aware_rate,
        "blind_base_sum_minus_delta": blind_volume + blind_rate - dcount,
        "aware_base_sum_minus_delta": aware_volume + aware_rate - dcount,
    }


def _load_jsonl(model_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(model_dir.glob("episodes_shard*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def summarize_episode(row: dict[str, Any], regime: str) -> tuple[dict[str, Any], dict[str, int]]:
    """Collapse one logged episode to counters plus integer identity residuals."""
    trace = row.get("trace") or []
    residuals: dict[str, int] = {}
    kinds = {k: 0 for k in KINDS}
    n_ok = n_fail = 0
    fb_fail = sing_fail = un_fail = 0
    feas_acc = infeas_acc = feas_tot = infeas_tot = 0
    length_mismatch = 0
    prem = 0
    next_ok = rep_imm = rep_earlier = 0
    failed_seen: list[str] = []
    cands_sum = 0
    goal = f"craft {row.get('goal_item', '')}"
    for i, step in enumerate(trace):
        kind = classify_step(step)
        kinds[kind] += 1
        ok = bool(step["ok"])
        if ok:
            n_ok += 1
        else:
            n_fail += 1
            if step["action"] == goal:
                prem += 1
        if kind == "fallback" and not ok:
            fb_fail += 1
        elif kind == "singleton" and not ok:
            sing_fail += 1
        elif kind == "unthresholded" and not ok:
            un_fail += 1
        acc = (step.get("scores") or {}).get("acc")
        if acc is not None:
            if not (len(acc) == len(step["feas"]) == len(step["cands"])):
                length_mismatch += 1
            else:
                for flag, feas in zip(acc, step["feas"]):
                    if feas:
                        feas_tot += 1
                        if flag:
                            feas_acc += 1
                    else:
                        infeas_tot += 1
                        if flag:
                            infeas_acc += 1
        cands_sum += len(step["cands"])
        if not ok:
            if i + 1 < len(trace) and trace[i + 1]["ok"]:
                next_ok += 1
            if i + 1 < len(trace) and trace[i + 1]["action"] == step["action"]:
                rep_imm += 1
            if step["action"] in failed_seen:
                rep_earlier += 1
            failed_seen.append(step["action"])

    steps = int(row["steps_used"])
    fails = int(row["n_fails"])
    residuals["len_trace"] = len(trace) - steps
    residuals["trace_fails"] = n_fail - fails
    residuals["execution"] = steps - fails - n_ok
    residuals["trace_fb"] = n_fb_count(trace) - int(row["n_all_rejected_fallback"])
    residuals["kind_sum"] = sum(kinds.values()) - steps
    residuals["fail_parts"] = (
        kinds["infeasible_accepted"] + fb_fail + sing_fail + un_fail - fails
    )
    residuals["length_mismatch"] = length_mismatch
    residuals["premature"] = prem - int(row["n_premature_goal_craft"])
    residuals["feas_acc"] = feas_acc - int(row["n_feas_acc"])
    residuals["infeas_acc"] = infeas_acc - int(row["n_infeas_acc"])
    residuals["feas_tot"] = feas_tot - int(row["n_feas_tot"])
    residuals["infeas_tot"] = infeas_tot - int(row["n_infeas_tot"])

    unnec_logged = "n_unnecessary_actions" in row
    unnec = int(row["n_unnecessary_actions"]) if unnec_logged else None
    if unnec_logged:
        assert unnec is not None
        residuals["unnec_exceeds_ok"] = max(0, unnec - n_ok)
        residuals["progress_split"] = steps - fails - unnec - (n_ok - unnec)
        if row["won"]:
            residuals["won_progress_opt"] = steps - fails - unnec - int(row["opt_steps"])
    elif row["won"]:
        residuals["won_opt"] = steps - fails - int(row["opt_steps"])

    if "n_decision_steps" in row:
        residuals["decision_steps"] = int(row["n_decision_steps"]) - steps
    if "n_errors_followed_by_ok" in row:
        residuals["errors_followed"] = int(row["n_errors_followed_by_ok"]) - next_ok

    logged_proposer = row.get("proposer")
    if logged_proposer is not None and logged_proposer != regime:
        residuals["proposer_label"] = 1
    else:
        residuals["proposer_label"] = 0

    n_ok_progress = (n_ok - unnec) if unnec is not None else None
    record = {
        "game_id": row["game_id"],
        "cond": row["cond"],
        "depth": int(row["depth"]),
        "obs_mode": row["obs_mode"],
        "won": bool(row["won"]),
        "censored": bool(row["censored"]),
        "steps_used": steps,
        "n_fails": fails,
        "n_ok": n_ok,
        "opt_steps": int(row["opt_steps"]),
        "n_unnecessary_actions": unnec,
        "n_progress": n_ok_progress,
        "n_decision_steps": int(row["n_decision_steps"]) if "n_decision_steps" in row else None,
        "n_premature_goal_craft": int(row["n_premature_goal_craft"]),
        "n_premature_goal_proposed": (
            int(row["n_premature_goal_proposed"]) if "n_premature_goal_proposed" in row else None
        ),
        "n_useful_prereq_proposed": (
            int(row["n_useful_prereq_proposed"]) if "n_useful_prereq_proposed" in row else None
        ),
        "n_parse_fallback": int(row["n_parse_fallback"]) if "n_parse_fallback" in row else None,
        "n_useful_rejected": int(row["n_useful_rejected"]),
        "n_all_rejected_fallback": int(row["n_all_rejected_fallback"]),
        "n_feas_tot": int(row["n_feas_tot"]),
        "n_infeas_tot": int(row["n_infeas_tot"]),
        "n_feas_acc": int(row["n_feas_acc"]),
        "n_infeas_acc": int(row["n_infeas_acc"]),
        "n_cands_tot": int(row["n_cands_tot"]) if "n_cands_tot" in row else None,
        "trace_cands_sum": cands_sum,
        "trace_steps": len(trace),
        "rec_next_ok": next_ok,
        "rec_repeat_immediate": rep_imm,
        "rec_repeat_earlier": rep_earlier,
        "fallback_fail": fb_fail,
        "singleton_fail": sing_fail,
        "unthresholded_fail": un_fail,
        "regime": regime,
        "unnec_logged": unnec_logged,
    }
    for kind in KINDS:
        record[f"step_{kind}"] = kinds[kind]
    return record, residuals


def n_fb_count(trace: list[dict[str, Any]]) -> int:
    return sum(1 for step in trace if step.get("fb"))


def load_regime(model_dir: Path, regime: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = _load_jsonl(model_dir)
    records: list[dict[str, Any]] = []
    max_abs = 0
    worst = ""
    n_unnec_pos = 0
    n_unnec_logged = 0
    unnec_sum = 0
    primary_unthresholded = 0
    by_check: dict[str, int] = defaultdict(int)
    for row in rows:
        rec, residuals = summarize_episode(row, regime)
        records.append(rec)
        if rec["unnec_logged"]:
            n_unnec_logged += 1
            unnec_sum += int(rec["n_unnecessary_actions"] or 0)
            if rec["n_unnecessary_actions"]:
                n_unnec_pos += 1
        if rec["cond"] in TASK_CONDS:
            primary_unthresholded += rec["step_unthresholded"]
        for name, value in residuals.items():
            by_check[name] = max(by_check[name], abs(int(value)))
            if abs(int(value)) > max_abs:
                max_abs = abs(int(value))
                worst = f"{name}={int(value)} game={rec['game_id']} cond={rec['cond']}"
    audit = {
        "n_episodes": len(records),
        "max_abs_residual": max_abs,
        "worst": worst,
        "max_abs_by_check": dict(by_check),
        "n_unnecessary_logged": n_unnec_logged,
        "n_unnecessary_positive": n_unnec_pos,
        "unnecessary_sum": unnec_sum,
        "primary_unthresholded_steps": primary_unthresholded,
        "censored": int(sum(1 for r in records if r["censored"])),
        "won": int(sum(1 for r in records if r["won"])),
    }
    return records, audit


def index_records(records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, dict[str, Any]]], int]:
    by: dict[str, dict[str, dict[str, Any]]] = {}
    dups = 0
    for rec in records:
        slot = by.setdefault(rec["game_id"], {})
        if rec["cond"] in slot:
            dups += 1
        slot[rec["cond"]] = rec
    return by, dups


def paired_ids(by: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    return sorted(g for g, conds in by.items() if all(c in conds for c in PAIRED_CONDS))


def stratum_ids(
    by: dict[str, dict[str, dict[str, Any]]],
    ids: list[str],
    depth: int | None = None,
    obs_mode: str | None = None,
) -> list[str]:
    out = []
    for gid in ids:
        blind = by[gid]["blind"]
        if depth is not None and blind["depth"] != depth:
            continue
        if obs_mode is not None and blind["obs_mode"] != obs_mode:
            continue
        out.append(gid)
    return out


def _exact_diffs(
    by: dict[str, dict[str, dict[str, Any]]], ids: list[str], c1: str, c0: str, field: str
) -> list[float] | None:
    diffs: list[float] = []
    for gid in ids:
        va = by[gid][c1][field]
        vb = by[gid][c0][field]
        if va is None or vb is None:
            return None
        diffs.append(float(va) - float(vb))
    return diffs


def _field_summary(diffs: list[float], boot: bool) -> dict[str, Any]:
    exact = float(sum(diffs) / len(diffs))
    if not boot:
        return {"n": len(diffs), "mean": round(exact, 4), "mean_exact": exact}
    summary = paired_boot_and_flip(np.asarray(diffs, dtype=float))
    summary.pop("p_flip_raw", None)
    summary["mean_exact"] = exact
    return summary


def _level_means(
    by: dict[str, dict[str, dict[str, Any]]], ids: list[str], cond: str, fields: tuple[str, ...]
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for field in fields:
        vals = [by[g][cond][field] for g in ids]
        if any(v is None for v in vals):
            out[field] = None
        else:
            out[field] = float(sum(vals) / len(vals))
    return out


def _kitagawa_block(
    levels: dict[str, dict[str, float | None]], c1: str, c0: str, count_field: str, vol_field: str
) -> dict[str, float] | None:
    ca, cb = levels[c1][count_field], levels[c0][count_field]
    va, vb = levels[c1][vol_field], levels[c0][vol_field]
    if None in (ca, cb, va, vb) or va == 0 or vb == 0:
        return None
    raw = kitagawa(float(ca), float(cb), float(va), float(vb))
    return {k: round(float(v), 6) for k, v in raw.items()}


def build_stratum(
    by: dict[str, dict[str, dict[str, Any]]],
    ids: list[str],
    fields: tuple[str, ...],
    boot: bool,
) -> dict[str, Any]:
    level_fields = (
        "steps_used",
        "n_fails",
        "n_ok",
        "opt_steps",
        "n_decision_steps",
        "n_unnecessary_actions",
        "n_progress",
    )
    levels = {cond: _level_means(by, ids, cond, level_fields) for cond in TASK_CONDS}
    censored = {cond: int(sum(1 for g in ids if by[g][cond]["censored"])) for cond in TASK_CONDS}
    contrasts: dict[str, Any] = {}
    for c1, c0, name in (
        ("aware", "blind", "aware_vs_blind"),
        ("aware", "neutral", "aware_vs_neutral"),
    ):
        block: dict[str, Any] = {"n": len(ids), "reference": c0, "fields": {}}
        for field in fields:
            diffs = _exact_diffs(by, ids, c1, c0, field)
            block["fields"][field] = None if diffs is None else _field_summary(diffs, boot=boot)
        ref_steps = levels[c0]["steps_used"]
        opt = levels[c0]["opt_steps"]
        d_steps = None if block["fields"]["steps_used"] is None else block["fields"]["steps_used"]["mean_exact"]
        block["norm_by_reference_steps"] = None if not ref_steps else round(d_steps / ref_steps, 6)
        block["norm_by_opt_steps"] = None if not opt else round(d_steps / opt, 6)
        ref_dec = levels[c0]["n_decision_steps"]
        block["norm_by_reference_decisions"] = (
            None if not ref_dec else round(d_steps / ref_dec, 6)
        )
        block["decision_count_field"] = (
            "n_decision_steps" if ref_dec is not None else "absent_use_steps_used_via_trace_length"
        )
        # Volume for the rate split is steps_used, which equals the decision
        # count wherever that counter is stored and equals len(trace) everywhere.
        block["fail_kitagawa"] = _kitagawa_block(levels, c1, c0, "n_fails", "steps_used")
        block["unnecessary_kitagawa"] = _kitagawa_block(
            levels, c1, c0, "n_unnecessary_actions", "steps_used"
        )
        contrasts[name] = block
    return {"n": len(ids), "censored": censored, "levels": _round_levels(levels), "contrasts": contrasts}


def _round_levels(levels: dict[str, dict[str, float | None]]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for cond, fields in levels.items():
        out[cond] = {k: (None if v is None else round(float(v), 6)) for k, v in fields.items()}
    return out


CONTRAST_FIELDS = (
    "steps_used",
    "n_fails",
    "n_ok",
    "opt_steps",
    "n_unnecessary_actions",
    "n_progress",
    "n_decision_steps",
    "step_fallback",
    "step_feasible_accepted",
    "step_infeasible_accepted",
    "step_singleton",
    "step_unthresholded",
    "fallback_fail",
    "singleton_fail",
    "unthresholded_fail",
    "n_all_rejected_fallback",
    "n_useful_rejected",
    "n_premature_goal_craft",
)


def _opposite_signs(cell: dict[str, Any]) -> bool:
    fields = cell["contrasts"]["aware_vs_blind"]["fields"]
    fails = fields["n_fails"]["mean_exact"]
    unnec = fields["n_unnecessary_actions"]["mean_exact"]
    if fails is None or unnec is None:
        return False
    return (fails > 0 and unnec < 0) or (fails < 0 and unnec > 0)


def _ratio(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return round(num / den, 6)


def condition_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    def mean(field: str) -> float | None:
        vals = [r[field] for r in rows]
        if any(v is None for v in vals):
            return None
        return round(float(sum(vals) / n), 6)

    if all(r["n_cands_tot"] is not None and r["n_decision_steps"] not in (None, 0) for r in rows):
        mean_k = round(
            sum(int(r["n_cands_tot"]) for r in rows) / sum(int(r["n_decision_steps"]) for r in rows),
            6,
        )
        mean_k_source = "n_cands_tot/n_decision_steps"
    else:
        den = sum(r["trace_steps"] for r in rows)
        mean_k = round(sum(r["trace_cands_sum"] for r in rows) / den, 6) if den else None
        mean_k_source = "trace_candidate_lists"
    fails = sum(r["n_fails"] for r in rows)
    return {
        "n": n,
        "censored": int(sum(1 for r in rows if r["censored"])),
        "won": int(sum(1 for r in rows if r["won"])),
        "steps_mean": mean("steps_used"),
        "fails_mean": mean("n_fails"),
        "unnecessary_mean": mean("n_unnecessary_actions"),
        "progress_mean": mean("n_progress"),
        "opt_mean": mean("opt_steps"),
        "decision_steps_mean": mean("n_decision_steps"),
        "composition": {
            "useful_prereq_proposed_per_ep": mean("n_useful_prereq_proposed"),
            "feasible_candidates_per_ep": mean("n_feas_tot"),
            "infeasible_candidates_per_ep": mean("n_infeas_tot"),
            "premature_goal_executed_per_ep": mean("n_premature_goal_craft"),
            "premature_goal_proposed_per_ep": mean("n_premature_goal_proposed"),
            "parse_fallback_per_ep": mean("n_parse_fallback"),
            "mean_k": mean_k,
            "mean_k_source": mean_k_source,
            "useful_rejected_per_ep": mean("n_useful_rejected"),
            "all_rejected_fallback_per_ep": mean("n_all_rejected_fallback"),
            "feasible_accepted_candidates_per_ep": mean("n_feas_acc"),
            "infeasible_accepted_candidates_per_ep": mean("n_infeas_acc"),
        },
        "recovery": {
            "n_fails": int(fails),
            "fraction_next_step_ok": _ratio(sum(r["rec_next_ok"] for r in rows), fails),
            "repeat_immediate_rate": _ratio(sum(r["rec_repeat_immediate"] for r in rows), fails),
            "repeat_earlier_fail_rate": _ratio(sum(r["rec_repeat_earlier"] for r in rows), fails),
            "denominator": "all failed steps, including terminal fails",
        },
        "step_kind_means": {f"step_{k}": mean(f"step_{k}") for k in KINDS},
    }


def _model_block(records: list[dict[str, Any]], boot_top: bool) -> dict[str, Any]:
    by, dups = index_records(records)
    ids = paired_ids(by)
    if dups:
        raise RuntimeError(f"duplicate game/condition rows: {dups}")
    top = build_stratum(by, ids, CONTRAST_FIELDS, boot=boot_top)
    cells = {}
    for mode in MODES:
        for depth in DEPTHS:
            cells[f"{mode}_d{depth}"] = build_stratum(
                by, stratum_ids(by, ids, depth=depth, obs_mode=mode), CONTRAST_FIELDS, boot=False
            )
    by_depth = {
        str(depth): build_stratum(by, stratum_ids(by, ids, depth=depth), CONTRAST_FIELDS, boot=False)
        for depth in DEPTHS
    }
    by_mode = {
        mode: build_stratum(by, stratum_ids(by, ids, obs_mode=mode), CONTRAST_FIELDS, boot=False)
        for mode in MODES
    }
    conditions = {}
    for cond in TASK_CONDS:
        conditions[cond] = condition_block([by[g][cond] for g in ids])
    # Blind vs none is the frozen competence gate. Point estimate only here;
    # the frozen verdict is not reopened.
    bnone = _exact_diffs(by, ids, "blind", "none", "steps_used")
    assert bnone is not None
    return {
        "n_paired": len(ids),
        "duplicate_rows": dups,
        "overall": top,
        "cells": cells,
        "by_depth": by_depth,
        "by_obs_mode": by_mode,
        "conditions": conditions,
        "blind_vs_none_steps": _field_summary(bnone, boot=boot_top),
    }


def _published_errors(block: dict[str, Any], targets: dict[str, float]) -> dict[str, float]:
    errors = {}
    fields = block["overall"]["contrasts"]["aware_vs_blind"]["fields"]
    for field, target in targets.items():
        got = fields[field]["mean_exact"]
        errors[field] = abs(float(got) - float(target))
    return errors


def assemble() -> dict[str, Any]:
    dev_audits = {}
    for model in DSCL_MODELS:
        _, audit = load_regime(ARCHIVE / "dscl_dev_td" / model, "topdown_chain")
        dev_audits[f"topdown_chain/{model}"] = audit
    _, llm_dev_audit = load_regime(ARCHIVE / "dscl_dev_llm" / LLM_MODEL, "llm")
    dev_audits[f"llm/{LLM_MODEL}"] = llm_dev_audit

    dscl_models = {}
    dscl_audits = {}
    for model in DSCL_MODELS:
        records, audit = load_regime(ARCHIVE / "dscl_depdag" / model, "topdown_chain")
        dscl_audits[model] = audit
        dscl_models[model] = _model_block(records, boot_top=True)
    llm_records, llm_audit = load_regime(ARCHIVE / "dscl_llm_depdag" / LLM_MODEL, "llm")
    llm_block = _model_block(llm_records, boot_top=True)

    dscl_errors = {
        model: _published_errors(dscl_models[model], {"steps_used": target})
        for model, target in PUBLISHED_DSCL_STEPS_AB.items()
    }
    llm_errors = _published_errors(llm_block, PUBLISHED_LLM_AB)
    identity_max = max(
        max(a["max_abs_residual"] for a in dscl_audits.values()),
        llm_audit["max_abs_residual"],
        max(a["max_abs_residual"] for a in dev_audits.values()),
    )
    gate_ok = identity_max == 0 and all(v["steps_used"] < GATE_ATOL for v in dscl_errors.values()) and all(
        v < GATE_ATOL for v in llm_errors.values()
    )
    depth_errors = {}
    qwen_cells = dscl_models["qwen3.5-9b"]["cells"]
    for key, target in PUBLISHED_QWEN_DEPTH.items():
        exact = qwen_cells[key]["contrasts"]["aware_vs_blind"]["fields"]["steps_used"]["mean_exact"]
        depth_errors[key] = abs(round(exact, 3) - target)

    fa = llm_block["overall"]["contrasts"]["aware_vs_blind"]["fields"]["n_fails"]["mean_exact"]
    ua = llm_block["overall"]["contrasts"]["aware_vs_blind"]["fields"]["n_unnecessary_actions"]["mean_exact"]
    pa = llm_block["overall"]["contrasts"]["aware_vs_blind"]["fields"]["n_progress"]["mean_exact"]
    sa = llm_block["overall"]["contrasts"]["aware_vs_blind"]["fields"]["steps_used"]["mean_exact"]

    topdown_fail_equals_steps = {}
    for model, block in dscl_models.items():
        fields = block["overall"]["contrasts"]["aware_vs_blind"]["fields"]
        topdown_fail_equals_steps[model] = round(
            abs(fields["n_fails"]["mean_exact"] - fields["steps_used"]["mean_exact"]), 8
        )
    dev_topdown_unnec = sum(
        dev_audits[f"topdown_chain/{model}"]["unnecessary_sum"] for model in DSCL_MODELS
    )
    splits_unnecessary = dev_topdown_unnec != 0

    metrics: dict[str, Any] = {
        "identity": {
            "execution_when_unnecessary_logged": "steps_used = n_fails + n_unnecessary_actions + n_progress",
            "progress_definition": "n_progress = n_ok - n_unnecessary_actions",
            "trace": "steps_used = len(trace) = n_fails + n_ok",
            "topdown_confirmatory": "steps_used = n_fails + opt_steps",
            "topdown_splits_unnecessary": splits_unnecessary,
            "development_topdown_unnecessary_sum": dev_topdown_unnec,
            "decision_partition": (
                "steps_used = step_fallback + step_feasible_accepted + step_infeasible_accepted"
                " + step_singleton + step_unthresholded"
            ),
            "fail_parts": (
                "n_fails = step_infeasible_accepted + fallback_fail + singleton_fail + unthresholded_fail"
            ),
            "candidate_counters_are_not_step_terms": (
                "n_feas_acc and n_infeas_acc count accepted candidates, not executed steps"
            ),
            "won_when_unnecessary_logged": "n_progress = opt_steps",
            "max_abs_residual_confirmatory_and_development": identity_max,
            "confirmatory_audits": {"dscl": dscl_audits, "dscl_llm": llm_audit},
        },
        "definitions": {
            "population": (
                "Paired games that contain none, oracle, blind, aware, neutral, and swapped. "
                "Censored episodes stay in every mean."
            ),
            "development_population": "dscl_dev_td and dscl_dev_llm, seed 20261219. Definitions only.",
            "recovery_next_ok": (
                "Fraction of failed steps whose next trace step has ok true. "
                "Terminal fails stay in the denominator."
            ),
            "repeat_immediate": (
                "Fraction of failed steps whose next trace step has the same action string. "
                "Terminal fails stay in the denominator."
            ),
            "repeat_earlier": (
                "Fraction of failed steps whose action string already failed earlier in the episode."
            ),
            "kitagawa": (
                "Accounting identity on ratios of means. blind_base prices Δdecisions at the "
                "baseline fail rate. aware_base prices Δdecisions at the aware fail rate. "
                "Not a scaling law and not a causal split."
            ),
            "per_decision_normalizer": (
                "n_decision_steps when the logger stored it, and always mean baseline steps_used "
                "and mean baseline opt_steps. Confirmatory topdown omitted n_decision_steps. "
                "len(trace) = steps_used on those logs, and development logs have "
                "n_decision_steps = steps_used, so the step gap is a gap in decision count."
            ),
        },
        "gate": {
            "passed": gate_ok,
            "atol": GATE_ATOL,
            "published_dscl_steps_aware_minus_blind": PUBLISHED_DSCL_STEPS_AB,
            "published_llm_aware_minus_blind": PUBLISHED_LLM_AB,
            "abs_error_dscl_steps": dscl_errors,
            "abs_error_llm": llm_errors,
            "qwen_depth_cell_abs_error_vs_published_3dp": depth_errors,
            "llm_steps_used_gate": "not assessable",
            "llm_steps_used_gate_note": (
                "The frozen DS-CL-LLM steps_used gate failed. This file does not reopen it. "
                "The recomputed aware−blind interval is descriptive. "
                "secondary_diagnostics.json reports a fails upper CI of +1.725 from a different "
                "Monte Carlo seed; the point estimate is the matched quantity."
            ),
        },
        "development": {
            "seed": 20261219,
            "role": "Labelled development population for the identity. No threshold was fit.",
            "audits": dev_audits,
        },
        "dscl": {
            "proposer": "topdown_chain",
            "unnecessary_counter": "absent on confirmatory logs; identically zero on development logs",
            "models": dscl_models,
        },
        "dscl_llm": {
            "proposer": "llm",
            "model": LLM_MODEL,
            "models": {LLM_MODEL: llm_block},
        },
        "interpretation": {
            "arithmetic_split_is_causal_mediation": False,
            "llm_delta_fails": fa,
            "llm_delta_unnecessary": ua,
            "llm_delta_progress": pa,
            "llm_delta_steps": sa,
            "llm_abs_unnecessary_over_abs_fails": abs(ua) / abs(fa),
            "llm_fail_plus_unnecessary": fa + ua,
            "topdown_abs_fail_minus_steps": topdown_fail_equals_steps,
            "opposition_inside_topdown_chain": splits_unnecessary
            or any(v != 0 for v in topdown_fail_equals_steps.values()),
            "opposition_inside_topdown_reason": (
                "The unnecessary term is 0 at every model, depth, and observation mode. "
                "The fail term equals the step term."
            ),
            "llm_cells_opposite_fail_and_unnecessary": [
                key for key, cell in llm_block["cells"].items()
                if _opposite_signs(cell)
            ],
            "llm_cells_same_sign_fail_and_unnecessary": [
                key for key, cell in llm_block["cells"].items()
                if not _opposite_signs(cell)
            ],
            "cross_proposer_comparison": "confounded",
            "confounders": [
                "proposer (topdown_chain versus llm)",
                "episode seed (20261218 versus 20261220)",
                "episodes per depth×mode cell (30 versus 20)",
                "censoring (0 on confirmatory topdown versus the LLM censored counts)",
                "LLM arm is qwen3.5-9b only",
            ],
        },
    }
    return _clean(metrics)


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    return obj


def confirmatory_gate_numbers() -> dict[str, Any]:
    """Point estimates and the max identity residual, without bootstrap."""
    out: dict[str, Any] = {"dscl": {}, "max_abs_residual": 0, "singleton_steps_primary_qwen": 0}
    worst_audit = 0
    for model in DSCL_MODELS:
        records, audit = load_regime(ARCHIVE / "dscl_depdag" / model, "topdown_chain")
        worst_audit = max(worst_audit, audit["max_abs_residual"])
        by, _ = index_records(records)
        ids = paired_ids(by)
        diffs = _exact_diffs(by, ids, "aware", "blind", "steps_used")
        assert diffs is not None
        cens = {cond: int(sum(1 for g in ids if by[g][cond]["censored"])) for cond in TASK_CONDS}
        out["dscl"][model] = {
            "n": len(ids),
            "steps_aware_minus_blind": float(sum(diffs) / len(diffs)),
            "censored": cens,
        }
        if model == "qwen3.5-9b":
            out["singleton_steps_primary_qwen"] = int(
                sum(
                    by[g][c]["step_singleton"]
                    for g in ids
                    for c in TASK_CONDS
                )
            )
            four = 0
            steps = 0
            for g in ids:
                for c in TASK_CONDS:
                    rec = by[g][c]
                    steps += rec["steps_used"]
                    four += (
                        rec["step_fallback"]
                        + rec["step_feasible_accepted"]
                        + rec["step_infeasible_accepted"]
                    )
            out["qwen_primary_steps"] = steps
            out["qwen_primary_four_kinds"] = four
    records, audit = load_regime(ARCHIVE / "dscl_llm_depdag" / LLM_MODEL, "llm")
    worst_audit = max(worst_audit, audit["max_abs_residual"])
    by, _ = index_records(records)
    ids = paired_ids(by)
    llm = {"n": len(ids)}
    for field in ("steps_used", "n_fails", "n_unnecessary_actions"):
        diffs = _exact_diffs(by, ids, "aware", "blind", field)
        assert diffs is not None
        llm[field] = float(sum(diffs) / len(diffs))
    llm["censored"] = {cond: int(sum(1 for g in ids if by[g][cond]["censored"])) for cond in TASK_CONDS}
    out["llm"] = llm
    dev_max = 0
    for model in DSCL_MODELS:
        _, audit = load_regime(ARCHIVE / "dscl_dev_td" / model, "topdown_chain")
        dev_max = max(dev_max, audit["max_abs_residual"])
    _, audit = load_regime(ARCHIVE / "dscl_dev_llm" / LLM_MODEL, "llm")
    dev_max = max(dev_max, audit["max_abs_residual"])
    out["max_abs_residual"] = worst_audit
    out["development_max_abs_residual"] = dev_max
    return out


def _fmt(value: Any, signed: bool = True, digits: int = 4) -> str:
    if value is None:
        return "not logged"
    number = float(value)
    if signed:
        return f"{number:+.{digits}f}"
    return f"{number:.{digits}f}"


def _mean(block: dict[str, Any], contrast: str, field: str) -> Any:
    return block["contrasts"][contrast]["fields"][field]["mean"]


def _ci(block: dict[str, Any], contrast: str, field: str) -> str:
    summary = block["contrasts"][contrast]["fields"][field]
    if "ci95" not in summary:
        return ""
    lo, hi = summary["ci95"]
    return f" [{_fmt(lo)}, {_fmt(hi)}]"


def write_report(metrics: dict[str, Any], path: Path) -> None:
    g = metrics["gate"]
    ident = metrics["identity"]
    interp = metrics["interpretation"]
    lines: list[str] = []
    lines.append("# Closed-loop execution-cost decomposition")
    lines.append("")
    lines.append("## Identity")
    lines.append("")
    lines.append(
        "Each non-empty proposal executes one action, and `EnvState.step` increments "
        "`step_idx` by one. The logger's trace has one record per executed action."
    )
    lines.append("")
    lines.append(
        f"On every confirmatory and development episode, `{ident['trace']}`. "
        f"The maximum absolute residual across those checks is "
        f"{ident['max_abs_residual_confirmatory_and_development']}."
    )
    lines.append("")
    dev_unnec = ident["development_topdown_unnecessary_sum"]
    opt_bits = []
    for model, block in metrics["dscl"]["models"].items():
        opt_bits.append(f"`{model}` {_fmt(_mean(block['overall'], 'aware_vs_blind', 'opt_steps'))}")
    won_bits = []
    for model, audit in ident["confirmatory_audits"]["dscl"].items():
        won_bits.append(f"`{model}` {audit['won']}/{audit['n_episodes']} won, {audit['censored']} censored")
    lines.append(
        "`topdown_chain` does not split productive versus unnecessary successes. "
        f"Development episodes (seed {metrics['development']['seed']}) store `n_unnecessary_actions`. "
        f"The sum of that counter across topdown development episodes is {dev_unnec}. "
        "Confirmatory topdown logs omit the field. "
        f"Confirmatory topdown win counts: {'; '.join(won_bits)}. "
        f"`{ident['topdown_confirmatory']}`. "
        f"Aware−blind `opt_steps`: {', '.join(opt_bits)}. "
        "The step gap equals the fail gap."
    )
    lines.append("")
    lines.append(
        "The LLM proposer stores the split. "
        f"`{ident['execution_when_unnecessary_logged']}`, with `{ident['progress_definition']}`. "
        f"On every won episode, `{ident['won_when_unnecessary_logged']}`."
    )
    lines.append("")
    lines.append(
        "A second partition, from the trace flags the logger writes, also sums to `steps_used`: "
        f"`{ident['decision_partition']}`. "
        "Singleton is the `len(cands) == 1` branch, which does not score acceptance. "
        "Leaving singleton out leaves a nonzero residual equal to the singleton count. "
        f"`{ident['fail_parts']}`. "
        f"{ident['candidate_counters_are_not_step_terms']}."
    )
    lines.append("")
    lines.append("## Gate")
    lines.append("")
    lines.append(
        "Primary means include censored episodes. "
        f"The published point estimates match within {g['atol']}."
        if g["passed"]
        else "The published point estimates do not match. Decomposition stopped."
    )
    lines.append("")
    lines.append("| Regime | Model | N | Censored aware / blind / neutral | Aware−blind steps | Published |")
    lines.append("|---|---|---:|---|---:|---:|")
    for model, target in g["published_dscl_steps_aware_minus_blind"].items():
        block = metrics["dscl"]["models"][model]["overall"]
        cens = block["censored"]
        lines.append(
            f"| topdown_chain | `{model}` | {block['n']} | "
            f"{cens['aware']} / {cens['blind']} / {cens['neutral']} | "
            f"{_fmt(_mean(block, 'aware_vs_blind', 'steps_used'))}{_ci(block, 'aware_vs_blind', 'steps_used')} | "
            f"{_fmt(target)} |"
        )
    llm = metrics["dscl_llm"]["models"][LLM_MODEL]["overall"]
    cens = llm["censored"]
    pub = g["published_llm_aware_minus_blind"]
    lines.append(
        f"| llm | `{LLM_MODEL}` | {llm['n']} | "
        f"{cens['aware']} / {cens['blind']} / {cens['neutral']} | "
        f"{_fmt(_mean(llm, 'aware_vs_blind', 'steps_used'))}{_ci(llm, 'aware_vs_blind', 'steps_used')} | "
        f"{_fmt(pub['steps_used'])} |"
    )
    lines.append("")
    lines.append(
        f"DS-CL-LLM aware−blind fails {_fmt(_mean(llm, 'aware_vs_blind', 'n_fails'))}"
        f"{_ci(llm, 'aware_vs_blind', 'n_fails')} "
        f"(published {_fmt(pub['n_fails'])}); "
        f"unnecessary {_fmt(_mean(llm, 'aware_vs_blind', 'n_unnecessary_actions'))} "
        f"(published {_fmt(pub['n_unnecessary_actions'])})."
    )
    lines.append("")
    bnone = metrics["dscl_llm"]["models"][LLM_MODEL]["blind_vs_none_steps"]
    lines.append(
        f"The DS-CL-LLM `steps_used` gate remains not assessable. "
        f"Recomputed blind−none steps are {_fmt(bnone['mean'])} "
        f"[{_fmt(bnone['ci95'][0])}, {_fmt(bnone['ci95'][1])}]. "
        f"{g['llm_steps_used_gate_note']}"
    )
    lines.append("")
    lines.append("## Aware−blind and aware−neutral components")
    lines.append("")
    lines.append(
        "Topdown components are the decision-rule step kinds. They sum to the step gap. "
        "The execution gap is the fail gap."
    )
    lines.append("")
    lines.append(
        "| Model | Contrast | Δ steps | Δ fails | Δ fallback | Δ feasible-accepted | Δ infeasible-accepted | Δ singleton |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for model, block in metrics["dscl"]["models"].items():
        overall = block["overall"]
        for contrast in ("aware_vs_blind", "aware_vs_neutral"):
            lines.append(
                f"| `{model}` | {contrast} | "
                f"{_fmt(_mean(overall, contrast, 'steps_used'))} | "
                f"{_fmt(_mean(overall, contrast, 'n_fails'))} | "
                f"{_fmt(_mean(overall, contrast, 'step_fallback'))} | "
                f"{_fmt(_mean(overall, contrast, 'step_feasible_accepted'))} | "
                f"{_fmt(_mean(overall, contrast, 'step_infeasible_accepted'))} | "
                f"{_fmt(_mean(overall, contrast, 'step_singleton'))} |"
            )
    lines.append("")
    lines.append(
        "LLM components are the logged execution kinds. "
        "`Δ steps = Δ fails + Δ unnecessary + Δ progress`."
    )
    lines.append("")
    lines.append("| Contrast | Δ steps | Δ fails | Δ unnecessary | Δ progress | Δ opt_steps |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for contrast in ("aware_vs_blind", "aware_vs_neutral"):
        lines.append(
            f"| {contrast} | {_fmt(_mean(llm, contrast, 'steps_used'))} | "
            f"{_fmt(_mean(llm, contrast, 'n_fails'))} | "
            f"{_fmt(_mean(llm, contrast, 'n_unnecessary_actions'))} | "
            f"{_fmt(_mean(llm, contrast, 'n_progress'))} | "
            f"{_fmt(_mean(llm, contrast, 'opt_steps'))} |"
        )
    lines.append("")
    lines.append("## Depth and observation mode")
    lines.append("")
    lines.append(
        "Same contrasts inside depth 2, 3, and 4 and inside `explicit` versus `history_only`. "
        "Per-decision columns divide the aware−blind step gap by mean reference `steps_used` "
        "and by mean reference `opt_steps`. Confirmatory topdown has no `n_decision_steps` field. "
        "Where the field exists it equals `steps_used`, so dividing by reference decisions "
        "matches dividing by reference steps."
    )
    lines.append("")
    lines.append(
        "| Model | Cell | N | Cens. A/B | Δ steps | Δ fails | Δ steps / blind steps | Δ steps / opt | "
        "Fail volume (blind rate) | Fail rate (aware volume) |"
    )
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for model, block in metrics["dscl"]["models"].items():
        for key, cell in block["cells"].items():
            ab = cell["contrasts"]["aware_vs_blind"]
            kit = ab["fail_kitagawa"]
            lines.append(
                f"| `{model}` | {key} | {cell['n']} | "
                f"{cell['censored']['aware']}/{cell['censored']['blind']} | "
                f"{_fmt(_mean(cell, 'aware_vs_blind', 'steps_used'))} | "
                f"{_fmt(_mean(cell, 'aware_vs_blind', 'n_fails'))} | "
                f"{_fmt(ab['norm_by_reference_steps'])} | {_fmt(ab['norm_by_opt_steps'])} | "
                f"{_fmt(kit['blind_base_volume'])} | {_fmt(kit['blind_base_rate'])} |"
            )
    lines.append("")
    lines.append("Aware−neutral inside the same topdown cells. The execution gap remains the fail gap.")
    lines.append("")
    lines.append(
        "| Model | Cell | N | Δ steps | Δ fails | Δ fallback | Δ feasible-accepted | Δ infeasible-accepted | Δ singleton |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for model, block in metrics["dscl"]["models"].items():
        for key, cell in block["cells"].items():
            lines.append(
                f"| `{model}` | {key} | {cell['n']} | "
                f"{_fmt(_mean(cell, 'aware_vs_neutral', 'steps_used'))} | "
                f"{_fmt(_mean(cell, 'aware_vs_neutral', 'n_fails'))} | "
                f"{_fmt(_mean(cell, 'aware_vs_neutral', 'step_fallback'))} | "
                f"{_fmt(_mean(cell, 'aware_vs_neutral', 'step_feasible_accepted'))} | "
                f"{_fmt(_mean(cell, 'aware_vs_neutral', 'step_infeasible_accepted'))} | "
                f"{_fmt(_mean(cell, 'aware_vs_neutral', 'step_singleton'))} |"
            )
    lines.append("")
    lines.append("LLM proposer, Qwen3.5-9B, aware−blind cells. Censored episodes remain in the cell means.")
    lines.append("")
    lines.append(
        "| Cell | N | Cens. A/B | Δ steps | Δ fails | Δ unnecessary | Δ progress | "
        "Δ steps / blind steps | Δ steps / opt | Δ steps / blind decisions |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, cell in metrics["dscl_llm"]["models"][LLM_MODEL]["cells"].items():
        ab = cell["contrasts"]["aware_vs_blind"]
        lines.append(
            f"| {key} | {cell['n']} | {cell['censored']['aware']}/{cell['censored']['blind']} | "
            f"{_fmt(_mean(cell, 'aware_vs_blind', 'steps_used'))} | "
            f"{_fmt(_mean(cell, 'aware_vs_blind', 'n_fails'))} | "
            f"{_fmt(_mean(cell, 'aware_vs_blind', 'n_unnecessary_actions'))} | "
            f"{_fmt(_mean(cell, 'aware_vs_blind', 'n_progress'))} | "
            f"{_fmt(ab['norm_by_reference_steps'])} | {_fmt(ab['norm_by_opt_steps'])} | "
            f"{_fmt(ab['norm_by_reference_decisions'])} |"
        )
    lines.append("")
    lines.append("LLM proposer, aware−neutral cells.")
    lines.append("")
    lines.append("| Cell | N | Δ steps | Δ fails | Δ unnecessary | Δ progress |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key, cell in metrics["dscl_llm"]["models"][LLM_MODEL]["cells"].items():
        lines.append(
            f"| {key} | {cell['n']} | "
            f"{_fmt(_mean(cell, 'aware_vs_neutral', 'steps_used'))} | "
            f"{_fmt(_mean(cell, 'aware_vs_neutral', 'n_fails'))} | "
            f"{_fmt(_mean(cell, 'aware_vs_neutral', 'n_unnecessary_actions'))} | "
            f"{_fmt(_mean(cell, 'aware_vs_neutral', 'n_progress'))} |"
        )
    lines.append("")
    lines.append("### Per-decision accounting of the fail count, by depth")
    lines.append("")
    lines.append(
        "For every DS-CL model the step gap equals the fail gap, and `steps_used` equals the "
        "decision count. The fail gap therefore splits into more decisions, priced at the blind "
        "fail rate, and a higher or lower fail rate, priced at the aware decision count. "
        "The other order is reported beside it. This is an accounting identity on ratios of means."
    )
    lines.append("")
    lines.append(
        "| Model | Depth | N | Δ steps | / blind steps | / opt | "
        "Volume at blind rate | Rate at aware volume | Volume at aware rate | Rate at blind volume |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model, block in metrics["dscl"]["models"].items():
        for depth, cell in block["by_depth"].items():
            ab = cell["contrasts"]["aware_vs_blind"]
            kit = ab["fail_kitagawa"]
            lines.append(
                f"| `{model}` | {depth} | {cell['n']} | "
                f"{_fmt(_mean(cell, 'aware_vs_blind', 'steps_used'))} | "
                f"{_fmt(ab['norm_by_reference_steps'])} | {_fmt(ab['norm_by_opt_steps'])} | "
                f"{_fmt(kit['blind_base_volume'])} | {_fmt(kit['blind_base_rate'])} | "
                f"{_fmt(kit['aware_base_volume'])} | {_fmt(kit['aware_base_rate'])} |"
            )
    lines.append("")
    lines.append("## Candidate composition")
    lines.append("")
    lines.append(
        "Counters are means per episode on the paired population. "
        "`mean K` is `n_cands_tot / n_decision_steps` when both counters exist, "
        "and otherwise the mean length of the logged candidate lists. "
        "Useful-prerequisite proposals, premature-goal proposals, and parse fallbacks are "
        "reported only when the logger stored them. Feasible and infeasible totals count "
        "candidates on scored steps, which excludes singletons."
    )
    lines.append("")
    comp_header = (
        "| Regime | Model | Cond | Useful prereq | Feasible cands | Infeasible cands | "
        "Premature executed | Premature proposed | Parse fallback | Mean K | "
        "Useful rejected | All-rejected fallback |"
    )
    lines.append(comp_header)
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    regimes = [("topdown_chain", metrics["dscl"]["models"]), ("llm", metrics["dscl_llm"]["models"])]
    for regime, models in regimes:
        for model, block in models.items():
            for cond, cond_block in block["conditions"].items():
                c = cond_block["composition"]
                lines.append(
                    f"| {regime} | `{model}` | {cond} | "
                    f"{_fmt(c['useful_prereq_proposed_per_ep'], signed=False)} | "
                    f"{_fmt(c['feasible_candidates_per_ep'], signed=False)} | "
                    f"{_fmt(c['infeasible_candidates_per_ep'], signed=False)} | "
                    f"{_fmt(c['premature_goal_executed_per_ep'], signed=False)} | "
                    f"{_fmt(c['premature_goal_proposed_per_ep'], signed=False)} | "
                    f"{_fmt(c['parse_fallback_per_ep'], signed=False)} | "
                    f"{_fmt(c['mean_k'], signed=False, digits=3)} | "
                    f"{_fmt(c['useful_rejected_per_ep'], signed=False)} | "
                    f"{_fmt(c['all_rejected_fallback_per_ep'], signed=False)} |"
                )
    lines.append("")
    lines.append("## Recovery")
    lines.append("")
    lines.append(metrics["definitions"]["recovery_next_ok"])
    lines.append(metrics["definitions"]["repeat_immediate"])
    lines.append(metrics["definitions"]["repeat_earlier"])
    lines.append("")
    lines.append(
        "| Regime | Model | Cond | Failed steps | Next step ok | Immediate same action | Earlier same failed action |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for regime, models in regimes:
        for model, block in models.items():
            for cond, cond_block in block["conditions"].items():
                r = cond_block["recovery"]
                lines.append(
                    f"| {regime} | `{model}` | {cond} | {r['n_fails']} | "
                    f"{_fmt(r['fraction_next_step_ok'], signed=False)} | "
                    f"{_fmt(r['repeat_immediate_rate'], signed=False)} | "
                    f"{_fmt(r['repeat_earlier_fail_rate'], signed=False)} |"
                )
    lines.append("")
    lines.append("## What the arithmetic does not identify")
    lines.append("")
    lines.append("An arithmetic split is not a causal mediation estimate.")
    lines.append("")
    lines.append(
        f"Inside the LLM regime the aware−blind fail term is {_fmt(interp['llm_delta_fails'])} "
        f"steps per episode and the unnecessary term is {_fmt(interp['llm_delta_unnecessary'])}. "
        f"The absolute unnecessary term is {_fmt(interp['llm_abs_unnecessary_over_abs_fails'], signed=False)} "
        f"times the absolute fail term. Their sum is {_fmt(interp['llm_fail_plus_unnecessary'])} "
        f"steps per episode. The progress term is {_fmt(interp['llm_delta_progress'])}, and the "
        f"step gap is {_fmt(interp['llm_delta_steps'])}. "
        "Opposite signs of those two terms hold in "
        + ", ".join(f"`{c}`" for c in interp["llm_cells_opposite_fail_and_unnecessary"])
        + ". The same sign holds in "
        + ", ".join(f"`{c}`" for c in interp["llm_cells_same_sign_fail_and_unnecessary"])
        + "."
    )
    lines.append("")
    lines.append(
        "That opposition does not appear inside `topdown_chain`. "
        f"{interp['opposition_inside_topdown_reason']} "
        "The absolute difference between the fail gap and the step gap is "
        + ", ".join(f"`{m}` {v}" for m, v in interp["topdown_abs_fail_minus_steps"].items())
        + "."
    )
    lines.append("")
    lines.append(
        "The cross-architecture comparison is confounded: "
        + "; ".join(interp["confounders"])
        + "."
    )
    lines.append("")
    lines.append("## Development population")
    lines.append("")
    lines.append(metrics["development"]["role"])
    lines.append("")
    lines.append("| Slice | Episodes | Max abs residual | Unnecessary sum | Episodes with unnecessary > 0 |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, audit in metrics["development"]["audits"].items():
        lines.append(
            f"| `{name}` | {audit['n_episodes']} | {audit['max_abs_residual']} | "
            f"{audit['unnecessary_sum']} | {audit['n_unnecessary_positive']} |"
        )
    lines.append("")
    lines.append("## Figures")
    lines.append("")
    lines.append(
        "- `figures/qwen35_ab_components.pdf` and `.png`: Qwen3.5 aware−blind step components "
        "under `topdown_chain` and under the LLM proposer."
    )
    lines.append(
        "- `figures/qwen35_depth_norm.pdf` and `.png`: Qwen3.5 topdown step gap by depth, "
        "with the gap divided by mean blind `steps_used` and by mean `opt_steps`."
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_figures(metrics: dict[str, Any], fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    qwen = metrics["dscl"]["models"]["qwen3.5-9b"]["overall"]["contrasts"]["aware_vs_blind"]
    llm = metrics["dscl_llm"]["models"][LLM_MODEL]["overall"]["contrasts"]["aware_vs_blind"]
    left = [
        ("fallback", qwen["fields"]["step_fallback"]["mean"], "fallback"),
        ("feasible-accepted", qwen["fields"]["step_feasible_accepted"]["mean"], "feasible_accepted"),
        ("infeasible-accepted", qwen["fields"]["step_infeasible_accepted"]["mean"], "infeasible_accepted"),
        ("singleton", qwen["fields"]["step_singleton"]["mean"], "singleton"),
        ("steps (sum)", qwen["fields"]["steps_used"]["mean"], "total"),
    ]
    right = [
        ("fails", llm["fields"]["n_fails"]["mean"], "n_fails"),
        ("unnecessary", llm["fields"]["n_unnecessary_actions"]["mean"], "n_unnecessary_actions"),
        ("progress", llm["fields"]["n_progress"]["mean"], "n_progress"),
        ("steps (sum)", llm["fields"]["steps_used"]["mean"], "total"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), constrained_layout=True)
    _barh(axes[0], left, "topdown_chain")
    _barh(axes[1], right, "LLM proposer")
    fig.suptitle("Qwen3.5-9B aware − blind steps per episode", fontsize=11)
    _save(fig, fig_dir / "qwen35_ab_components")

    cells = metrics["dscl"]["models"]["qwen3.5-9b"]["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), constrained_layout=True)
    x = np.arange(len(DEPTHS))
    width = 0.36
    for ax, key, ylabel, title in (
        (axes[0], "steps", "Aware − blind steps per episode", "Step gap"),
        (axes[1], "norm", "Step gap / baseline", "Per-decision normalization"),
    ):
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"depth {d}" for d in DEPTHS])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    for i, mode in enumerate(MODES):
        steps = [
            cells[f"{mode}_d{d}"]["contrasts"]["aware_vs_blind"]["fields"]["steps_used"]["mean"]
            for d in DEPTHS
        ]
        by_steps = [
            cells[f"{mode}_d{d}"]["contrasts"]["aware_vs_blind"]["norm_by_reference_steps"]
            for d in DEPTHS
        ]
        by_opt = [
            cells[f"{mode}_d{d}"]["contrasts"]["aware_vs_blind"]["norm_by_opt_steps"]
            for d in DEPTHS
        ]
        offset = (i - 0.5) * width
        axes[0].bar(
            x + offset, steps, width=width, color=PALETTE[mode], hatch=HATCH[mode],
            edgecolor="black", linewidth=0.4, label=mode,
        )
        axes[1].bar(
            x + offset - width / 4, by_steps, width=width / 2, color=PALETTE[mode],
            edgecolor="black", linewidth=0.4, label=f"{mode} / blind steps",
        )
        axes[1].bar(
            x + offset + width / 4, by_opt, width=width / 2, color=PALETTE[mode],
            hatch="//", edgecolor="black", linewidth=0.4, label=f"{mode} / opt steps",
        )
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("Qwen3.5-9B topdown_chain step gap by depth", fontsize=11)
    _save(fig, fig_dir / "qwen35_depth_norm")


def _barh(ax: Any, rows: list[tuple[str, float, str]], title: str) -> None:
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    y = np.arange(len(rows))
    for i, (_lab, val, key) in enumerate(rows):
        ax.barh(
            i, val, color=PALETTE[key], hatch=HATCH[key], edgecolor="black",
            linewidth=0.4, height=0.72,
        )
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Steps per episode")
    ax.set_title(title)
    span = max(abs(v) for v in vals) if vals else 1.0
    pad = 0.08 * span
    for i, val in enumerate(vals):
        ax.text(
            val + (pad if val >= 0 else -pad),
            i,
            f"{val:+.3f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8,
        )
    lo = min(0.0, min(vals)) - 4 * pad
    hi = max(0.0, max(vals)) + 5 * pad
    ax.set_xlim(lo, hi)


def _save(fig: Any, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=160)
    fig.clf()


def write_checksums(root: Path) -> None:
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    lines = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(root).as_posix()}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_mismatch(metrics: dict[str, Any], path: Path) -> None:
    gate = metrics["gate"]
    lines = [
        "# Closed-loop decomposition mismatch",
        "",
        "The recomputed point estimates do not match the frozen JSON within 1e-3, "
        "or an identity residual is nonzero. No component figure is reported.",
        "",
        f"Gate passed: {gate['passed']}.",
        "",
        f"Absolute errors, DS-CL steps: `{json.dumps(gate['abs_error_dscl_steps'])}`.",
        "",
        f"Absolute errors, DS-CL-LLM: `{json.dumps(gate['abs_error_llm'])}`.",
        "",
        f"Max absolute identity residual: {metrics['identity']['max_abs_residual_confirmatory_and_development']}.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    metrics = assemble()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT_DIR / "figures"
    metrics_path = OUT_DIR / "metrics.json"
    report_path = OUT_DIR / "report.md"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not loaded["gate"]["passed"]:
        write_mismatch(loaded, report_path)
        return 2
    write_figures(loaded, fig_dir)
    write_report(loaded, report_path)
    write_checksums(OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
