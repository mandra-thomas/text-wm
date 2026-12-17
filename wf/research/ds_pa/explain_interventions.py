"""Diagnostic fixed-trajectory splices on archived DepDAG confirmatory scores.

Each arm copies blind log-odds onto a subset of aware log-odds and re-decides
pv10 at the aware tau. The tau is the development FPR 0.10 value already used
by explain_decision. Nothing is refit. Arms are diagnostic, not deployable.
A fixed-trajectory splice is not a closed-loop effect.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds_pa.analyze_hx import (
    ARCHIVE,
    MODELS,
    ROOT,
    _jsonable,
    _slices,
    choose_states,
    load_pack,
    per_game,
    picks_from_scores,
    random_restore_mask,
)
from wf.research.ds_pa.explain_decision import (
    ITEMS,
    PUBLISHED,
    games_digest,
    observed_fields,
    policy_taus,
    write_sha256,
)

ARMS = (
    "suppressed_useful",
    "suppressed_works_not_useful",
    "inflated_fail",
)
SHAM_SEED = 20261217
N_SHAM = 20
GATE_TOL = 1e-4
OUT_DIR = Path(__file__).resolve().parents[3] / "notes/research/DS/explanatory/interventions"
SCORE_ROOTS = ("qual_depdag", "conf_depdag")

LIMITATION = (
    "Closed-loop counterfactual replay of these splices is not identified from the "
    "archived traces, because scores are stored on the realized path only. A successor "
    "state after a different action was not scored."
)


def count_matched_restore_mask(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Restore k indices out of n. The arguments are n, k, and rng only."""
    return random_restore_mask(n, k, rng)


def _accepts(scores: np.ndarray, tau: float) -> np.ndarray:
    return np.isfinite(scores) & (scores > tau)


def candidate_arm_mask(
    works: np.ndarray,
    useful: np.ndarray,
    scores_b: np.ndarray,
    scores_a: np.ndarray,
    tau_b: float,
    tau_a: float,
    arm: str,
) -> np.ndarray:
    """Candidates whose blind log-odds replace the aware log-odds. Diagnostic."""
    if arm not in ARMS:
        raise KeyError(arm)
    blind_acc = _accepts(scores_b, tau_b)
    aware_acc = _accepts(scores_a, tau_a)
    useful_f = np.asarray(useful, dtype=float)
    useful_known = np.isfinite(useful_f)
    useful_yes = useful_known & (useful_f >= 0.5)
    works_b = np.asarray(works, dtype=bool)
    if arm == "suppressed_useful":
        return useful_yes & blind_acc & (~aware_acc)
    if arm == "suppressed_works_not_useful":
        return useful_known & works_b & (~useful_yes) & blind_acc & (~aware_acc)
    return (~works_b) & aware_acc & (~blind_acc)


def splice_scores(scores_aware: np.ndarray, scores_blind: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hybrid = np.array(scores_aware, dtype=float, copy=True)
    chosen = np.asarray(mask, dtype=bool)
    hybrid[chosen] = np.asarray(scores_blind, dtype=float)[chosen]
    return hybrid


def episode_mean(state_vals: np.ndarray, pack) -> float:
    """Mean over games of the within-game sum. Same aggregation as explain_decision."""
    return float(per_game(np.asarray(state_vals, dtype=float), pack).mean())


def _r5(value: float) -> float:
    return round(float(value), 5)


def sham_generator(model_index: int, arm_index: int, draw: int) -> np.random.Generator:
    return np.random.default_rng([SHAM_SEED, int(model_index), int(arm_index), int(draw)])


def statewise_count_matched_mask(pack, arm_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Within each state, restore as many candidates as the arm marks in that state."""
    out = np.zeros(len(arm_mask), dtype=bool)
    marked = np.asarray(arm_mask, dtype=bool)
    for _s, lo, hi in _slices(pack):
        out[lo:hi] = count_matched_restore_mask(hi - lo, int(marked[lo:hi].sum()), rng)
    return out


def _endpoint_block(
    pack,
    picks_h: np.ndarray,
    picks_b: np.ndarray,
    picks_a: np.ndarray,
    regret: np.ndarray,
) -> dict[str, float]:
    fail_h = (~pack.works[picks_h]).astype(float)
    fail_b = (~pack.works[picks_b]).astype(float)
    fail_a = (~pack.works[picks_a]).astype(float)
    reg_h = np.asarray(regret, dtype=float)[picks_h]
    reg_b = np.asarray(regret, dtype=float)[picks_b]
    reg_a = np.asarray(regret, dtype=float)[picks_a]
    fail_level = episode_mean(fail_h, pack)
    regret_level = episode_mean(reg_h, pack)
    d_fail_a = episode_mean(fail_h - fail_a, pack)
    d_reg_a = episode_mean(reg_h - reg_a, pack)
    d_fail_b = episode_mean(fail_h - fail_b, pack)
    d_reg_b = episode_mean(reg_h - reg_b, pack)
    if abs((episode_mean(fail_a, pack) + d_fail_a) - fail_level) > 1e-8:
        raise RuntimeError("fail per-episode identity failed")
    if abs((episode_mean(reg_a, pack) + d_reg_a) - regret_level) > 1e-8:
        raise RuntimeError("regret per-episode identity failed")
    return {
        "fail_per_ep": fail_level,
        "regret_per_ep": regret_level,
        "delta_fail_per_ep_vs_aware": d_fail_a,
        "delta_regret_per_ep_vs_aware": d_reg_a,
        "delta_fail_per_ep_vs_blind": d_fail_b,
        "delta_regret_per_ep_vs_blind": d_reg_b,
    }


def _round_block(raw: dict[str, float]) -> dict[str, float]:
    return {key: _r5(val) for key, val in raw.items()}


def evaluate_mask(
    pack,
    mask: np.ndarray,
    tau_a: float,
    picks_b: np.ndarray,
    picks_a: np.ndarray,
    regret: np.ndarray,
) -> dict[str, float]:
    hybrid = splice_scores(pack.L["aware"], pack.L["blind"], mask)
    picks_h = picks_from_scores(pack, hybrid, tau_a, "pv10")
    return _endpoint_block(pack, picks_h, picks_b, picks_a, regret)


def _mean_blocks(blocks: list[dict[str, float]]) -> dict[str, float]:
    keys = blocks[0].keys()
    return {key: float(np.mean([block[key] for block in blocks])) for key in keys}


def sham_endpoints(
    pack,
    arm_mask: np.ndarray,
    tau_a: float,
    picks_b: np.ndarray,
    picks_a: np.ndarray,
    regret: np.ndarray,
    model_index: int,
    arm_index: int,
) -> dict[str, Any]:
    draws = [
        evaluate_mask(
            pack,
            statewise_count_matched_mask(pack, arm_mask, sham_generator(model_index, arm_index, draw)),
            tau_a,
            picks_b,
            picks_a,
            regret,
        )
        for draw in range(N_SHAM)
    ]
    mean_raw = _mean_blocks(draws)
    return {
        "label": "diagnostic",
        "deployable": False,
        "seed": SHAM_SEED,
        "seed_sequence": [SHAM_SEED, model_index, arm_index, "draw"],
        "n_draws": N_SHAM,
        "selection": (
            "within each state, the same count as the arm, drawn by a generator "
            "that receives only that count, the state length, and the seed"
        ),
        "mean": _round_block(mean_raw),
        "draws": draws,
    }


def _published_pv10(published: dict[str, Any], model: str) -> dict[str, float]:
    block = published[model]["decisions"]["pv10"]
    gap = block["aware_minus_blind"]
    return {
        "blind_fail_per_ep": float(block["blind_fail_per_ep"]),
        "blind_regret_per_ep": float(block["blind_regret_per_ep"]),
        "aware_fail_per_ep": float(gap["cond_fail_per_ep"]),
        "aware_regret_per_ep": float(gap["cond_regret_per_ep"]),
        "delta_fail_per_ep": float(gap["delta_fail_per_ep"]["estimate"]),
        "delta_regret_per_ep": float(gap["delta_regret_per_ep"]["estimate"]),
    }


def _load_model(model: str):
    items = ITEMS["depdag"]
    dirs = [ARCHIVE / root / model for root in SCORE_ROOTS]
    dev = load_pack(items, dirs, model, "qual")
    conf = load_pack(items, dirs, model, "confirmatory")
    useful, regret = observed_fields(items, "confirmatory")
    if len(useful) != len(conf.works) or len(regret) != len(conf.works):
        raise RuntimeError(f"{model}: observed fields are not aligned with the pack")
    n_useful_missing = int((~np.isfinite(useful)).sum())
    n_regret_missing = int((~np.isfinite(regret)).sum())
    if n_useful_missing or n_regret_missing:
        raise RuntimeError(
            f"{model}: confirmatory useful missing {n_useful_missing}, regret missing {n_regret_missing}; not imputed"
        )
    if not np.array_equal(conf.useful, useful >= 0.5):
        raise RuntimeError(f"{model}: pack useful disagrees with the observed useful field")
    if float(np.max(np.abs(conf.regret - regret))) > 0.0:
        raise RuntimeError(f"{model}: pack regret disagrees with the observed regret field")
    tau_b, tau_a = policy_taus(dev, "pv10", None)
    return conf, useful, regret, float(tau_b), float(tau_a)


def untouched_contrasts(pack, picks_b: np.ndarray, picks_a: np.ndarray, regret: np.ndarray) -> dict[str, float]:
    fail_b = (~pack.works[picks_b]).astype(float)
    fail_a = (~pack.works[picks_a]).astype(float)
    reg_b = np.asarray(regret, dtype=float)[picks_b]
    reg_a = np.asarray(regret, dtype=float)[picks_a]
    return {
        "blind_fail_per_ep": episode_mean(fail_b, pack),
        "aware_fail_per_ep": episode_mean(fail_a, pack),
        "blind_regret_per_ep": episode_mean(reg_b, pack),
        "aware_regret_per_ep": episode_mean(reg_a, pack),
        "delta_fail_per_ep": episode_mean(fail_a - fail_b, pack),
        "delta_regret_per_ep": episode_mean(reg_a - reg_b, pack),
    }


def _gate_row(model: str, raw: dict[str, float], tau_b: float, tau_a: float, published: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    got = {key: _r5(val) for key, val in raw.items()}
    exp = _published_pv10(published, model)
    mismatches = []
    for key in ("delta_fail_per_ep", "delta_regret_per_ep"):
        if abs(got[key] - exp[key]) > GATE_TOL:
            mismatches.append(f"{model} pv10 {key}: got {got[key]} published {exp[key]}")
    row = {
        "tau_blind": tau_b,
        "tau_aware": tau_a,
        "got": got,
        "published": exp,
        "matched": not mismatches,
    }
    return row, mismatches


def confirmatory_pv10_gate(published: dict[str, Any] | None = None) -> dict[str, Any]:
    """Untouched aware−blind pv10. Stops interpretation when a published estimate is missed."""
    if published is None:
        published = json.loads(PUBLISHED["depdag"].read_text())
    mismatches = []
    rows = {}
    for model in MODELS:
        conf, _useful, regret, tau_b, tau_a = _load_model(model)
        picks_b = choose_states(conf, "blind", "pv10", tau_b)
        picks_a = choose_states(conf, "aware", "pv10", tau_a)
        raw = untouched_contrasts(conf, picks_b, picks_a, regret)
        row, model_miss = _gate_row(model, raw, tau_b, tau_a, published)
        mismatches.extend(model_miss)
        rows[model] = row
    return {"passed": not mismatches, "tolerance": GATE_TOL, "mismatches": mismatches, "models": rows}


def _arm_record(
    pack,
    arm: str,
    arm_index: int,
    model_index: int,
    tau_b: float,
    tau_a: float,
    useful: np.ndarray,
    regret: np.ndarray,
    picks_b: np.ndarray,
    picks_a: np.ndarray,
) -> dict[str, Any]:
    mask = candidate_arm_mask(pack.works, useful, pack.L["blind"], pack.L["aware"], tau_b, tau_a, arm)
    raw = evaluate_mask(pack, mask, tau_a, picks_b, picks_a, regret)
    n_states = 0
    for _s, lo, hi in _slices(pack):
        if bool(mask[lo:hi].any()):
            n_states += 1
    sham = sham_endpoints(pack, mask, tau_a, picks_b, picks_a, regret, model_index, arm_index)
    return {
        "label": "diagnostic",
        "deployable": False,
        "n_candidates": int(mask.sum()),
        "n_states": n_states,
        **_round_block(raw),
        "sham": sham,
    }


def analyze(published: dict[str, Any] | None = None) -> dict[str, Any]:
    if published is None:
        published = json.loads(PUBLISHED["depdag"].read_text())
    loaded = []
    mismatches: list[str] = []
    rows: dict[str, Any] = {}
    for model in MODELS:
        bundle = _load_model(model)
        conf, _useful, regret, tau_b, tau_a = bundle
        picks_b = choose_states(conf, "blind", "pv10", tau_b)
        picks_a = choose_states(conf, "aware", "pv10", tau_a)
        raw = untouched_contrasts(conf, picks_b, picks_a, regret)
        row, model_miss = _gate_row(model, raw, tau_b, tau_a, published)
        mismatches.extend(model_miss)
        rows[model] = row
        loaded.append((bundle, picks_b, picks_a, raw))
    gate = {"passed": not mismatches, "tolerance": GATE_TOL, "mismatches": mismatches, "models": rows}
    payload: dict[str, Any] = {
        "estimand": (
            "fixed-trajectory splice: at each logged confirmatory state, replace a subset of "
            "aware log-odds with the blind log-odds and re-decide pv10 at the aware tau"
        ),
        "fixed_trajectory_is_closed_loop": False,
        "evidentiary_status": "diagnostic reanalysis of previously inspected games",
        "deployable": False,
        "no_new_threshold": True,
        "no_classifier": True,
        "arms_combined": False,
        "limitation": LIMITATION,
        "aggregation": (
            "per-game sum of state outcomes, then the mean over games, rounded to 5 decimals; "
            "the same aggregation as explain_decision"
        ),
        "acceptance": "L > tau, each condition at its own development FPR 0.10 tau",
        "tau_source": "explain_decision.policy_taus on DepDAG qual; not refit on confirmatory scores",
        "population": None,
        "gate": {k: v for k, v in gate.items() if k != "models"},
        "gate_models": gate["models"],
        "definitions": {
            "suppressed_useful": "useful==1, L_blind>tau_blind, and not L_aware>tau_aware",
            "suppressed_works_not_useful": "works==1, useful==0, L_blind>tau_blind, and not L_aware>tau_aware",
            "inflated_fail": "works==0, L_aware>tau_aware, and not L_blind>tau_blind",
            "sham": (
                f"count-matched inside each state, {N_SHAM} draws, "
                f"seed sequence [{SHAM_SEED}, model_index, arm_index, draw]; "
                "the mask function does not read works or useful"
            ),
            "redecision_tau": "aware tau",
        },
        "models": {},
    }
    if not gate["passed"]:
        payload["status"] = "not_assessable"
        payload["models"] = {}
        return payload
    items = ITEMS["depdag"]
    for model_index, model in enumerate(MODELS):
        (conf, useful, regret, tau_b, tau_a), picks_b, picks_a, raw_base = loaded[model_index]
        if payload["population"] is None:
            payload["population"] = {
                "domain": "depdag",
                "partition": "confirmatory",
                "items": str(items.relative_to(ROOT)),
                "score_dirs": list(SCORE_ROOTS),
                "n_games": len(conf.games),
                "n_states": len(conf.state_ids),
                "n_candidates": int(len(conf.works)),
                "game_ids_sha256": games_digest(conf.games),
                "policy": "pv10",
                "label": "diagnostic reanalysis of previously inspected games",
            }
        masks = [
            candidate_arm_mask(conf.works, useful, conf.L["blind"], conf.L["aware"], tau_b, tau_a, arm)
            for arm in ARMS
        ]
        overlap = masks[0] & masks[1] | masks[0] & masks[2] | masks[1] & masks[2]
        if bool(overlap.any()):
            raise RuntimeError(f"{model}: diagnostic arms overlap")
        arms = {}
        for arm_index, arm in enumerate(ARMS):
            arms[arm] = _arm_record(
                conf, arm, arm_index, model_index, tau_b, tau_a, useful, regret, picks_b, picks_a
            )
        payload["models"][model] = {
            "tau_blind": tau_b,
            "tau_aware": tau_a,
            "tau_refit_on_confirmatory": False,
            "untouched": {key: _r5(val) for key, val in raw_base.items()},
            "arms": arms,
        }
    payload["status"] = "diagnostic"
    return payload


def _fmt(value: float | None, digits: int = 5) -> str:
    if value is None:
        return "NA"
    return f"{value:+.{digits}f}"


def _fmt_u(value: float | None, digits: int = 5) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def _arm_row(name: str, block: dict[str, Any]) -> str:
    sham = block["sham"]["mean"]
    return (
        f"| {name} | {block['n_candidates']} | {block['n_states']} | "
        f"{_fmt_u(block['fail_per_ep'])} | {_fmt_u(block['regret_per_ep'])} | "
        f"{_fmt(block['delta_fail_per_ep_vs_aware'])} | {_fmt(block['delta_regret_per_ep_vs_aware'])} | "
        f"{_fmt(block['delta_fail_per_ep_vs_blind'])} | {_fmt(block['delta_regret_per_ep_vs_blind'])} | "
        f"{_fmt_u(sham['fail_per_ep'])} | {_fmt(sham['delta_fail_per_ep_vs_aware'])} | "
        f"{_fmt(sham['delta_regret_per_ep_vs_aware'])} | {_fmt(sham['delta_fail_per_ep_vs_blind'])} | "
        f"{_fmt(sham['delta_regret_per_ep_vs_blind'])} |"
    )


def render_report(payload: dict[str, Any]) -> str:
    pop = payload.get("population") or {}
    lines = [
        "# Diagnostic fixed-trajectory splices",
        "",
        (
            "A fixed-trajectory splice is not a closed-loop effect. On each logged DepDAG "
            "confirmatory state, one diagnostic arm copies blind log-odds onto a subset of the "
            "aware log-odds and re-decides pv10 at the aware tau. Every arm is diagnostic, not "
            "deployable. The games were already inspected. No new threshold was fit and no "
            "classifier was trained. The three arms and their count-matched shams are reported "
            "separately for every model."
        ),
        "",
        f"Limitation. {payload['limitation']} No closed-loop replay was run.",
        "",
        "## Population and gate",
        "",
    ]
    if payload.get("status") == "not_assessable":
        lines += [
            "The untouched aware−blind pv10 gate missed `notes/research/DS/dsq_depdag/metrics.json` by more than 1e-4. The splices are not interpreted.",
            "",
        ]
        for row in payload["gate"]["mismatches"]:
            lines.append(f"- {row}")
        lines.append("")
        return "\n".join(lines) + "\n"
    lines += [
        (
            f"DepDAG confirmatory, `{pop['items']}`, {pop['n_games']} games, {pop['n_states']} states, "
            f"{pop['n_candidates']} candidates. Score directories `{', '.join(pop['score_dirs'])}`. "
            f"Game-id SHA-256 `{pop['game_ids_sha256']}`."
        ),
        (
            "Taus are the DepDAG qual FPR 0.10 values from `explain_decision.policy_taus`. "
            "They are not refit on the confirmatory scores. Acceptance is `L > tau`. "
            "The re-decision uses the aware tau on the spliced scores."
        ),
        (
            "Fail and regret per episode are the mean over games of the within-game sum of state outcomes, "
            "the same aggregation as `explain_decision`. A delta versus aware is the spliced policy minus the untouched aware policy."
        ),
        "",
        (
            f"Gate passed. Untouched aware−blind pv10 fail and regret match "
            f"`notes/research/DS/dsq_depdag/metrics.json` within {payload['gate']['tolerance']}."
        ),
        "",
        "| model | tau blind | tau aware | fail aware−blind | published fail | regret aware−blind | published regret |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        row = payload["gate_models"][model]
        got = row["got"]
        exp = row["published"]
        lines.append(
            f"| `{model}` | {_fmt_u(row['tau_blind'], 5)} | {_fmt_u(row['tau_aware'], 5)} | "
            f"{_fmt(got['delta_fail_per_ep'])} | {_fmt(exp['delta_fail_per_ep'])} | "
            f"{_fmt(got['delta_regret_per_ep'])} | {_fmt(exp['delta_regret_per_ep'])} |"
        )
    lines += [
        "",
        "## Arm definitions",
        "",
        "Candidates are spliced only when the predicate below holds. Useful and regret are the observed item fields. Neither field is missing on this population, and neither is imputed.",
        "",
        "| arm | predicate |",
        "|---|---|",
        "| suppressed_useful | useful = 1, blind accepts (`L_blind > tau_blind`), aware rejects (`L_aware > tau_aware` is false) |",
        "| suppressed_works_not_useful | works = 1, useful = 0, blind accepts, aware rejects |",
        "| inflated_fail | works = 0, aware accepts, blind rejects |",
        "",
        (
            f"The sham for an arm restores the same number of candidates inside each state. "
            f"The {N_SHAM} draws use `numpy` generator seeds `[{SHAM_SEED}, model_index, arm_index, draw]`, "
            "with models and arms in the order below. The mask function takes the state length, the count, and the generator. "
            "It does not read works or useful. The reported sham figure is the mean of the 20 per-episode estimates."
        ),
        "",
        "## Spliced policies",
        "",
        "Each row is one diagnostic arm. Sham columns are means over 20 count-matched draws. Absolute levels are fail and regret per episode. Deltas are spliced minus untouched aware, and spliced minus blind.",
        "",
    ]
    header = (
        "| arm | n candidates | n states | fail/ep | regret/ep | "
        "Δfail vs aware | Δregret vs aware | Δfail vs blind | Δregret vs blind | "
        "sham fail/ep | sham Δfail vs aware | sham Δregret vs aware | sham Δfail vs blind | sham Δregret vs blind |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for model in MODELS:
        block = payload["models"][model]
        base = block["untouched"]
        lines += [
            f"### `{model}`",
            "",
            (
                f"Untouched blind fail/ep {_fmt_u(base['blind_fail_per_ep'])}, regret/ep {_fmt_u(base['blind_regret_per_ep'])}. "
                f"Untouched aware fail/ep {_fmt_u(base['aware_fail_per_ep'])}, regret/ep {_fmt_u(base['aware_regret_per_ep'])}."
            ),
            "",
            header,
            sep,
        ]
        for arm in ARMS:
            lines.append(_arm_row(arm, block["arms"][arm]))
        lines.append("")
    lines += [
        "The three arms are not combined, and no arm is selected as a winner.",
        "",
    ]
    return "\n".join(lines) + "\n"


def _write_mismatch(payload: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Mismatch", "", "No interpretation.", ""]
    lines += [f"- {row}" for row in payload["gate"]["mismatches"]]
    (OUT_DIR / "MISMATCH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    payload = analyze()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if payload.get("status") == "not_assessable":
        _write_mismatch(payload)
        raise SystemExit(2)
    mismatch = OUT_DIR / "MISMATCH.md"
    if mismatch.exists():
        mismatch.unlink()
    # Draws stay in the analysis object for audit of the mean; the written JSON
    # keeps the mean and the seed, which determine the reported sham.
    public = json.loads(json.dumps(_jsonable(payload)))
    for model_block in public["models"].values():
        for arm_block in model_block["arms"].values():
            arm_block["sham"].pop("draws", None)
    metrics_path = OUT_DIR / "metrics.json"
    report_path = OUT_DIR / "report.md"
    metrics_path.write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_report(public), encoding="utf-8")
    write_sha256(OUT_DIR, [metrics_path, report_path])
    qwen = public["models"]["qwen3.5-9b"]["arms"]
    print("GATE", "PASS")
    for arm in ARMS:
        block = qwen[arm]
        print(
            arm,
            "dfail_vs_aware",
            block["delta_fail_per_ep_vs_aware"],
            "sham",
            block["sham"]["mean"]["delta_fail_per_ep_vs_aware"],
            "fail",
            block["fail_per_ep"],
            "sham_fail",
            block["sham"]["mean"]["fail_per_ep"],
        )


if __name__ == "__main__":
    main()
