"""Decision-level explanatory analysis. Imports the frozen rules; does not retune them.

Development population: DepDAG qual, description only.
Evaluation populations are not used to choose a threshold or a classifier.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds_pa.analyze_dspa import _get_score, _open_read, load_scores
from wf.research.ds_pa.analyze_hx import (
    ARCHIVE,
    MODELS,
    POLS_FROZEN,
    ROOT,
    _jsonable,
    _slices,
    choose_states,
    classify_change,
    even_game,
    fit_tau,
    load_frozen_withlist_taus,
    load_pack,
    per_game,
    qual_features,
    reproduction,
    reversal_table,
)

CLASSES = ("fallback", "inflation", "suppression", "other")
CLASS_POLICIES = ("pv10", "pv20", "argmax", "vg10")
BAND_NAT = 0.5
QWEN = "qwen3.5-9b"
FROZEN_QWEN_NEUTRAL_PV10_FAIL = -0.053
QWEN_PV10_EXPECTED = {
    "n_changed": 386,
    "fallback": 86,
    "inflation": 39,
    "suppression": 183,
    "other": 78,
    "fail_harm": 129,
    "fail_benefit": 53,
    "class_fail_harm": {"fallback": 68, "inflation": 33, "suppression": 28, "other": 0},
    "class_fail_benefit": {"fallback": 0, "inflation": 0, "suppression": 0, "other": 53},
}

OUT_DIR = ROOT / "notes/research/DS/explanatory/decision"
ITEMS = {
    "depdag": ROOT / "data/ds_pa/depdag_v1.jsonl.gz",
    "house": ROOT / "data/ds_pa/house_qual_v1.jsonl.gz",
    "withlist": ROOT / "data/ds_pa/withlist_fresh_v1.jsonl.gz",
}
PUBLISHED = {
    "depdag": ROOT / "notes/research/DS/dsq_depdag/metrics.json",
    "house": ROOT / "notes/research/DS/dsq_house_d1/metrics.json",
    "withlist": ROOT / "notes/research/DS/dspa_withlist/metrics.json",
}

CHOSEN_PAIR_DEFINITION = (
    "On a mixed state with every blind and aware score finite, (a) is the "
    "aware-minus-blind change in the within-state mean margin: mean score on "
    "working candidates minus mean score on failing candidates. (b) is the "
    "aware-minus-blind change in the score margin of the blind-chosen action "
    "minus the aware-chosen action, "
    "(L_aware[i_blind] - L_aware[i_aware]) - (L_blind[i_blind] - L_blind[i_aware]). "
    "No cutoff is applied to either margin."
)


def class_severity(
    labels: np.ndarray,
    fail_gap: np.ndarray,
    regret_gap: np.ndarray | None,
    n_games: int,
    use_regret: bool,
) -> dict[str, Any]:
    """Per-class sums and means. Unchanged rows contribute only through the net sum."""
    labels = np.asarray(labels)
    fail_gap = np.asarray(fail_gap, dtype=float)
    blocks: dict[str, Any] = {}
    for name in CLASSES:
        mask = labels == name
        n = int(mask.sum())
        sum_fail = float(fail_gap[mask].sum()) if n else 0.0
        block: dict[str, Any] = {
            "n": n,
            "sum_fail_gap": sum_fail,
            "mean_fail_gap": None if n == 0 else sum_fail / n,
            "contribution_fail_per_ep": sum_fail / n_games if n_games else None,
        }
        if use_regret:
            rg = np.asarray(regret_gap, dtype=float)
            sum_reg = float(rg[mask].sum()) if n else 0.0
            block["sum_regret_gap"] = sum_reg
            block["mean_regret_gap"] = None if n == 0 else sum_reg / n
            block["contribution_regret_per_ep"] = sum_reg / n_games if n_games else None
        blocks[name] = block
    sum_fail_classes = float(sum(blocks[c]["sum_fail_gap"] for c in CLASSES))
    net_fail = float(fail_gap.sum())
    identity: dict[str, Any] = {
        "fail_sum_residual": sum_fail_classes - net_fail,
        "fail_contribution_residual": (sum_fail_classes / n_games if n_games else 0.0)
        - (net_fail / n_games if n_games else 0.0),
    }
    net: dict[str, Any] = {
        "n_games": int(n_games),
        "sum_fail_gap": net_fail,
        "contribution_fail_per_ep": net_fail / n_games if n_games else None,
    }
    if use_regret:
        rg = np.asarray(regret_gap, dtype=float)
        sum_reg_classes = float(sum(blocks[c]["sum_regret_gap"] for c in CLASSES))
        net_reg = float(rg.sum())
        identity["regret_sum_residual"] = sum_reg_classes - net_reg
        identity["regret_contribution_residual"] = (sum_reg_classes / n_games if n_games else 0.0) - (
            net_reg / n_games if n_games else 0.0
        )
        net["sum_regret_gap"] = net_reg
        net["contribution_regret_per_ep"] = net_reg / n_games if n_games else None
    return {"classes": blocks, "net": net, "identity": identity}


def mean_margin_change(scores_b: np.ndarray, scores_a: np.ndarray, works: np.ndarray) -> float | None:
    if not (np.all(np.isfinite(scores_b)) and np.all(np.isfinite(scores_a))):
        return None
    y = np.asarray(works, dtype=bool)
    if int(y.sum()) == 0 or int((~y).sum()) == 0:
        return None
    margin_b = float(scores_b[y].mean() - scores_b[~y].mean())
    margin_a = float(scores_a[y].mean() - scores_a[~y].mean())
    return margin_a - margin_b


def chosen_pair_margin_change(scores_b: np.ndarray, scores_a: np.ndarray, i_b: int, i_a: int) -> float | None:
    vals = (scores_b[i_b], scores_b[i_a], scores_a[i_b], scores_a[i_a])
    if not all(np.isfinite(v) for v in vals):
        return None
    pair_b = float(scores_b[i_b] - scores_b[i_a])
    pair_a = float(scores_a[i_b] - scores_a[i_a])
    return pair_a - pair_b


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return None
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _sign_stats(a: list[float], b: list[float]) -> dict[str, Any]:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    n = int(len(aa))
    if n == 0:
        return {
            "n": 0,
            "n_opposite_sign": 0,
            "n_same_sign": 0,
            "n_zero_margin": 0,
            "fraction_opposite_sign": None,
            "fraction_same_sign": None,
            "pearson_r": None,
            "mean_margin_change": None,
            "mean_chosen_pair_margin_change": None,
        }
    prod = np.sign(aa) * np.sign(bb)
    n_opp = int(np.sum(prod < 0))
    n_same = int(np.sum(prod > 0))
    n_zero = int(np.sum(prod == 0))
    return {
        "n": n,
        "n_opposite_sign": n_opp,
        "n_same_sign": n_same,
        "n_zero_margin": n_zero,
        "fraction_opposite_sign": n_opp / n,
        "fraction_same_sign": n_same / n,
        "pearson_r": pearson(aa, bb),
        "mean_margin_change": float(aa.mean()),
        "mean_chosen_pair_margin_change": float(bb.mean()),
    }


def policy_taus(dev, policy: str, frozen: dict[str, float] | None) -> tuple[float, float]:
    if frozen is not None:
        if policy in ("pv10", "vg10"):
            return float(frozen["blind"]), float(frozen["aware"])
        if policy == "pv20":
            return float(frozen["blind20"]), float(frozen["aware20"])
        return 0.0, 0.0
    if policy in ("pv10", "vg10"):
        return fit_tau(dev, "blind", 0.10), fit_tau(dev, "aware", 0.10)
    if policy == "pv20":
        return fit_tau(dev, "blind", 0.20), fit_tau(dev, "aware", 0.20)
    return 0.0, 0.0


def _walk_kept(items: Path, part: str):
    with _open_read(items) as fh:
        for ln in fh:
            row = json.loads(ln)
            if str(row.get("partition")) != part:
                continue
            sid = str(row.get("state_id") or row["sid"])
            kept = []
            for ci, cand in enumerate(row.get("cands") or []):
                if cand.get("works") is None:
                    continue
                kept.append((ci, cand))
            if kept:
                yield sid, kept


def observed_fields(items: Path, part: str) -> tuple[np.ndarray, np.ndarray]:
    useful, regret = [], []
    for _sid, kept in _walk_kept(items, part):
        for _ci, cand in kept:
            u = cand.get("useful")
            r = cand.get("regret")
            useful.append(np.nan if u is None else float(bool(u)))
            regret.append(np.nan if r is None else float(r))
    return np.asarray(useful, dtype=float), np.asarray(regret, dtype=float)


def load_condition(items: Path, score_dirs: list[Path], model: str, part: str, cond: str) -> np.ndarray:
    scores = load_scores(score_dirs, model)
    out = []
    for sid, kept in _walk_kept(items, part):
        for ci, cand in kept:
            cid = str(cand.get("cand_id", ci))
            act = str(cand.get("action", ""))
            out.append(_get_score(scores, sid, cid, act, cond))
    return np.asarray(out, dtype=float)


def games_digest(games: list[str]) -> str:
    h = hashlib.sha256()
    for game in games:
        h.update(game.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _published_estimate(published: dict[str, Any], model: str, policy: str, key: str) -> float | None:
    try:
        return float(published[model]["decisions"][policy]["aware_minus_blind"][key]["estimate"])
    except (KeyError, TypeError, ValueError):
        return None


def _rank_summary(ranks: list[int]) -> dict[str, Any]:
    if not ranks:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "frac_rank_1": None, "counts": {}}
    arr = np.asarray(ranks, dtype=float)
    values, counts = np.unique(arr.astype(int), return_counts=True)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "frac_rank_1": float(np.mean(arr == 1)),
        "counts": {str(int(v)): int(c) for v, c in zip(values, counts)},
    }


def _rejected_status(works_i: bool, useful_i: float) -> str:
    if not works_i:
        return "failing"
    if not np.isfinite(useful_i):
        return "works_useful_unobserved"
    if useful_i >= 0.5:
        return "useful"
    return "works_but_not_useful"


def _empty_status() -> dict[str, int]:
    return {"useful": 0, "works_but_not_useful": 0, "failing": 0, "works_useful_unobserved": 0}


def margin_comparison(pack, picks_b: np.ndarray, picks_a: np.ndarray) -> dict[str, Any]:
    a_all: list[float] = []
    b_all: list[float] = []
    a_ch: list[float] = []
    b_ch: list[float] = []
    n_changed = 0
    n_changed_undefined = 0
    for s, lo, hi in _slices(pack):
        sl = slice(lo, hi)
        i_b = int(picks_b[s] - lo)
        i_a = int(picks_a[s] - lo)
        changed = i_b != i_a
        if changed:
            n_changed += 1
        mean_change = mean_margin_change(pack.L["blind"][sl], pack.L["aware"][sl], pack.works[sl])
        pair_change = chosen_pair_margin_change(pack.L["blind"][sl], pack.L["aware"][sl], i_b, i_a)
        if mean_change is None or pair_change is None:
            if changed:
                n_changed_undefined += 1
            continue
        a_all.append(mean_change)
        b_all.append(pair_change)
        if changed:
            a_ch.append(mean_change)
            b_ch.append(pair_change)
    changed_stats = _sign_stats(a_ch, b_ch)
    return {
        "definition": CHOSEN_PAIR_DEFINITION,
        "n_mixed_states_both_defined": len(a_all),
        "n_changed": n_changed,
        "n_changed_mixed": len(a_ch),
        "n_changed_margin_undefined": n_changed_undefined,
        "mixed_states": _sign_stats(a_all, b_all),
        "changed_mixed_states": changed_stats,
        "fraction_changed_states_opposite_sign": None
        if n_changed == 0
        else changed_stats["n_opposite_sign"] / n_changed,
        "fraction_changed_states_same_sign": None if n_changed == 0 else changed_stats["n_same_sign"] / n_changed,
    }


def band_vs_crossing(pack, tau_b: float, tau_a: float, useful_obs: np.ndarray) -> dict[str, Any]:
    blind = pack.L["blind"]
    aware = pack.L["aware"]
    both = np.isfinite(blind) & np.isfinite(aware)

    def block(base: np.ndarray) -> dict[str, Any]:
        n = int(base.sum())
        if n == 0:
            return {
                "n": 0,
                "frac_abs_L_minus_tau_le_0.5_blind": None,
                "frac_abs_L_minus_tau_le_0.5_aware": None,
                "frac_opposite_sides_of_own_tau": None,
            }
        return {
            "n": n,
            "frac_abs_L_minus_tau_le_0.5_blind": float(np.mean(np.abs(blind[base] - tau_b) <= BAND_NAT)),
            "frac_abs_L_minus_tau_le_0.5_aware": float(np.mean(np.abs(aware[base] - tau_a) <= BAND_NAT)),
            "frac_opposite_sides_of_own_tau": float(np.mean((blind[base] > tau_b) != (aware[base] > tau_a))),
        }

    failing = both & (~pack.works)
    useful = both & np.isfinite(useful_obs) & (useful_obs >= 0.5)
    return {
        "band_half_width_nat": BAND_NAT,
        "band_refit": False,
        "tau_blind_fpr10": tau_b,
        "tau_aware_fpr10": tau_a,
        "rule": "accepted iff L > tau; opposite sides means one condition accepts and the other does not",
        "all_finite_both": block(both),
        "failing": block(failing),
        "useful_observed": block(useful),
        "n_useful_unobserved_among_finite_both": int((both & ~np.isfinite(useful_obs)).sum()),
    }


def _policy_record(
    pack,
    dev,
    policy: str,
    frozen: dict[str, float] | None,
    useful_obs: np.ndarray,
    regret_obs: np.ndarray,
    use_regret: bool,
    published: dict[str, Any] | None,
    model: str,
) -> dict[str, Any]:
    tau_b, tau_a = policy_taus(dev, policy, frozen)
    picks_b = choose_states(pack, "blind", policy, tau_b)
    picks_a = choose_states(pack, "aware", policy, tau_a)
    labels = []
    fail_gap = np.zeros(len(pack.state_ids), dtype=float)
    regret_gap = np.zeros(len(pack.state_ids), dtype=float)
    harm = {c: {"fail_harm": 0, "fail_benefit": 0, "regret_harm": 0, "regret_benefit": 0} for c in CLASSES}
    anatomy = None
    if policy == "pv10":
        anatomy = {
            "rejected_rank": [],
            "replacement_rank": [],
            "rejected_status": _empty_status(),
            "replacement_works": 0,
            "replacement_fails": 0,
            "by_class": {
                c: {
                    "rejected_rank": [],
                    "replacement_rank": [],
                    "rejected_status": _empty_status(),
                    "replacement_works": 0,
                    "replacement_fails": 0,
                }
                for c in CLASSES
            },
        }
    for s, lo, hi in _slices(pack):
        i_b = int(picks_b[s] - lo)
        i_a = int(picks_a[s] - lo)
        sl = slice(lo, hi)
        label = classify_change(
            policy,
            i_b,
            i_a,
            pack.works[sl],
            pack.L["blind"][sl],
            pack.L["aware"][sl],
            pack.ranks[sl],
            tau_b,
            tau_a,
        )
        labels.append(label)
        gb = int(picks_b[s])
        ga = int(picks_a[s])
        fail_b = float(not bool(pack.works[gb]))
        fail_a = float(not bool(pack.works[ga]))
        fail_gap[s] = fail_a - fail_b
        if use_regret:
            regret_gap[s] = float(regret_obs[ga] - regret_obs[gb])
        if label == "unchanged":
            continue
        cell = harm[label]
        if fail_a == 1.0 and fail_b == 0.0:
            cell["fail_harm"] += 1
        if fail_a == 0.0 and fail_b == 1.0:
            cell["fail_benefit"] += 1
        if use_regret:
            rb = float(regret_obs[gb])
            ra = float(regret_obs[ga])
            if ra > rb:
                cell["regret_harm"] += 1
            if ra < rb:
                cell["regret_benefit"] += 1
        if anatomy is not None:
            status = _rejected_status(bool(pack.works[gb]), float(useful_obs[gb]))
            rank_b = int(pack.ranks[gb])
            rank_a = int(pack.ranks[ga])
            anatomy["rejected_rank"].append(rank_b)
            anatomy["replacement_rank"].append(rank_a)
            anatomy["rejected_status"][status] += 1
            works_a = bool(pack.works[ga])
            anatomy["replacement_works" if works_a else "replacement_fails"] += 1
            sub = anatomy["by_class"][label]
            sub["rejected_rank"].append(rank_b)
            sub["replacement_rank"].append(rank_a)
            sub["rejected_status"][status] += 1
            sub["replacement_works" if works_a else "replacement_fails"] += 1
    rev = reversal_table(pack, picks_b, picks_a, policy, tau_b, tau_a)
    labels_arr = np.asarray(labels)
    for name in CLASSES:
        got_n = int(np.sum(labels_arr == name))
        exp = rev["classes"][name]
        if got_n != exp["n"] or harm[name]["fail_harm"] != exp["fail_harm"] or harm[name]["fail_benefit"] != exp["fail_benefit"]:
            raise RuntimeError(f"class table diverged from reversal_table for {model} {policy} {name}")
        if use_regret and (
            harm[name]["regret_harm"] != exp["regret_harm"] or harm[name]["regret_benefit"] != exp["regret_benefit"]
        ):
            raise RuntimeError(f"regret class counts diverged for {model} {policy} {name}")
    severity = class_severity(labels_arr, fail_gap, regret_gap if use_regret else None, len(pack.games), use_regret)
    if abs(severity["identity"]["fail_sum_residual"]) > 1e-8:
        raise RuntimeError(f"fail class-sum identity failed for {model} {policy}")
    if use_regret and abs(severity["identity"]["regret_sum_residual"]) > 1e-8:
        raise RuntimeError(f"regret class-sum identity failed for {model} {policy}")
    classes_out = {}
    for name in CLASSES:
        block = dict(severity["classes"][name])
        block.update(harm[name])
        classes_out[name] = block
    delta_fail = round(float(per_game(fail_gap, pack).mean()), 5)
    delta_regret = round(float(per_game(regret_gap, pack).mean()), 5) if use_regret else None
    published_fail = _published_estimate(published, model, policy, "delta_fail_per_ep") if published else None
    published_regret = _published_estimate(published, model, policy, "delta_regret_per_ep") if published and use_regret else None
    out: dict[str, Any] = {
        "tau_blind": tau_b,
        "tau_aware": tau_a,
        "n_changed": int(rev["n_changed"]),
        "delta_fail_per_ep": delta_fail,
        "delta_regret_per_ep": delta_regret,
        "published_delta_fail_per_ep": published_fail,
        "published_delta_regret_per_ep": published_regret,
        "classes": classes_out,
        "net": severity["net"],
        "identity": severity["identity"],
    }
    if anatomy is not None:
        by_class = {}
        for name in CLASSES:
            sub = anatomy["by_class"][name]
            by_class[name] = {
                "n": classes_out[name]["n"],
                "rejected_rank": _rank_summary(sub["rejected_rank"]),
                "replacement_rank": _rank_summary(sub["replacement_rank"]),
                "rejected_status": sub["rejected_status"],
                "replacement_works": sub["replacement_works"],
                "replacement_fails": sub["replacement_fails"],
            }
        out["pv10_change_anatomy"] = {
            "n_changed": int(rev["n_changed"]),
            "rejected_rank": _rank_summary(anatomy["rejected_rank"]),
            "replacement_rank": _rank_summary(anatomy["replacement_rank"]),
            "rejected_status": anatomy["rejected_status"],
            "replacement_works": anatomy["replacement_works"],
            "replacement_fails": anatomy["replacement_fails"],
            "by_class": by_class,
            "useful_field": "observed item field; missing values are works_useful_unobserved and are not imputed",
        }
    return out


def _half_contributions(pack, policy_labels_fail: tuple[np.ndarray, np.ndarray], game_mask: np.ndarray) -> dict[str, Any]:
    labels, fail_gap = policy_labels_fail
    keep = game_mask[pack.g_state]
    n_games = int(game_mask.sum())
    severity = class_severity(labels[keep], fail_gap[keep], None, n_games, False)
    if abs(severity["identity"]["fail_sum_residual"]) > 1e-8:
        raise RuntimeError("half-sample fail class-sum identity failed")
    return {
        "n_games": n_games,
        "n_states": int(keep.sum()),
        "net_fail_per_ep": severity["net"]["contribution_fail_per_ep"],
        "classes": {
            name: {
                "n": severity["classes"][name]["n"],
                "sum_fail_gap": severity["classes"][name]["sum_fail_gap"],
                "contribution_fail_per_ep": severity["classes"][name]["contribution_fail_per_ep"],
            }
            for name in CLASSES
        },
    }


def _sign_name(value: float | None) -> int:
    if value is None or value == 0:
        return 0
    return 1 if value > 0 else -1


def _policy_arrays(pack, dev, policy: str, frozen: dict[str, float] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tau_b, tau_a = policy_taus(dev, policy, frozen)
    picks_b = choose_states(pack, "blind", policy, tau_b)
    picks_a = choose_states(pack, "aware", policy, tau_a)
    labels = []
    fail_gap = np.zeros(len(pack.state_ids), dtype=float)
    for s, lo, hi in _slices(pack):
        i_b = int(picks_b[s] - lo)
        i_a = int(picks_a[s] - lo)
        sl = slice(lo, hi)
        labels.append(
            classify_change(
                policy, i_b, i_a, pack.works[sl], pack.L["blind"][sl], pack.L["aware"][sl], pack.ranks[sl], tau_b, tau_a
            )
        )
        fail_gap[s] = float(not bool(pack.works[picks_a[s]])) - float(not bool(pack.works[picks_b[s]]))
    return np.asarray(labels), fail_gap, picks_b, picks_a


def analyze_population(
    name: str,
    items: Path,
    score_roots: list[str],
    part_dev: str | None,
    part_eval: str,
    frozen_by_model: dict[str, dict[str, float]] | None,
    use_regret: bool,
    published: dict[str, Any] | None,
    include_neutral: bool,
    include_halves: bool,
    describe_dev: bool,
    class_policies: tuple[str, ...] = CLASS_POLICIES,
) -> dict[str, Any]:
    models: dict[str, Any] = {}
    dev_models: dict[str, Any] = {}
    halves: dict[str, Any] = {}
    neutral: dict[str, Any] = {}
    mismatches: list[str] = []
    pop_eval = None
    pop_dev = None
    for model in MODELS:
        dirs = [ARCHIVE / root / model for root in score_roots]
        dev = load_pack(items, dirs, model, part_dev) if part_dev else None
        ev = load_pack(items, dirs, model, part_eval)
        useful_obs, regret_obs = observed_fields(items, part_eval)
        if len(useful_obs) != len(ev.works):
            raise RuntimeError(f"{name} {model}: observed-field alignment {len(useful_obs)} != {len(ev.works)}")
        n_regret_missing = int((~np.isfinite(regret_obs)).sum())
        n_useful_missing = int((~np.isfinite(useful_obs)).sum())
        regret_ok = use_regret and n_regret_missing == 0
        if pop_eval is None:
            pop_eval = {
                "domain": name,
                "items": str(items.relative_to(ROOT)),
                "partition": part_eval,
                "score_dirs": score_roots,
                "n_games": len(ev.games),
                "n_states": len(ev.state_ids),
                "n_candidates": int(len(ev.works)),
                "game_ids_sha256": games_digest(ev.games),
                "n_regret_missing": n_regret_missing,
                "n_useful_missing": n_useful_missing,
            }
        if describe_dev and dev is not None and pop_dev is None:
            u_dev, r_dev = observed_fields(items, part_dev)
            pop_dev = {
                "domain": name,
                "items": str(items.relative_to(ROOT)),
                "partition": part_dev,
                "score_dirs": score_roots,
                "n_games": len(dev.games),
                "n_states": len(dev.state_ids),
                "n_candidates": int(len(dev.works)),
                "game_ids_sha256": games_digest(dev.games),
                "n_regret_missing": int((~np.isfinite(r_dev)).sum()),
                "n_useful_missing": int((~np.isfinite(u_dev)).sum()),
                "role": "development description only; not used to choose a threshold or a classifier",
            }
        frozen = None if frozen_by_model is None else frozen_by_model[model]
        tau_holder = dev if dev is not None else ev
        policies = {}
        for policy in class_policies:
            policies[policy] = _policy_record(
                ev, tau_holder, policy, frozen, useful_obs, regret_obs, regret_ok, published, model
            )
            if published is not None:
                got = policies[policy]["delta_fail_per_ep"]
                exp = policies[policy]["published_delta_fail_per_ep"]
                if exp is not None and abs(got - exp) > 1e-4:
                    mismatches.append(f"{name} {model} {policy} delta_fail_per_ep: got {got} published {exp}")
                if regret_ok:
                    got_r = policies[policy]["delta_regret_per_ep"]
                    exp_r = policies[policy]["published_delta_regret_per_ep"]
                    if exp_r is not None and abs(got_r - exp_r) > 1e-4:
                        mismatches.append(f"{name} {model} {policy} delta_regret_per_ep: got {got_r} published {exp_r}")
                try:
                    pub_block = published[model]["decisions"][policy]["aware_minus_blind"]
                except (KeyError, TypeError):
                    pub_block = None
                if isinstance(pub_block, dict) and "n_changed" in pub_block:
                    if int(pub_block["n_changed"]) != policies[policy]["n_changed"]:
                        mismatches.append(
                            f"{name} {model} {policy} n_changed: got {policies[policy]['n_changed']} published {pub_block['n_changed']}"
                        )
                    got_harm = sum(policies[policy]["classes"][c]["fail_harm"] for c in CLASSES)
                    got_ben = sum(policies[policy]["classes"][c]["fail_benefit"] for c in CLASSES)
                    if "n_harmful_fail" in pub_block and int(pub_block["n_harmful_fail"]) != got_harm:
                        mismatches.append(
                            f"{name} {model} {policy} n_harmful_fail: got {got_harm} published {pub_block['n_harmful_fail']}"
                        )
                    if "n_beneficial_fail" in pub_block and int(pub_block["n_beneficial_fail"]) != got_ben:
                        mismatches.append(
                            f"{name} {model} {policy} n_beneficial_fail: got {got_ben} published {pub_block['n_beneficial_fail']}"
                        )
        tau10_b, tau10_a = policy_taus(tau_holder, "pv10", frozen)
        model_out: dict[str, Any] = {
            "n_games": len(ev.games),
            "n_states": len(ev.state_ids),
            "n_candidates": int(len(ev.works)),
            "n_regret_missing": n_regret_missing,
            "n_useful_missing": n_useful_missing,
            "regret_endpoint": "reported" if regret_ok else "skipped_not_imputed",
            "policies": policies,
            "band_vs_crossing": band_vs_crossing(ev, tau10_b, tau10_a, useful_obs),
            "margin_vs_chosen_pair": {},
        }
        for policy in class_policies:
            tb, ta = policy_taus(tau_holder, policy, frozen)
            pb = choose_states(ev, "blind", policy, tb)
            pa = choose_states(ev, "aware", policy, ta)
            model_out["margin_vs_chosen_pair"][policy] = margin_comparison(ev, pb, pa)
        if include_neutral:
            if dev is None:
                raise RuntimeError("neutral comparison needs a development pack")
            neutral_vec_dev = load_condition(items, dirs, model, part_dev, "neutral")
            neutral_vec = load_condition(items, dirs, model, part_eval, "neutral")
            if len(neutral_vec_dev) != len(dev.L["blind"]) or len(neutral_vec) != len(ev.L["blind"]):
                raise RuntimeError(f"neutral alignment failed for {model}")
            dev.L["neutral"] = neutral_vec_dev
            ev.L["neutral"] = neutral_vec
            tau_n = fit_tau(dev, "neutral", 0.10)
            tau_b = fit_tau(dev, "blind", 0.10)
            picks_b = choose_states(ev, "blind", "pv10", tau_b)
            picks_n = choose_states(ev, "neutral", "pv10", tau_n)
            gap = (~ev.works[picks_n]).astype(float) - (~ev.works[picks_b]).astype(float)
            estimate = round(float(per_game(gap, ev).mean()), 5)
            published_n = None
            if published is not None:
                try:
                    published_n = float(
                        published[model]["decisions"]["pv10"]["neutral_minus_blind"]["delta_fail_per_ep"]["estimate"]
                    )
                except (KeyError, TypeError, ValueError):
                    published_n = None
            if published_n is not None and abs(estimate - published_n) > 1e-4:
                mismatches.append(f"{name} {model} neutral pv10 fail: got {estimate} published {published_n}")
            neutral[model] = {
                "tau_blind_fpr10": tau_b,
                "tau_neutral_fpr10": tau_n,
                "delta_fail_per_ep_neutral_minus_blind": estimate,
                "delta_fail_per_ep_aware_minus_blind": policies["pv10"]["delta_fail_per_ep"],
                "published_neutral_minus_blind": published_n,
            }
        if include_halves:
            even = np.array([even_game(g) for g in ev.games])
            half_out = {"even": {}, "odd": {}}
            for policy in CLASS_POLICIES:
                labels, fail_gap, _pb, _pa = _policy_arrays(ev, tau_holder, policy, frozen)
                half_out["even"][policy] = _half_contributions(ev, (labels, fail_gap), even)
                half_out["odd"][policy] = _half_contributions(ev, (labels, fail_gap), ~even)
            agreement = {}
            for policy in CLASS_POLICIES:
                agreement[policy] = {}
                for class_name in CLASSES:
                    odd_c = half_out["odd"][policy]["classes"][class_name]["contribution_fail_per_ep"]
                    even_c = half_out["even"][policy]["classes"][class_name]["contribution_fail_per_ep"]
                    s_odd, s_even = _sign_name(odd_c), _sign_name(even_c)
                    if s_odd == 0 or s_even == 0:
                        status = "undefined"
                    elif s_odd == s_even:
                        status = "agree"
                    else:
                        status = "disagree"
                    agreement[policy][class_name] = {
                        "odd_contribution_fail_per_ep": odd_c,
                        "even_contribution_fail_per_ep": even_c,
                        "sign_odd": s_odd,
                        "sign_even": s_even,
                        "sign_agreement": status,
                    }
            halves[model] = {
                "label": "cross-fit reanalysis of previously inspected games",
                "n_games_odd": int((~even).sum()),
                "n_games_even": int(even.sum()),
                "odd_game_ids_sha256": games_digest([g for g, flag in zip(ev.games, even) if not flag]),
                "even_game_ids_sha256": games_digest([g for g, flag in zip(ev.games, even) if flag]),
                "halves": half_out,
                "sign_agreement": agreement,
            }
        if describe_dev and dev is not None:
            u_dev, _r_dev = observed_fields(items, part_dev)
            if len(u_dev) != len(dev.works):
                raise RuntimeError(f"{name} {model}: dev alignment")
            dev_policies = {}
            for policy in ("pv10", "pv20"):
                tb, ta = policy_taus(dev, policy, frozen)
                pb = choose_states(dev, "blind", policy, tb)
                pa = choose_states(dev, "aware", policy, ta)
                dev_policies[policy] = margin_comparison(dev, pb, pa)
            tau_b, tau_a = policy_taus(dev, "pv10", frozen)
            dev_models[model] = {
                "locked_rule_features_reread": qual_features(dev, tau_b, tau_a),
                "band_vs_crossing": band_vs_crossing(dev, tau_b, tau_a, u_dev),
                "margin_vs_chosen_pair": dev_policies,
                "note": "Description of the development population. Not used to choose a threshold or a classifier.",
            }
        models[model] = model_out
    return {
        "evaluation": pop_eval,
        "development": pop_dev,
        "models": models,
        "development_models": dev_models,
        "halves": halves,
        "neutral_beside_aware_pv10_fail": neutral,
        "mismatches": mismatches,
    }


def qwen35_pv10_class_counts() -> dict[str, Any]:
    """Confirmatory DepDAG pv10 class counts for the frozen Qwen3.5 check."""
    items = ITEMS["depdag"]
    dirs = [ARCHIVE / "qual_depdag" / QWEN, ARCHIVE / "conf_depdag" / QWEN]
    dev = load_pack(items, dirs, QWEN, "qual")
    conf = load_pack(items, dirs, QWEN, "confirmatory")
    useful_obs, regret_obs = observed_fields(items, "confirmatory")
    record = _policy_record(conf, dev, "pv10", None, useful_obs, regret_obs, True, None, QWEN)
    harm = sum(record["classes"][c]["fail_harm"] for c in CLASSES)
    benefit = sum(record["classes"][c]["fail_benefit"] for c in CLASSES)
    got = {
        "n_changed": record["n_changed"],
        "fallback": record["classes"]["fallback"]["n"],
        "inflation": record["classes"]["inflation"]["n"],
        "suppression": record["classes"]["suppression"]["n"],
        "other": record["classes"]["other"]["n"],
        "fail_harm": harm,
        "fail_benefit": benefit,
        "class_fail_harm": {c: record["classes"][c]["fail_harm"] for c in CLASSES},
        "class_fail_benefit": {c: record["classes"][c]["fail_benefit"] for c in CLASSES},
    }
    mismatches = []
    for key, expected in QWEN_PV10_EXPECTED.items():
        if got[key] != expected:
            mismatches.append(f"{key}: got {got[key]} expected {expected}")
    return {"passed": not mismatches, "got": got, "expected": QWEN_PV10_EXPECTED, "mismatches": mismatches}


def depdag_reproduction_gate() -> dict[str, Any]:
    published = json.loads(PUBLISHED["depdag"].read_text())
    return reproduction(ITEMS["depdag"], published)


def _fmt(value: float | None, digits: int = 5, signed: bool = True) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "NA"
    if signed:
        return f"{value:+.{digits}f}"
    return f"{value:.{digits}f}"


def _fmt_r(value: float | None) -> str:
    return "NA" if value is None else f"{value:+.3f}"


def _class_table(policy_block: dict[str, Any], with_regret: bool) -> list[str]:
    if with_regret:
        header = (
            "| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | "
            "regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |"
        )
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    else:
        header = "| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |"
        sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for name in CLASSES:
        cell = policy_block["classes"][name]
        if with_regret:
            lines.append(
                f"| {name} | {cell['n']} | {cell['fail_harm']} | {cell['fail_benefit']} | "
                f"{_fmt(cell['sum_fail_gap'], 3)} | {_fmt(cell['mean_fail_gap'], 3)} | {_fmt(cell['contribution_fail_per_ep'])} | "
                f"{cell['regret_harm']} | {cell['regret_benefit']} | {_fmt(cell['sum_regret_gap'], 3)} | "
                f"{_fmt(cell['mean_regret_gap'], 3)} | {_fmt(cell['contribution_regret_per_ep'])} |"
            )
        else:
            lines.append(
                f"| {name} | {cell['n']} | {cell['fail_harm']} | {cell['fail_benefit']} | "
                f"{_fmt(cell['sum_fail_gap'], 3)} | {_fmt(cell['mean_fail_gap'], 3)} | {_fmt(cell['contribution_fail_per_ep'])} |"
            )
    net = policy_block["net"]
    if with_regret:
        lines.append(
            f"| net | {policy_block['n_changed']} changed |  |  | {_fmt(net['sum_fail_gap'], 3)} |  | "
            f"{_fmt(net['contribution_fail_per_ep'])} |  |  | {_fmt(net['sum_regret_gap'], 3)} |  | "
            f"{_fmt(net['contribution_regret_per_ep'])} |"
        )
    else:
        lines.append(
            f"| net | {policy_block['n_changed']} changed |  |  | {_fmt(net['sum_fail_gap'], 3)} |  | "
            f"{_fmt(net['contribution_fail_per_ep'])} |"
        )
    return lines


def _anatomy_lines(block: dict[str, Any]) -> list[str]:
    anat = block["pv10_change_anatomy"]
    status = anat["rejected_status"]
    rej = anat["rejected_rank"]
    rep = anat["replacement_rank"]
    lines = [
        (
            f"Among {anat['n_changed']} pv10 changes, the rejected action has mean rank {_fmt(rej['mean'], 2, signed=False)} "
            f"and median {_fmt(rej['median'], 1, signed=False)}; the replacement has mean rank {_fmt(rep['mean'], 2, signed=False)} "
            f"and median {_fmt(rep['median'], 1, signed=False)}."
        ),
        (
            f"Rejected action: useful {status['useful']}, works-but-not-useful {status['works_but_not_useful']}, "
            f"failing {status['failing']}, works with useful unobserved {status['works_useful_unobserved']}. "
            f"Replacement works in {anat['replacement_works']} and fails in {anat['replacement_fails']}."
        ),
        "",
        "| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CLASSES:
        sub = anat["by_class"][name]
        st = sub["rejected_status"]
        lines.append(
            f"| {name} | {sub['n']} | {_fmt(sub['rejected_rank']['median'], 1, signed=False)} | "
            f"{_fmt(sub['replacement_rank']['median'], 1, signed=False)} | {st['useful']} | {st['works_but_not_useful']} | "
            f"{st['failing']} | {st['works_useful_unobserved']} | {sub['replacement_works']} |"
        )
    return lines


def _margin_row(model: str, block: dict[str, Any]) -> str:
    mixed = block["mixed_states"]
    changed = block["changed_mixed_states"]
    return (
        f"| `{model}` | {block['n_mixed_states_both_defined']} | {_fmt_r(mixed['pearson_r'])} | "
        f"{block['n_changed']} | {block['n_changed_mixed']} | {_fmt_r(changed['pearson_r'])} | "
        f"{_fmt(changed['fraction_same_sign'], 3, signed=False)} | "
        f"{_fmt(changed['fraction_opposite_sign'], 3, signed=False)} | "
        f"{_fmt(block['fraction_changed_states_same_sign'], 3, signed=False)} | "
        f"{_fmt(block['fraction_changed_states_opposite_sign'], 3, signed=False)} |"
    )


def _band_row(model: str, block: dict[str, Any]) -> str:
    all_b = block["all_finite_both"]
    fail = block["failing"]
    useful = block["useful_observed"]
    return (
        f"| `{model}` | {all_b['n']} | {_fmt(all_b['frac_abs_L_minus_tau_le_0.5_blind'], 3, signed=False)} | "
        f"{_fmt(all_b['frac_abs_L_minus_tau_le_0.5_aware'], 3, signed=False)} | "
        f"{_fmt(all_b['frac_opposite_sides_of_own_tau'], 3, signed=False)} | "
        f"{_fmt(fail['frac_abs_L_minus_tau_le_0.5_aware'], 3, signed=False)} | "
        f"{_fmt(fail['frac_opposite_sides_of_own_tau'], 3, signed=False)} | "
        f"{_fmt(useful['frac_abs_L_minus_tau_le_0.5_aware'], 3, signed=False)} | "
        f"{_fmt(useful['frac_opposite_sides_of_own_tau'], 3, signed=False)} |"
    )


def _population_lines(title: str, pop: dict[str, Any], label: str) -> list[str]:
    return [
        f"### {title}",
        "",
        f"Label: {label.rstrip('.')}.",
        "",
        (
            f"Items `{pop['items']}`, partition `{pop['partition']}`, score directories `{', '.join(pop['score_dirs'])}`. "
            f"{pop['n_games']} games, {pop['n_states']} states, {pop['n_candidates']} candidates. "
            f"SHA-256 of game ids in sorted pack order: `{pop['game_ids_sha256']}`."
        ),
        (
            f"Regret field missing on {pop['n_regret_missing']} of {pop['n_candidates']} candidates. "
            f"Useful field missing on {pop['n_useful_missing']} of {pop['n_candidates']}."
        ),
        "",
    ]


def render_report(payload: dict[str, Any]) -> str:
    dep = payload["depdag_confirmatory"]
    house = payload["house_d1_confirmatory"]
    wl = payload["withlist_confirmatory"]
    dev = payload["depdag_qual"]
    lines: list[str] = [
        "# Decision-level explanatory analysis",
        "",
        "Models are reported separately. No model is pooled with another.",
        "",
        "## Evaluation populations",
        "",
        "These populations were not used to choose a threshold or a classifier. The 0.5 nat band width is unchanged. Policy taus are the published FPR 0.10 and FPR 0.20 thresholds.",
        "",
    ]
    lines += _population_lines(
        "DepDAG confirmatory",
        dep["evaluation"],
        "held-out reanalysis of the full 150 games, and of the odd and even games separately. HX already inspected this sample.",
    )
    odd_model = next(iter(dep["halves"]))
    odd_n = dep["halves"][odd_model]["n_games_odd"]
    even_n = dep["halves"][odd_model]["n_games_even"]
    lines += [
        (
            f"Odd games: {odd_n}. Even games: {even_n}. The split is `analyze_hx.even_game` "
            f"(SHA-256 of the game id). Odd-game digest `{dep['halves'][odd_model]['odd_game_ids_sha256']}`. "
            f"Even-game digest `{dep['halves'][odd_model]['even_game_ids_sha256']}`."
        ),
        "",
    ]
    lines += _population_lines(
        "House D1 confirmatory",
        house["evaluation"],
        "transfer reanalysis. Taus are fit on house qual at the published FPR targets. Regret is absent on every confirmatory candidate and is not imputed.",
    )
    lines += _population_lines(
        "Withlist confirmatory",
        wl["evaluation"],
        "fail endpoint only. Taus are the frozen values in `notes/research/DS/dspa_withlist/metrics.json`. Regret is not imputed and regret gaps are not reported.",
    )
    lines += [
        "Evidentiary status: this file is a held-out reanalysis of previously inspected games, not a prospective confirmation.",
        "",
        "## Development population",
        "",
    ]
    lines += _population_lines(
        "DepDAG qual",
        dev["development"],
        "development description only.",
    )
    lines += [
        "## Reproduction",
        "",
        (
            f"DepDAG aware−blind fail and regret per episode were recomputed for pv10, pv20, pv0, argmax, and vg10, "
            f"four models. The gate {'passed' if payload['reproduction_depdag']['passed'] else 'failed'}: "
            f"{payload['reproduction_depdag']['n_ok']} point estimates lie within 1e-4 of `notes/research/DS/dsq_depdag/metrics.json`."
        ),
        (
            "Qwen3.5-9B confirmatory pv10 class counts match the frozen table: "
            "386 changed; fallback 86, inflation 39, suppression 183, other 78; fail harm 129, fail benefit 53. "
            "Per-class fail harm is 68, 33, 28, and 0; per-class fail benefit is 0, 0, 0, and 53."
        ),
        "Class contributions sum to the net gap. The sum residual is stored in `metrics.json` and is below 1e-8 on every reported policy.",
        "",
        "Reversal classes use `analyze_hx.classify_change` with priority fallback, inflation, suppression, other. A fail gap is 1 when the aware choice fails and the blind choice works, −1 in the opposite case, and 0 when both fail or both work. A regret gap is aware regret minus blind regret on the two chosen actions. The per-episode contribution of a class is the sum of its state gaps divided by the number of games. Unchanged states have gap 0.",
        "",
        "## DepDAG confirmatory classes and severity",
        "",
        "Held-out reanalysis. Full sample of 150 games.",
        "",
    ]
    for model in MODELS:
        block = dep["models"][model]
        lines += [f"### `{model}`", ""]
        for policy in CLASS_POLICIES:
            pol = block["policies"][policy]
            lines += [
                (
                    f"`{policy}`: {pol['n_changed']} changed states. "
                    f"Fail per episode {_fmt(pol['delta_fail_per_ep'])} "
                    f"(published {_fmt(pol['published_delta_fail_per_ep'])}). "
                    f"Regret per episode {_fmt(pol['delta_regret_per_ep'])} "
                    f"(published {_fmt(pol['published_delta_regret_per_ep'])})."
                ),
                "",
            ]
            lines += _class_table(pol, True)
            lines.append("")
        lines += ["#### pv10 changed actions", ""]
        lines += _anatomy_lines(block["policies"]["pv10"])
        lines.append("")
    lines += [
        "## Mean margin and chosen-pair margin",
        "",
        CHOSEN_PAIR_DEFINITION,
        "",
        "Qual is the development description. Confirmatory numbers are the held-out reanalysis. House and withlist rows are transfer reanalyses of the same comparison. No cutoff was chosen.",
        "",
        "The correlations and sign fractions describe the two margins on the states where both are defined. They do not establish that margin-to-tau explains the fail harm.",
        "",
        "### DepDAG qual",
        "",
        "| model | mixed states | pearson r | changed | changed mixed | pearson r on changed mixed | same-sign fraction of changed mixed | opposite-sign fraction of changed mixed | same-sign fraction of all changed | opposite-sign fraction of all changed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        lines.append(_margin_row(model, dev["development_models"][model]["margin_vs_chosen_pair"]["pv10"]))
    lines += [
        "",
        "pv10 is the pair above. pv20 on the same development states:",
        "",
        "| model | mixed states | pearson r | changed mixed | pearson r on changed mixed | opposite-sign fraction of changed mixed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        block = dev["development_models"][model]["margin_vs_chosen_pair"]["pv20"]
        lines.append(
            f"| `{model}` | {block['n_mixed_states_both_defined']} | {_fmt_r(block['mixed_states']['pearson_r'])} | "
            f"{block['n_changed_mixed']} | {_fmt_r(block['changed_mixed_states']['pearson_r'])} | "
            f"{_fmt(block['changed_mixed_states']['fraction_opposite_sign'], 3, signed=False)} |"
        )
    lines += [
        "",
        "### DepDAG confirmatory",
        "",
        "| model | policy | mixed states | pearson r | changed mixed | pearson r on changed mixed | same-sign fraction of changed mixed | opposite-sign fraction of changed mixed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        for policy in CLASS_POLICIES:
            block = dep["models"][model]["margin_vs_chosen_pair"][policy]
            changed = block["changed_mixed_states"]
            lines.append(
                f"| `{model}` | {policy} | {block['n_mixed_states_both_defined']} | {_fmt_r(block['mixed_states']['pearson_r'])} | "
                f"{block['n_changed_mixed']} | {_fmt_r(changed['pearson_r'])} | "
                f"{_fmt(changed['fraction_same_sign'], 3, signed=False)} | {_fmt(changed['fraction_opposite_sign'], 3, signed=False)} |"
            )
    lines += [
        "",
        "### House D1 confirmatory and withlist confirmatory",
        "",
        "pv10 only. Withlist is the fail endpoint; the margin comparison uses scores and does not use regret.",
        "",
        "| population | model | mixed states | pearson r | changed mixed | pearson r on changed mixed | opposite-sign fraction of changed mixed |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, dom in (("house D1", house), ("withlist", wl)):
        for model in MODELS:
            block = dom["models"][model]["margin_vs_chosen_pair"]["pv10"]
            changed = block["changed_mixed_states"]
            lines.append(
                f"| {label} | `{model}` | {block['n_mixed_states_both_defined']} | {_fmt_r(block['mixed_states']['pearson_r'])} | "
                f"{block['n_changed_mixed']} | {_fmt_r(changed['pearson_r'])} | "
                f"{_fmt(changed['fraction_opposite_sign'], 3, signed=False)} |"
            )
    lines += [
        "",
        "## Band and crossing",
        "",
        "The band is `|L - tau| <= 0.5` at each condition's own FPR 0.10 tau. The width was not refit. Crossing is the fraction of candidates whose blind and aware scores lie on opposite sides of their own tau, with acceptance `L > tau`. Fractions below use candidates with both scores finite. Useful rows use the observed useful field.",
        "",
        "### DepDAG qual",
        "",
        "| model | n | band blind | band aware | crossing | aware band, failing | crossing, failing | aware band, useful | crossing, useful |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        lines.append(_band_row(model, dev["development_models"][model]["band_vs_crossing"]))
    lines += [
        "",
        "### DepDAG confirmatory",
        "",
        "| model | n | band blind | band aware | crossing | aware band, failing | crossing, failing | aware band, useful | crossing, useful |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        lines.append(_band_row(model, dep["models"][model]["band_vs_crossing"]))
    lines += [
        "",
        "### House D1 confirmatory",
        "",
        "Useful is unobserved on every house candidate, so the useful columns are empty.",
        "",
        "| model | n | band blind | band aware | crossing | aware band, failing | crossing, failing | aware band, useful | crossing, useful |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        lines.append(_band_row(model, house["models"][model]["band_vs_crossing"]))
    lines += [
        "",
        "### Withlist confirmatory",
        "",
        "| model | n | band blind | band aware | crossing | aware band, failing | crossing, failing | aware band, useful | crossing, useful |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        lines.append(_band_row(model, wl["models"][model]["band_vs_crossing"]))
    lines += [
        "",
        "## Odd and even confirmatory halves",
        "",
        "Cross-fit reanalysis of previously inspected games. HX used the even half as its confirmation half and inspected the full confirmatory sample. The signed fail contribution of each class is the sum of fail gaps on states in that half, divided by the number of games in that half. Sign agreement is defined when both contributions are nonzero.",
        "",
    ]
    for model in MODELS:
        half = dep["halves"][model]
        lines += [
            f"### `{model}`",
            "",
            f"Odd games {half['n_games_odd']}, even games {half['n_games_even']}.",
            "",
            "| policy | class | odd fail per ep | even fail per ep | sign agreement |",
            "|---|---|---:|---:|---|",
        ]
        for policy in CLASS_POLICIES:
            for name in CLASSES:
                cell = half["sign_agreement"][policy][name]
                lines.append(
                    f"| {policy} | {name} | {_fmt(cell['odd_contribution_fail_per_ep'])} | "
                    f"{_fmt(cell['even_contribution_fail_per_ep'])} | {cell['sign_agreement']} |"
                )
            odd_net = half["halves"]["odd"][policy]["net_fail_per_ep"]
            even_net = half["halves"]["even"][policy]["net_fail_per_ep"]
            lines.append(f"| {policy} | net | {_fmt(odd_net)} | {_fmt(even_net)} |  |")
        lines.append("")
    lines += [
        "## Neutral beside aware",
        "",
        "DepDAG confirmatory pv10 fail per episode. Neutral uses the neutral qual FPR 0.10 tau. Aware is the aware−blind estimate from the class table above.",
        "",
        "| model | neutral − blind | published neutral − blind | aware − blind |",
        "|---|---:|---:|---:|",
    ]
    for model in MODELS:
        cell = dep["neutral_beside_aware_pv10_fail"][model]
        lines.append(
            f"| `{model}` | {_fmt(cell['delta_fail_per_ep_neutral_minus_blind'])} | "
            f"{_fmt(cell['published_neutral_minus_blind'])} | {_fmt(cell['delta_fail_per_ep_aware_minus_blind'])} |"
        )
    lines += [
        "",
        (
            f"The frozen Qwen3.5-9B neutral−blind pv10 fail figure −0.053 matches the recomputed estimate "
            f"{_fmt(dep['neutral_beside_aware_pv10_fail'][QWEN]['delta_fail_per_ep_neutral_minus_blind'])} within 1e-3."
        ),
        "",
        "## House D1 confirmatory",
        "",
        "Transfer reanalysis. Regret gaps are omitted because the regret field is absent. Useful is unobserved, so the rejected-action status is failing or works-with-useful-unobserved.",
        "",
    ]
    for model in MODELS:
        block = house["models"][model]
        lines += [f"### `{model}`", ""]
        for policy in CLASS_POLICIES:
            pol = block["policies"][policy]
            if pol.get("status") == "not_computed":
                lines += [
                    f"`{policy}` is not computed. {pol['reason']} Published fail per episode {_fmt(pol.get('published_delta_fail_per_ep'))}.",
                    "",
                ]
                continue
            lines += [
                (
                    f"`{policy}`: {pol['n_changed']} changed states. Fail per episode {_fmt(pol['delta_fail_per_ep'])} "
                    f"(published {_fmt(pol['published_delta_fail_per_ep'])})."
                ),
                "",
            ]
            lines += _class_table(pol, False)
            lines.append("")
        lines += ["#### pv10 changed actions", ""]
        lines += _anatomy_lines(block["policies"]["pv10"])
        lines.append("")
    lines += [
        "## Withlist confirmatory",
        "",
        "Fail endpoint only. Regret gaps are omitted. 3114 of 6325 candidates have no regret field; those values are not imputed. Useful is reported only where the item field is present. vg10 is not computed, because that selector reads regret.",
        "",
    ]
    for model in MODELS:
        block = wl["models"][model]
        lines += [f"### `{model}`", ""]
        for policy in CLASS_POLICIES:
            pol = block["policies"][policy]
            if pol.get("status") == "not_computed":
                lines += [
                    f"`{policy}` is not computed. {pol['reason']} Published fail per episode {_fmt(pol.get('published_delta_fail_per_ep'))}.",
                    "",
                ]
                continue
            lines += [
                (
                    f"`{policy}`: {pol['n_changed']} changed states. Fail per episode {_fmt(pol['delta_fail_per_ep'])} "
                    f"(published {_fmt(pol['published_delta_fail_per_ep'])})."
                ),
                "",
            ]
            lines += _class_table(pol, False)
            lines.append("")
        lines += ["#### pv10 changed actions", ""]
        lines += _anatomy_lines(block["policies"]["pv10"])
        lines.append("")
    lines += [
        "## Figures",
        "",
        "- `figures/qwen35_pv10_pv20_signed_gaps.pdf` and `.png`: Qwen3.5-9B signed fail and regret contributions by class at pv10 and pv20.",
        "- `figures/models_pv10_signed_fail.pdf` and `.png`: four models, pv10 signed fail contribution by class.",
        "",
        "Figure titles name the signed gaps. They do not state a cause.",
        "",
    ]
    return "\n".join(lines) + "\n"


def write_figures(payload: dict[str, Any], fig_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    class_labels = ["fallback", "inflation", "suppression", "other"]
    x = np.arange(len(class_labels))
    qwen = payload["depdag_confirmatory"]["models"][QWEN]["policies"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=False)
    series = (
        ("pv10", "#0072B2", ""),
        ("pv20", "#E69F00", "//"),
    )
    panels = (
        (axes[0], "contribution_fail_per_ep", "Fail gap per episode (aware − blind)"),
        (axes[1], "contribution_regret_per_ep", "Regret gap per episode (aware − blind)"),
    )
    width = 0.36
    for ax, key, ylabel in panels:
        for j, (policy, color, hatch) in enumerate(series):
            vals = [qwen[policy]["classes"][name][key] for name in class_labels]
            ax.bar(
                x + (j - 0.5) * width,
                vals,
                width,
                label=policy,
                color=color,
                hatch=hatch,
                edgecolor="black",
                linewidth=0.4,
            )
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(class_labels)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
    fig.suptitle("Qwen3.5-9B DepDAG confirmatory: signed gaps by reversal class")
    fig.tight_layout()
    p1_pdf = fig_dir / "qwen35_pv10_pv20_signed_gaps.pdf"
    p1_png = fig_dir / "qwen35_pv10_pv20_signed_gaps.png"
    fig.savefig(p1_pdf)
    fig.savefig(p1_png, dpi=160)
    plt.close(fig)

    styles = {
        "mistral-7b-v0.3": ("#0072B2", "", "Mistral-7B"),
        "qwen3-8b": ("#E69F00", "//", "Qwen3-8B"),
        "qwen3.5-9b": ("#D55E00", "\\\\", "Qwen3.5-9B"),
        "gemma4-31b-it": ("#009E73", "xx", "Gemma-31B"),
    }
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    width = 0.18
    for j, model in enumerate(MODELS):
        color, hatch, label = styles[model]
        vals = [
            payload["depdag_confirmatory"]["models"][model]["policies"]["pv10"]["classes"][name]["contribution_fail_per_ep"]
            for name in class_labels
        ]
        ax.bar(
            x + (j - 1.5) * width,
            vals,
            width,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.4,
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.set_ylabel("Fail gap per episode (aware − blind)")
    ax.set_xlabel("Reversal class")
    ax.legend(frameon=False, ncol=2)
    ax.set_title("DepDAG confirmatory pv10: signed fail gap by reversal class")
    fig.tight_layout()
    p2_pdf = fig_dir / "models_pv10_signed_fail.pdf"
    p2_png = fig_dir / "models_pv10_signed_fail.png"
    fig.savefig(p2_pdf)
    fig.savefig(p2_png, dpi=160)
    plt.close(fig)
    return [p1_pdf, p1_png, p2_pdf, p2_png]


def write_sha256(out_dir: Path, paths: list[Path]) -> None:
    lines = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = path.relative_to(out_dir).as_posix()
        lines.append(f"{digest}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mismatch(lines: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "# Mismatch\n\nNo interpretation.\n\n" + "\n".join(f"- {line}" for line in lines) + "\n"
    (OUT_DIR / "MISMATCH.md").write_text(text, encoding="utf-8")


def main() -> None:
    published_depdag = json.loads(PUBLISHED["depdag"].read_text())
    gate = reproduction(ITEMS["depdag"], published_depdag)
    print("REPRODUCTION", "PASS" if gate["passed"] else "FAIL", "ok", gate["n_ok"])
    if not gate["passed"]:
        _write_mismatch(gate["mismatches"])
        raise SystemExit(2)
    qwen_gate = qwen35_pv10_class_counts()
    print("QWEN_PV10", "PASS" if qwen_gate["passed"] else "FAIL", qwen_gate["got"])
    if not qwen_gate["passed"]:
        _write_mismatch(qwen_gate["mismatches"])
        raise SystemExit(2)
    published_house = json.loads(PUBLISHED["house"].read_text())
    published_wl = json.loads(PUBLISHED["withlist"].read_text())
    wtaus = load_frozen_withlist_taus()
    wtaus_num = {model: {k: v for k, v in block.items() if k != "source"} for model, block in wtaus.items()}
    print("running depdag")
    depdag = analyze_population(
        "depdag",
        ITEMS["depdag"],
        ["qual_depdag", "conf_depdag"],
        "qual",
        "confirmatory",
        None,
        True,
        published_depdag,
        True,
        True,
        True,
    )
    qwen_neutral = depdag["neutral_beside_aware_pv10_fail"][QWEN]["delta_fail_per_ep_neutral_minus_blind"]
    neutral_mismatches = list(depdag["mismatches"])
    if abs(qwen_neutral - FROZEN_QWEN_NEUTRAL_PV10_FAIL) > 1e-3:
        neutral_mismatches.append(
            f"qwen3.5-9b neutral pv10 fail {qwen_neutral} differs from frozen {FROZEN_QWEN_NEUTRAL_PV10_FAIL} by more than 1e-3"
        )
    if neutral_mismatches:
        _write_mismatch(neutral_mismatches)
        raise SystemExit(2)
    print("running house")
    house = analyze_population(
        "house",
        ITEMS["house"],
        ["qual_house", "conf_house_d1"],
        "qual",
        "confirmatory",
        None,
        False,
        published_house,
        False,
        False,
        False,
    )
    print("running withlist")
    withlist = analyze_population(
        "withlist",
        ITEMS["withlist"],
        ["conf_withlist"],
        None,
        "confirmatory",
        wtaus_num,
        False,
        published_wl,
        False,
        False,
        False,
        class_policies=("pv10", "pv20", "argmax"),
    )
    vg10_reason = (
        "The vg10 selector reads regret. 3114 of 6325 confirmatory candidates have no regret field. "
        "The field is not imputed, so vg10 classes are not assigned."
    )
    for model in MODELS:
        withlist["models"][model]["policies"]["vg10"] = {
            "status": "not_computed",
            "reason": vg10_reason,
            "published_delta_fail_per_ep": _published_estimate(published_wl, model, "vg10", "delta_fail_per_ep"),
        }
    extra = house["mismatches"] + withlist["mismatches"]
    if extra:
        _write_mismatch(extra)
        raise SystemExit(2)
    payload = {
        "estimand": "decision-level explanatory reanalysis of published aware-minus-blind choices",
        "evidentiary_status": "held-out reanalysis, not prospective confirmation",
        "no_new_classifier": True,
        "band_half_width_nat": BAND_NAT,
        "band_refit": False,
        "definitions": {
            "class_priority": "fallback, inflation, suppression, other via analyze_hx.classify_change",
            "fail_gap": "1{aware choice fails} - 1{blind choice fails}",
            "regret_gap": "regret of the aware choice minus regret of the blind choice; omitted when the item field is missing",
            "contribution_per_ep": "sum of state gaps in the class divided by n_games; unchanged gaps are 0; sum over classes equals the net gap",
            "chosen_pair_margin": CHOSEN_PAIR_DEFINITION,
            "band": "|L - tau_fpr10| <= 0.5 against that condition's own tau; width not refit",
            "crossing": "(L_blind > tau_blind) differs from (L_aware > tau_aware)",
            "withlist_regret": "skipped; 3114/6325 confirmatory candidates lack regret; not imputed",
            "withlist_vg10": "not computed; the selector reads regret and the missing values are not imputed",
            "house_regret": "skipped; the regret field is absent on every confirmatory candidate; not imputed",
        },
        "reproduction_depdag": gate,
        "qwen35_pv10_gate": qwen_gate,
        "depdag_qual": {"development": depdag["development"], "development_models": depdag["development_models"]},
        "depdag_confirmatory": {
            "label": "held-out reanalysis",
            "evaluation": depdag["evaluation"],
            "models": depdag["models"],
            "halves": depdag["halves"],
            "neutral_beside_aware_pv10_fail": depdag["neutral_beside_aware_pv10_fail"],
        },
        "house_d1_confirmatory": {
            "label": "transfer reanalysis",
            "evaluation": house["evaluation"],
            "models": house["models"],
        },
        "withlist_confirmatory": {
            "label": "fail endpoint only; transfer reanalysis",
            "tau_source": "notes/research/DS/dspa_withlist/metrics.json",
            "evaluation": withlist["evaluation"],
            "models": withlist["models"],
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mismatch_path = OUT_DIR / "MISMATCH.md"
    if mismatch_path.exists():
        mismatch_path.unlink()
    metrics_path = OUT_DIR / "metrics.json"
    report_path = OUT_DIR / "report.md"
    metrics_path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_report(payload), encoding="utf-8")
    figure_paths = write_figures(payload, OUT_DIR / "figures")
    write_sha256(OUT_DIR, [metrics_path, report_path, *figure_paths])
    qwen_pv20 = payload["depdag_confirmatory"]["models"][QWEN]["policies"]["pv20"]
    print("WROTE", OUT_DIR)
    print(
        "QWEN_PV20",
        qwen_pv20["n_changed"],
        {name: qwen_pv20["classes"][name]["n"] for name in CLASSES},
    )
    pair = payload["depdag_confirmatory"]["models"][QWEN]["margin_vs_chosen_pair"]["pv10"]["changed_mixed_states"]
    print(
        "QWEN_PV10_PAIR",
        "same",
        pair["fraction_same_sign"],
        "opposite",
        pair["fraction_opposite_sign"],
        "r",
        pair["pearson_r"],
    )


if __name__ == "__main__":
    main()
