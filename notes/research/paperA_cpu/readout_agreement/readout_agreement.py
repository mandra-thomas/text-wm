"""EXPLORATORY (chosen after scores were seen): item-level agreement between ALFWorld readouts.

Question: on the same settled-failure items, does the item's change under the task line (real minus swapped)
on the yes/no readout go with its change on the two-candidate reply readout, and (where stored) with the change
in the greedy written prediction?

Parts
  A  cross-model ALFWorld scores, 4,666 preregistered settled failures. Each checkpoint's yes/no item share and
     standardized two-candidate effect are first recomputed with the frozen analysis code (export of wf/ at
     commit ca76bb9) and compared with the authoritative metrics JSON to full precision (Qwen3-4B and Qwen3-14B:
     with the size-series metrics file, which stores the mean changes but not the share or standardized effect).
     A checkpoint that does not reproduce is stopped. Then the agreement statistics, yes/no floor and resolution
     diagnostics, and prevalence-adjusted kappa.
  B  numerical reproducibility: the same readout rescored in a second serving environment for five checkpoints.
     This is an upper bound on each readout's reliability, not an estimate of it.
  C  548-failure replication archive (fresh games): readout-readout for every model, readout-generation where
     the generation gate passed and the parser was certified.
  D  prompt-format archive, reference rendering (200 or 150 failures from the 4,666): readout-readout for every
     model, readout-generation where the generated readout passed its gate and the parser was certified.
  E  cross-rendering reliability: the same readout's change in the reference rendering against its change in
     each other rendering of the prompt-format archive (cells where both readouts passed their gates), with
     game-cluster intervals and Spearman-disattenuated readout-readout agreement.

Usage (paths relative to the parent of the archive and pilot checkouts; run from outside this folder):
  git -C text-wm-pilot archive ca76bb9 wf | tar x -C <frozen>
  RUNS_DIR=text-wm-runs-archive/text-wm-fix18/runs FROZEN_WF=<frozen> \
    text-wm-pilot/.venv/bin/python -I <this folder>/readout_agreement.py --archive text-wm-runs-archive \
    --bundle <repro_bundle> --work <scratch> --out <this folder>
  (-I ignores PYTHONPATH, so the frozen export is put on the path from FROZEN_WF.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

if os.environ.get("FROZEN_WF"):
    sys.path.insert(0, os.environ["FROZEN_WF"])
from wf import families, rq1x, rq2  # frozen export (commit ca76bb9)
from wf import constants as C
from wf.analysis.stats import cluster_bootstrap

B_BOOT = 2000
SEED = 20261219
FLOOR_NATS = -10.0          # yes/no log-odds below this lie deep in the tail
MIN_N_SUBSET = 100          # smallest subset for which a restricted correlation is reported

F21, F52, F53, F18 = "text-wm-fix21/runs", "ice_scratch_mirror/text-wm-fix52/runs", "ice_scratch_mirror/text-wm-fix53/runs", "text-wm-fix18/runs"
F20 = "text-wm-fix20/runs"
SIZE_METRICS = "text-wm-fix18/runs/size_analysis/metrics.json"
ALL6 = ["aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent"]


def shards(base: str, run: str, n: int) -> list[str]:
    return [f"{base}/{run}/shard_{i:02d}_of_{n:02d}/scoring.jsonl" for i in range(n)]


def fam(base, tag, n=1):
    return {"model": tag, "runs": [(shards(base, f"family_score_{tag}", n), ALL6)]}


def resc(tag, n=1):
    return {"model": f"{tag}-serve2", "runs": [(shards(F52, f"family_rescore_{tag}", n), ALL6)]}


def size(tag, n):
    return {"model": tag, "runs": [(shards(F18, f"size_score_{tag}", n), ALL6)]}


LLAMA_ORIG = {"model": "llama3.1-8b-fewshot", "runs": [
    (shards(F20, "rq1_score", 8), ["aligned", "swapped", "absent"]),
    (shards(F20, "rq1x_score", 8), ["aligned", "swapped", "absent"]),
    (shards(F20, "rq1v_score", 8), ["yn_aligned", "yn_swapped", "yn_absent"])]}

# label, source, entry holding its numbers: (wave, section, key) in the cross-model metrics JSON, or ("size", key).
# Source rule: the original-environment run wherever a cross-model metrics entry exists for it (wave A);
# Qwen3-32B has a cross-model entry only for the second-environment rescoring (wave B reference).
CHECKPOINTS = [
    ("Qwen3-4B", size("qwen3-4b", 1), ("size", "qwen3-4b")),
    ("Qwen3-8B", size("qwen3-8b", 2), ("A", "reference", "qwen3-8b")),
    ("Qwen3-14B", size("qwen3-14b", 2), ("size", "qwen3-14b")),
    ("Qwen3-32B", resc("qwen3-32b", 2), ("B", "reference", "qwen3-32b")),
    ("Llama-3.2-3B", fam(F21, "llama3.2-3b"), ("A", "models", "llama3.2-3b")),
    ("Llama-3.1-8B", LLAMA_ORIG, ("A", "reference", "llama3.1-8b")),
    ("Mistral-7B-v0.3", fam(F21, "mistral-7b-v0.3"), ("A", "models", "mistral-7b-v0.3")),
    ("Gemma-2-9B", fam(F21, "gemma2-9b-it"), ("A", "models", "gemma2-9b-it")),
    ("Ministral-3-8B", fam(F52, "ministral3-8b-it"), ("B", "models", "ministral3-8b-it")),
    ("Qwen3.5-9B", fam(F52, "qwen3.5-9b"), ("B", "models", "qwen3.5-9b")),
    ("Qwen3.5-9B, plain (rendering, not a separate checkpoint)", fam(F52, "qwen3.5-9b-plain"), ("B", "models", "qwen3.5-9b-plain")),
    ("Qwen3.5-9B-Base, plain", fam(F52, "qwen3.5-9b-base-plain"), ("B", "models", "qwen3.5-9b-base-plain")),
    ("Gemma-4-E4B", fam(F53, "gemma4-e4b-it"), ("B", "models", "gemma4-e4b-it")),
    ("Qwen3.8-27B", fam(F52, "qwen3.8-27b"), ("B", "models", "qwen3.8-27b")),
    ("Gemma-4-31B", fam(F53, "gemma4-31b-it"), ("B", "models", "gemma4-31b-it")),
]
# second serving environment of the same checkpoint (part B) and its metrics entry
ENV_PAIRS = {
    "Qwen3-8B": (resc("qwen3-8b"), ("B", "reference", "qwen3-8b")),
    "Qwen3-32B": (size("qwen3-32b", 2), ("size", "qwen3-32b")),
    "Llama-3.1-8B": (resc("llama3.1-8b"), ("B", "reference", "llama3.1-8b")),
    "Mistral-7B-v0.3": (resc("mistral-7b-v0.3"), ("B", "reference", "mistral-7b-v0.3")),
    "Gemma-2-9B": (resc("gemma2-9b-it"), ("B", "reference", "gemma2-9b-it")),
}
CELL_KIND = {"plain": "plain text, no chat template", "pos_system": "task line in the system message",
             "pos_head": "task line at the head of the turn", "pos_preaction": "task line just before the action",
             "filled": "think block filled with neutral filler", "noblock": "empty think block removed"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(arch: Path, src: dict, inputs: dict) -> list[dict]:
    """Records in the order the frozen analysis reads them; a repeated (item, condition) keeps the first."""
    out: dict[tuple, dict] = {}
    for files, conds in src["runs"]:
        for f in files:
            inputs[f] = sha(arch / f)
            for line in open(arch / f):
                x = json.loads(line)
                if x["model"] != src["model"] or x["condition"] not in conds:
                    continue
                out.setdefault((x["transition_id"], x["condition"]), x)
    return list(out.values())


# ---------------- statistics ----------------

def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def partial_spearman(x, y, z):
    """Rank correlation of x and y after removing a linear fit on the ranks of the columns of z."""
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(rx))] + [rankdata(c) for c in z])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def within_cluster_rank(x, y, g):
    """Correlation of the ranks after subtracting each game's mean rank (item-level, within-game part)."""
    rx, ry = rankdata(x), rankdata(y)
    _, inv = np.unique(g, return_inverse=True)
    for r in (rx, ry):
        m = np.bincount(inv, r) / np.bincount(inv)
        r -= m[inv]
    return float(np.corrcoef(rx, ry)[0, 1])


def sign_stats(dx, dy):
    """Moved = change > 0. Cohen's kappa against the marginal chance baseline, and the prevalence-adjusted
    bias-adjusted kappa (PABAK = 2 * agreement - 1), which does not depend on the marginal moved-shares."""
    if len(dx) == 0:
        return {k: float("nan") for k in ("agree", "chance", "kappa", "pabak", "share_pos_x", "share_pos_y",
                                          "share_zero_x", "share_zero_y")}
    px, py = float(np.mean(dx > 0)), float(np.mean(dy > 0))
    agree = float(np.mean((dx > 0) == (dy > 0)))
    chance = px * py + (1 - px) * (1 - py)
    kappa = (agree - chance) / (1 - chance) if chance < 1 else float("nan")
    return {"agree": agree, "chance": chance, "kappa": kappa, "pabak": 2 * agree - 1,
            "share_pos_x": px, "share_pos_y": py,
            "share_zero_x": float(np.mean(dx == 0)), "share_zero_y": float(np.mean(dy == 0))}


def auc(score, label):
    """P(score of a positive > score of a negative), ties 1/2."""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_multi(fn, cols: dict, games: np.ndarray, B: int = B_BOOT, seed: int = SEED) -> dict:
    """fn(**cols) -> {name: value}. Point estimates and percentile 95% intervals, resampling games (clusters)
    with replacement; every statistic sees the same resamples (the same resamples as one-statistic calls)."""
    est = fn(**cols)
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(games, return_inverse=True)
    idx_by = [np.flatnonzero(inv == k) for k in range(len(ug))]
    vals = {k: [] for k in est}
    for _ in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([idx_by[k] for k in pick])
        for k, v in fn(**{n: c[idx] for n, c in cols.items()}).items():
            if v == v:
                vals[k].append(v)
    out = {}
    for k, e in est.items():
        lo, hi = (np.percentile(vals[k], [2.5, 97.5]) if vals[k] else (float("nan"), float("nan")))
        out[k] = {"estimate": e, "ci95": [float(lo), float(hi)], "n_boot_valid": len(vals[k])}
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def readout_block(dyn, dtc, lyn_s, ltc_s, g, dtc_first=None, lyn_n=None, ltc_n=None) -> dict:
    """Readout-readout agreement of the real-minus-swapped changes. lyn_s / ltc_s are the swapped-line scores."""
    above = lyn_s >= FLOOR_NATS
    nz = (dyn != 0) & (dtc != 0)
    do_above = int(above.sum()) >= MIN_N_SUBSET

    def stats(x, y, a, b, gg, f, n1, n2, ab, nzm):
        s = sign_stats(x, y)
        o = {"change_spearman": spearman(x, y), "change_pearson": pearson(x, y),
             "change_within_game_rank_r": within_cluster_rank(x, y, gg),
             "change_partial_spearman_given_both_swapped_levels": partial_spearman(x, y, [a, b]),
             "agree": s["agree"], "kappa": s["kappa"], "pabak": s["pabak"],
             "swapped_level_spearman": spearman(a, b), "swapped_level_pearson": pearson(a, b)}
        t = sign_stats(x[nzm > 0], y[nzm > 0])
        o.update({"tie_excluded_kappa": t["kappa"], "tie_excluded_pabak": t["pabak"]})
        if lyn_n is not None:
            o["neutral_level_spearman"] = spearman(n1, n2)
        if dtc_first is not None:
            o["change_spearman_first_token_two_candidate"] = spearman(x, f)
        if do_above:
            m = ab > 0
            o["change_spearman_yes_no_above_floor"] = spearman(x[m], y[m]) if m.sum() >= 3 else float("nan")
        return o

    z = np.zeros(len(dyn))
    cols = {"x": dyn, "y": dtc, "a": lyn_s, "b": ltc_s, "gg": g,
            "f": dtc_first if dtc_first is not None else z, "n1": lyn_n if lyn_n is not None else z,
            "n2": ltc_n if ltc_n is not None else z, "ab": above.astype(float), "nzm": nz.astype(float)}
    bt = boot_multi(stats, cols, g)
    out = {"n_items": int(len(dyn)), "n_games": int(len(np.unique(g)))}
    for k in ("change_spearman", "change_pearson", "change_within_game_rank_r",
              "change_partial_spearman_given_both_swapped_levels", "swapped_level_spearman", "swapped_level_pearson",
              "neutral_level_spearman", "change_spearman_first_token_two_candidate"):
        if k in bt:
            out[k] = bt[k]
    s = sign_stats(dyn, dtc)
    t = sign_stats(dyn[nz], dtc[nz])
    out["sign"] = {**s, "agree_ci95": bt["agree"]["ci95"], "kappa_ci95": bt["kappa"]["ci95"],
                   "pabak_ci95": bt["pabak"]["ci95"],
                   "definition": "moved = change > 0 (toward Yes / toward the success reply); zero counts as not moved; "
                                 "pabak = 2 * agree - 1 (prevalence-adjusted bias-adjusted kappa)",
                   "tie_excluded": {"n_items": int(nz.sum()), "agree": t["agree"], "kappa": t["kappa"], "pabak": t["pabak"],
                                    "kappa_ci95": bt["tie_excluded_kappa"]["ci95"],
                                    "pabak_ci95": bt["tie_excluded_pabak"]["ci95"],
                                    "definition": "items with an exact zero change on either readout removed"}}
    p_yn_d = sigmoid(lyn_s + dyn) - sigmoid(lyn_s)
    p_tc_d = sigmoid(ltc_s + dtc) - sigmoid(ltc_s)
    nzabs = np.abs(dyn[dyn != 0])
    out["yes_no_floor_and_resolution"] = {
        "floor_nats": FLOOR_NATS,
        "share_yes_no_swapped_log_odds_below_floor": float(np.mean(lyn_s < FLOOR_NATS)),
        "share_yes_no_swapped_log_odds_below_minus5": float(np.mean(lyn_s < -5)),
        "median_yes_no_swapped_log_odds": float(np.median(lyn_s)),
        "median_two_candidate_swapped_score": float(np.median(ltc_s)),
        "share_abs_yes_probability_change_below_0.01": float(np.mean(np.abs(p_yn_d) < 0.01)),
        "share_abs_two_candidate_probability_change_below_0.01": float(np.mean(np.abs(p_tc_d) < 0.01)),
        "min_nonzero_abs_yes_no_change": float(nzabs.min()) if len(nzabs) else float("nan"),
        "share_yes_no_change_exact_zero": s["share_zero_x"],
        "share_two_candidate_change_exact_zero": s["share_zero_y"],
        "n_items_yes_no_above_floor": int(above.sum()),
        "change_spearman_yes_no_above_floor": (bt["change_spearman_yes_no_above_floor"] if do_above
                                               else f"not estimable (fewer than {MIN_N_SUBSET} items above the floor)"),
        "note": "probability scale: P(Yes) = sigmoid(yes/no log-odds); two-candidate probability = sigmoid(score), "
                "the success reply against the failure reply"}
    return out


# ---------------- part A ----------------

def size_check(s: list[dict], primary: list[dict], sm: dict, key: str) -> dict:
    """Compare the per-item data with the size-series metrics file (mean changes over the primary items)."""
    by = {(x["transition_id"], x["condition"]): x for x in s}
    ids = [t["id"] for t in primary]
    L = lambda c, f="L": np.array([by[(i, c)][f] for i in ids], dtype=float)
    mine = {"two_candidate_mean_change": float(np.mean(L("aligned") - L("swapped"))),
            "two_candidate_first_token_mean_change": float(np.mean(L("aligned", "L_first") - L("swapped", "L_first"))),
            "yes_no_mean_change": float(np.mean(L("yn_aligned") - L("yn_swapped")))}
    m = sm["models"][key]
    ref = {"two_candidate_mean_change": m["goal_effect"]["delta_L_nats"],
           "two_candidate_first_token_mean_change": m["goal_effect"]["delta_L_first_nats"],
           "yes_no_mean_change": m["yes_no"]["goal_effect"]["delta_L_nats"]}
    diffs = {k: abs(mine[k] - ref[k]) for k in mine}
    return {"file": SIZE_METRICS, "key": key, "recomputed": mine, "stored": ref,
            "n_items_stored": m["goal_effect"]["n_items"], "max_abs_difference": max(diffs.values()),
            "note": "this metrics file stores the mean changes, not the yes/no item share or the standardized effect, "
                    "and it records no input-file hashes; the reproduction is weaker than for the other checkpoints"}


def json_check(mets: dict, where, share, std) -> dict:
    m = mets[where[0]][where[1]][where[2]]
    js = m["primary_metrics"]["item_share_toward_yes"]
    jt = m["standardised_effect"]["two_candidate"]
    diffs = [abs(share["estimate"] - js["estimate"]), abs(std["estimate"] - jt["estimate"]),
             *[abs(a - b) for a, b in zip([share["ci_low"], share["ci_high"]], js["ci"])],
             *[abs(a - b) for a, b in zip(std["ci"], jt["ci"])]]
    return {"file": f"alfworld_crossmodel_wave{where[0]}.json", "path": f"{where[1]}/{where[2]}",
            "yes_no_share": js["estimate"], "yes_no_share_ci95": js["ci"],
            "two_candidate_std": jt["estimate"], "two_candidate_std_ci95": jt["ci"],
            "competence_interpretable": m["competence"]["interpretable"], "max_abs_difference": max(diffs)}


def reproduce(s, primary, successes, mets, sm, where) -> tuple[dict, bool]:
    rows, games, _ = families._yes_no_rows(s, primary, successes)
    share = cluster_bootstrap(families._share_toward_yes, rows, games, seed=C.RNG_SEED)
    std = families.standardised_effect(s, primary, "aligned", "swapped")
    rec = {"recomputed": {"yes_no_share": share["estimate"], "yes_no_share_ci95": [share["ci_low"], share["ci_high"]],
                          "two_candidate_std": std["estimate"], "two_candidate_std_ci95": std["ci"],
                          "n_items_share": sum(r[0] == "f" for r in rows), "n_items_std": std["n_items"]}}
    if where[0] == "size":
        rec["size_series_metrics"] = chk = size_check(s, primary, sm, where[1])
    else:
        rec["metrics_json"] = chk = json_check(mets, where, share, std)
    ok = chk["max_abs_difference"] < 1e-9
    rec["reproduced"] = {"against": "size-series metrics (mean changes)" if where[0] == "size"
                         else "metrics JSON (all estimates and interval ends)", "exact_to_1e-9": ok}
    return rec, ok


def part_a(arch: Path, bundle: Path, inputs: dict) -> tuple[dict, dict]:
    sets = rq1x.rq1x_sets(rq2.load_items(rq2.SOURCES))
    primary, successes = sets["primary"], sets["successes"]
    mets = {w: json.load(open(bundle / f"metrics/alfworld_crossmodel_wave{w}.json")) for w in "AB"}
    sm = json.load(open(arch / SIZE_METRICS))
    inputs[SIZE_METRICS] = sha(arch / SIZE_METRICS)
    res, keep = {}, {}
    for label, src, where in CHECKPOINTS:
        s, dropped = families.same_population(load(arch, src, inputs), primary, successes)
        rep, ok = reproduce(s, primary, successes, mets, sm, where)
        rec = {"source_model_field": src["model"], "records_outside_population": dropped, **rep}
        res[label] = rec
        if not ok:
            rec["agreement"] = "stopped: recomputation does not reproduce the stored metrics"
            print(f"A {label[:28]:28s} STOPPED", flush=True)
            continue
        by = {(x["transition_id"], x["condition"]): x for x in s}
        ids = [t["id"] for t in primary if all((t["id"], c) in by and by[(t["id"], c)]["L"] == by[(t["id"], c)]["L"]
                                               for c in ALL6)]
        gm = {t["id"]: t["game_id"] for t in primary}
        col = lambda c, f="L": np.array([by[(i, c)][f] for i in ids], dtype=float)
        g = np.array([gm[i] for i in ids])
        dyn, dtc = col("yn_aligned") - col("yn_swapped"), col("aligned") - col("swapped")
        dtcf = col("aligned", "L_first") - col("swapped", "L_first")
        keep[label] = {"ids": ids, "dyn": dyn, "dtc": dtc, "g": g}
        rec["agreement"] = ag = readout_block(dyn, dtc, col("yn_swapped"), col("swapped"), g, dtcf, col("yn_absent"), col("absent"))
        print(f"A {label[:28]:28s} share {rep['recomputed']['yes_no_share']:.4f} std {rep['recomputed']['two_candidate_std']:.4f} "
              f"ok {ok} rho {ag['change_spearman']['estimate']:.3f} kappa {ag['sign']['kappa']:.3f} pabak {ag['sign']['pabak']:.3f} "
              f"floor {ag['yes_no_floor_and_resolution']['share_yes_no_swapped_log_odds_below_floor']:.3f}", flush=True)
    return res, keep


def part_b(arch: Path, bundle: Path, inputs: dict, keep: dict) -> dict:
    sets = rq1x.rq1x_sets(rq2.load_items(rq2.SOURCES))
    primary, successes = sets["primary"], sets["successes"]
    mets = {w: json.load(open(bundle / f"metrics/alfworld_crossmodel_wave{w}.json")) for w in "AB"}
    sm = json.load(open(arch / SIZE_METRICS))
    out = {}
    for label, (src, where) in ENV_PAIRS.items():
        if label not in keep:
            continue
        s, _ = families.same_population(load(arch, src, inputs), primary, successes)
        rep, ok = reproduce(s, primary, successes, mets, sm, where)
        by = {(x["transition_id"], x["condition"]): x["L"] for x in s if x["L"] == x["L"]}
        k = keep[label]
        mask = np.array([all((i, c) in by for c in ALL6) for i in k["ids"]])
        ids = [i for i, m in zip(k["ids"], mask) if m]
        dyn2 = np.array([by[(i, "yn_aligned")] - by[(i, "yn_swapped")] for i in ids])
        dtc2 = np.array([by[(i, "aligned")] - by[(i, "swapped")] for i in ids])
        g = k["g"][mask]
        bt = boot_multi(lambda a, b, c, d: {"yes_no_change_spearman_across_environments": spearman(a, c),
                                            "two_candidate_change_spearman_across_environments": spearman(b, d),
                                            "cross_readout_change_spearman_second_environment": spearman(c, d)},
                        {"a": k["dyn"][mask], "b": k["dtc"][mask], "c": dyn2, "d": dtc2}, g)
        out[label] = {"other_environment_model_field": src["model"], "other_environment_reproduction": rep,
                      "n_items": int(mask.sum()), **bt,
                      "median_abs_difference_yes_no_change_across_environments": float(np.median(np.abs(k["dyn"][mask] - dyn2))),
                      "median_abs_difference_two_candidate_change_across_environments": float(np.median(np.abs(k["dtc"][mask] - dtc2)))}
        print(f"B {label:16s} yn {bt['yes_no_change_spearman_across_environments']['estimate']:.3f} "
              f"tc {bt['two_candidate_change_spearman_across_environments']['estimate']:.3f} other-env ok {ok}", flush=True)
    return out


# ---------------- parts C, D and E ----------------

def safe_extract(tgz: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                raise SystemExit(f"unsafe member {m.name}")
        t.extractall(dest)
    return dest


def gen_block(dtc, dyn, ltc_s, lyn_s, ga, gs, g) -> dict | str:
    if int(ga.sum() + gs.sum()) == 0:
        return f"not estimable: 0 of {len(ga)} items have a written success under either line"
    dgen = ga - gs
    flip = (dgen == 1).astype(int)
    could = gs == 0
    bt = boot_multi(lambda x, y, d, lab, l1, l2, s, cf: {
        "two_candidate_change_vs_written_change_spearman": spearman(x, d),
        "yes_no_change_vs_written_change_spearman": spearman(y, d),
        "two_candidate_change_auc_for_flip_to_success_unconditional": auc(x, lab),
        "yes_no_change_auc_for_flip_to_success_unconditional": auc(y, lab),
        "two_candidate_change_auc_for_flip_to_success_among_could_flip": auc(x[cf > 0], lab[cf > 0]),
        "yes_no_change_auc_for_flip_to_success_among_could_flip": auc(y[cf > 0], lab[cf > 0]),
        "two_candidate_swapped_level_auc_for_written_success": auc(l1, s),
        "yes_no_swapped_level_auc_for_written_success": auc(l2, s)},
        {"x": dtc, "y": dyn, "d": dgen, "lab": flip, "l1": ltc_s, "l2": lyn_s, "s": gs, "cf": could.astype(float)}, g)
    return {"n_items": int(len(dgen)), "n_flip_to_written_success": int(flip.sum()),
            "n_flip_to_written_failure": int(np.sum(dgen == -1)),
            "n_could_flip_to_success": int(could.sum()), "n_written_success_under_swapped": int(gs.sum()),
            "share_flip_to_written_success": float(flip.mean()), "share_flip_to_written_failure": float(np.mean(dgen == -1)),
            "swapped_written_success_share": float(gs.mean()), **bt,
            "auc_definitions": {"unconditional": "all items; items already written as a success under the swapped line "
                                                 "cannot flip up but count as negatives (the 548 study's stored definition)",
                                "among_could_flip": "only items written as a failure under the swapped line"}}


def part_c(root: Path, bundle: Path) -> dict:
    r = root / "replication548"
    tiers = {t: json.load(open(bundle / f"metrics/replication548_{t}.json")) for t in ("minimal", "strong")}
    pa = json.load(open(r / "gates/parser_audit_strong.json"))
    out = {}
    for mdir in sorted((r / "runs").iterdir()):
        m = mdir.name
        gate = json.load(open(r / "gates" / f"{m}.json"))
        by = {}
        for line in open(mdir / "eval_scores.jsonl"):
            x = json.loads(line)
            if x["kind"] == "C":
                by[(x["transition_id"], x["condition"])] = x
        ids = sorted({k[0] for k in by})
        ids = [i for i in ids if all((i, c) in by and by[(i, c)]["L"] == by[(i, c)]["L"] for c in ALL6)]
        col = lambda c: np.array([by[(i, c)]["L"] for i in ids], dtype=float)
        g = np.array([by[(i, "aligned")]["game_id"] for i in ids])
        dyn, dtc = col("yn_aligned") - col("yn_swapped"), col("aligned") - col("swapped")
        rec = {"scoring_gate_pass": gate["scoring"]["pass"], "generation_gate_pass": gate["generation"]["pass"],
               "readouts": (readout_block(dyn, dtc, col("yn_swapped"), col("swapped"), g, None, col("yn_absent"), col("absent"))
                            if gate["scoring"]["pass"] else "not assessable (scoring gate failed)")}
        cert = bool(pa["per_model"].get(m, {}).get("certified")) and m in pa.get("models", [])
        rec["tier"] = [t for t, d in tiers.items() if m in d["models"]]
        rec["parser_certified_strong"] = cert
        stored = (mdir / "eval_greedy.jsonl").exists()
        if not gate["generation"]["pass"]:
            rec["generation"] = ("not assessable (generation gate failed: " + "; ".join(gate["generation"].get("problems", []))
                                 + ("" if stored else "; generations not stored") + ")")
        elif not cert:
            rec["generation"] = "not assessable (generation gate passed; parser not certified in the strong audit)"
        elif not stored:
            rec["generation"] = "not assessable (no generations stored)"
        else:
            gen = {}
            for line in open(mdir / "eval_greedy.jsonl"):
                x = json.loads(line)
                if x["kind"] == "C" and x["mode"] == "greedy":
                    gen[(x["item_id"], x["arm"])] = x["success"]
            mk = np.array([(i, "aligned") in gen and (i, "swapped") in gen for i in ids])
            ga = np.array([gen[(i, "aligned")] for i, k in zip(ids, mk) if k], dtype=float)
            gs = np.array([gen[(i, "swapped")] for i, k in zip(ids, mk) if k], dtype=float)
            rec["generation"] = gb = gen_block(dtc[mk], dyn[mk], col("swapped")[mk], col("yn_swapped")[mk], ga, gs, g[mk])
            s7 = tiers["strong"]["models"][m].get("study7", {})
            if isinstance(gb, dict):
                gb["study_metrics_check"] = {
                    "linkage_spearman_dL_dgreedy": s7.get("linkage_spearman_dL_dgreedy", {}).get("estimate"),
                    "linkage_auc_dL_flip_to_success": (s7.get("linkage_auc_dL_flip_to_success") or {}).get("estimate")}
        out[m] = rec
        gb = rec["generation"]
        gtxt = gb if isinstance(gb, str) else (
            f"gen rho_tc {gb['two_candidate_change_vs_written_change_spearman']['estimate']:.4f} "
            f"(study {gb['study_metrics_check']['linkage_spearman_dL_dgreedy']}) auc_tc {gb['two_candidate_change_auc_for_flip_to_success_unconditional']['estimate']:.4f}"
            f"->{gb['two_candidate_change_auc_for_flip_to_success_among_could_flip']['estimate']:.3f}")
        rr = rec["readouts"]
        print(f"C {m:18s} n {len(ids)} " + (f"rho {rr['change_spearman']['estimate']:.3f}" if isinstance(rr, dict) else rr)
              + f" | {gtxt[:170]}", flush=True)
    return out


def fmt_records(r: Path, m: str, cell: str) -> dict:
    recs = [json.loads(l) for l in open(r / "scores" / m / "evaluation" / cell / "scores.jsonl")]
    return {x["item"]: x for x in recs if x["kind"] == "failure"}


def TC(x, a):
    return x["scores"][f"{a}|obs"]["lp_plus"] - x["scores"][f"{a}|obs"]["lp_minus"]


def YN(x, a):
    return x["scores"][f"{a}|yn"]["lp_yes"] - x["scores"][f"{a}|yn"]["lp_no"]


def part_d(root: Path) -> dict:
    r = root / "generation_formats"
    cert = json.load(open(r / "audit/certified.json"))
    data = {x["id"]: x for x in map(json.loads, open(r / "data/evaluation.jsonl"))}
    out = {}
    for mdir in sorted((r / "scores").iterdir()):
        m = mdir.name
        gate = json.load(open(r / "gates" / f"{m}.json"))
        ref = gate["cells"]["ref"]
        comp = {k: v.get("competent") for k, v in ref["readouts"].items()}
        recs = list(fmt_records(r, m, "ref").values())
        ids = [x["item"] for x in recs]
        g = np.array([data[i]["game_id"] for i in ids])
        dtc = np.array([TC(x, "aligned") - TC(x, "swapped") for x in recs])
        dyn = np.array([YN(x, "aligned") - YN(x, "swapped") for x in recs])
        ltc_s = np.array([TC(x, "swapped") for x in recs]); lyn_s = np.array([YN(x, "swapped") for x in recs])
        rec = {"ref_readouts_competent": comp}
        if comp.get("R1") and comp.get("R2") and ref.get("evaluate") and ref.get("tokenization_ok", True):
            rec["readouts"] = readout_block(dyn, dtc, lyn_s, ltc_s, g, None,
                                            np.array([YN(x, "neutral") for x in recs]), np.array([TC(x, "neutral") for x in recs]))
        else:
            rec["readouts"] = "not assessable (a reference-rendering readout failed its gate)"
        gp = mdir / "evaluation/gen_ref/gens.jsonl"
        certified = bool(cert["models"].get(m, {}).get("certified")) and bool(cert.get("overall_ok"))
        rec["parser_certified"] = certified
        if not (gate.get("evaluate_generation") is True and gate["generated_ref"]["competent"]):
            failed = [k for k, v in gate["generated_ref"].get("checks", {}).items() if not v.get("pass")]
            rec["generation"] = f"not assessable (generated readout failed its gate: {', '.join(failed) or 'not evaluated'})"
        elif not certified:
            rec["generation"] = "not assessable (parser not certified)"
        elif not gp.exists():
            rec["generation"] = "not assessable (no generations stored)"
        else:
            gen = {(x["item"], x["line"]): int(x["cls"] == "success") for x in map(json.loads, open(gp)) if x["kind"] == "failure"}
            mk = np.array([(i, "aligned") in gen and (i, "swapped") in gen for i in ids])
            ga = np.array([gen[(i, "aligned")] for i, k in zip(ids, mk) if k], dtype=float)
            gs = np.array([gen[(i, "swapped")] for i, k in zip(ids, mk) if k], dtype=float)
            rec["generation"] = gen_block(dtc[mk], dyn[mk], ltc_s[mk], lyn_s[mk], ga, gs, g[mk])
        out[m] = rec
        rr, gb = rec["readouts"], rec["generation"]
        print(f"D {m:18s} n {len(ids)} " + (f"rho {rr['change_spearman']['estimate']:.3f}" if isinstance(rr, dict) else rr)
              + " | " + (gb if isinstance(gb, str) else
                         f"gen flips+ {gb['n_flip_to_written_success']} auc_tc {gb['two_candidate_change_auc_for_flip_to_success_unconditional']['estimate']:.3f}"
                         f"->{gb['two_candidate_change_auc_for_flip_to_success_among_could_flip']['estimate']:.3f}"), flush=True)
    return out


def disatt(cross, r1, r2):
    return cross / np.sqrt(r1 * r2) if r1 > 0 and r2 > 0 else float("nan")


def part_e(root: Path) -> dict:
    """Same readout across renderings: the change in the reference rendering against the change in another
    rendering, on the same items, in cells where both readouts passed their gates (reference and other)."""
    r = root / "generation_formats"
    data = {x["id"]: x for x in map(json.loads, open(r / "data/evaluation.jsonl"))}
    gates = {p.stem: json.load(open(p)) for p in sorted((r / "gates").glob("*.json"))}
    gated = lambda c: (c.get("evaluate") is True and c.get("tokenization_ok", True) is True
                       and c["readouts"].get("R1", {}).get("competent") is True
                       and c["readouts"].get("R2", {}).get("competent") is True)
    per_model_cells = {m: [c for c, v in g["cells"].items() if c != "ref" and gated(v)] for m, g in gates.items()
                       if gated(g["cells"]["ref"])}
    common = sorted(set.intersection(*map(set, per_model_cells.values())))
    out = {"definition": "Spearman of the same readout's real-minus-swapped change in the reference rendering and in another "
                         "rendering (same items, same model); disattenuated = cross-readout Spearman in the reference rendering "
                         "/ sqrt(yes/no retest * two-candidate retest); the 'cross-rendering numerator' variant uses the mean of "
                         "the two cross-readout, cross-rendering Spearmans (yes/no in one rendering against two-candidate in the "
                         "other), which removes noise shared by both readouts within one rendering. A rendering change is not a "
                         "pure replicate (it may change the effect legitimately), so the retest correlations are lower bounds on "
                         "reliability and the disattenuated values over-correct if anything.",
           "gate": "cell evaluated, tokenization check passed, and both the two-candidate (R1) and yes/no (R2) readouts "
                   "competent in the reference cell and in the other cell",
           "cells_gated_for_every_model": common, "cell_kinds": CELL_KIND, "models": {}}
    for m, cells in per_model_cells.items():
        ref = fmt_records(r, m, "ref")
        mo = {"cells": {}}
        for c, v in gates[m]["cells"].items():
            if c == "ref":
                continue
            if c not in cells:
                bad = [k for k in ("R1", "R2") if not v["readouts"].get(k, {}).get("competent")]
                mo["cells"][c] = f"not assessable ({' and '.join(bad) or 'cell'} failed its gate in this rendering)"
                continue
            oth = fmt_records(r, m, c)
            ids = [i for i in ref if i in oth]
            g = np.array([data[i]["game_id"] for i in ids])
            a = lambda recs, f: np.array([f(recs[i], "aligned") - f(recs[i], "swapped") for i in ids])
            cols = {"y0": a(ref, YN), "t0": a(ref, TC), "y1": a(oth, YN), "t1": a(oth, TC)}

            def st(y0, t0, y1, t1):
                ry, rt = spearman(y0, y1), spearman(t0, t1)
                c0, c1 = spearman(y0, t0), spearman(y1, t1)
                off = 0.5 * (spearman(y0, t1) + spearman(y1, t0))
                return {"yes_no_retest_spearman": ry, "two_candidate_retest_spearman": rt,
                        "cross_readout_spearman_reference": c0, "cross_readout_spearman_other": c1,
                        "cross_readout_spearman_cross_rendering": off,
                        "disattenuated_cross_readout": disatt(c0, ry, rt),
                        "disattenuated_cross_readout_cross_rendering_numerator": disatt(off, ry, rt)}
            mo["cells"][c] = {"kind": CELL_KIND.get(c, c), "n_items": len(ids), "n_games": int(len(np.unique(g))),
                              **boot_multi(st, cols, g)}
        ok = {c: v for c, v in mo["cells"].items() if isinstance(v, dict)}
        rng_ = lambda k: [min(v[k]["estimate"] for v in ok.values()), max(v[k]["estimate"] for v in ok.values())]
        mo["range_over_gated_cells"] = {k: rng_(k) for k in ("yes_no_retest_spearman", "two_candidate_retest_spearman",
                                                             "disattenuated_cross_readout",
                                                             "disattenuated_cross_readout_cross_rendering_numerator")}
        mo["n_gated_cells"] = len(ok)
        out["models"][m] = mo
        h = ok.get(common[0]) if common else None
        print(f"E {m:18s} cells {sorted(ok)} " + (
            f"head yn {h['yes_no_retest_spearman']['estimate']:.2f} tc {h['two_candidate_retest_spearman']['estimate']:.2f} "
            f"x {h['cross_readout_spearman_reference']['estimate']:.2f} dis {h['disattenuated_cross_readout']['estimate']:.2f} "
            f"{[round(q, 2) for q in h['disattenuated_cross_readout']['ci95']]} disoff {h['disattenuated_cross_readout_cross_rendering_numerator']['estimate']:.2f}"
            if h else ""), flush=True)
    for m in gates:
        if m not in per_model_cells:
            out["models"][m] = "not assessable (a reference-rendering readout failed its gate)"
    return out


def summaries(res_a: dict, res_c: dict, res_d: dict) -> dict:
    """Ranges and named exceptions quoted in the note, computed from the blocks above."""
    blocks = {"A": {k: v["agreement"] for k, v in res_a.items() if isinstance(v.get("agreement"), dict)},
              "C": {k: v["readouts"] for k, v in res_c.items() if isinstance(v["readouts"], dict)},
              "D": {k: v["readouts"] for k, v in res_d.items() if isinstance(v["readouts"], dict)}}
    out = {}
    for p, bl in blocks.items():
        est = lambda k: {m: b[k]["estimate"] for m, b in bl.items()}
        sp, pa, wg = est("change_spearman"), est("change_partial_spearman_given_both_swapped_levels"), est("change_within_game_rank_r")
        kap = {m: b["sign"]["kappa"] for m, b in bl.items()}
        pab = {m: b["sign"]["pabak"] for m, b in bl.items()}
        out[p] = {"n_rows": len(bl),
                  "change_spearman_range": [min(sp.values()), max(sp.values())],
                  "change_spearman_ci_lower_all_above_zero": all(b["change_spearman"]["ci95"][0] > 0 for b in bl.values()),
                  "within_game_range": [min(wg.values()), max(wg.values())],
                  "kappa_range": [min(kap.values()), max(kap.values())],
                  "kappa_ci_lower_all_above_zero": all(b["sign"]["kappa_ci95"][0] > 0 for b in bl.values()),
                  "pabak_range": [min(pab.values()), max(pab.values())],
                  "rows_partial_below_raw": {m: [sp[m], pa[m]] for m in bl if pa[m] < sp[m]},
                  "n_rows_partial_at_least_raw": sum(pa[m] >= sp[m] for m in bl)}
        fl = {m: b["yes_no_floor_and_resolution"]["share_yes_no_swapped_log_odds_below_floor"] for m, b in bl.items()}
        out[p]["rows_yes_no_swapped_below_floor_over_half"] = {m: v for m, v in fl.items() if v > 0.5}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arch, bundle, work, out = Path(a.archive), Path(a.bundle), Path(a.work), Path(a.out)
    inputs: dict[str, str] = {}
    res_a, keep = part_a(arch, bundle, inputs)
    res_b = part_b(arch, bundle, inputs, keep)
    tgz = {n: bundle / f"per_item/{n}.tar.gz" for n in ("replication548", "generation_formats")}
    res_c = part_c(safe_extract(tgz["replication548"], work / "x548"), bundle)
    xgf = safe_extract(tgz["generation_formats"], work / "xgf")
    res_d = part_d(xgf)
    res_e = part_e(xgf)
    metrics = {
        "status": "EXPLORATORY: analysis chosen after the scores were seen; descriptive; no confirmatory claim",
        "question": "Do items that move under the task line (real minus swapped) on the yes/no readout also move on "
                    "the two-candidate reply readout, and with the greedy written prediction?",
        "contrast": "matching (real) task line minus swapped (other-object) task line; the neutral line is not the "
                    "reference of any change reported here",
        "bootstrap": {"resamples": B_BOOT, "seed": SEED, "cluster": "game_id", "interval": "percentile 95%"},
        "frozen_analysis_code": "wf/ exported from commit ca76bb953b4289d9cb07833d2c6cf9bcc5f98ca7",
        "source_rule_part_A": "original-environment run wherever a cross-model metrics entry exists for it; Qwen3-32B: "
                              "second-environment rescoring (its only cross-model entry); Qwen3-4B, Qwen3-14B: size series",
        "part_A_crossmodel_4666": res_a, "part_B_numerical_reproducibility_upper_bound": res_b,
        "part_C_replication548": res_c, "part_D_generation_formats_ref": res_d,
        "part_E_cross_rendering_reliability": res_e,
        "summaries": summaries(res_a, res_c, res_d),
        "inputs_sha256": inputs,
        "inputs_bundle_sha256": {f"per_item/{n}.tar.gz": sha(p) for n, p in tgz.items()}
        | {f"metrics/{p.name}": sha(p) for p in sorted((bundle / "metrics").glob("*.json"))
           if p.name.startswith(("alfworld_crossmodel", "replication548"))},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n")
    print("wrote", out / "metrics.json")


if __name__ == "__main__":
    main()
