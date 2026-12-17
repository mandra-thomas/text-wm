"""DepDAG qual/dev features only. No confirmatory states are read."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wf.research.ds.existing_data import auroc_exact, threshold_for_rate
from wf.research.ds_pa.analyze_dspa import _get_score, _open_read, load_scores

ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT.parent / "text-wm-runs-archive" / "research_2026-12" / "DSPA" / "runs"
ITEMS = ROOT / "data" / "ds_pa" / "depdag_v1.jsonl.gz"
OUT = ROOT / "notes" / "research" / "DS" / "hx" / "dev_features.json"
MODELS = ("mistral-7b-v0.3", "qwen3-8b", "qwen3.5-9b", "gemma4-31b-it")
CONDS = ("blind", "aware")


def _states() -> list[dict]:
    rows = []
    with _open_read(ITEMS) as fh:
        for ln in fh:
            r = json.loads(ln)
            if str(r.get("partition")) == "qual":
                rows.append(r)
    return rows


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def features_for(model: str, states: list[dict]) -> dict:
    dirs = [ARCHIVE / "qual_depdag" / model, ARCHIVE / "conf_depdag" / model]
    qual_sids = {str(s["state_id"]) for s in states}
    scores = load_scores(dirs, model)
    scores = {k: v for k, v in scores.items() if k.split("|", 1)[0] in qual_sids}

    y, lb, la = [], [], []
    ws_auc = []
    margin_b, margin_a = [], []
    shifts = {k: [] for k in ("failing", "working", "useful", "goal_chain", "non_goal_chain")}
    by_cond_scores = {c: {"failing": [], "useful": []} for c in CONDS}
    rank1_fail = []
    n_skip = 0

    for st in states:
        sid = str(st["state_id"])
        pairs = []
        for ci, c in enumerate(st.get("cands") or []):
            cid = str(c.get("cand_id", ci))
            act = str(c.get("action", ""))
            rec = {}
            ok = True
            for cond in CONDS:
                val = _get_score(scores, sid, cid, act, cond)
                if val != val:  # NaN
                    ok = False
                    break
                rec[cond] = float(val)
            if not ok or c.get("works") is None:
                n_skip += 1
                continue
            works = bool(c["works"])
            useful = bool(c.get("useful"))
            goal_chain = bool(c.get("in_goal_chain"))
            pairs.append((c, rec, works, useful, goal_chain))
        if not pairs:
            continue
        # Rank-1 is the proposer's first action, even if a later candidate was dropped.
        rank1 = [p for p in pairs if int(p[0].get("rank", 99)) == 1]
        if rank1:
            rank1_fail.append(0.0 if rank1[0][2] else 1.0)
        ys = [1 if p[2] else 0 for p in pairs]
        for p in pairs:
            _, rec, works, useful, goal_chain = p
            y.append(ys and (1 if works else 0))
            lb.append(rec["blind"])
            la.append(rec["aware"])
            delta = rec["aware"] - rec["blind"]
            shifts["failing" if not works else "working"].append(delta)
            if useful:
                shifts["useful"].append(delta)
            shifts["goal_chain" if goal_chain else "non_goal_chain"].append(delta)
            for cond in CONDS:
                if not works:
                    by_cond_scores[cond]["failing"].append(rec[cond])
                if useful:
                    by_cond_scores[cond]["useful"].append(rec[cond])
        if 0 in ys and 1 in ys:
            y_arr = np.array(ys, dtype=int)
            b_arr = np.array([p[1]["blind"] for p in pairs])
            a_arr = np.array([p[1]["aware"] for p in pairs])
            ws_auc.append(float(auroc_exact(b_arr, y_arr)))
            margin_b.append(float(b_arr[y_arr == 1].mean() - b_arr[y_arr == 0].mean()))
            margin_a.append(float(a_arr[y_arr == 1].mean() - a_arr[y_arr == 0].mean()))

    y_arr = np.array(y, dtype=int)
    b_arr = np.array(lb, dtype=float)
    taus = {}
    near = {}
    for cond in CONDS:
        fail = np.array(by_cond_scores[cond]["failing"], dtype=float)
        useful = np.array(by_cond_scores[cond]["useful"], dtype=float)
        tau = float(threshold_for_rate(fail, 0.10, conservative=True)) if len(fail) else None
        taus[cond] = tau
        def frac(xs: np.ndarray, tau: float | None) -> float | None:
            if tau is None or len(xs) == 0:
                return None
            return float(np.mean(np.abs(xs - tau) <= 0.5))
        near[cond] = {
            "failing": frac(fail, tau),
            "useful": frac(useful, tau),
            "n_failing": int(len(fail)),
            "n_useful": int(len(useful)),
        }

    return {
        "model": model,
        "split": "depdag_qual",
        "n_candidates_scored_both": len(y),
        "n_candidates_skipped": n_skip,
        "n_mixed_states_margin": len(margin_b),
        "blind_pooled_auroc": float(auroc_exact(b_arr, y_arr)),
        "blind_within_state_auroc": _mean(ws_auc),
        "within_state_margin_blind": _mean(margin_b),
        "within_state_margin_aware": _mean(margin_a),
        "mean_shift_aware_minus_blind": {k: _mean(v) for k, v in shifts.items()},
        "tau_fpr10": taus,
        "frac_within_0.5nat_of_tau": near,
        "rank1_fail_rate": _mean(rank1_fail),
        "n_states_rank1": len(rank1_fail),
    }


def main() -> None:
    states = _states()
    assert len(states) == 401, len(states)
    out = {
        "source": "DepDAG qual only. Confirmatory states were not aggregated.",
        "within_0.5nat": "inclusive absolute distance |L - tau_fpr10| <= 0.5",
        "margin": "unweighted mean over mixed states of (mean L on working candidates minus mean L on failing candidates)",
        "within_state_auroc": "unweighted mean of per-state blind AUROC on mixed states",
        "rank1_fail_rate": "fraction of qual states whose rank-1 candidate fails",
        "models": {m: features_for(m, states) for m in MODELS},
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for m, f in out["models"].items():
        print(
            m,
            "auc", round(f["blind_pooled_auroc"], 3),
            "ws", round(f["blind_within_state_auroc"], 3),
            "Mb", round(f["within_state_margin_blind"], 3),
            "Ma", round(f["within_state_margin_aware"], 3),
            "nearF", None if f["frac_within_0.5nat_of_tau"]["aware"]["failing"] is None else round(f["frac_within_0.5nat_of_tau"]["aware"]["failing"], 3),
            "nearU", None if f["frac_within_0.5nat_of_tau"]["aware"]["useful"] is None else round(f["frac_within_0.5nat_of_tau"]["aware"]["useful"], 3),
            "r1", round(f["rank1_fail_rate"], 3),
        )


if __name__ == "__main__":
    main()
