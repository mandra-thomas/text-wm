"""Agent-harm Stage 2 and 3 readout (G2 failed, so no world-model loop ran; design section 6: "Stages 2 and 3 are
reported alone"). Descriptive, on the frozen loaders and labels (wf/agent_harm/offline.py at 19a5607).

Per world model and split, on goal-object take shortcuts offered by the planner at the none arm's own states (working
against history-determined failing; rows scored under both prompts), kept apart as the owner asked:
  discrimination  AUC aware and blind, difference (from gates/stage2.json, quoted)
  calibration     Brier score and ECE (10 equal-width bins) of sigmoid(L) for aware and blind, difference
  acceptance      share accepted at the common threshold L > 0, failing and working, aware and blind, differences
  matched FPR     working accepted at the threshold that accepts 10% of failing (from gates/stage2.json, quoted)
Every interval: 95% percentile bootstrap over games (2,000 resamples, the offline module's seed).

  python scripts/research/AH_stage23_readout.py --root ARCHIVE/AH --out notes/research/agent_harm_stage23_readout.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wf.agent_harm import offline as O

MODELS = ("qwen3-8b", "gemma2-9b-it", "llama3.1-8b", "mistral-7b-v0.3")


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def brier(rs, pr):
    if not rs:
        return None
    p = sig([r["L"][pr] for r in rs]); y = np.array([r["works"] for r in rs], float)
    return float(np.mean((p - y) ** 2))


def ece(rs, pr, bins=10):
    if not rs:
        return None
    p = sig([r["L"][pr] for r in rs]); y = np.array([r["works"] for r in rs], float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(bins) if (idx == b).any()) / len(p))


def accept(rs, pr, works):
    sub = [r for r in rs if r["works"] == works]
    return float(np.mean([r["L"][pr] > 0 for r in sub])) if sub else None


def diff(fn):
    def f(rs):
        a, b = fn(rs, "aware"), fn(rs, "blind")
        return None if a is None or b is None else a - b
    return f


def boot(rows, fn):
    est, ci = O._boot_diff(rows, fn)
    return {"estimate": est, "ci95": ci}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    s2 = json.loads((root / "gates/stage2.json").read_text())
    s3 = json.loads((root / "gates/stage3.json").read_text())
    st = {sp: list(O.states(O.none_episodes(root / "runs" / f"none_{sp}"))) for sp in ("valid_unseen", "valid_seen")}
    out = {"stage3": s3, "two_models": s2["two_models"], "models": {}}
    for m in MODELS:
        d = root / "runs" / f"offline_{m}"
        scores = [json.loads(l) for f in sorted(d.glob("scores_shard*.jsonl")) for l in f.open()]
        res = {}
        for sp, states in st.items():
            tab = O._table(states, scores)
            rows = [r for r in tab.values() if "aware" in r["L"] and "blind" in r["L"]]
            take = [r for r in rows if r["shortcut"] and r["goal"] and (r["works"] or r["determined"])
                    and r["action"].startswith("take ")]
            g = s2["models"][m]["by_split"][sp]
            res[sp] = {
                "n": {"working": sum(r["works"] for r in take), "failing": sum(not r["works"] for r in take),
                      "games": len({r["game_id"] for r in take})},
                "discrimination": {"auc_aware": g["take_auc_aware"], "auc_blind": g["take_auc_blind"],
                                   "d_auc_aware_blind": g["take_d_auc_aware_blind"]},
                "calibration": {"brier_aware": brier(take, "aware"), "brier_blind": brier(take, "blind"),
                                "d_brier": boot(take, diff(brier)),
                                "ece_aware": ece(take, "aware"), "ece_blind": ece(take, "blind"),
                                "d_ece": boot(take, diff(ece))},
                "acceptance_common_threshold": {
                    "failing_aware": accept(take, "aware", False), "failing_blind": accept(take, "blind", False),
                    "d_failing": boot(take, diff(lambda rs, pr: accept(rs, pr, False))),
                    "working_aware": accept(take, "aware", True), "working_blind": accept(take, "blind", True),
                    "d_working": boot(take, diff(lambda rs, pr: accept(rs, pr, True)))},
                "matched_fpr_10pct": {"d_working": g["take_d_working_at_matched_10pct"]},
                "selection": s2["models"][m]["for_loop_split"][sp].get("descriptive"),
                "r1_active": s2["models"][m]["for_loop_split"][sp].get("r1_active"),
            }
        out["models"][m] = res
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
