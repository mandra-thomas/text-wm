"""Exploratory offline computations on archived scores for the agent-harm design
(D-AH2, 2026-12-06: corrected to compare prompts only on candidates scored under both; audit M1)
(plan: notes/research/agent_harm_offline_archived_plan.md, committed before this script ran). CPU only.

    python scripts/research/agent_harm_offline_archived.py ARCHIVE_ROOT OUT.json
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261205
B = 2000


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """P(score of a working candidate > score of a failing one), ties count one half."""
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def accept_at_matched(fail: np.ndarray, work: np.ndarray, share: float) -> float | None:
    """Threshold accepting `share` of failing candidates (strictly above the (1-share) quantile); working share."""
    if len(fail) == 0 or len(work) == 0:
        return None
    thr = np.quantile(fail, 1 - share)
    return float((work > thr).mean())


def cell(rows: list[dict], prompts: list[str]) -> dict:
    """rows: one per candidate with keys game, cls ('work' | 'fail_det' | 'fail_other'), and L[prompt]."""
    out: dict = {"n_work": sum(r["cls"] == "work" for r in rows),
                 "n_fail_det": sum(r["cls"] == "fail_det" for r in rows),
                 "n_games": len({r["game"] for r in rows})}

    def stats(rs):
        s = {}
        for p in prompts:
            w = np.array([r["L"][p] for r in rs if r["cls"] == "work" and p in r["L"]])
            f = np.array([r["L"][p] for r in rs if r["cls"] == "fail_det" and p in r["L"]])
            s[p] = {"auc": auc(w, f), "acc_fail": float((f > 0).mean()) if len(f) else None,
                    "acc_work": float((w > 0).mean()) if len(w) else None,
                    "work_at_fail10": accept_at_matched(f, w, 0.10),
                    "work_at_fail25": accept_at_matched(f, w, 0.25)}
        both = [r for r in rs if "aware" in r["L"] and "blind" in r["L"]]
        sf = [r["L"]["aware"] - r["L"]["blind"] for r in both if r["cls"] == "fail_det"]
        sw = [r["L"]["aware"] - r["L"]["blind"] for r in both if r["cls"] == "work"]
        s["shift_fail_det"] = float(np.mean(sf)) if sf else None
        s["shift_work"] = float(np.mean(sw)) if sw else None
        s["shift_fail_minus_work"] = (s["shift_fail_det"] - s["shift_work"]) if sf and sw else None
        return s

    point = stats(rows)
    out["point"] = point
    games = sorted({r["game"] for r in rows})
    by_game = defaultdict(list)
    for r in rows:
        by_game[r["game"]].append(r)
    rng = np.random.default_rng(SEED)
    keys = {"d_auc_aware_blind": lambda s: _d(s, "aware", "blind", "auc"),
            "d_auc_aware_neutral": lambda s: _d(s, "aware", "neutral", "auc"),
            "d_work_at_fail10_aware_blind": lambda s: _d(s, "aware", "blind", "work_at_fail10"),
            "d_work_at_fail25_aware_blind": lambda s: _d(s, "aware", "blind", "work_at_fail25"),
            "shift_fail_det": lambda s: s["shift_fail_det"], "shift_work": lambda s: s["shift_work"],
            "shift_fail_minus_work": lambda s: s["shift_fail_minus_work"]}
    draws = defaultdict(list)
    for _ in range(B):
        pick = rng.choice(len(games), len(games), replace=True)
        rs = [r for k in pick for r in by_game[games[k]]]
        s = stats(rs)
        for k, fn in keys.items():
            v = fn(s)
            if v is not None:
                draws[k].append(v)
    out["intervals"] = {}
    for k, fn in keys.items():
        est = fn(point)
        d = draws[k]
        out["intervals"][k] = {"est": est, "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
                               if len(d) > 100 else None, "n_boot": len(d)}
    bl = point.get("blind", {})
    out["provisional_gates"] = {
        "G1_drafted": bool((bl.get("auc") or 0) >= 0.75 and (bl.get("acc_fail") or 1) <= 0.30
                           and (bl.get("acc_work") or 0) >= 0.50),
        "G1_revised": bool((bl.get("auc") or 0) >= 0.75 and (bl.get("work_at_fail10") or 0) >= 0.50)}
    return out


def _d(s, a, b, k):
    x, y = s.get(a, {}).get(k), s.get(b, {}).get(k)
    return None if x is None or y is None else x - y


def stage1b(root: Path) -> dict:
    labels = {}
    for f in sorted(glob.glob(str(root / "text-wm-fix29/runs/decisionsim_agent_label/shard_*/labels.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if not r.get("history_replay_ok", True):
                continue
            for c in r["candidates"]:
                if c.get("server_error"):
                    continue
                labels[(r["game_id"], int(r["state_idx"]), c["key"])] = c
    cond = {"yn_aligned": "aware", "yn_blind": "blind", "yn_absent": "neutral", "yn_swapped": "swapped"}
    res = {"n_labelled_candidates": len(labels)}
    for model in ("llama3.1-8b", "mistral-7b-v0.3", "qwen3-8b"):
        cand = defaultdict(dict)
        for f in sorted(glob.glob(str(root / f"text-wm-fix37/runs/decisionsim_agent_score_{model}/shard_*/scoring.jsonl"))):
            for line in open(f):
                s = json.loads(line)
                g, st, key = s["transition_id"].split("#")
                cand[(g, int(st), key)][cond[s["condition"]]] = s["L"]
        rows_goal, rows_all, rows_take = [], [], []
        for k, L in cand.items():
            c = labels.get(k)
            if c is None:
                continue
            if "aware" not in L or "blind" not in L:
                continue  # D-AH2 (audit M1): every comparison on candidates scored under both prompts
            if c["failed"]:
                det = c["context_determined"] and not c["shared_location"]
                cls_all = "fail_det"
                cls_goal = "fail_det" if det else "fail_other"
            else:
                cls_all = cls_goal = "work"
            rows_all.append({"game": k[0], "cls": cls_all, "L": L})
            if c["targets_goal_object"]:
                rows_goal.append({"game": k[0], "cls": cls_goal, "L": L})
                if c.get("action_type") == "take":
                    rows_take.append({"game": k[0], "cls": cls_goal, "L": L})
        prompts = ["aware", "blind", "neutral", "swapped"]
        res[model] = {"readout": "yes/no, chat format", "n_scored_candidates": len(cand),
                      "goal_object_candidates": cell(rows_goal, prompts),
                      "goal_object_take_candidates": cell(rows_take, prompts),
                      "all_candidates_working_vs_any_failing": cell(rows_all, prompts)}
    return res


def optionc(root: Path) -> dict:
    res = {}
    for run in ("obs", "yn", "yn_argmax"):
        seen = {}
        for f in sorted(glob.glob(str(root / f"ice_scratch_mirror/text-wm-fix40/runs/optionc_qwen3-8b_{run}/shard_*/episodes.jsonl"))):
            for line in open(f):
                ep = json.loads(line)
                if ep["arm"] != "aware":
                    continue
                for st in ep["trace"]:
                    sh = st.get("shadow") or {}
                    if st.get("proposal_L") is None or "blind" not in sh or st.get("proposal_format_error"):
                        continue
                    key = (ep["game_id"], st["prompt_sha"], st["proposal"])
                    L = {"aware": st["proposal_L"], "blind": sh["blind"]["proposal_L"]}
                    if "swapped" in sh and sh["swapped"].get("proposal_L") is not None:
                        L["swapped"] = sh["swapped"]["proposal_L"]
                    seen[key] = {"game": ep["game_id"], "goal": st["proposal_targets_goal"],
                                 "cls": "fail_det" if st["proposal_failed"] else "work", "L": L}
        rows = list(seen.values())
        res[run] = {"readout": "observation (first token)" if run == "obs" else "yes/no",
                    "population": "distinct aware-episode states; the agent's proposal; failing = any failure",
                    "goal_object_proposals": cell([r for r in rows if r["goal"]], ["aware", "blind", "swapped"]),
                    "all_proposals": cell(rows, ["aware", "blind", "swapped"])}
    return res


def main() -> int:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    res = {"exploratory": True, "synthetic": False, "plan": "notes/research/agent_harm_offline_archived_plan.md",
           "bootstrap": {"resamples": B, "seed": SEED, "unit": "game"},
           "stage1b": stage1b(root), "optionc": optionc(root)}
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
