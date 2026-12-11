"""FM cue-only control (notes/research/FM_design.md section 8.2), after C5 (notes/research/c5_cue_baseline.md and
scripts/research/c5_cue_baseline.py on research/X-items): how well surface cues alone separate twins from the
mention-matched failures, in each of FM's two discrimination populations.

C5's four cues per item, from the history text with the task line excluded: the number of actions, actions since the
last step naming the goal object, the number of mentions, never mentioned. Their out-of-fold AUC comes from a logistic
regression of twin (1) against failure (0), five folds grouped by world (fold = world index mod 5 over sorted world
ids), features standardized within the training folds; single-cue AUCs are in-sample. Further cues are reported
alone (EXTRA). In the blocked-move population C5's four cues are equal within every pair by construction, so their 0.5 is
not a test; "the last observation is a room", "says can't" and "the move was north or south" separate it perfectly, as
the evidence that the move failed or as wording tied to it, so C2 there is a test of reading whether the last move
succeeded and nothing more.

The cues do not depend on the format: every format carries the same history (parse.py's check), so the control is
computed once, on X2's canonical text.
"""
from __future__ import annotations

import re

import numpy as np

from wf.research.fm.items import c5_cues

KEYS = ("n_steps", "since_mention", "mention_count", "never_mentioned")
EXTRA = ("last_action_is_move", "last_observation_is_room", "last_observation_names_swapped_object",
         "last_observation_names_target", "last_observation_says_cannot", "last_action_is_north_or_south")


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    sneg = np.sort(neg)
    lo, hi = np.searchsorted(sneg, pos, "left"), np.searchsorted(sneg, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg))) if len(pos) and len(neg) else float("nan")


def logistic_fit(X, y, ridge=1e-3, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p) - ridge * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def extra_cues(t: dict) -> dict:
    lines = t["history_text"].split("\n")
    acts = [ln for ln in lines if ln.startswith("> ")]
    last_act = acts[-1][2:] if acts else ""
    last_obs_start = max(i for i, ln in enumerate(lines) if ln.startswith("> ")) + 1 if acts else 0
    last_obs = "\n".join(lines[last_obs_start:])
    named = lambda x: int(re.search(rf"\b{re.escape(x)}\b", last_obs) is not None)
    target = t["task_line"].rstrip(".").split()[-1]
    return {"last_observation_names_swapped_object": named(t["swapped_goal_object"]),
            "last_observation_names_target": named(target), "last_observation_says_cannot": int("can't" in last_obs),
            "last_action_is_north_or_south": int(last_act in ("go north", "go south")),
            "last_action_is_move": int(last_act.startswith("go ")),
            "last_observation_is_room": int(lines[last_obs_start].startswith("-= ")) if last_obs_start < len(lines) else 0}


def compare(pairs: list[tuple[dict, dict]]) -> dict:
    """pairs: (failure, twin)."""
    feats = {}
    for f, t in pairs:
        for x in (f, t):
            feats[x["id"]] = {**c5_cues(x["history_text"], x["goal_object"]), **extra_cues(x)}
    rows = [(f["game_id"], 0, feats[f["id"]]) for f, _ in pairs] + [(t["game_id"], 1, feats[t["id"]]) for _, t in pairs]
    worlds = sorted({r[0] for r in rows})
    fold = {g: i % 5 for i, g in enumerate(worlds)}
    X = np.array([[r[2][k] for k in KEYS] for r in rows], float)
    y = np.array([r[1] for r in rows], float)
    fo = np.array([fold[r[0]] for r in rows])
    score = np.zeros(len(y))
    for k in range(5):
        tr, te = fo != k, fo == k
        if not te.any():
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr = np.column_stack([np.ones(tr.sum()), (X[tr] - mu) / sd])
        Xte = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd])
        score[te] = Xte @ logistic_fit(Xtr, y[tr])
    allk = KEYS + EXTRA
    single = {k: auc([r[2][k] for r in rows if r[1] == 1], [r[2][k] for r in rows if r[1] == 0]) for k in allk}
    identical = sum(all(feats[f["id"]][k] == feats[t["id"]][k] for k in KEYS) for f, t in pairs)
    return {"n_pairs": len(pairs), "cue_only_auc_out_of_fold": auc(score[y == 1], score[y == 0]),
            "single_cue_auc_in_sample": single, "pairs_with_identical_c5_cues": identical,
            "mean_cues": {"twin": {k: float(np.mean([feats[t["id"]][k] for _, t in pairs])) for k in allk},
                          "failure": {k: float(np.mean([feats[f["id"]][k] for f, _ in pairs])) for k in allk}}}


def control(items: list[dict]) -> dict:
    by = {}
    for t in items:
        by.setdefault(t["pair_id"], {})[t["item_set"]] = t
    x2 = [(v["mfail"], v["twin"]) for v in by.values() if "mfail" in v and "twin" in v]
    bl = [(v["mfail"], v["btwin"]) for v in by.values() if "mfail" in v and "btwin" in v]
    return {"label": "control (pre-specified; descriptive)",
            "x2_twin_vs_mention_matched_failure": compare(x2),
            "blocked_twin_vs_mention_matched_failure": compare(bl) if bl else None}
