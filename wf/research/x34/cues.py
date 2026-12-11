"""Cue-only baseline: the negative control for twin designs (C5 lesson; notes/research/c5_cue_baseline.md on
research/F1-coherence, b09ea53). No model is involved.

Can features of the text that do not decide the outcome already separate successes from failures? Models, each a
ridge-logistic fit scored out of fold (5 folds grouped by cluster):
  c5        C5's four cues (steps, steps since the goal object was last named, how often, never named);
  listed    c5 plus history length, mentions of the swapped object, any error reply, the last action's type;
  actions   the last one, two and three action names only (no view, object or outcome);
  extended  listed + actions + "the test call's tool was already used" + "the last view repeats an earlier one".
`front_occupied` (X4: some object, any object, is directly in front) is reported alone, because it is part of the
deciding fact: it says whether a model must bind WHICH object is in front.

How to read it. A high AUC is evidence that cues give the answer away. A low one says only that the cues in the list do
not; it is never evidence that no cue does. The `actions` and `extended` sets were added on 2026-12-11 after the
methodological review found cues the first list had missed, so the list is not complete by construction. The
bands (0.90 "gives the answer away", 0.65 "partly separates") were fixed by hand on the day the first numbers were
seen; they are descriptions, not a pre-registered test. `label_consistency_auc` compares the text checker's verdict with
the label; the builders drop disagreeing items, so it is 1.00 by construction and is NOT a positive control.
"""
from __future__ import annotations

import json
import re

import numpy as np

GIVES_AWAY, PARTLY = 0.90, 0.65
C5_CUES = ("n_steps", "steps_since_goal_mention", "goal_mention_count", "goal_never_named")


def auc(pos, neg) -> float:
    """P(a failure's value > a twin's), ties one half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


# ---------------- per-environment step parsing ----------------

def steps_of(t: dict) -> list[tuple[str, str]]:
    """(action, output) per step of the history, task line excluded, in every environment."""
    env = t.get("env")
    if env == "tau":
        return [(h["name"], h["output"]) for h in t["history"]]
    if env == "babyai":
        lines = t["history_text"].split("\n")
        return [(lines[i][2:], lines[i + 1]) for i in range(2, len(lines) - 1, 2)]
    # ALFWorld / TextWorld: "> action\nobservation" lines after the first observation and the task line
    if "history_pairs" in t:
        return [(a, o) for a, o in t["history_pairs"]]
    lines = [ln for ln in t["history_text"].split("\n") if not ln.startswith("Your task is to:")]
    out, act = [], None
    for ln in lines[1:]:
        if ln.startswith("> "):
            act = ln[2:]
        elif act is not None:
            out.append((act, ln))
            act = None
    return out


def _initial(t: dict) -> str:
    if t.get("env") == "tau":
        return ""
    return t["history_text"].split("\n")[0]


def features(t: dict) -> dict:
    g, z = t.get("goal_object") or "", t.get("swapped_goal_object") or ""
    st = steps_of(t)
    named = [i for i, (_, o) in enumerate(st) if g and g in o]
    init_named = bool(g) and g in _initial(t)
    n = len(st)
    if named:
        since = n - 1 - named[-1]
    else:
        since = n if init_named else n + 1
    count = sum(o.count(g) for _, o in st) + (_initial(t).count(g) if g else 0)
    outs = [o for _, o in st]
    last_act = st[-1][0] if st else ""
    return {
        "n_steps": n, "steps_since_goal_mention": since, "goal_mention_count": count,
        "goal_never_named": int(count == 0),
        "history_chars": len(t["history_text"]),
        "swap_mention_count": sum(o.count(z) for _, o in st) + (_initial(t).count(z) if z else 0),
        "has_error_reply": int(any(o.startswith("Error") or o == "Nothing happens." for o in outs)),
        "last_action_type": _action_type(t, last_act),
        "test_tool_already_used": int(t.get("env") == "tau" and any(a == t["action_call"]["name"] for a, _ in st)),
        "last_view_repeats": int(len(st) > 1 and st[-1][1] in [o for _, o in st[:-1]] + [_initial(t)]),
        "ngrams": ["|".join(a for a, _ in st[-k:]) for k in (1, 2, 3) if len(st) >= k],
    }


def front_occupied(t: dict) -> int:
    from wf.research.x34.babyai import parse_view

    return int(any((0, 1) in ps for n, ps in parse_view(t["last_view"])["objects"].items() if n != "wall"))


def _action_type(t: dict, a: str) -> str:
    if t.get("env") == "tau":
        return a
    return re.sub(r"\s.*$", "", a) if not a.startswith(("turn", "go", "pick")) else " ".join(a.split()[:2])


SURFACE_NUMERIC = C5_CUES + ("history_chars", "swap_mention_count", "has_error_reply")
EXTENDED = SURFACE_NUMERIC + ("test_tool_already_used", "last_view_repeats")


def _design(rows: list[dict], cats: list[str] | None, which: tuple[str, ...]) -> np.ndarray:
    X = [[r[c] for c in which] for r in rows]
    if cats is not None:
        X = [x + [float(r["last_action_type"] == c) for c in cats] for x, r in zip(X, rows)]
    X = np.asarray(X, float)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    return np.column_stack([np.ones(len(X)), (X - X.mean(0)) / sd])


def _ridge_logit(X: np.ndarray, y: np.ndarray, lam: float = 1.0, it: int = 50) -> np.ndarray:
    w = np.zeros(X.shape[1])
    R = lam * np.eye(X.shape[1])
    R[0, 0] = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + R @ w
        H = X.T @ (X * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def oof_auc(rows: list[dict], y: np.ndarray, groups: list[str], which: tuple[str, ...], with_cat: bool,
            ngrams: bool = False, folds: int = 5, seed: int = 0) -> float:
    cats = sorted({r["last_action_type"] for r in rows}) if with_cat else None
    X = _design(rows, cats, which)
    if ngrams:
        voc = sorted({g for r in rows for g in r["ngrams"]})
        G = np.array([[float(g in r["ngrams"]) for g in voc] for r in rows])
        G = G - G.mean(0)
        X = np.column_stack([X, G])
    ug = sorted(set(groups))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ug))
    fold_of = {ug[i]: k % folds for k, i in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        if not te.any() or len(set(y[tr])) < 2:
            continue
        w = _ridge_logit(X[tr], y[tr])
        pred[te] = X[te] @ w
    return auc(pred[y == 1], pred[y == 0])


def reading(a: float) -> str:
    s = max(a, 1 - a)
    return "gives the answer away" if s >= GIVES_AWAY else ("partly separates" if s >= PARTLY else "listed cues do not separate")


def baseline(items: list[dict], success_set: str = "twin", failure_set: str = "mfail",
             fact=None) -> dict:
    """Cue-only baseline for one comparison of one item set. `fact(t)` returns the deciding-fact verdict
    ("PASS"/"FAIL"), the positive control."""
    by_pair = {}
    for t in items:
        by_pair.setdefault(t["pair_id"], {})[t["item_set"]] = t
    prs = [(d[failure_set], d[success_set]) for d in by_pair.values() if failure_set in d and success_set in d]
    rows = [features(f) for f, _ in prs] + [features(s) for _, s in prs]
    y = np.array([1] * len(prs) + [0] * len(prs))
    groups = [f["game_id"] for f, _ in prs] + [s["game_id"] for _, s in prs]
    single = {}
    for c in EXTENDED:
        single[c] = auc([r[c] for r, yy in zip(rows, y) if yy == 1], [r[c] for r, yy in zip(rows, y) if yy == 0])
    cats = sorted({r["last_action_type"] for r in rows})
    for c in cats:
        single[f"last_action={c}"] = auc([float(r["last_action_type"] == c) for r, yy in zip(rows, y) if yy == 1],
                                         [float(r["last_action_type"] == c) for r, yy in zip(rows, y) if yy == 0])
    out = {"comparison": f"{success_set} vs {failure_set}", "n_pairs": len(prs), "single_cue_auc": single,
           "near_perfect_single_cues": sorted(k for k, v in single.items() if v == v and abs(v - 0.5) >= 0.40)}
    if len(prs) >= 10 and len(set(groups)) >= 5:
        a5 = oof_auc(rows, y, groups, C5_CUES, with_cat=False)
        aa = oof_auc(rows, y, groups, SURFACE_NUMERIC, with_cat=True)
        out.update({"oof_auc_c5_cues": a5, "oof_auc_all_surface_cues": aa, "reading_c5": reading(a5),
                    "reading_all_surface": reading(aa)})
        ac = oof_auc(rows, y, groups, (), with_cat=False, ngrams=True)
        ex = oof_auc(rows, y, groups, EXTENDED, with_cat=True, ngrams=True)
        out.update({"oof_auc_actions_only": ac, "oof_auc_extended": ex, "reading_extended": reading(max(ex, ac, aa, a5))})
    if prs and prs[0][0].get("env") == "babyai":
        out["front_occupied_share"] = {"failure": float(np.mean([front_occupied(f) for f, _ in prs])),
                                       "success": float(np.mean([front_occupied(s) for _, s in prs]))}
    if fact is not None:
        vf, vs = [fact(f) for f, _ in prs], [fact(s) for _, s in prs]
        out["label_consistency_auc"] = auc([v == "FAIL" for v in vf], [v == "FAIL" for v in vs])
        out["n_checker_unknown"] = sum(v == "UNKNOWN" for v in vf + vs)
    # within each pair: the share of pairs in which the failure's value is above, equal to, below the twin's (a model
    # sees one item at a time, so the pooled AUCs above are what a cue can do for it; this describes the construction)
    wp = {}
    for c in EXTENDED:
        d = [features(f)[c] - features(s_)[c] for f, s_ in prs]
        wp[c] = {"failure_higher": float(np.mean([x > 0 for x in d])) if d else None,
                 "equal": float(np.mean([x == 0 for x in d])) if d else None}
    out["within_pair_direction"] = wp
    # C2's margin is a within-pair quantity, so a cue with one direction in (almost) every pair matters there even when
    # its pooled AUC is near 0.5
    out["one_directional_within_pair"] = sorted(c for c, w in wp.items() if w["failure_higher"] is not None and (
        w["failure_higher"] >= 0.95 or 1 - w["failure_higher"] - w["equal"] >= 0.95))
    means = {}
    for c in SURFACE_NUMERIC:
        means[c] = {"failure": float(np.mean([r[c] for r, yy in zip(rows, y) if yy == 1])) if prs else None,
                    "success": float(np.mean([r[c] for r, yy in zip(rows, y) if yy == 0])) if prs else None}
    out["means"] = means
    return out


def main(argv=None) -> int:
    """python -m wf.research.x34.cues ITEMS.jsonl [SUCCESS_SET ...] -> JSON on stdout"""
    import sys

    argv = sys.argv[1:] if argv is None else argv
    items = [json.loads(x) for x in open(argv[0]) if x.strip()]
    env = items[0].get("env")
    fact = None
    if env == "tau":
        from wf.tau import checker

        fact = lambda t: checker.check(t["history"], t["action_call"]).verdict
    elif env == "babyai":
        from wf.research.x34.babyai import text_check

        fact = lambda t: text_check(t["history_text"], t["action"])
    sets = argv[1:] or ["twin"]
    res = {s: baseline(items, s, "mfail", fact) for s in sets}
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
