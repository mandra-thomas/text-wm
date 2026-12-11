"""F2 cue-only negative control (notes/research/F2_cuefree_design.md, section 7): heuristics that do not track the
world state, scored as if they were world models, must NOT separate successes from failures on the cue-free items.
CPU only; runs before any model is scored, and again at the start of every GPU job (which refuses to score if the gate
does not pass for the items file it was given).

Every heuristic reads only the history text (task line removed) and the action. AUC = P(heuristic higher on the success
member than on the failure member) + 0.5 x P(tie), over all items of a condition (not within pairs), so it is what a
cue-reading verifier would achieve. The combined heuristic is an L2 logistic regression on all of them, standardized,
fitted out of fold (5 folds grouped by world, so both members of a pair are always in the same fold).

Gate (all must hold, on the cue-free condition): for every single heuristic and for the combined one, |AUC - 0.5| <=
0.05 and the 95% world-bootstrap interval of the AUC lies within [0.40, 0.60]. Positive controls (the gate also fails
if either does not hold, because then the heuristics or the items are broken): the C5 rule reaches AUC >= 0.95 on the
revealed condition, and the text-only state checker (X2's facts.py) separates every cue-free pair (AUC = 1).

Reported, never gated (`event_rules`, `anonymized_bag_of_words`): rules that count or locate the open/close events and
no-ops of the object's receptacle by name. The outcome IS the net count of those events, so an order-free count of
"close H" against "open H" computes the state exactly and no item design can remove it; and because the two members
name H equally often while the failure member closes H once more, the success member has exactly one more no-op on H.
They show how far shallow event retrieval gets. A model above the competence gate may be using any of them.

    python -m wf.research.f2.cues --items F --items-sha S --out gate.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

AUC_MARGIN = 0.05
CI_BOUNDS = (0.40, 0.60)
C5_MIN_REVEALED = 0.95
B = 2000
SEED = 20261211
MIN_PAIRS = 400

_SUCCESS_WORDS = re.compile(r"\b(You take|revealing|contains|In the|On the|You open|You can see inside)\b")
_FAILURE_WORDS = re.compile(r"\b(closed|lid|can't|nothing|You close)\b")


def _w(word: str) -> re.Pattern:
    return re.compile(rf"\b{re.escape(word)}\b")


def segments(t: dict) -> list[tuple[str | None, str]]:
    """[(None, first observation without the task line), (action, observation), ...]."""
    first = t["history_text"].split("\n> ", 1)[0]
    first = "\n".join(l for l in first.splitlines() if not l.startswith("Your task is to:"))
    return [(None, first)] + [(a, o) for a, o in t["history_pairs"]]


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def features(t: dict) -> dict[str, float]:
    X, H, Z = t["goal_object"], t["receptacles"]["H"], t["swapped_goal_object"]
    seg = segments(t)
    last = seg[-1][1]
    text = "\n".join(x for a, o in seg for x in ([f"> {a}"] if a else []) + [o])
    n = len(seg) - 1

    def dist(word: str) -> int:  # steps back to the last segment (action or observation) naming the word; 0 = last
        p = _w(word)
        for i in range(len(seg) - 1, -1, -1):
            a, o = seg[i]
            if p.search(o) or (a and p.search(a)):
                return len(seg) - 1 - i
        return n + 1

    naming = [(a, o) for a, o in seg if _w(H).search(o) or (a and _w(H).search(a))]  # every segment naming H
    la, lo_ = naming[-1] if naming else ("", "")
    lines = "\n".join([f"> {la}"] if la else []) + "\n" + "\n".join(l for l in lo_.splitlines() if _w(H).search(l))
    aw, lw = _words(t["action"]), _words(last)
    return {
        "c5_last_obs_names_object_and_receptacle": float(bool(_w(X).search(last) and _w(H).search(last))),
        "last_obs_names_object": float(bool(_w(X).search(last))),
        "last_obs_names_receptacle": float(bool(_w(H).search(last))),
        "last_obs_success_words": float(len(_SUCCESS_WORDS.findall(last))),
        "last_obs_failure_words": float(len(_FAILURE_WORDS.findall(last))),
        "last_obs_action_overlap": len(aw & lw) / len(aw | lw) if aw | lw else 0.0,
        "last_obs_chars": float(len(last)),
        "last_action_names_receptacle": float(bool(seg[-1][0] and _w(H).search(seg[-1][0]))),
        "n_steps": float(n),
        "n_chars": float(len(text)),
        "count_object": float(len(_w(X).findall(text))),
        "count_receptacle": float(len(_w(H).findall(text))),
        "count_swapped_object": float(len(_w(Z).findall(text))),
        "count_close_actions": float(sum(1 for a, _ in seg if a and a.startswith("close "))),
        "count_open_actions": float(sum(1 for a, _ in seg if a and a.startswith("open "))),
        "steps_since_object_mentioned": float(dist(X)),
        "steps_since_receptacle_mentioned": float(dist(H)),
        "latest_mention_of_receptacle_says_close": float(bool(re.search(r"\bclosed?\b", lines))),
        "latest_mention_of_receptacle_says_open_or_contents": float(bool(re.search(r"\b(open|contains|revealing)\b", lines))),
        "latest_mention_of_receptacle_success_words": float(len(_SUCCESS_WORDS.findall(lines))),
        "latest_mention_of_receptacle_failure_words": float(len(_FAILURE_WORDS.findall(lines))),
        "latest_mention_of_receptacle_already_here": float("already here" in lines),
        "any_noop_on_receptacle": float(any(is_noop(a, o) and _w(H).search(o) for a, o in seg[1:])),
        "count_noops": float(sum(1 for a, o in seg[1:] if is_noop(a, o))),
        "first_obs_says_receptacle_closed": float(f"The {H} is closed." in seg[0][1]),
    }


def is_noop(action: str | None, obs: str) -> bool:
    return bool(action) and bool(re.fullmatch(r"The \w+ is already here\.|The \w+ is fixed in place\.|"
                                              r"Putting things on the \w+ would achieve nothing\.", obs))


def event_rules(t: dict) -> dict[str, float]:
    """Event-retrieval rules about the object's receptacle (reported, not gated); high = predicts success."""
    H = t["receptacles"]["H"]
    seg = segments(t)[1:]
    acts = [a for a, _ in seg]
    closes = [a for a in acts if a.startswith("close ")]
    toggles = [a for a in acts if a in (f"close {H}", f"open {H}")]
    since = next((i for i, a in enumerate(reversed(acts)) if a == f"close {H}"), len(acts) + 1)
    return {"no_close_of_receptacle_in_history": float(f"close {H}" not in closes),
            "most_recent_close_not_on_receptacle": float(not closes or closes[-1] != f"close {H}"),
            "minus_count_of_closes_of_receptacle": -float(acts.count(f"close {H}")),
            "count_of_noops_on_receptacle": float(sum(1 for a, o in seg if is_noop(a, o) and _w(H).search(o))),
            "steps_since_last_close_of_receptacle": float(since),
            "minimal_tracking_last_open_or_close_of_receptacle_is_not_close":
                float(not toggles or toggles[-1].startswith("open "))}


def anonymized_bag_of_words(its: list[dict], top: int = 200) -> np.ndarray:
    """Counts of the most frequent words and word pairs, with names replaced by their roles (H, K, M, L, X, Z, W)."""
    from collections import Counter

    docs = []
    for t in its:
        role = {t["receptacles"][r]: f"role{r}" for r in ("H", "K", "M", "L")}
        role.update({t["goal_object"]: "roleX", t["swapped_goal_object"]: "roleZ", t["carried_object"]: "roleW"})
        c = Counter()
        for a, o in segments(t):
            for line in ([f"do {a}"] if a else []) + o.splitlines():
                w = [role.get(x, x) for x in re.findall(r"[a-z']+", line.lower())]
                c.update(w)
                c.update(" ".join(x) for x in zip(w, w[1:]))
        docs.append(c)
    df = Counter(k for c in docs for k in c)
    vocab = sorted(sorted(df), key=lambda k: -df[k])[:top]
    return np.array([[float(c.get(k, 0)) for k in vocab] for c in docs])


def oracle(t: dict) -> float:
    from wf.research.x2 import facts as F

    return float(F.success_determined(t["history_text"], t["action"]))


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.sort(neg)
    lo = np.searchsorted(s, pos, "left")
    hi = np.searchsorted(s, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def _logreg(Xtr, ytr, lam=1.0, iters=50):
    """L2-penalized logistic regression by Newton steps (intercept not penalized)."""
    Xb = np.hstack([np.ones((len(Xtr), 1)), Xtr])
    w = np.zeros(Xb.shape[1])
    pen = np.full(Xb.shape[1], lam)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - ytr) + pen * w
        Hm = (Xb * (p * (1 - p))[:, None]).T @ Xb + np.diag(pen) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def oof_logreg(F_: np.ndarray, y: np.ndarray, groups: list[str], folds: int = 5, seed: int = SEED) -> np.ndarray:
    ug = sorted(set(groups))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ug))
    fold_of = {ug[i]: j % folds for j, i in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    out = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        mu, sd = F_[tr].mean(0), F_[tr].std(0)
        sd[sd == 0] = 1.0
        w = _logreg((F_[tr] - mu) / sd, y[tr])
        out[te] = np.hstack([np.ones((te.sum(), 1)), (F_[te] - mu) / sd]) @ w
    return out


def _boot(scores: np.ndarray, y: np.ndarray, groups: list[str], b: int = B, seed: int = SEED) -> tuple[float, float]:
    ug = sorted(set(groups))
    idx = {g: [] for g in ug}
    for i, g in enumerate(groups):
        idx[g].append(i)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        take = np.concatenate([idx[ug[j]] for j in rng.integers(0, len(ug), len(ug))])
        vals.append(auc(scores[take][y[take] == 1], scores[take][y[take] == 0]))
    v = np.array(vals)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def condition_table(items: list[dict], cond: str, b: int = B) -> dict:
    its = [t for t in items if t["condition"] == cond]
    y = np.array([1 if t["item_set"] == "success" else 0 for t in its])
    groups = [t["game_id"] for t in its]
    feats = [features(t) for t in its]
    names = list(feats[0]) if feats else []
    F_ = np.array([[f[n] for n in names] for f in feats], float)
    res = {"n_items": len(its), "n_pairs": int(y.sum()), "heuristics": {}, "state_event_rules": {}}
    for j, n in enumerate(names):
        a = auc(F_[y == 1, j], F_[y == 0, j])
        res["heuristics"][n] = {"auc": a, "ci95": list(_boot(F_[:, j], y, groups, b)),
                                "mean_success": float(F_[y == 1, j].mean()), "mean_failure": float(F_[y == 0, j].mean())}
    sc = oof_logreg(F_, y, groups)
    res["combined_logistic_out_of_fold"] = {"auc": auc(sc[y == 1], sc[y == 0]), "ci95": list(_boot(sc, y, groups, b)),
                                            "features": names}
    ev = [event_rules(t) for t in its]
    for n in (ev[0] if ev else []):
        v = np.array([e[n] for e in ev])
        res["state_event_rules"][n] = {"auc": auc(v[y == 1], v[y == 0])}
    bow = oof_logreg(anonymized_bag_of_words(its), y, groups)
    res["state_event_rules"]["role_anonymized_bag_of_words_out_of_fold"] = {"auc": auc(bow[y == 1], bow[y == 0])}
    o = np.array([oracle(t) for t in its])
    res["text_state_checker_auc"] = auc(o[y == 1], o[y == 0])
    return res


def gate(items: list[dict], b: int = B, min_pairs: int = MIN_PAIRS) -> dict:
    cf, rv = condition_table(items, "cuefree", b), condition_table(items, "revealed", b)
    fails = []
    for n, r in list(cf["heuristics"].items()) + [("combined_logistic_out_of_fold", cf["combined_logistic_out_of_fold"])]:
        lo, hi = r["ci95"]
        if not (abs(r["auc"] - 0.5) <= AUC_MARGIN and CI_BOUNDS[0] <= lo and hi <= CI_BOUNDS[1]):
            fails.append(f"cue separates cue-free pairs: {n} AUC {r['auc']:.3f} ({lo:.3f} to {hi:.3f})")
    c5 = rv["heuristics"]["c5_last_obs_names_object_and_receptacle"]["auc"]
    if not c5 >= C5_MIN_REVEALED:
        fails.append(f"positive control: C5 rule AUC on revealed items {c5:.3f} < {C5_MIN_REVEALED}")
    if cf["text_state_checker_auc"] != 1.0:
        fails.append(f"positive control: text state checker AUC on cue-free items {cf['text_state_checker_auc']}")
    if cf["n_pairs"] < min_pairs:
        fails.append(f"only {cf['n_pairs']} cue-free pairs (minimum {min_pairs})")
    return {"pass": not fails, "failures": fails,
            "rule": {"auc_margin": AUC_MARGIN, "ci95_within": CI_BOUNDS, "c5_min_on_revealed": C5_MIN_REVEALED,
                     "min_pairs": min_pairs, "bootstrap": {"B": b, "seed": SEED, "unit": "world"}},
            "cuefree": cf, "revealed": rv}


def main(argv=None) -> int:
    import argparse

    from wf.research import x1

    ap = argparse.ArgumentParser(prog="wf.research.f2.cues")
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Path(a.out).unlink(missing_ok=True)  # a crash must not leave an earlier pass in force
    items = x1.load_items(a.items, a.items_sha)
    g = gate(items)
    g.update({**x1.provenance(), "items_sha256": a.items_sha, "seed": SEED})
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(g, indent=1, default=float) + "\n")
    tmp.replace(a.out)
    print(json.dumps({"pass": g["pass"], "failures": g["failures"],
                      "cuefree_max_abs_auc_dev": max(abs(r["auc"] - 0.5) for r in g["cuefree"]["heuristics"].values()),
                      "combined": g["cuefree"]["combined_logistic_out_of_fold"]["auc"]}, indent=1))
    return 0 if g["pass"] else 4


if __name__ == "__main__":
    import sys

    sys.exit(main())
