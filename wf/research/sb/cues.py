"""Cue-only negative control for the state-and-belief items (design section 4; F2's method, wf/research/f2/cues.py).

Heuristics that read the history text (task line removed), the known-state line and the action, but do not track the
state of the action's receptacle H, are scored as if they were world models. Per condition they must NOT separate
successes from failures. CPU only; runs before any model is scored, and every GPU job refuses to start unless this
gate passed for the items it was given.

Gated surface heuristics (`features`): mentions, recency and counts of the goal object and of H, lengths, verbs and
success/failure words of the last observation, whether the last line names H, the first observation's state words, and
the C5 rule. AUC = P(higher on the success member) + 0.5 P(tie), over all items of a condition. The combined heuristic is
an L2 logistic regression on all of them, out of fold (5 folds grouped by world).

Gate, per condition (stated, inference, k1, k2, k4, k8): every single heuristic has |AUC - 0.5| <= 0.05 and a 95%
world-bootstrap interval inside [0.40, 0.60]; the combined one must not favour the truth (AUC <= 0.55, upper bound
<= 0.60). The combined bound is one-sided because the two members of a pair are mirrored across the two pair types
(close-type, open-type), so an out-of-fold linear fit anti-learns and lands below 0.5 on cue-free items; the
within-pair permutation null is reported beside it to show this. The known-state line of the stated and
inference conditions is the deciding information itself: its word counts are reported (`statement_words`), and the
gate only requires that no word count favours the truth by more than 0.05 (in the inference condition the one word that
differs, "closed" for the success member's K, points AWAY from the truth). Positive control: the text-only state checker
(items.text_state) separates every pair (AUC 1) in every condition.

Reported, never gated (`event_rules`): rules that read the last open/close event of H (or of H or K, inverted when on
K: after the deciding step H and K are always in opposite states, so this rule separates every pair; it reads the
deciding event, which is tracking K and the H-K relation rather than H directly), counts of H's opens and closes, and
an interaction combination (pairwise products of H-naming, verb and first-observation features). At k = 1 the
deciding event is the last step, so these rules ARE the one-step state tracking the study measures; no item design
removes them. The analysis therefore reports every reading split by whether the deciding step names H or K.

    python -m wf.research.sb.cues --items F --items-sha S --out gate.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from wf.research.f2.cues import _boot, auc, oof_logreg
from wf.research.sb.items import CONDITIONS, text_state

AUC_MARGIN = 0.05
CI_BOUNDS = (0.40, 0.60)
B = 2000
SEED = 20261214
MIN_PAIRS = 200
N_PERM = 100
INTERACT = ("last_action_names_receptacle", "last_action_is_close", "last_action_is_open", "count_receptacle",
            "steps_since_receptacle_mentioned", "count_close_actions", "count_open_actions",
            "first_obs_says_receptacle_closed", "first_obs_says_receptacle_empty")

_SUCCESS_WORDS = re.compile(r"\b(You put|revealing|contains|In the|On the|You open|You can see inside|empty)\b")
_FAILURE_WORDS = re.compile(r"\b(closed|lid|can't|nothing|You close)\b")


def _w(word: str) -> re.Pattern:
    return re.compile(rf"\b{re.escape(word)}\b")


def segments(t: dict) -> list[tuple[str | None, str]]:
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

    def dist(word: str) -> int:
        p = _w(word)
        for i in range(len(seg) - 1, -1, -1):
            a, o = seg[i]
            if p.search(o) or (a and p.search(a)):
                return len(seg) - 1 - i
        return n + 1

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
        "last_action_is_close": float(bool(seg[-1][0] and seg[-1][0].startswith("close "))),
        "last_action_is_open": float(bool(seg[-1][0] and seg[-1][0].startswith("open "))),
        "n_steps": float(n),
        "n_chars": float(len(text)),
        "count_object": float(len(_w(X).findall(text))),
        "count_receptacle": float(len(_w(H).findall(text))),
        "count_swapped_object": float(len(_w(Z).findall(text))),
        "count_close_actions": float(sum(1 for a, _ in seg if a and a.startswith("close "))),
        "count_open_actions": float(sum(1 for a, _ in seg if a and a.startswith("open "))),
        "count_success_words": float(len(_SUCCESS_WORDS.findall(text))),
        "count_failure_words": float(len(_FAILURE_WORDS.findall(text))),
        "steps_since_object_mentioned": float(dist(X)),
        "steps_since_receptacle_mentioned": float(dist(H)),
        "first_obs_says_receptacle_closed": float(f"The {H} is closed." in seg[0][1]),
        "first_obs_says_receptacle_empty": float(f"The {H} is empty." in seg[0][1]),
    }


def statement_words(t: dict) -> dict[str, float]:
    """Word-level readings of the known-state line, each oriented as a reader that does not parse the sentence would
    use it (high = predicts success): "open" words for success, "closed" words against it, the first state word."""
    s = t.get("statement") or ""
    first = re.search(r"\b(open|closed)\b", s)
    return {"statement_open_minus_closed_words": float(len(re.findall(r"\bopen\b", s)) - len(re.findall(r"\bclosed\b", s))),
            "statement_first_state_word_is_open": float(bool(first) and first.group(1) == "open"),
            "statement_chars": float(len(s)),
            "statement_names_receptacle_first": float(bool(re.match(rf"Known state: The {re.escape(t['receptacles']['H'])}\b", s)))}


def event_rules(t: dict) -> dict[str, float]:
    """Rules that read H's events (reported, not gated); high = predicts success."""
    H = t["receptacles"]["H"]
    acts = [a for a, _ in segments(t)[1:]]
    tog = [a for a in acts if a in (f"close {H}", f"open {H}")]
    since = next((i for i, a in enumerate(reversed(acts)) if a in (f"close {H}", f"open {H}")), len(acts) + 1)
    K = t["receptacles"]["K"]
    hk = [a for a in acts if a in (f"close {H}", f"open {H}", f"close {K}", f"open {K}")]
    inv = (hk[-1].startswith("open ") if hk[-1].endswith(f" {H}") else hk[-1].startswith("close ")) if hk else False
    return {"last_event_on_receptacle_is_open": float(bool(tog) and tog[-1].startswith("open ")),
            # review item 4: H and K are in opposite states after the deciding step in every member, so the last
            # open/close event on H or K, inverted when it is on K, separates every pair without tracking H itself
            "last_H_or_K_event_inverted_if_on_K": float(inv),
            "minus_count_of_closes_of_receptacle": -float(acts.count(f"close {H}")),
            "count_of_opens_of_receptacle": float(acts.count(f"open {H}")),
            "steps_since_last_event_on_receptacle": float(since)}


def perm_null(F_: np.ndarray, y: np.ndarray, groups: list[str], n: int = N_PERM) -> dict:
    """The combined heuristic's out-of-fold AUC when the success/failure labels are swapped within a random half of
    the pairs (a world's two members): the distribution a cue-free item set produces. Members of a pair are mirrored
    across the two pair types, so out-of-fold fits anti-learn and the null is centred below 0.5 (reported, not gated)."""
    rng = np.random.default_rng(SEED + 1)
    ug = sorted(set(groups))
    vals = []
    for _ in range(n):
        flip = {g: rng.random() < 0.5 for g in ug}
        yp = np.array([1 - v if flip[g] else v for v, g in zip(y, groups)])
        sc = oof_logreg(F_, yp, groups, seed=SEED)
        vals.append(auc(sc[yp == 1], sc[yp == 0]))
    v = np.array(vals)
    return {"n": n, "mean": float(v.mean()), "q025": float(np.quantile(v, 0.025)), "q975": float(np.quantile(v, 0.975))}


def oracle(t: dict) -> float:
    return float(text_state(t["history_text"], t["receptacles"]["H"]) == "open")


def condition_table(items: list[dict], cond: str, b: int = B) -> dict:
    its = [t for t in items if t["condition"] == cond]
    y = np.array([1 if t["item_set"] == "success" else 0 for t in its])
    groups = [t["game_id"] for t in its]
    feats = [features(t) for t in its]
    names = list(feats[0]) if feats else []
    F_ = np.array([[f[n] for n in names] for f in feats], float)
    res = {"n_items": len(its), "n_pairs": int(y.sum()), "heuristics": {}, "statement_words": {}, "event_rules": {}}
    for j, n in enumerate(names):
        res["heuristics"][n] = {"auc": auc(F_[y == 1, j], F_[y == 0, j]), "ci95": list(_boot(F_[:, j], y, groups, b)),
                                "mean_success": float(F_[y == 1, j].mean()),
                                "mean_failure": float(F_[y == 0, j].mean())}
    sc = oof_logreg(F_, y, groups, seed=SEED)
    res["combined_logistic_out_of_fold"] = {"auc": auc(sc[y == 1], sc[y == 0]), "ci95": list(_boot(sc, y, groups, b)),
                                            "features": names, "within_pair_permutation_null": perm_null(F_, y, groups)}
    for n in statement_words(its[0]) if its else []:
        v = np.array([statement_words(t)[n] for t in its])
        res["statement_words"][n] = {"auc": auc(v[y == 1], v[y == 0])}
    for n in event_rules(its[0]) if its else []:
        v = np.array([event_rules(t)[n] for t in its])
        res["event_rules"][n] = {"auc": auc(v[y == 1], v[y == 0])}
    # a combination that can capture interactions (reported, not gated): pairwise products of the event-free
    # features that touch H's naming, verbs and the first observation, out of fold by world (review item 4)
    sel = [names.index(n) for n in INTERACT if n in names]
    Fi = np.hstack([F_] + [F_[:, [i]] * F_[:, [j]] for a_, i in enumerate(sel) for j in sel[a_ + 1:]])
    sci = oof_logreg(Fi, y, groups, seed=SEED)
    res["combined_with_interactions_out_of_fold"] = {"auc": auc(sci[y == 1], sci[y == 0]), "n_features": Fi.shape[1]}
    o = np.array([oracle(t) for t in its])
    res["text_state_checker_auc"] = auc(o[y == 1], o[y == 0])
    return res


def gate(items: list[dict], b: int = B, min_pairs: int = MIN_PAIRS) -> dict:
    fails, tables = [], {}
    for cond in CONDITIONS:
        tab = condition_table(items, cond, b)
        tables[cond] = tab
        for n, r in tab["heuristics"].items():
            lo, hi = r["ci95"]
            if not (abs(r["auc"] - 0.5) <= AUC_MARGIN and CI_BOUNDS[0] <= lo and hi <= CI_BOUNDS[1]):
                fails.append(f"{cond}: cue separates pairs: {n} AUC {r['auc']:.3f} ({lo:.3f} to {hi:.3f})")
        r = tab["combined_logistic_out_of_fold"]
        if not (r["auc"] <= 0.5 + AUC_MARGIN and r["ci95"][1] <= CI_BOUNDS[1]):
            fails.append(f"{cond}: the combined cue favours the truth: AUC {r['auc']:.3f} ({r['ci95'][0]:.3f} to "
                         f"{r['ci95'][1]:.3f})")
        for n, r in tab["statement_words"].items():
            if r["auc"] > 0.5 + AUC_MARGIN:
                fails.append(f"{cond}: a statement word reading favours the truth: {n} AUC {r['auc']:.3f}")
        if tab["text_state_checker_auc"] != 1.0:
            fails.append(f"{cond}: positive control: text state checker AUC {tab['text_state_checker_auc']}")
        if tab["n_pairs"] < min_pairs:
            fails.append(f"{cond}: only {tab['n_pairs']} pairs (minimum {min_pairs})")
    return {"pass": not fails, "failures": fails,
            "rule": {"auc_margin": AUC_MARGIN, "ci95_within": CI_BOUNDS, "min_pairs": min_pairs,
                     "bootstrap": {"B": b, "seed": SEED, "unit": "world"}},
            "conditions": tables}


def main(argv=None) -> int:
    import argparse

    from wf.research import x1

    ap = argparse.ArgumentParser(prog="wf.research.sb.cues")
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-pairs", type=int, default=MIN_PAIRS)
    a = ap.parse_args(argv)
    Path(a.out).unlink(missing_ok=True)  # a crash must not leave an earlier pass in force
    items = x1.load_items(a.items, a.items_sha)
    g = gate(items, min_pairs=a.min_pairs)
    g.update({**x1.provenance(), "items_sha256": a.items_sha, "seed": SEED})
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(g, indent=1, default=float) + "\n")
    tmp.replace(a.out)
    print(json.dumps({"pass": g["pass"], "failures": g["failures"],
                      "combined": {c: g["conditions"][c]["combined_logistic_out_of_fold"]["auc"] for c in CONDITIONS}},
                     indent=1))
    return 0 if g["pass"] else 4


if __name__ == "__main__":
    import sys

    sys.exit(main())
