"""POST HOC description of the MIT minimal plan (not part of the frozen analysis; no test, no multiplicity correction).

    PYTHONPATH=. python scripts/research/mit_minimal_posthoc_2026-12-15.py --root MIT_RUNS --metrics metrics.json --out posthoc.json

MIT_RUNS is the study's runs folder (or a copy holding eval/{ls,sb}/<model>, {ls,sb}/items, {ls,sb}/gates). Only the minimal
plan's units are read: 96 LS items (qwen3-8b, llama3.1-8b) and the first 64 PA-SB worlds by seed (qwen3-8b).

1. Which side moves: for every presentation and cell group, the mean log-odds when the task line names the action's object
   (A, or "aligned") and when it names the other object (B, or "swapped"), the change of each side from ordinary
   conditioning, and the ordinary neutral line ("explore the house") and the task-deleted prompt as references.
2. The same contrasts on the probability scale (P(Yes)/(P(Yes)+P(No)) on the success question) and the decision scale
   (share of pairs where the answer crosses from No to Yes, or from Yes to No, when the task names A instead of B).
3. Share of correct answers where the outcome is settled.
4. Own-state texts where the LS failure is settled; what the PA-SB relevance texts say about success.
Added after the independent review of the results note:
5. LS contrasts split by question (success, failure) in nats, the question-averaged contrast in probability, and the share
   of correct answers per question; the fact presentation's settled contrasts at levels -2 and +2 separately; the slope per
   question under ordinary conditioning.
6. PA-SB discrimination by task line and in probability; intervals for the changes in the share of correct answers; the
   relevance-reasoning change by distance.
Checked against metrics.json before anything is written: the LS level contrasts (U, F, S) and the PA-SB goal effects.
Intervals are the frozen code's t intervals over items (LS) or worlds (PA-SB).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from wf.research.ls import stats as S
from wf.research.ls.score import read_jsonl
from wf.research.mit import analysis as A
from wf.research.mit import gate as G
from wf.research.mit import methods as M
from wf.research.sb.score import load_partition

SIG = A._sig
OPEN_UNINF = [(lv, h) for lv in M.LS_UNINFORMATIVE for h in M.LS_OPEN]
OPEN_ALL = [(lv, h) for lv in M.LS_LEVELS for h in M.LS_OPEN]


def summ(x):
    t = S.tsummary([float(v) for v in x])
    return {"estimate": t["estimate"], "ci95": t["ci95"]}


def flips(a, b):
    """a, b: log-odds per (unit, cell) with the task naming A and B."""
    a, b = np.asarray(a), np.asarray(b)
    return {"no_to_yes_when_A_named": float(np.mean((a > 0) & (b <= 0))),
            "yes_to_no_when_A_named": float(np.mean((a <= 0) & (b > 0))), "n_pairs": int(a.size)}


def ls(root: Path, model: str, met: dict, n: int = 96) -> dict:
    recs = read_jsonl(root / "eval/ls" / model / "scores.jsonl")
    assert len(recs) == n
    pol = json.loads((root / "ls/gates" / f"{model}.json").read_text())["readout"] == "polarity_avg"
    methods = [m for m in M.METHODS if m in recs[0]["methods"]]
    out = {"methods": {}}

    def cells(group, k):
        lv = (-2, 2) if k == "fact" else M.LS_LEVELS
        return {"open, uninformative": OPEN_UNINF, "failure settled": [(x, "Hf") for x in lv],
                "success settled": [(x, "Hs") for x in lv]}[group]

    def side(r, k, cs, cue):
        if k == "neutral":
            return float(np.mean([A.ls_l(r["scores"], "ordinary", "neutral", None, h, "-", pol) for _, h in cs]))
        c = "A" if k == "removal" else cue
        return float(np.mean([A.ls_l(r["scores"], k, "goal", lv, h, c, pol) for lv, h in cs]))

    def q(r, k, lv, h, cue):
        c = "A" if k == "removal" else cue
        return S.ell(r["scores"][f"{k}|goal|{lv}|{h}|{c}|s"])

    def lf(r, k, lv, h, cue):
        """Failure question, sign turned so that positive means success."""
        c = "A" if k == "removal" else cue
        return -S.ell(r["scores"][f"{k}|goal|{lv}|{h}|{c}|f"])

    def by_question(r_all, k, cs, group):
        def con(fn, kk, tr=lambda x: x):
            return np.array([np.mean([tr(fn(r, kk, lv, h, "A")) - tr(fn(r, kk, lv, h, "B")) for lv, h in cs]) for r in r_all])
        ps = {kk: (con(q, kk, SIG) + con(lf, kk, SIG)) / 2 for kk in (k, "ordinary")}
        res = {"success_question_nats": summ(con(q, k)), "failure_question_nats": summ(con(lf, k)),
               "success_question_nats_change_from_ordinary": summ(con(q, k) - con(q, "ordinary")),
               "failure_question_nats_change_from_ordinary": summ(con(lf, k) - con(lf, "ordinary")),
               "success_question_prob_change_from_ordinary": summ(con(q, k, SIG) - con(q, "ordinary", SIG)),
               "failure_question_prob_change_from_ordinary": summ(con(lf, k, SIG) - con(lf, "ordinary", SIG)),
               "question_averaged_prob_contrast": summ(ps[k]),
               "question_averaged_prob_contrast_change_from_ordinary": summ(ps[k] - ps["ordinary"])}
        if group != "open, uninformative":
            yes = group == "success settled"

            def ok(nm, kk):
                """The answer is Yes only if Yes is strictly more likely than No (a tie counts as No), on both questions."""
                said_yes = (lambda *x: q(*x) > 0) if nm == "success" else (lambda *x: lf(*x) < 0)
                want = yes if nm == "success" else not yes
                return np.array([np.mean([said_yes(r, kk, lv, h, c) == want for lv, h in cs for c in "AB"]) for r in r_all])
            for nm in ("success", "failure"):
                res[f"share_correct_{nm}_question"] = float(ok(nm, k).mean())
                res[f"share_correct_{nm}_question_change_from_ordinary"] = summ(ok(nm, k) - ok(nm, "ordinary"))
        return res

    key = {"open, uninformative": "U", "failure settled": "F", "success settled": "S"}
    for k in methods:
        o = out["methods"][k] = {}
        for g in key:
            cs = cells(g, k)
            a = [side(r, k, cs, "A") for r in recs]
            b = [side(r, k, cs, "B") for r in recs]
            oa = [side(r, "ordinary", cs, "A") for r in recs]
            ob = [side(r, "ordinary", cs, "B") for r in recs]
            ne = [side(r, "neutral", cs, "-") for r in recs]
            ref = met["estimates"][k][A._g(k, key[g])]["estimate"]
            assert abs(np.mean(a) - np.mean(b) - ref) < 1e-9, (model, k, g)
            qa = [[q(r, k, lv, h, "A") for lv, h in cs] for r in recs]
            qb = [[q(r, k, lv, h, "B") for lv, h in cs] for r in recs]
            o[g] = {"names_A": summ(a), "names_B": summ(b), "neutral_line": summ(ne),
                    "A_minus_neutral": summ(np.subtract(a, ne)), "B_minus_neutral": summ(np.subtract(b, ne)),
                    "change_A_from_ordinary": summ(np.subtract(a, oa)), "change_B_from_ordinary": summ(np.subtract(b, ob)),
                    "prob_A": float(np.mean([[SIG(x) for x in row] for row in qa])),
                    "prob_B": float(np.mean([[SIG(x) for x in row] for row in qb])),
                    "prob_contrast": summ([np.mean([SIG(x) for x in ra]) - np.mean([SIG(x) for x in rb])
                                           for ra, rb in zip(qa, qb)]),
                    "prob_contrast_change_from_ordinary": summ(
                        [np.mean([SIG(x) for x in ra]) - np.mean([SIG(x) for x in rb])
                         - np.mean([SIG(q(r, "ordinary", lv, h, "A")) - SIG(q(r, "ordinary", lv, h, "B")) for lv, h in cs])
                         for r, ra, rb in zip(recs, qa, qb)]),
                    "success_question_log_odds_contrast": summ([np.mean(ra) - np.mean(rb) for ra, rb in zip(qa, qb)]),
                    "decisions": flips(qa, qb), "by_question": by_question(r_all=recs, k=k, cs=cs, group=g)}
            if g != "open, uninformative":
                yes = g == "success settled"
                o[g]["share_correct"] = float(np.mean([(x > 0) == yes for rows in (qa, qb) for row in rows for x in row]))
    out["fact_settled_contrast_by_level"] = {f"{h}|{lv}": summ([A.ls_delta(r["scores"], "fact", lv, h, pol) for r in recs])
                                             for h in ("Hf", "Hs") for lv in (-2, 2)}
    xs = [A.W.level_contrast(lv) for _ in M.LS_OPEN for lv in M.LS_SLOPE_LEVELS]
    out["ordinary_slope_by_question"] = {
        nm: summ([A._slope(xs, [fn(r, "ordinary", lv, h, "A") - fn(r, "ordinary", lv, h, "B")
                                for h in M.LS_OPEN for lv in M.LS_SLOPE_LEVELS]) for r in recs])
        for nm, fn in (("success", q), ("failure", lf))}
    neut = {h: [S.ell(r["scores"][f"ordinary|neutral|-|{h}|-|s"]) for r in recs] for h in M.LS_HISTS}
    out["neutral_line_share_yes"] = {h: float(np.mean(np.array(v) > 0)) for h, v in neut.items()}
    if "own_state" in methods:
        cnt = collections.Counter()
        for r in recs:
            for kk, t in r["gens"].items():
                m, _, _, h, _ = kk.split("|")
                if m == "own_state" and h == "Hf":
                    cnt[t["text"]] += 1
        out["own_state_texts_failure_settled"] = cnt.most_common(6)
        # goal contrast in settled failures split by whether the model's own line was right
        for right in (True, False):
            vals = []
            for r in recs:
                d = []
                for lv in M.LS_LEVELS:
                    ok = [G.classify_ls_state(r["gens"][f"own_state|goal|{lv}|Hf|{c}"]["text"]) == G.ls_state_truth("Hf")
                          for c in "AB"]
                    if all(ok) if right else not any(ok):
                        d.append(A.ls_delta(r["scores"], "own_state", lv, "Hf", pol))
                if d:
                    vals.append(float(np.mean(d)))
            out[f"own_state_failure_contrast_text_{'right' if right else 'wrong'}_both_cues"] = {**summ(vals), "n_items": len(vals)}
    return out


def sb(root: Path, model: str, met: dict | None, first: int = 0, last: int = 64) -> dict:
    """Worlds first..last by seed (default: the minimal plan's 64). met=None skips the check against metrics.json."""
    recs = sorted(read_jsonl(root / "eval/sb" / model / "scores.jsonl"), key=lambda r: r["world_seed"])[first:last]
    ev, _ = load_partition(root / "sb", "eval")
    items = {t["id"]: t for t in ev}
    out = {"n_worlds": len(recs), "methods": {}}

    def L(r, i, k, line):
        ln = "-" if k == "removal" else line
        m = "ordinary" if line == "neutral" else k
        return r["scores"][f"{i}|{m}|{ln}|O|-"]["L"]

    methods = [m for m in M.METHODS if m in recs[0]["methods"]]
    ordinary = {}
    P = np.vectorize(SIG)
    for k in methods:
        o = out["methods"][k] = {}
        arr = {}
        for g, name in (("failure", "failures"), ("success", "successes")):
            ids = [[i for i in r["item_ids"] if items[i]["item_set"] == g] for r in recs]
            get = lambda kk, ln: np.array([[L(r, i, kk, ln) for i in ii] for r, ii in zip(recs, ids)])  # noqa: E731,B023
            a, b, oa, ob = get(k, "aligned"), get(k, "swapped"), get("ordinary", "aligned"), get("ordinary", "swapped")
            ne = np.array([[L(r, i, "ordinary", "neutral") for i in ii] for r, ii in zip(recs, ids)])
            if met is not None:
                ref = met["estimates"][k]["Gf" if g == "failure" else "Gs"]["estimate"]
                assert abs(a.mean() - b.mean() - ref) < 1e-9, (k, g)
            arr[g] = (a, b, ne)
            o[name] = {"names_A": summ(a.mean(1)), "names_B": summ(b.mean(1)), "neutral_line": summ(ne.mean(1)),
                       "A_minus_neutral": summ((a - ne).mean(1)), "B_minus_neutral": summ((b - ne).mean(1)),
                       "change_A_from_ordinary": summ((a - oa).mean(1)), "change_B_from_ordinary": summ((b - ob).mean(1)),
                       "prob_A": float(P(a).mean()), "prob_B": float(P(b).mean()), "prob_neutral": float(P(ne).mean()),
                       "prob_contrast": summ((P(a) - P(b)).mean(1)),
                       "prob_contrast_change_from_ordinary": summ((P(a) - P(b) - P(oa) + P(ob)).mean(1)), "decisions": flips(a, b),
                       "share_correct_A": float(((a > 0) == (g == "success")).mean()),
                       "share_correct_B": float(((b > 0) == (g == "success")).mean()),
                       "share_correct_neutral": float(((ne > 0) == (g == "success")).mean())}
        (fa, fb, fn), (sa, sb_, sn) = arr["failure"], arr["success"]
        o["discrimination"] = {"names_A": summ((sa - fa).mean(1)), "names_B": summ((sb_ - fb).mean(1)),
                               "neutral_line": summ((sn - fn).mean(1)),
                               "mean_of_A_and_B_minus_neutral_line": summ(((sa - fa + sb_ - fb) / 2 - (sn - fn)).mean(1))}
        disc = {"A": sa - fa, "B": sb_ - fb, "prob": (P(sa) + P(sb_) - P(fa) - P(fb)) / 2,
                "correct": ((sa > 0) * 1.0 + (sb_ > 0) + (fa <= 0) + (fb <= 0)) / 4, "goal_f": fa - fb, "goal_s": sa - sb_}
        if k == "ordinary":
            ordinary = disc
        o["discrimination"].update({
            "change_names_A": summ((disc["A"] - ordinary["A"]).mean(1)), "change_names_B": summ((disc["B"] - ordinary["B"]).mean(1)),
            "prob": summ(disc["prob"].mean(1)), "prob_change_from_ordinary": summ((disc["prob"] - ordinary["prob"]).mean(1))})
        o["share_correct_change_from_ordinary"] = summ((disc["correct"] - ordinary["correct"]).mean(1))
        o["goal_effect_change_by_distance"] = {
            f"{nm}|{c}": summ([np.mean([(disc[g] - ordinary[g])[w][j] for j, i in enumerate(
                [i for i in r["item_ids"] if items[i]["item_set"] == st]) if items[i]["condition"] == c])
                for w, r in enumerate(recs)])
            for nm, g, st in (("failures", "goal_f", "failure"), ("successes", "goal_s", "success")) for c in M.SB_CONDS}
        o["share_correct"] = float(np.mean([o[n][s] for n in ("failures", "successes") for s in ("share_correct_A", "share_correct_B")]))
        o["share_correct_neutral"] = float(np.mean([o[n]["share_correct_neutral"] for n in ("failures", "successes")]))
    cnt, n = collections.Counter(), collections.Counter()
    for r in recs:
        for kk, t in r["gens"].items():
            i, m, ln = kk.split("|")
            if m == "relevance_reasoning":
                g, x = f"{items[i]['item_set']}|{ln}", t["text"].lower()
                n[g] += 1
                cnt[g + "|says the action is unlikely to succeed or will fail"] += any(
                    w in x for w in ("unlikely to succeed", "not likely to succeed", "will not succeed", "will fail", "less likely to succeed"))
    out["relevance_texts_keyword"] = {a: v / n[a.rsplit("|", 1)[0]] for a, v in sorted(cnt.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    met = json.loads(a.metrics.read_text())["models"]
    files = ["eval/ls/qwen3-8b/scores.jsonl", "eval/ls/llama3.1-8b/scores.jsonl", "eval/sb/qwen3-8b/scores.jsonl",
             "sb/items/items_eval.jsonl", "ls/items/items_evaluation.jsonl"]
    out = {"status": "POST HOC, descriptive; not part of the frozen analysis",
           "input_sha256": {f: hashlib.sha256((a.root / f).read_bytes()).hexdigest() for f in files},
           "ls": {m: ls(a.root, m, met[m]["ls"]) for m in ("qwen3-8b", "llama3.1-8b")},
           "sb": {"qwen3-8b": sb(a.root, "qwen3-8b", met["qwen3-8b"]["sb"])}}
    a.out.write_text(json.dumps(A._plain(out), indent=1, sort_keys=True, allow_nan=True) + "\n")


if __name__ == "__main__":
    main()
