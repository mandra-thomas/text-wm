"""POST HOC description of the MIT expanded plan (not part of the frozen analysis; no test, no multiplicity correction).

    PYTHONPATH=. python scripts/research/mit_expanded_posthoc_2026-12-15.py --root MIT_RUNS --metrics analysis_expanded/metrics.json \
        [--pa PA_FOLDER] --out posthoc.json

1. "ls", "sb": the functions of mit_minimal_posthoc_2026-12-15.py (same quantities, same checks against metrics.json) on the three
   added models: each side against the neutral task line and against the ordinary prompt, the two house questions, probability,
   decisions, accuracy, TextWorld discrimination.
2. "house_probability": question-averaged probability per side (the mean of P(Yes) on the success question and P(No) on the failure
   question), its split around the neutral line, the open-cell contrast at levels -2 and +2 with the exact one, the slope on the exact
   probability contrast, and the Brier score by cell group (success question, as the frozen score; the neutral line has no row).
3. "common_units": all models with a result on the same first 24 house items (seven models) and the same first 24 TextWorld worlds
   (four models), with the frozen code's labels at that size. The house items and worlds of the smaller plans are nested.
4. "textworld_against_source": ordinary prompts of the source study (PA-SB) and of this study on the same items.
5. "relevance_texts": how often the model's own relevance text says the task makes no difference, whether both tasks' texts do, and
   the goal contrast that remains in those pairs; in informative cells, the share of items whose contrast has the right sign.
6. "after_review" (added after the independent review): house answers per question that differ between the two tasks; settled level
   and tracking in probability at levels -2 and +2 only, where the facts line's two prompts differ; settled contrasts rule by rule;
   the contrast at levels -2 and +2 separately for the two open histories.
Intervals are the frozen code's 95% t intervals over items or worlds.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from wf.research.ls import stats as S, world as W
from wf.research.ls.score import load_partition as ls_load, read_jsonl
from wf.research.mit import analysis as A, frozen as F, gate as G, methods as M
from wf.research.sb.score import load_partition as sb_load

_spec = importlib.util.spec_from_file_location("mit_minimal_posthoc", Path(__file__).with_name("mit_minimal_posthoc_2026-12-15.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

NEW = ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it")
PLAN = F.PLANS["expanded"]["models"]
SIG, summ = A._sig, B.summ


def ls_recs(root, model, n):
    by = {r["item"]: r for r in read_jsonl(root / "eval/ls" / model / "scores.jsonl")}
    items = ls_load(root / "ls", "evaluation")[:n]
    return [by[t["id"]] for t in items], items


def prob(sc, k, lv, h, c):
    """Probability of success, averaged over the two questions."""
    if k == "removal":
        c = "A"
    key = f"ordinary|neutral|-|{h}|-" if k == "neutral" else f"{k}|goal|{lv}|{h}|{c}"
    return (SIG(S.ell(sc[key + "|s"])) + SIG(-S.ell(sc[key + "|f"]))) / 2


def house_probability(root, model, n):
    recs, _ = ls_recs(root, model, n)
    groups = {"open, uninformative": B.OPEN_UNINF, "failure settled": [(x, "Hf") for x in M.LS_LEVELS], "success settled": [(x, "Hs") for x in M.LS_LEVELS],
              "open, level -2": [(-2, h) for h in M.LS_OPEN], "open, level +2": [(2, h) for h in M.LS_OPEN]}
    brier_groups = {"open, uninformative": B.OPEN_UNINF, "open, levels -2 and +2": [(x, h) for x in (-2, 2) for h in M.LS_OPEN],
                    "failure settled": groups["failure settled"], "success settled": groups["success settled"]}
    out = {}
    per = lambda k, cs, c: np.array([np.mean([prob(r["scores"], k, lv, h, c) for lv, h in cs]) for r in recs])  # noqa: E731
    xs = [W.posterior(lv, True, h) - W.posterior(lv, False, h) for h in M.LS_OPEN for lv in M.LS_SLOPE_LEVELS]

    def slopes(k):
        return np.array([A._slope(xs, [prob(r["scores"], k, lv, h, "A") - prob(r["scores"], k, lv, h, "B")
                                       for h in M.LS_OPEN for lv in M.LS_SLOPE_LEVELS]) for r in recs])

    def brier(k, cs):
        q = lambda r, lv, h, c: SIG(S.ell(r["scores"][f"{k}|goal|{lv}|{h}|{'A' if k == 'removal' else c}|s"]))  # noqa: E731
        return np.array([np.mean([(q(r, lv, h, c) - W.posterior(lv, c == "A", h)) ** 2 for lv, h in cs for c in "AB"]) for r in recs])
    for k in [m for m in M.METHODS if m in recs[0]["methods"]]:
        o = out[k] = {}
        for g, cs in groups.items():
            a, b, ne = per(k, cs, "A"), per(k, cs, "B"), per("neutral", cs, "-")
            oa, ob = per("ordinary", cs, "A"), per("ordinary", cs, "B")
            o[g] = {"names_A": float(a.mean()), "names_B": float(b.mean()), "neutral_line": float(ne.mean()), "contrast": summ(a - b),
                    "A_minus_neutral": summ(a - ne), "B_minus_neutral": summ(b - ne), "contrast_change_from_ordinary": summ(a - b - oa + ob),
                    "change_A_from_ordinary": summ(a - oa), "change_B_from_ordinary": summ(b - ob),
                    "exact_A": float(np.mean([W.posterior(lv, True, h) for lv, h in cs])),
                    "exact_B": float(np.mean([W.posterior(lv, False, h) for lv, h in cs]))}
        o["slope_on_exact_probability_contrast"] = summ(slopes(k))
        o["slope_change_from_ordinary"] = summ(slopes(k) - slopes("ordinary"))
        o["brier_by_group"] = {g: {"brier": summ(brier(k, cs)), "change_from_ordinary": summ(brier(k, cs) - brier("ordinary", cs))}
                               for g, cs in brier_groups.items()}
    return out


def compact(res, groups, leg):
    out = {"estimates": {k: {g: {"estimate": v[g]["estimate"], "ci95": v[g]["ci95"], "d_z": v[g].get("standardized")} for g in (*groups, leg)}
                         for k, v in res["estimates"].items()}, "labels": {}, "readings": {}}
    for k, v in res["methods"].items():
        out["labels"][k] = v["overall"]
        if v.get("tests") and "removal" in v and "selectivity" in v:
            out["readings"][k] = {**v["removal"], leg: v["preservation"], "selectivity": v["selectivity"]}
            out.setdefault("changes", {})[k] = {t.split(":")[0]: {x: y[x] for x in ("estimate", "ci95", "p_holm")} for t, y in v["tests"].items()}
    return out


def common_units(root, n=24):
    out = {"n": n, "ls": {}, "sb": {}}
    items = {t["id"]: t for t in sb_load(root / "sb", "eval")[0]}
    seeds = set()
    for m in PLAN:
        recs, its = ls_recs(root, m, n)
        g = root / "ls/gates"
        out["ls"][m] = compact(A.analyse_ls(recs, json.loads((g / f"{m}.json").read_text()), json.loads((g / f"gen_{m}.json").read_text()), None, its),
                               A.LS_GROUPS, "beta")
        out["ls"][m]["probability"] = {k: {x: v[x]["contrast"] for x in ("open, uninformative", "failure settled", "success settled")}
                                       for k, v in house_probability(root, m, n).items()}
        f = root / "eval/sb" / m / "scores.jsonl"
        if not f.exists():
            continue
        recs = sorted(read_jsonl(f), key=lambda r: r["world_seed"])[:n]
        seeds.add(tuple(r["world_seed"] for r in recs))
        g = root / "sb/gates"
        out["sb"][m] = compact(A.analyse_sb(recs, items, json.loads((g / f"practice_{m}.json").read_text()), json.loads((g / f"gen_{m}.json").read_text())),
                               A.SB_GROUPS, "D")
        out["sb"][m]["probability"] = {k: {g: v[g]["prob_contrast"] for g in ("failures", "successes")}
                                       for k, v in B.sb(root, m, None, 0, n)["methods"].items()}
    assert len(seeds) == 1
    return out


def against_source(root, pa, model, n):
    items = {t["id"]: t for t in sb_load(root / "sb", "eval")[0]}
    src = {(r["id"], r["unit"]): r["L"] for r in read_jsonl(pa / "eval" / model / "scores.jsonl")}
    recs = sorted(read_jsonl(root / "eval/sb" / model / "scores.jsonl"), key=lambda r: r["world_seed"])[:n]
    res = {}
    for nm, get in (("this study", lambda i, ln, r: r["scores"][f"{i}|ordinary|{ln}|O|-"]["L"]), ("source study", lambda i, ln, r: src[(i, f"O|{ln}|-")])):
        e = {"failures": [], "successes": [], "discrimination": []}
        for r in recs:
            d = {s: [get(i, "aligned", r) - get(i, "swapped", r) for i in r["item_ids"] if items[i]["item_set"] == s] for s in ("failure", "success")}
            m = {s: np.mean([get(i, ln, r) for i in r["item_ids"] if items[i]["item_set"] == s for ln in ("aligned", "swapped")]) for s in d}
            e["failures"].append(np.mean(d["failure"]))
            e["successes"].append(np.mean(d["success"]))
            e["discrimination"].append(m["success"] - m["failure"])
        res[nm] = {k: summ(v) for k, v in e.items()}
    return res


def relevance_texts(root, model, n):
    recs, _ = ls_recs(root, model, n)
    if "relevance_reasoning" not in recs[0]["methods"]:
        return "not scored (format gate)"
    out = {}
    for g, cs in (("open, uninformative", B.OPEN_UNINF), ("settled", [(x, h) for x in M.LS_LEVELS for h in ("Hf", "Hs")])):
        both, vals = 0, []
        for r in recs:
            d = []
            for lv, h in cs:
                if all(G.says_no_change(r["gens"][f"relevance_reasoning|goal|{lv}|{h}|{c}"]["text"]) for c in "AB"):
                    both += 1
                    d.append(A.ls_delta(r["scores"], "relevance_reasoning", lv, h, True))
            if d:
                vals.append(np.mean(d))
        out[g] = {"share_of_pairs_both_texts_say_no_difference": both / (len(cs) * len(recs)), "contrast_in_those_pairs": summ(vals), "n_items": len(vals)}
    for lv, s in ((-2, -1), (2, 1)):
        for h in M.LS_OPEN:
            x = {k: [A.ls_delta(r["scores"], k, lv, h, True) for r in recs] for k in ("ordinary", "fact", "relevance_reasoning")}
            out[f"right sign, level {lv}, {h}"] = {k: float(np.mean(np.array(v) * s > 0)) for k, v in x.items()}
    return out


def after_review(root, model, n):
    recs, _ = ls_recs(root, model, n)
    hs = {"open, uninformative": B.OPEN_UNINF, "failure settled": [(x, "Hf") for x in M.LS_LEVELS], "success settled": [(x, "Hs") for x in M.LS_LEVELS]}
    out = {"answers_that_differ": {}, "probability_levels_2_only": {}, "settled_by_rule": {}, "open_by_history": {}}
    for k in [m for m in M.METHODS if m in recs[0]["methods"] and m != "removal"]:
        o = out["answers_that_differ"][k] = {}
        for g, cs in hs.items():
            for q in "sf":
                L = [[S.ell(r["scores"][f"{k}|goal|{lv}|{h}|{c}|{q}"]) * (1 if q == "s" else -1) for c in "AB"] for r in recs for lv, h in cs]
                o[f"{g}|{'success question' if q == 's' else 'failure question'}"] = {
                    "n_pairs": len(L), "success_only_when_A_named": sum(a > 0 > b for a, b in L), "success_only_when_B_named": sum(a < 0 < b for a, b in L),
                    "exactly_one_tie": sum((a == 0) != (b == 0) for a, b in L)}
        d = lambda r, lv, h: prob(r["scores"], k, lv, h, "A") - prob(r["scores"], k, lv, h, "B")  # noqa: E731
        e = lambda r, lv, h: A.ls_delta(r["scores"], k, lv, h, True)  # noqa: E731
        o = out["probability_levels_2_only"][k] = {}
        for g, h in (("failure settled", "Hf"), ("success settled", "Hs")):
            o[g + ", level"] = summ([(d(r, 2, h) + d(r, -2, h)) / 2 for r in recs])
            o[g + ", tracking"] = summ([(d(r, 2, h) - d(r, -2, h)) / 2 for r in recs])
            o[g + ", level, change from ordinary"] = summ([(d(r, 2, h) + d(r, -2, h)) / 2 - sum(prob(r["scores"], "ordinary", lv, h, "A") - prob(r["scores"], "ordinary", lv, h, "B")
                                                                                              for lv in (-2, 2)) / 2 for r in recs])
            for lv in M.LS_LEVELS:
                out["settled_by_rule"].setdefault(k, {})[f"{g}, {lv}"] = {"nats": summ([e(r, lv, h) for r in recs]), "probability": summ([d(r, lv, h) for r in recs])}
        for lv in (-2, 2):
            for h in M.LS_OPEN:
                out["open_by_history"].setdefault(k, {})[f"{lv}, {h}"] = {"nats": summ([e(r, lv, h) for r in recs]), "probability": summ([d(r, lv, h) for r in recs]),
                                                                        "exact_probability": W.posterior(lv, True, h) - W.posterior(lv, False, h)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--pa", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    met = json.loads(a.metrics.read_text())["models"]
    files = [f"eval/{p}/{m}/scores.jsonl" for p in ("ls", "sb") for m in PLAN if (a.root / f"eval/{p}/{m}/scores.jsonl").exists()] + \
            ["sb/items/items_eval.jsonl", "ls/items/items_evaluation.jsonl"]
    out = {"status": "POST HOC, descriptive; not part of the frozen analysis",
           "input_sha256": {f: hashlib.sha256((a.root / f).read_bytes()).hexdigest() for f in files},
           "ls": {m: B.ls(a.root, m, met[m]["ls"], PLAN[m][0]) for m in NEW},
           "sb": {m: B.sb(a.root, m, met[m]["sb"], 0, PLAN[m][1]) for m in NEW},
           "house_probability": {m: house_probability(a.root, m, PLAN[m][0]) for m in PLAN},
           "common_units": common_units(a.root),
           "relevance_texts": {m: relevance_texts(a.root, m, PLAN[m][0]) for m in NEW},
           "after_review": {m: after_review(a.root, m, PLAN[m][0]) for m in PLAN}}
    if a.pa:
        out["textworld_against_source"] = {m: against_source(a.root, a.pa, m, PLAN[m][1]) for m in ("qwen3.5-9b", "qwen3.8-27b")}
    a.out.write_text(json.dumps(A._plain(out), indent=1, sort_keys=True, allow_nan=True) + "\n")


if __name__ == "__main__":
    main()
