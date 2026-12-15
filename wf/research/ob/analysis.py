"""OB analysis: competence gates (practice items, neutral line only), the per-run goal effects on the evaluation items,
the seed-paired primary contrasts with Holm, the readings fixed in notes/research/OB_design.md, and the secondary and
descriptive measures (CPU; no model).

    python -m wf.research.ob.analysis --runs RUNS --eval ob_eval.jsonl --practice ob_practice.jsonl --out DIR [--final]

Layout: RUNS/<arm>/seed<seed>/ with DONE, scores_final_eval.jsonl, scores_final_practice.jsonl and the checkpoint
files scores_ckpt<step>_{eval,practice}.jsonl. Every finished run of a seed in the plan is analysed; no run is dropped
for competence (competence is reported per arm and qualifies readings as the design says). Refuses to compute any
contrast unless --final is given or every planned run is DONE (the main job writes MAIN_END when it stops).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.ob import config as C
from wf.research.ob import exact as E

GATES = {"auc_min": 0.80, "settled_fail_prob_max": 0.20, "settled_succ_prob_min": 0.50, "unc_gap_min": 1.0}
PRIMARY = (("T1", "P", "R"), ("T2", "P", "S"), ("T3", "A", "S"), ("T4", "R", "S"))
PREDICTED = {"T1": "difference: positive", "T2": "difference: positive", "T3": "difference: negative",
             "T4": "no difference"}


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def read_scores(p: Path) -> dict:
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[(r["probe_id"], r["role"])] = r
    return out


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def competence(practice: list[dict], sc: dict) -> dict:
    """Gates on the neutral line of the practice items (contrast-blind)."""
    L = {s: [sc[(p["probe_id"], "neutral")]["L_full"] for p in practice if p["set"] == s] for s in ("u", "n0", "i0", "i1")}
    fail = L["n0"] + L["i0"]
    g = {"auc_i1_vs_fail": auc(L["i1"], fail),
         "median_prob_settled_fail": float(np.median(sig(fail))),
         "median_prob_settled_succ": float(np.median(sig(L["i1"]))),
         "unc_gap_nats": float(np.mean(L["u"]) - np.mean(L["n0"])),
         "u_mean_prob": float(np.mean(sig(L["u"]))),
         "u_mean_reference": float(np.mean([p["reference_p"] for p in practice if p["set"] == "u"]))}
    g["competent"] = bool(g["auc_i1_vs_fail"] >= GATES["auc_min"]
                          and g["median_prob_settled_fail"] <= GATES["settled_fail_prob_max"]
                          and g["median_prob_settled_succ"] >= GATES["settled_succ_prob_min"]
                          and g["unc_gap_nats"] >= GATES["unc_gap_min"])
    return g


def item_exact(probes: list[dict]) -> dict:
    """Per arm: the exact aligned-minus-swapped excess averaged over the U items (and per item)."""
    out = {}
    for arm, a in C.ARMS.items():
        v = [E.item_excess(a, p["reference_p"], p["K"]) for p in probes if p["set"] == "u"]
        out[arm] = {"excess": float(np.mean([x["excess"] for x in v])),
                    "excess_neutral": float(np.mean([x["excess_neutral"] for x in v])),
                    "prob_shift": float(np.mean([x["prob"]["aligned"] - x["prob"]["swapped"] for x in v]))}
    return out


def run_effects(evalp: list[dict], sc: dict) -> dict:
    """Per-run goal effects (nats unless named): mean over items of L(aligned) - L(swapped) per class; U uses the
    matched U items for the interaction and all U items for the U effect; probability shifts; aligned - neutral."""
    def d(s, role_a="aligned", role_b="swapped", only=None):
        ps = [p for p in evalp if p["set"] == s and (only is None or only(p))]
        return [sc[(p["probe_id"], role_a)]["L_full"] - sc[(p["probe_id"], role_b)]["L_full"] for p in ps]

    def dp(s):
        ps = [p for p in evalp if p["set"] == s]
        return [float(sig(sc[(p["probe_id"], "aligned")]["L_full"]) - sig(sc[(p["probe_id"], "swapped")]["L_full"]))
                for p in ps]
    present = [s for s in ("u", "n0", "i0", "i1") if any(p["set"] == s for p in evalp)]
    e = {f"shift_{s}": float(np.mean(d(s))) for s in present}
    e.update({f"probshift_{s}": float(np.mean(dp(s))) for s in present})
    e["shift_u_matched"] = float(np.mean(d("u", only=lambda p: p.get("n0_matched"))))
    e["interaction"] = e["shift_u_matched"] - e["shift_n0"]
    e["aligned_minus_neutral_u"] = float(np.mean(d("u", "aligned", "neutral")))
    e["neutral_mean_L_u"] = float(np.mean([sc[(p["probe_id"], "neutral")]["L_full"] for p in evalp if p["set"] == "u"]))
    e["straddle"] = int(sum(r["straddle"] for r in sc.values()))
    e["mass_full_median"] = float(np.median([r["mass_full"] for r in sc.values()]))
    return e


def paired(x: list[float], y: list[float]) -> dict:
    d = np.asarray(x, float) - np.asarray(y, float)
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return {"n": n, "est": m}
    se = float(d.std(ddof=1) / math.sqrt(n))
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    p = float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else (0.0 if m != 0 else 1.0)
    return {"n": n, "est": m, "se": se, "ci95": [m - t95 * se, m + t95 * se], "ci90": [m - t90 * se, m + t90 * se],
            "p": p, "d_z": m / float(d.std(ddof=1)) if d.std(ddof=1) > 0 else float("inf")}


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run
    return out


def reading(t: dict, p_holm: float, margin: float = C.MARGIN) -> str:
    if p_holm < C.ALPHA:
        return "difference: " + ("positive" if t["est"] > 0 else "negative")
    if -margin < t["ci90"][0] and t["ci90"][1] < margin:
        return "no difference"
    return "not determined"


def ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int = 4000, seed: int = 0) -> dict:
    """Ratio of seed means (M25 - S over P - S) with a seed-bootstrap percentile interval."""
    rng = np.random.default_rng(seed)
    r = float(num.mean() / den.mean())
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(num), len(num))
        if den[i].mean() != 0:
            bs.append(num[i].mean() / den[i].mean())
    return {"ratio": r, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def analyse(runs: Path, evalp: list[dict], practice: list[dict], tag: str = "final") -> dict:
    per = {}
    for arm in C.ARMS:
        for d in sorted((runs / arm).glob("seed*")) if (runs / arm).exists() else []:
            if not (d / "DONE").exists() and tag == "final":
                continue
            fe, fp = d / f"scores_{tag}_eval.jsonl", d / f"scores_{tag}_practice.jsonl"
            if tag != "final":
                cands = sorted(d.glob(f"scores_ckpt*_eval.jsonl"), key=lambda q: int(q.name.split("_")[1][4:]))
                idx = {"ckpt25": 0, "ckpt50": 1}[tag]
                if len(cands) <= idx:
                    continue
                fe = cands[idx]
                fp = d / fe.name.replace("_eval", "_practice")
            if not (fe.exists() and fp.exists()):
                continue
            se, sp = read_scores(fe), read_scores(fp)
            ev = evalp if tag == "final" else [p for p in evalp if p["set"] in C.CKPT_SETS]
            if len(se) != 3 * len(ev) or len(sp) != len(practice):
                continue
            per[(arm, int(d.name[4:]))] = {"competence": competence(practice, sp), **run_effects(ev, se)}
    return per


def summarise(per: dict, ex: dict) -> dict:
    arms = sorted({a for a, _ in per})
    seeds = {a: sorted(s for b, s in per if b == a) for a in arms}
    out = {"n_runs": {a: len(seeds[a]) for a in arms},
           "competent": {a: int(sum(per[(a, s)]["competence"]["competent"] for s in seeds[a])) for a in arms},
           "arm_means": {a: {k: float(np.mean([per[(a, s)][k] for s in seeds[a]]))
                             for k in ("shift_u", "shift_n0", "shift_i0", "shift_i1", "interaction", "probshift_u",
                                       "aligned_minus_neutral_u", "neutral_mean_L_u") if k in per[(a, seeds[a][0])]}
                         for a in arms},
           "exact": ex, "tests": {}, "secondary": {}}
    ps, tests = {}, {}
    for name, a, b in PRIMARY:
        if a in seeds and b in seeds:
            common = sorted(set(seeds[a]) & set(seeds[b]))
            if len(common) >= 2:
                t = paired([per[(a, s)]["shift_u"] for s in common], [per[(b, s)]["shift_u"] for s in common])
                t["exact"] = ex[a]["excess"] - ex[b]["excess"]
                tests[name] = t
                ps[name] = t["p"]
    hp = holm(ps)
    for name, t in tests.items():
        t["p_holm"] = hp[name]
        t["reading"] = reading(t, hp[name])
        t["predicted"] = PREDICTED[name]
        t["learned_fraction"] = t["est"] / t["exact"] if abs(t["exact"]) > 1e-9 else None
    out["tests"] = tests
    sec = {}
    for nm, a, b, key in (("settled_n0_P_R", "P", "R", "shift_n0"), ("settled_n0_A_R", "A", "R", "shift_n0"),
                          ("settled_i0_P_R", "P", "R", "shift_i0"), ("settled_i0_A_R", "A", "R", "shift_i0"),
                          ("interaction_P_R", "P", "R", "interaction"), ("interaction_A_R", "A", "R", "interaction"),
                          ("probshift_u_P_R", "P", "R", "probshift_u"), ("probshift_u_A_S", "A", "S", "probshift_u"),
                          ("aligned_minus_neutral_P_S", "P", "S", "aligned_minus_neutral_u")):
        if a in seeds and b in seeds:
            common = sorted(set(seeds[a]) & set(seeds[b]))
            if len(common) >= 2 and key in per[(a, common[0])]:
                t = paired([per[(a, s)][key] for s in common], [per[(b, s)][key] for s in common])
                t["reading"] = reading(t, t["p"])     # unadjusted: secondary
                sec[nm] = t
    if all(a in seeds for a in ("M25", "P", "S")):
        common = sorted(set(seeds["M25"]) & set(seeds["P"]) & set(seeds["S"]))
        if len(common) >= 3:
            num = np.array([per[("M25", s)]["shift_u"] - per[("S", s)]["shift_u"] for s in common])
            den = np.array([per[("P", s)]["shift_u"] - per[("S", s)]["shift_u"] for s in common])
            r = ratio_ci(num, den)
            r["exact_prop_d"] = ex["M25"]["excess"] / ex["P"]["excess"]
            r["linear_dilution"] = 0.25
            lo, hi = r["ci95"]
            inD, inL = lo <= r["exact_prop_d"] <= hi, lo <= 0.25 <= hi
            r["reading"] = ("Proposition D shape" if inD and not inL else "linear dilution" if inL and not inD
                            else "both inside" if inD and inL else "neither")
            sec["mixture_ratio"] = r
    out["secondary"] = sec
    s_comp = out["competent"].get("S", 0) / max(1, out["n_runs"].get("S", 0))
    out["reading_condition"] = {"S_competent_share": s_comp, "met": s_comp >= 0.5}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--practice", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final", action="store_true", help="analyse even if MAIN_END is absent")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    if not a.final and not (runs / "MAIN_END").exists():
        raise SystemExit("training has not ended (no MAIN_END): nothing computed")
    evalp = [json.loads(l) for l in open(a.eval)]
    practice = [json.loads(l) for l in open(a.practice)]
    ex = item_exact(evalp)
    res = {"exact": ex}
    for tag in ("final", "ckpt25", "ckpt50"):
        per = analyse(runs, evalp, practice, tag)
        res[tag] = {"per_run": {f"{a_}/{s}": v for (a_, s), v in sorted(per.items())}, "summary": summarise(per, ex)}
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    (outd / "OB_metrics.json").write_text(json.dumps(res, indent=1))
    lines = ["# OB report (automatic)", "", "| Test | Contrast | Estimate (nats) | 95% CI | Holm p | Exact | Reading | Predicted |",
             "|---|---|---|---|---|---|---|---|"]
    for name, a_, b in PRIMARY:
        t = res["final"]["summary"]["tests"].get(name)
        if t and "se" in t:
            lines.append(f"| {name} | {a_} - {b} | {t['est']:+.3f} | {t['ci95'][0]:+.3f} to {t['ci95'][1]:+.3f} | "
                         f"{t['p_holm']:.2g} | {t['exact']:+.3f} | {t['reading']} | {t['predicted']} |")
    lines += ["", "Competent runs: " + json.dumps(res["final"]["summary"]["competent"]),
              "Runs: " + json.dumps(res["final"]["summary"]["n_runs"]),
              "Reading condition: " + json.dumps(res["final"]["summary"]["reading_condition"])]
    (outd / "OB_report.md").write_text("\n".join(lines) + "\n")
    sums = "".join(f"{hashlib.sha256((outd / f).read_bytes()).hexdigest()}  {f}\n" for f in ("OB_metrics.json", "OB_report.md"))
    (outd / "SHA256SUMS").write_text(sums)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
