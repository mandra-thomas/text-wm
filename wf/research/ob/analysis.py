"""OB analysis: competence gates (practice items, neutral line only), the per-run goal effects on the evaluation items,
the two pre-registered families of seed-paired contrasts with Holm, the joint reading from the outcome table, and the
secondary, exploratory and descriptive measures fixed in notes/research/OB_design.md (CPU; no model).

    python -m wf.research.ob.analysis --runs RUNS --eval ob_eval.jsonl --practice ob_practice.jsonl --out DIR [--final]

Layout: RUNS/<arm>/seed<seed>/ (DONE, scores_final_eval.jsonl, scores_final_practice.jsonl, checkpoint files
scores_ckpt<step>_{eval,practice}.jsonl) and RUNS/BASE/ (the untrained model, scored once). Only the seeds assigned
in the main jobs' end records (MAIN_END.<label>) are analysed; a skipped run is listed with its reason; no run is
dropped for competence (competence is reported per arm and flags every reading that uses an arm with fewer than half
its runs competent). Refuses to compute anything until every main job listed in RUNS/MAIN_JOBS has written its end
record, unless --final is given.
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
# Family M (mechanism; uncertain items): manipulation uptake and the base-rate control.
FAMILY_M = (("T1", "P", "R", "shift_u"), ("T2", "P", "S", "shift_u"), ("T3", "A", "S", "shift_u"),
            ("T4", "R", "S", "shift_u"))
# Family F (the phenomenon: settled failures and the interaction with uncertainty; review finding 2).
FAMILY_F = (("F1", "P", "R", "shift_n0"), ("F2", "P", "R", "interaction"), ("F3", "A", "R", "shift_n0"))
PREDICTED = {"T1": "difference: positive", "T2": "difference: positive", "T3": "difference: negative",
             "T4": "no difference", "F1": "not negative (no theory prediction of size)",
             "F2": "difference: positive", "F3": "not positive (no theory prediction of size)"}
FRACTION_RANGE = (0.3, 1.0)       # the a-priori learned fraction (design section 7; centre 0.6)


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
    """Per arm: the exact aligned-minus-swapped excess averaged over the U items (settled classes: 0 by
    Proposition C), the aligned-minus-neutral value and the probability shift."""
    out = {}
    for arm, a in C.ARMS.items():
        v = [E.item_excess(a, p["reference_p"], p["K"]) for p in probes if p["set"] == "u"]
        out[arm] = {"excess": float(np.mean([x["excess"] for x in v])),
                    "excess_neutral": float(np.mean([x["excess_neutral"] for x in v])),
                    "prob_shift": float(np.mean([x["prob"]["aligned"] - x["prob"]["swapped"] for x in v])),
                    "excess_range": [float(min(x["excess"] for x in v)), float(max(x["excess"] for x in v))]}
    return out


def run_effects(evalp: list[dict], sc: dict) -> dict:
    """Per-run goal effects (nats unless named): mean over a class's items of L(aligned) - L(swapped); the interaction
    uses the matched U items; probability shifts; aligned - neutral on U."""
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


def paired(x: list[float], y: list[float] | None = None) -> dict:
    """Paired (or, with y None, one-sample) t summary."""
    d = np.asarray(x, float) - (np.asarray(y, float) if y is not None else 0.0)
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return {"n": n, "est": m}
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    p = float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else (0.0 if m != 0 else 1.0)
    return {"n": n, "est": m, "se": se, "ci95": [m - t95 * se, m + t95 * se], "ci90": [m - t90 * se, m + t90 * se],
            "p": p, "d_z": m / sd if sd > 0 else float("inf")}


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run
    return out


def reading(t: dict, p_adj: float, margin: float = C.MARGIN) -> str:
    if "se" not in t:
        return "not computed (fewer than 2 seeds)"
    if p_adj < C.ALPHA:
        return "difference: " + ("positive" if t["est"] > 0 else "negative")
    if -margin < t["ci90"][0] and t["ci90"][1] < margin:
        return "no difference"
    return "not determined"


def fraction_reading(t: dict) -> dict | None:
    """Learned fraction: the estimate over its exact value, with the 95% interval divided by the same constant; read
    against FRACTION_RANGE as inside, below, above or overlapping (review finding 3)."""
    if "se" not in t or abs(t.get("exact", 0.0)) < 1e-9:
        return None
    lo, hi = sorted([t["ci95"][0] / t["exact"], t["ci95"][1] / t["exact"]])
    f = t["est"] / t["exact"]
    a, b = FRACTION_RANGE
    r = ("inside" if a <= lo and hi <= b else "below" if hi < a else "above" if lo > b else "overlapping")
    return {"fraction": f, "ci95": [lo, hi], "range": list(FRACTION_RANGE), "reading": r}


def fieller(num: np.ndarray, den: np.ndarray, level: float = 0.95) -> dict:
    """Fieller interval for mean(num)/mean(den) over seeds (paired; review finding 4)."""
    n = len(num)
    a, b = num.mean(), den.mean()
    S = np.cov(np.vstack([num, den]), ddof=1) / n
    t = stats.t.ppf(0.5 + level / 2, n - 1)
    q = b * b - t * t * S[1, 1]
    if q <= 0:
        return {"ratio": float(a / b) if b else float("nan"), "ci95": None, "note": "denominator not distinct from 0"}
    disc = (a * b - t * t * S[0, 1]) ** 2 - q * (a * a - t * t * S[0, 0])
    disc = max(disc, 0.0)
    lo = ((a * b - t * t * S[0, 1]) - math.sqrt(disc)) / q
    hi = ((a * b - t * t * S[0, 1]) + math.sqrt(disc)) / q
    return {"ratio": float(a / b), "ci95": [float(lo), float(hi)]}


def analyse(runs: Path, evalp: list[dict], practice: list[dict], tag: str = "final", seeds_ok=None) -> tuple:
    per, skipped = {}, []
    for arm in C.ARMS:
        for d in sorted((runs / arm).glob("seed*")) if (runs / arm).exists() else []:
            seed = int(d.name[4:])
            if seeds_ok is not None and seed not in seeds_ok:
                skipped.append({"run": f"{arm}/{seed}", "reason": "seed not assigned in a main job's end record"})
                continue
            if not (d / "DONE").exists():
                skipped.append({"run": f"{arm}/{seed}", "reason": "not finished (no DONE)"})
                continue
            fe, fp = d / f"scores_{tag}_eval.jsonl", d / f"scores_{tag}_practice.jsonl"
            if tag != "final":
                cands = sorted(d.glob("scores_ckpt*_eval.jsonl"), key=lambda q: int(q.name.split("_")[1][4:]))
                idx = {"ckpt25": 0, "ckpt50": 1}[tag]
                if len(cands) <= idx:
                    skipped.append({"run": f"{arm}/{seed}", "reason": f"no {tag} scores"}); continue
                fe = cands[idx]
                fp = d / fe.name.replace("_eval", "_practice")
            if not (fe.exists() and fp.exists()):
                skipped.append({"run": f"{arm}/{seed}", "reason": f"{tag} score file missing"}); continue
            se, sp = read_scores(fe), read_scores(fp)
            ev = evalp if tag == "final" else [p for p in evalp if p["set"] in C.CKPT_SETS]
            if len(se) != 3 * len(ev) or len(sp) != len(practice):
                skipped.append({"run": f"{arm}/{seed}", "reason": f"{tag} score files incomplete"}); continue
            per[(arm, seed)] = {"competence": competence(practice, sp), **run_effects(ev, se)}
    return per, skipped


def _family(per, seeds, ex, fam, adjust: bool, flags: dict) -> dict:
    tests, ps = {}, {}
    for name, a, b, key in fam:
        if a in seeds and b in seeds:
            common = sorted(set(seeds[a]) & set(seeds[b]))
            if common and key in per[(a, common[0])]:
                t = paired([per[(a, s)][key] for s in common], [per[(b, s)][key] for s in common])
                t["contrast"] = f"{a} - {b} ({key})"
                t["exact"] = (ex[a]["excess"] - ex[b]["excess"]) if key in ("shift_u", "interaction") else 0.0
                t["flags"] = [f"{x}: fewer than half its runs competent" for x in (a, b) if flags.get(x)]
                tests[name] = t
                if "p" in t:
                    ps[name] = t["p"]
    hp = holm(ps) if adjust else dict(ps)
    for name, t in tests.items():
        t["p_adj"] = hp.get(name, float("nan"))
        t["reading"] = reading(t, hp.get(name, 1.0))
        t["predicted"] = PREDICTED[name]
        if name in ("T1", "T2", "T3"):
            t["learned_fraction"] = fraction_reading(t)
    return tests


def joint_reading(t: dict) -> str:
    """The outcome table of design section 9, first matching row (review finding 12)."""
    r = {k: t.get(k, {}).get("reading", "not computed") for k in ("T1", "T2", "T3", "T4")}
    pos, neg, nod = "difference: positive", "difference: negative", "no difference"
    if neg in (r["T1"], r["T2"]) or r["T3"] == pos or r["T4"] == neg:
        return "against the theory's direction on at least one contrast"
    if r["T1"] == pos and r["T2"] == pos and r["T3"] == neg and r["T4"] == nod:
        return ("privileged data produce the effect, anti-informed data reverse it, and randomizing the task line "
                "removes the part that the privileged coupling adds (the theory's direction on every contrast)")
    if r["T1"] == pos and r["T2"] == pos and r["T3"] == neg and r["T4"] == pos:
        return "as the theory says in direction, but part of the effect follows the outcome base rate (against P3)"
    if r["T1"] == pos and r["T2"] == pos and r["T3"] == neg:
        return "privileged data produce the effect and anti-informed data reverse it; the base-rate contrast is not determined"
    if r["T1"] == pos and r["T2"] == pos and r["T4"] == nod:
        return "privileged data produce the effect; the reversal is not shown"
    if r["T1"] == pos and r["T2"] == pos:
        return "privileged data produce the effect; the reversal and the base-rate contrast are not shown"
    if r["T1"] == nod and r["T2"] == nod:
        return "no effect of the information structure in this format (see competence and the manipulation check)"
    return "not determined; each test's reading is reported"


def phenomenon_reading(t: dict) -> str:
    r = {k: t.get(k, {}).get("reading", "not computed") for k in ("F1", "F2", "F3")}
    sp = {"difference: positive": "spread", "no difference": "no spread", "difference: negative": "reversed spread",
          "not determined": "not determined"}.get(r["F1"], r["F1"])
    it = {"difference: positive": "the effect is larger where the outcome is uncertain",
          "no difference": "no larger where uncertain", "difference: negative": "smaller where uncertain (against P7)",
          "not determined": "interaction not determined"}.get(r["F2"], r["F2"])
    return f"settled failures (P - R): {sp}; {it}; anti-informed settled (A - R): {r['F3']}"


def summarise(per: dict, ex: dict, adjust: bool = True, base: dict | None = None) -> dict:
    arms = sorted({a for a, _ in per})
    seeds = {a: sorted(s for b, s in per if b == a) for a in arms}
    comp = {a: int(sum(per[(a, s)]["competence"]["competent"] for s in seeds[a])) for a in arms}
    flags = {a: comp[a] < 0.5 * len(seeds[a]) for a in arms}
    keys = ("shift_u", "shift_n0", "shift_i0", "shift_i1", "interaction", "probshift_u", "aligned_minus_neutral_u",
            "neutral_mean_L_u")
    out = {"n_runs": {a: len(seeds[a]) for a in arms}, "competent": comp, "arm_flagged": flags,
           "arm_means": {a: {k: float(np.mean([per[(a, s)][k] for s in seeds[a]])) for k in keys
                             if k in per[(a, seeds[a][0])]} for a in arms},
           "exact": ex, "adjusted": adjust}
    # absolute levels (review finding 6): each arm's shift against its exact value, one-sample, unadjusted
    out["absolute"] = {}
    for a in arms:
        for k, exv in (("shift_u", ex[a]["excess"]), ("shift_n0", 0.0), ("shift_i0", 0.0)):
            if k in per[(a, seeds[a][0])]:
                t = paired([per[(a, s)][k] - exv for s in seeds[a]])
                t["exact"] = exv
                t["reading_vs_exact"] = reading(t, t.get("p", 1.0))
                if base and k in base:
                    t["base_model"] = base[k]
                out["absolute"][f"{a}/{k}"] = t
    out["family_M"] = _family(per, seeds, ex, FAMILY_M, adjust, flags)
    out["family_F"] = _family(per, seeds, ex, FAMILY_F, adjust, flags)
    out["joint_reading"] = joint_reading(out["family_M"])
    out["phenomenon_reading"] = phenomenon_reading(out["family_F"])
    sec = {}
    for nm, a, b, key in (("settled_i0_P_R", "P", "R", "shift_i0"), ("settled_i0_A_R", "A", "R", "shift_i0"),
                          ("interaction_A_R", "A", "R", "interaction"),
                          ("probshift_u_P_R", "P", "R", "probshift_u"), ("probshift_u_A_S", "A", "S", "probshift_u"),
                          ("aligned_minus_neutral_P_S", "P", "S", "aligned_minus_neutral_u")):
        if a in seeds and b in seeds:
            common = sorted(set(seeds[a]) & set(seeds[b]))
            if len(common) >= 2 and key in per[(a, common[0])]:
                t = paired([per[(a, s)][key] for s in common], [per[(b, s)][key] for s in common])
                # unadjusted; the probability scale is descriptive (the 0.25 margin is in nats)
                t["reading"] = "descriptive" if key.startswith("probshift") else reading(t, t["p"])
                sec[nm] = t
    out["secondary"] = sec
    if all(a in seeds for a in ("M25", "P", "S")):
        common = sorted(set(seeds["M25"]) & set(seeds["P"]) & set(seeds["S"]))
        if len(common) >= 3:
            num = np.array([per[("M25", s)]["shift_u"] - per[("S", s)]["shift_u"] for s in common])
            den = np.array([per[("P", s)]["shift_u"] - per[("S", s)]["shift_u"] for s in common])
            r = fieller(num, den)
            r["exact_probability_mixture"] = ex["M25"]["excess"] / ex["P"]["excess"]
            r["log_odds_dilution"] = 0.25
            r["n"] = len(common)
            gate = out["family_M"].get("T2", {}).get("reading") == "difference: positive"
            if not gate or r.get("ci95") is None:
                r["reading"] = "not read (T2 is not a positive difference, or the interval is unbounded)"
            else:
                lo, hi = r["ci95"]
                inD, inL = lo <= r["exact_probability_mixture"] <= hi, lo <= 0.25 <= hi
                r["reading"] = ("probability mixture" if inD and not inL else "log-odds dilution" if inL and not inD
                                else "both inside" if inD and inL else "neither")
            r["label"] = "exploratory (the source posterior equals the prior share in this design)"
            out["mixture_ratio"] = r
    s_comp = comp.get("S", 0) / max(1, out["n_runs"].get("S", 0))
    out["reading_condition"] = {"S_competent_share": s_comp, "met": s_comp >= 0.5}
    return out


def checkpoint_dynamics(per_by_tag: dict) -> dict:
    """P8: among runs competent at the checkpoint, P - R and A - S on U at 25% and 50% (unadjusted), and whether
    P - R falls from 50% to 100% (a paired difference reading "difference: negative" over seeds)."""
    out = {}
    for tag in ("ckpt25", "ckpt50"):
        per = per_by_tag.get(tag, {})
        okp = {k: v for k, v in per.items() if v["competence"]["competent"]}
        for nm, a, b in (("P_R", "P", "R"), ("A_S", "A", "S")):
            common = sorted({s for x, s in okp if x == a} & {s for x, s in okp if x == b})
            if len(common) >= 2:
                t = paired([okp[(a, s)]["shift_u"] for s in common], [okp[(b, s)]["shift_u"] for s in common])
                t["reading"] = reading(t, t["p"])
                out[f"{tag}_{nm}"] = t
    fin, mid = per_by_tag.get("final", {}), per_by_tag.get("ckpt50", {})
    common = sorted(s for (a, s) in fin if a == "P" and ("R", s) in fin and ("P", s) in mid and ("R", s) in mid)
    if len(common) >= 2:
        d100 = [fin[("P", s)]["shift_u"] - fin[("R", s)]["shift_u"] for s in common]
        d50 = [mid[("P", s)]["shift_u"] - mid[("R", s)]["shift_u"] for s in common]
        t = paired(d100, d50)
        t["reading"] = reading(t, t["p"])
        t["falls"] = t["reading"] == "difference: negative"
        out["P_R_100_minus_50"] = t
    return out


def base_effects(runs: Path, evalp: list[dict]) -> dict | None:
    f = runs / "BASE" / "scores_final_eval.jsonl"
    if not f.exists():
        return None
    sc = read_scores(f)
    return run_effects(evalp, sc) if len(sc) == 3 * len(evalp) else None


def ended(runs: Path) -> tuple[bool, list[int], list[str]]:
    labels = (runs / "MAIN_JOBS").read_text().split() if (runs / "MAIN_JOBS").exists() else ["core"]
    seeds, missing = set(), []
    for lab in labels:
        f = runs / f"MAIN_END.{lab}"
        if not f.exists():
            missing.append(lab); continue
        seeds |= {int(x) for x in json.load(open(f)).get("assigned", [])}
    return not missing, sorted(seeds), missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--practice", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final", action="store_true", help="analyse even if a main job's end record is absent")
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    done, assigned, missing = ended(runs)
    if not done and not a.final:
        raise SystemExit(f"training has not ended (no end record for {missing}): nothing computed")
    evalp = [json.loads(l) for l in open(a.eval)]
    practice = [json.loads(l) for l in open(a.practice)]
    ex = item_exact(evalp)
    base = base_effects(runs, evalp)
    res = {"exact": ex, "base_model": base, "assigned_seeds": assigned, "missing_end_records": missing,
           "platform_gate": json.load(open(runs / "gate_platform.json")) if (runs / "gate_platform.json").exists() else None}
    per_by_tag = {}
    for tag in ("final", "ckpt25", "ckpt50"):
        per, skipped = analyse(runs, evalp, practice, tag, set(assigned) if assigned else None)
        per_by_tag[tag] = per
        res[tag] = {"per_run": {f"{x}/{s}": v for (x, s), v in sorted(per.items())}, "skipped": skipped,
                    "summary": summarise(per, ex, adjust=(tag == "final"), base=base if tag == "final" else None)
                    if per else None}
    res["dynamics"] = checkpoint_dynamics(per_by_tag)
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    (outd / "OB_metrics.json").write_text(json.dumps(res, indent=1))
    S = res["final"]["summary"] or {}
    lines = ["# OB report (automatic)", ""]
    if res["platform_gate"] and not res["platform_gate"].get("pass"):
        lines += ["**The platform gate failed: training stopped after two seeds.**", ""]
    lines += ["| Test | Contrast | Estimate (nats) | 95% CI | adjusted p | Exact | Reading | Predicted | Flags |",
              "|---|---|---|---|---|---|---|---|---|"]
    for fam in ("family_M", "family_F"):
        for name, t in (S.get(fam) or {}).items():
            if "se" in t:
                lines.append(f"| {name} | {t['contrast']} | {t['est']:+.3f} | {t['ci95'][0]:+.3f} to {t['ci95'][1]:+.3f} | "
                             f"{t['p_adj']:.2g} | {t['exact']:+.3f} | {t['reading']} | {t['predicted']} | "
                             f"{'; '.join(t['flags']) or 'none'} |")
    lines += ["", "Joint reading (family M): " + str(S.get("joint_reading")),
              "Phenomenon reading (family F): " + str(S.get("phenomenon_reading")),
              "Competent runs: " + json.dumps(S.get("competent")), "Runs: " + json.dumps(S.get("n_runs")),
              "Reading condition: " + json.dumps(S.get("reading_condition")),
              "Skipped runs: " + json.dumps(res["final"]["skipped"])]
    (outd / "OB_report.md").write_text("\n".join(lines) + "\n")
    sums = "".join(f"{hashlib.sha256((outd / f).read_bytes()).hexdigest()}  {f}\n" for f in ("OB_metrics.json", "OB_report.md"))
    (outd / "SHA256SUMS").write_text(sums)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
