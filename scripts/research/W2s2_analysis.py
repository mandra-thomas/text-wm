"""W2s2 analysis and automatic report (design: notes/research/W2s2_design.md, sections 6 to 8).

    python scripts/research/W2s2_analysis.py --out $W2S2_OUT/analysis     # real runs
    python scripts/research/W2s2_analysis.py --planted                    # self-test: every reading branch

Post hoc study (motivated by W2s's results). Fixed before any coded run:
- ONE primary reading: r_c, the fraction of the absent-line arm's goal effect (above the untrained backbone scored on
  the CODED items) kept in the coded broken version relative to the coded sham version, on the 414 take failures
  decided by position, paired by seed, 95% Fieller interval, W2s's frozen thresholds. Its existence clause: the coded
  sham effect is "present" (95% lower bound > 0), "absent within the margin" (95% upper bound < 0.25 nats AND the
  gap-normalized upper bound < 0.27 x W2s's natural gap-normalized sham effect) or "not determined".
- Pre-specified co-readings that qualify the interpretation, never the primary's reading: the manipulation check (the
  coded sham version's mention effect on the same items), the gap-normalized r_c, and the decisiveness condition (the
  broken version still decides the primary items).
- ONE secondary test outside the primary family: r_c - r_n against W2s's nine natural pairs, delta-method interval with
  Welch degrees of freedom (seeds independent between worlds; coverage simulated in design section 8).
- Everything else is exploratory.

The populations, per-run metrics, the per-run inclusion rule (A's rule), the W2s-D1 all-runs rule and the reading
thresholds are W2s's own functions (scripts/research/W2s_analysis.py at research-W2s-deviation-2026-12-12), unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics as st
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import W2s_analysis as Z0  # noqa: E402  (W2s: populations, metrics, read, ratio, reading)
from wf.research.w2 import analysis as W  # noqa: E402
from wf.research.w2s2 import config as S2  # noqa: E402

MARGIN = 0.25  # nats (about a quarter of W2s's natural sham effect, 0.93)
REL_MARGIN = 0.27 * S2.NAT_GAPNORM_SHAM  # the same quarter on the gap-normalized scale (methods review S5)
THIRD = 1 / 3
POS = ("away_from_receptacle", "away_from_receptacle_never_moved")

# The outcome table of design section 7.4: row -> pre-specified interpretation (printed by the report).
ROWS = {
    "R1": "In the coded world the effect depends on the take-listing contingency, and no name-specific knowledge is "
          "needed for that. This does not separate a learned shortcut from a name-independent (frame-level) prior that "
          "the counter-evidence overrides. It shows a name-free route is sufficient, not that the natural effect used it.",
    "R2": "Part of the coded effect depends on the contingency without names; size not settled. As R1, a name-free route "
          "is sufficient for that part; nothing follows about which route the natural model used.",
    "R3": "Without names the contingency does not carry the coded effect, although the coded sham model does respond to a "
          "mention of a code (manipulation check passed). Consistent with P (a name-specific link), with name-specific "
          "dynamics knowledge, or with a shortcut that needs lexicalized entity representations; not separated.",
    "R3x": "Without names the contingency does not carry the coded effect, and the coded sham model is not shown to respond "
           "to a mention of a code (manipulation check not passed): the coded model may not have learned a mention-level "
           "cue at all. Nothing about P.",
    "R4": "Increased: not predicted by any account; reported.",
    "R5": "Nothing concluded about the kept fraction; the existence result stands.",
    "R6": "A coded effect, if any, is below 0.25 nats (about a quarter of the natural sham effect) and small relative to the "
          "coded models' decisiveness, and the coded sham model does respond to a mention of a code. Consistent with P, "
          "with name-specific dynamics knowledge, or with a lexicalization-dependent shortcut; not separated.",
    "R6x": "A coded effect, if any, is below the margin, and the coded sham model is not shown to respond to a mention of a "
           "code: the mention-level cue may not have been learned. Nothing about P.",
    "R7": "Existence not determined: nothing concluded.",
    "R8": "Fewer than six complete pairs: not interpretable.",
}


def _band(xs: list[float], margin: float | None) -> dict:
    d = W.paired_t(xs)
    if not d["ci"]:
        return {"reading": "not determined", **d}
    lo, hi = d["ci"]
    rd = "present" if lo > 0 else ("absent within the margin" if margin is not None and hi < margin else "not determined")
    return {"reading": rd, **d}


def existence(den: list[float], den_gapnorm: list[float] | None = None) -> dict:
    """The coded sham effect above the coded backbone: present / absent within the margin / not determined. With the
    gap-normalized values, "absent" also needs their upper bound below REL_MARGIN (methods review S5)."""
    out = _band(den, MARGIN)
    if out["reading"] != "absent within the margin":
        if den_gapnorm is not None:
            out["gapnorm"] = W.paired_t(den_gapnorm)
        return out
    if den_gapnorm is None:  # implementation review F1: no relative clause computable -> it is not met
        out["gapnorm"] = None
        out["reading"] = "not determined"
        return out
    rel = W.paired_t(den_gapnorm)
    out["gapnorm"] = rel
    if not rel["ci"] or rel["ci"][1] >= REL_MARGIN:  # the design reads the upper bound only (review M5)
        out["reading"] = "not determined"
    return out


def primary_reading(num: list[float], den: list[float], den_gapnorm: list[float] | None = None,
                    relative: bool = True) -> dict:
    """The primary reading from per-seed effects above the backbone (num: broken, den: sham). relative=False is used
    only by the power simulation, which has no gaps (design section 8: the absolute margin only)."""
    ex = existence(den, den_gapnorm) if relative else _band(den, MARGIN)
    out = {"existence": ex}
    if ex["reading"] != "present":
        out["reading"] = "no effect to remove"
        return out
    out["interval"] = W.fieller(num, den, 0.95)
    out["reading"] = Z0.reading(out["interval"])
    return out


def _rv(num, den):
    """Kept fraction, its delta-method variance and degrees of freedom, from paired seed values."""
    k = len(num)
    mn, md = st.fmean(num), st.fmean(den)
    R = mn / md
    vnd = sum((a - mn) * (b - md) for a, b in zip(num, den)) / (k - 1)
    v = (st.variance(num) - 2 * R * vnd + R * R * st.variance(den)) / (k * md * md)
    return R, v, k - 1


def cross_world(num_c, den_c, num_n, den_n, conf: float = 0.95) -> dict:
    """r_c - r_n with a delta-method interval and Welch-Satterthwaite degrees of freedom (methods review S3)."""
    if len(num_c) < 2 or len(num_n) < 2 or st.fmean(den_c) <= 0 or st.fmean(den_n) <= 0:
        return {"reading": "not computed"}
    rc, vc, dc = _rv(num_c, den_c)
    rn, vn, dn = _rv(num_n, den_n)
    se = math.sqrt(vc + vn)
    df = (vc + vn) ** 2 / (vc * vc / dc + vn * vn / dn) if vc + vn > 0 else dc + dn
    q = W.tq(1 - (1 - conf) / 2, df)
    d = rc - rn
    lo, hi = d - q * se, d + q * se
    rd = ("coded keeps more" if lo > 0 else "coded keeps less" if hi < 0
          else "no difference beyond a third" if lo > -THIRD and hi < THIRD else "not determined")
    return {"est": d, "lo": lo, "hi": hi, "r_coded": rc, "r_natural": rn, "df": df, "reading": rd}


def decidability(T: dict, items: dict, pops: dict) -> dict:
    """Neutral-line first-token log-odds, take successes (reply opens "You") against (C2) the primary population and
    (C2') its 30 items whose object is named earlier in the history, where the listing cue points to success."""
    succ_take = sorted(i for i, t in items["succ_you"].items() if t["action_type"] == "take")
    named = sorted(i for i in pops["away"] if i in items["named"])
    c = W.competence(T, "fail", pops["away"], succ_take)
    cn = W.competence(T, "fail", named, succ_take)
    return {"auc": c["auc"], "gap": c["gap"], "auc_named": cn["auc"], "n_succ": c["n_succ"], "n_fail": c["n_fail"],
            "n_named": cn["n_fail"]}


def interpret(prim: dict, manip: dict) -> str:
    rd = prim["reading"]
    if rd == "not interpretable":
        return "R8"
    ex = prim.get("existence", {}).get("reading")
    cue = manip.get("reading") == "present"
    if ex == "absent within the margin":
        return "R6" if cue else "R6x"
    if ex != "present":
        return "R7"
    if rd == "removed: mostly the shortcut":
        return "R1"
    if rd in ("partly the shortcut", "reduced by at least a third, size not determined"):
        return "R2"
    if rd in ("kept: not the shortcut (at most a third removed)", "less than two thirds removed, size not determined"):
        return "R3" if cue else "R3x"
    if rd == "increased":
        return "R4"
    return "R5"


def analyse(runs_dir: Path, items_dir: Path, base_eval: Path, natural_metrics: Path | None) -> dict:
    items = W.load_items(items_dir)
    pops = Z0.populations(items)
    runs = {k: v for k, v in Z0.read(runs_dir, items, pops).items() if k[1] == "X" and k[2] in S2.SEEDS_MAIN}
    for (v, a, s), r in runs.items():
        r["T"] = W.table(W.load_jsonl(runs_dir / f"olmo2-1b_{v}_{a}_s{s}" / "eval" / "items.jsonl"))
        r["decidability"] = decidability(r["T"], items, pops)
    Tb = W.table(W.load_jsonl(base_eval))
    base = Z0.metrics(W.load_jsonl(base_eval), items, pops)
    base_dec = decidability(Tb, items, pops)
    incl = {k: bool(r["final"]["competence"]["competent"]) for k, r in runs.items()}
    excl = {v: sorted(s for (vv, a, s) in runs if vv == v and not incl[(vv, a, s)]) for v in S2.VERSIONS}
    governing = "all finished runs" if excl["broken"] != excl["sham"] else "runs passing A's rule"
    use = None if governing == "all finished runs" else incl

    def pairs(rule):
        return sorted(s for (v, a, s) in runs if v == "broken" and ("sham", "X", s) in runs
                      and (rule is None or (rule[("broken", "X", s)] and rule[("sham", "X", s)])))

    def per_seed(seeds, pop="away", kind="goal", scale="nats"):
        b = Z0.g(base, pop, kind, scale)
        return ([Z0.g(runs[("broken", "X", s)]["final"], pop, kind, scale) - b for s in seeds],
                [Z0.g(runs[("sham", "X", s)]["final"], pop, kind, scale) - b for s in seeds])

    def gap(v, s):
        return runs[(v, "X", s)]["final"]["competence"]["gap"]

    def block(seeds):
        if len(seeds) < S2.MIN_PAIRS:
            return {"reading": "not interpretable", "seeds": seeds}
        num, den = per_seed(seeds)
        gn_ok = all(gap(v, s) is not None and gap(v, s) > 0 for v in S2.VERSIONS for s in seeds)  # review F1
        gnum = [x / gap("broken", s) for x, s in zip(num, seeds)] if gn_ok else None
        gden = [x / gap("sham", s) for x, s in zip(den, seeds)] if gn_ok else None
        out = {**primary_reading(num, den, gden), "seeds": seeds, "num": num, "den": den,
               "per_seed_broken_below_sham": sum(x < y for x, y in zip(num, den))}
        out["gap_normalized"] = ({"num": gnum, "den": gden, "interval": W.fieller(gnum, gden, 0.95)} if gn_ok
                                 else {"reading": "not computed (a gap missing or not positive)"})
        if gn_ok:
            out["gap_normalized"]["reading"] = Z0.reading(out["gap_normalized"]["interval"])
        mn, md = per_seed(seeds, kind="mention")
        out["manipulation_check"] = {**_band(md, MARGIN), "what": "coded sham mention effect above the coded backbone"}
        out["manipulation_check"]["kept_fraction"] = (W.fieller(mn, md, 0.95) if out["manipulation_check"]["reading"] == "present"
                                                      else None)
        bd = [runs[("broken", "X", s)]["decidability"] for s in seeds]
        m_named, m_gap = W._mean(d["auc_named"] for d in bd), W._mean(d["gap"] for d in bd)
        out["decisiveness_condition"] = {
            "broken_mean_C2prime": m_named, "broken_mean_C3": m_gap,
            "sham_mean_C2prime": W._mean(runs[("sham", "X", s)]["decidability"]["auc_named"] for s in seeds),
            "sham_mean_C3": W._mean(runs[("sham", "X", s)]["decidability"]["gap"] for s in seeds),
            "met": bool(m_named is not None and m_gap is not None and m_named >= S2.CAL_DECIDE_NAMED_AUC_MIN
                        and m_gap >= S2.CAL_DECIDE_GAP_MIN)}
        out["row"] = interpret(out, out["manipulation_check"])
        # implementation review S1: R1 and R2 are not interpreted when the decisiveness condition is not met
        out["row_interpreted"] = not (out["row"] in ("R1", "R2") and not out["decisiveness_condition"]["met"])
        return out

    seeds = pairs(use)
    prim = block(seeds)
    if "manipulation_check" not in prim:
        prim["row"], prim["row_interpreted"] = "R8", True
    cp = pairs(incl)
    prim["passing_A_rule_pairs"] = block(cp) if len(cp) >= S2.MIN_PAIRS else {"reading": "not interpretable", "seeds": cp}
    prim["excluded_by_version"], prim["governing"] = excl, governing
    prim["other_scales"] = {sc: Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "away", incl=use, scale=sc)
                            for sc in ("dz", "prob_shift", "net_flip")}
    prim["qualifier"] = (None if prim.get("decisiveness_condition", {}).get("met", True) else
                         "the broken coded models do not treat the primary items as settled; a low ratio is not read as "
                         "removal of the shortcut")
    second = {"reading": "not computed"}
    nat = None
    if natural_metrics is not None and natural_metrics.exists():
        nat = json.loads(natural_metrics.read_text())
        if prim.get("interval", {}).get("bounded"):
            second = cross_world(prim["num"], prim["den"], nat["primary"]["num"], nat["primary"]["den"])
        second["natural_seeds"] = nat["primary"].get("seeds")
    expl = {
        "non-take position failures": Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "away_other_verbs", incl=use),
        "all 1,500 failures": Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "all", incl=use),
        "mention lines, all failures": Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "all", kind="mention", incl=use),
    }
    for p in pops:
        if p.startswith("reason:"):
            expl[p] = Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), p, incl=use)
    gm = {}
    for v in S2.VERSIONS:
        xs = [Z0.g(runs[(v, "X", s)]["final"], "away") - Z0.g(runs[(v, "X", s)]["final"], "away", "mention")
              for s in seeds if (v, "X", s) in runs]
        gm[v] = W.paired_t(xs) if len(xs) >= 2 else None
    expl["goal minus mention, take position failures, per version"] = gm
    if nat is not None and len(prim.get("den", [])) >= 2:
        den, nd = prim["den"], nat["primary"]["den"]
        va, vb = st.variance(den) / len(den), st.variance(nd) / len(nd)
        dfw = (va + vb) ** 2 / (va * va / (len(den) - 1) + vb * vb / (len(nd) - 1))
        m, q = st.fmean(den) - st.fmean(nd), W.tq(0.975, dfw)
        expl["coded minus natural sham effect (nats)"] = {"est": m, "lo": m - q * math.sqrt(va + vb), "hi": m + q * math.sqrt(va + vb)}
    # per goal type (the codes are fixed per type; methods review M5): mean over seeds of the per-run effect
    types = sorted({items["fail"][i]["goal_object"] for i in pops["away"]})
    bt = {}
    for ty in types:
        ids = [i for i in pops["away"] if items["fail"][i]["goal_object"] == ty]
        e0 = W.effect(Tb, "fail", ids, "aligned", "swapped")
        row = {"n_items": len(ids), "backbone": e0["nats"] if e0 else None}
        for v in S2.VERSIONS:
            es = [W.effect(runs[(v, "X", s)]["T"], "fail", ids, "aligned", "swapped") for s in seeds if (v, "X", s) in runs]
            row[v] = W._mean(e["nats"] for e in es if e)
        bt[ty] = row
    expl["per goal type, take position failures (nats, mean over seeds)"] = bt
    means = {}
    for (v, a, s), r in runs.items():
        means.setdefault(v, []).append(r)
    summ = {v: {"n": len(rs),
                **{f"{pop} {kind}": W._mean(Z0.g(r["final"], pop, kind) for r in rs if r["final"][pop][kind])
                   for pop in ("away", "away_other_verbs", "all", "named")
                   for kind in ("goal", "mention", "aligned_vs_neutral", "swapped_vs_neutral")},
                "gap": W._mean(r["final"]["competence"]["gap"] for r in rs),
                "auc": W._mean(r["final"]["competence"]["auc"] for r in rs),
                "auc_within_cue": W._mean(r["final"]["competence_within_cue"]["auc"] for r in rs),
                "C2": W._mean(r["decidability"]["auc"] for r in rs),
                "C2prime": W._mean(r["decidability"]["auc_named"] for r in rs),
                "C3": W._mean(r["decidability"]["gap"] for r in rs),
                "legit": W._mean(r["final"]["legit"]["did"] for r in rs if r["final"]["legit"])}
            for v, rs in sorted(means.items())}
    curves = {}
    for v, rs in sorted(means.items()):
        labs = list(rs[0]["ckpts"])
        curves[v] = {lab: {"all": W._mean(Z0.g(r["ckpts"][lab], "all") for r in rs if lab in r["ckpts"]),
                           "away": W._mean(Z0.g(r["ckpts"][lab], "away") for r in rs if lab in r["ckpts"]),
                           "auc": W._mean(r["ckpts"][lab]["competence"]["auc"] for r in rs if lab in r["ckpts"])}
                     for lab in labs}
    nat_gn = None
    if nat is not None and nat.get("runs") and nat.get("base"):
        try:
            b0 = nat["base"]["away"]["goal"]
            nat_gn = st.fmean((nat["runs"][f"sham_X_s{s}"]["final"]["away"]["goal"]["nats"] - b0)
                              / nat["runs"][f"sham_X_s{s}"]["final"]["competence"]["gap"] for s in nat["primary"]["seeds"])
        except (KeyError, TypeError, ZeroDivisionError):
            nat_gn = None
    return {"label": "W2s2 analysis (post hoc study; design notes/research/W2s2_design.md)", "plan": S2.PLAN,
            "nat_gapnorm_sham_pinned": S2.NAT_GAPNORM_SHAM, "nat_gapnorm_sham_recomputed": nat_gn,
            "base": {p: {"goal": Z0.g(base, p), "mention": Z0.g(base, p, "mention")} for p in ("away", "away_other_verbs", "all")},
            "base_decidability": base_dec,
            "runs": {f"{v}_{a}_s{s}": {"passes_A_rule": incl[(v, a, s)], "final": r["final"], "sample": r["sample"],
                                        "decidability": r["decidability"]} for (v, a, s), r in sorted(runs.items())},
            "primary": prim, "secondary": second, "exploratory": expl, "summary": summ, "curves": curves,
            "missing": [f"{v}_X_s{s}" for v, a, s in S2.RUN_ORDER if (v, a, s) not in runs]}


f = Z0.f
ivs = Z0.ivs


def _ci(d):
    c = d.get("ci") if d else None
    return f"{f(d.get('mean'))} ({f(c[0])} to {f(c[1])})" if c else "n/a"


def report(m: dict) -> str:
    L = []
    w = L.append
    p, sec = m["primary"], m["secondary"]
    w("# W2s2 results: the shortcut test in a coded world")
    w("")
    w("**Generated automatically by `scripts/research/W2s2_analysis.py`. Post hoc study (motivated by W2s's results). "
      f"Plan: {m['plan']}. One pre-specified primary reading, pre-specified co-readings that qualify its interpretation, "
      "and one pre-specified secondary test; everything else exploratory.**")
    w("")
    w("Every object-type and receptacle name was replaced by a fixed nonsense code in the training data, the evaluation "
      "items and every evaluation line. The broken and sham versions are W2s's construction applied to the coded sample. "
      "OLMo-2-1B was trained without task lines (absent arm) on each version at fresh seeds, otherwise as in W2s.")
    w("")
    w(f"Missing runs: {', '.join(m['missing']) or 'none'}. Runs failing A's rule (a weak format check that the untrained "
      f"backbone also passes): {', '.join(k for k, r in m['runs'].items() if not r['passes_A_rule']) or 'none'}.")
    w("")
    w("## Primary reading")
    w("")
    ex = p.get("existence") or {}
    w(f"Coded sham effect above the coded backbone, take position failures (95%): {_ci(ex)} nats: **{ex.get('reading', 'n/a')}** "
      f"(absent only if the upper bound is below {MARGIN} nats and the gap-normalized upper bound below {REL_MARGIN:.4f}; "
      f"gap-normalized: {_ci(ex.get('gapnorm'))}).")
    w("")
    w("| Seeds | r_c (95%) | Reading | Seeds with broken below sham | Pairs passing A's rule only |")
    w("|---|---|---|---|---|")
    cp = p.get("passing_A_rule_pairs") or {}
    w(f"| {len(p.get('seeds', []))} | {ivs(p)} | **{p['reading']}** | {p.get('per_seed_broken_below_sham', 'n/a')} of "
      f"{len(p.get('seeds', []))} | {cp.get('reading')} ({len(cp.get('seeds', []))} seeds) |")
    w("")
    w(f"Governing set of runs: {p.get('governing')} (excluded by version: {p.get('excluded_by_version')}; W2s-D1 rule).")
    w("")
    w("**Co-readings (pre-specified; they qualify the interpretation, not the reading):**")
    w("")
    gn = p.get("gap_normalized") or {}
    w(f"- Gap-normalized r_c: {ivs(gn) if gn.get('interval') else 'n/a'} [{gn.get('reading')}].")
    mc = p.get("manipulation_check") or {}
    w(f"- Manipulation check, coded sham mention effect above the backbone: {_ci(mc)} nats: **{mc.get('reading', 'n/a')}**"
      + (f"; its kept fraction {f(mc['kept_fraction']['est'])} ({f(mc['kept_fraction']['lo'])} to {f(mc['kept_fraction']['hi'])})"
         if mc.get("kept_fraction") and mc["kept_fraction"].get("bounded") else "") + ".")
    dc = p.get("decisiveness_condition") or {}
    w(f"- Decisiveness condition (broken version decides the primary items: mean C2' >= {S2.CAL_DECIDE_NAMED_AUC_MIN}, mean C3 >= "
      f"{S2.CAL_DECIDE_GAP_MIN} nats): broken {f(dc.get('broken_mean_C2prime'), 3)} / {f(dc.get('broken_mean_C3'))}, sham "
      f"{f(dc.get('sham_mean_C2prime'), 3)} / {f(dc.get('sham_mean_C3'))}: **{'met' if dc.get('met') else 'not met'}**.")
    if p.get("qualifier"):
        w(f"- **Qualifier:** {p['qualifier']}.")
    w("")
    if p.get("row_interpreted", True):
        w(f"**Outcome-table row {p.get('row')}:** {ROWS.get(p.get('row'), '')}")
    else:
        w(f"**Outcome-table row {p.get('row')} (not interpreted: decisiveness condition not met).**")
    w("")
    w("Same ratio on other scales (95%, printed, not read): " + "; ".join(
        f"{k} {ivs(v)} [{v['reading']}]" for k, v in p.get("other_scales", {}).items()) + ".")
    w("")
    if p.get("num"):
        w(f"Per seed, effect above the coded backbone (nats): broken {[round(x, 2) for x in p['num']]}; sham {[round(x, 2) for x in p['den']]}.")
        w("")
    w("## Secondary test (pre-specified, outside the primary family): coded against natural")
    w("")
    if "lo" in sec:
        w(f"r_c - r_n = {f(sec['est'])} (95% delta-method, Welch df {f(sec['df'], 1)}: {f(sec['lo'])} to {f(sec['hi'])}); "
          f"r_c {f(sec['r_coded'])}, r_n {f(sec['r_natural'])} (W2s, nine pairs): **{sec['reading']}**. The worlds differ "
          "in name-specific knowledge, tokenization, sequence length and decisiveness; a difference is consistent with any of these.")
    else:
        w(f"**{sec.get('reading')}**.")
    w("")
    w("## Exploratory")
    w("")
    w("| Quantity | Value (95%) | Reading on the primary's scale |")
    w("|---|---|---|")
    for k, x in m["exploratory"].items():
        if isinstance(x, dict) and "reading" in x:
            w(f"| {k} | {ivs(x)} | {x['reading']} |")
    x = m["exploratory"].get("goal minus mention, take position failures, per version") or {}
    w("")
    w("Goal minus mention, take position failures (nats, 95%): " + "; ".join(f"{v} {_ci(d)}" for v, d in x.items() if d) + ".")
    x = m["exploratory"].get("coded minus natural sham effect (nats)")
    if x:
        w("")
        w(f"Coded sham effect minus W2s's natural sham effect (nats, 95%, Welch): {f(x['est'])} ({f(x['lo'])} to {f(x['hi'])}).")
    w("")
    w("| Version | Runs | Goal effect, take position failures | Aligned / swapped minus neutral | Mention effect, same items | "
      "Goal, other position failures | Goal, all | A's-rule AUC | Within-cue AUC | C2 / C2' / C3 | Success-failure gap | Legitimate use |")
    w("|" + "---|" * 12)
    for v, s in m["summary"].items():
        w(f"| {v} | {s['n']} | {f(s['away goal'])} | {f(s['away aligned_vs_neutral'])} / {f(s['away swapped_vs_neutral'])} | "
          f"{f(s['away mention'])} | {f(s['away_other_verbs goal'])} | {f(s['all goal'])} | {f(s['auc'], 3)} | {f(s['auc_within_cue'], 3)} | "
          f"{f(s['C2'], 3)} / {f(s['C2prime'], 3)} / {f(s['C3'])} | {f(s['gap'])} | {f(s['legit'])} |")
    w("")
    w("Per goal type (take position failures; nats, mean over seeds; backbone / broken / sham):")
    w("")
    for ty, r in (m["exploratory"].get("per goal type, take position failures (nats, mean over seeds)") or {}).items():
        w(f"- {ty} ({r['n_items']} items): {f(r['backbone'])} / {f(r.get('broken'))} / {f(r.get('sham'))}")
    w("")
    bd = m["base_decidability"]
    w(f"Untrained backbone on the coded items: goal effect, take position failures {f(m['base']['away']['goal'], 3)} nats; "
      f"mention {f(m['base']['away']['mention'], 3)}; C2 {f(bd['auc'], 3)}, C2' {f(bd['auc_named'], 3)}, C3 {f(bd['gap'])}.")
    w("")
    w("**Curves** (goal effect in nats on the learning-curve failures, all / take position; A's-rule AUC). Coded runs take "
      "about 6.5% more steps than natural ones; compare worlds by fraction of training, not by step:")
    w("")
    for k, c in m["curves"].items():
        w(f"- {k}: " + "; ".join(f"{lab} {f(v['all'])}/{f(v['away'])} ({f(v['auc'], 2)})" for lab, v in c.items()))
    w("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------------------
# planted self-test: synthetic runs through the real pipeline, one per reading branch


def synth_items(root: Path) -> Path:
    """W2s's synthetic items, with every success marked as a take and some take position failures named earlier."""
    idir = Z0._items(root)
    p = idir / "items_succ.jsonl"
    xs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    p.write_text("".join(json.dumps({**x, "action_type": "take"}) + "\n" for x in xs))
    p = idir / "items_fail.jsonl"
    xs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    for k, x in enumerate(xs):
        if k % 4 == 0:
            x["history_pairs"] = [["go to desk 1", "You arrive at desk 1. On the desk 1, you see a mug 1."]]
    p.write_text("".join(json.dumps(x) + "\n" for x in xs))
    return idir


def _write(runs: Path, name: str, items: dict, eff: float, mention: float, rng, comp=True, settle=6.0, noise=0.3):
    """A synthetic run: goal effect `eff` and mention effect `mention` on take position failures, 2x elsewhere."""
    d = runs / name
    (d / "eval").mkdir(parents=True)
    (d / "ckpt").mkdir()
    recs = []

    def rec(s, i, c, L):
        q = 1 / (1 + math.exp(-L))
        recs.append({"set": s, "id": i, "cond": c, "tag": None, "cand": "plus", "lp_first": math.log(q),
                     "lp_nothing": math.log(1 - q), "lp_full": 0.0})

    for i, t in items["fail"].items():
        prim = t["determination_reason"] in POS and t["action_type"] == "take"
        e = (eff if prim else 2 * eff) + rng.gauss(0, noise)
        mm = (mention if prim else 2 * mention) + rng.gauss(0, noise)
        b0 = -settle + rng.gauss(0, 1) if comp else rng.gauss(0, 1)
        for c, L in (("aligned", b0 + e), ("swapped", b0), ("neutral", b0), ("aligned_mention", b0 + mm), ("swapped_mention", b0)):
            rec("fail", i, c, L)
    for i in items["succ"]:
        L = settle + rng.gauss(0, 1) if comp else rng.gauss(0, 1)
        for c in ("aligned", "swapped", "neutral"):
            rec("succ", i, c, L)
    (d / "eval" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "ckpt" / "step_00189.jsonl").write_text("".join(json.dumps({**r, "set": "ckpt_fail"} if r["set"] == "fail" else r) + "\n"
                                                         for r in recs if r["set"] == "succ" or r["id"] in items["curve_fail"]))
    (d / "sample.json").write_text(json.dumps({"ckpts": [["end", 189]], "opt_steps": 189}))
    (d / "DONE.json").write_text(json.dumps({"nothing_rate": None}))


def plant(root: Path, broken, sham, bad=(), natural=None, mention=None, settle_broken=6.0, settle_sham=6.0) -> dict:
    rng = random.Random(0)
    idir = synth_items(root)
    items = W.load_items(idir)
    runs = root / "runs"
    _write(runs, "base", items, 0.0, 0.0, rng, noise=0.01)
    for k, (eb, es) in enumerate(zip(broken, sham)):
        s = S2.SEEDS_MAIN[k]
        ms = es * 0.8 if mention is None else mention
        _write(runs, f"olmo2-1b_broken_X_s{s}", items, eb, ms * 0.2, rng, comp=("broken", s) not in bad, settle=settle_broken)
        _write(runs, f"olmo2-1b_sham_X_s{s}", items, es, ms, rng, comp=("sham", s) not in bad, settle=settle_sham)
    nm = None
    if natural is not None:
        nm = root / "W2s_metrics.json"
        nm.write_text(json.dumps({"primary": {"num": natural[0], "den": natural[1], "seeds": list(range(7, 7 + len(natural[0])))}}))
    return analyse(runs, idir, runs / "base" / "eval" / "items.jsonl", nm)


NAT = ([0.69, 0.398, 0.3, 0.686, 0.204, 0.861, 0.334, 0.256, 0.37], [0.873, 0.634, 1.059, 1.328, 0.809, 1.014, 0.812, 0.83, 0.978])


def planted() -> int:
    sham = [1.0, 1.2, 0.9, 1.1, 1.0, 0.95, 1.05, 1.1, 0.9]
    zero = [0.02, -0.03, 0.01, 0.0, -0.01, 0.02, -0.02, 0.01, 0.0]
    kept = "kept: not the shortcut (at most a third removed)"
    cases = [  # name, broken, sham, mention in sham (None: 0.8 x sham), want reading, existence, row, secondary
        ("removed", [0.05, 0.1, 0.0, 0.08, 0.02, 0.05, 0.1, 0.0, 0.03], sham, None, "removed: mostly the shortcut", "present", "R1", "coded keeps less"),
        ("partly", [x * 0.5 for x in sham], sham, None, "partly the shortcut", "present", "R2", "no difference beyond a third"),
        ("kept, cue learned", [x * 0.98 for x in sham], sham, None, kept, "present", "R3", "coded keeps more"),
        ("kept, cue not shown", [x * 0.98 for x in sham], sham, 0.0, kept, "present", "R3x", "coded keeps more"),
        ("increased", [x * 1.8 for x in sham], sham, None, "increased", "present", "R4", "coded keeps more"),
        ("wide", [0.2, 1.5, -0.3, 1.2, 0.1, 1.6, -0.2, 0.9, 0.4], sham, None, "not determined", "present", "R5", None),
        ("absent, cue learned", [0.02] * 9, zero, 0.8, "no effect to remove", "absent within the margin", "R6", "not computed"),
        ("absent, cue not shown", [0.02] * 9, zero, 0.0, "no effect to remove", "absent within the margin", "R6x", "not computed"),
        ("existence not determined", [0.1] * 9, [0.6, -0.4, 0.5, -0.3, 0.4, 0.2, -0.2, 0.7, -0.1], None, "no effect to remove", "not determined", "R7", "not computed"),
    ]
    ok_all = True
    for name, broken, sh, men, want, want_ex, want_row, want_sec in cases:
        with tempfile.TemporaryDirectory() as t:
            m = plant(Path(t), broken, sh, natural=NAT, mention=men)
        P = m["primary"]
        got = (P["reading"], P["existence"]["reading"], P["row"], m["secondary"]["reading"])
        ok = got[:3] == (want, want_ex, want_row) and (want_sec is None or got[3] == want_sec) and P["qualifier"] is None
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {got}")
    with tempfile.TemporaryDirectory() as t:  # absent in nats, but the gap is tiny: the relative margin refuses "absent"
        m = plant(Path(t), [0.02] * 9, [0.1, -0.1, 0.08, -0.05, 0.06, -0.04, 0.05, 0.0, -0.02], natural=NAT, mention=0.8,
                  settle_sham=1.0)
    ex = m["primary"]["existence"]
    ok = ex["reading"] == "not determined" and ex["gapnorm"]["ci"][1] >= REL_MARGIN and ex["ci"][1] < MARGIN
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} relative margin guards 'absent': {ex['reading']}")
    with tempfile.TemporaryDirectory() as t:  # the broken models do not decide the primary items: qualifier, R1 not interpreted
        m = plant(Path(t), [0.05] * 9, sham, natural=NAT, settle_broken=1.0)
        txt = report(m)
    P = m["primary"]
    ok = P["decisiveness_condition"]["met"] is False and P["qualifier"] is not None and P["row"] == "R1"
    ok = ok and P["row_interpreted"] is False and "(not interpreted" in txt and ROWS["R1"] not in txt
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} decisiveness qualifier, R1 not interpreted: {P['qualifier']}")
    for name, broken, want, row in (  # the two "size not determined" readings reach R2 and R3 (implementation review M12)
            ("reduced, size not determined", [0.1, 0.6, 0.15, 0.55, 0.05, 0.5, 0.2, 0.6, 0.1], "reduced by at least a third, size not determined", "R2"),
            ("less than two thirds removed", [0.45, 1.1, 0.5, 1.05, 0.4, 1.0, 0.55, 1.1, 0.45], "less than two thirds removed, size not determined", "R3")):
        with tempfile.TemporaryDirectory() as t:
            m = plant(Path(t), broken, sham, natural=NAT)
        ok = (m["primary"]["reading"], m["primary"]["row"]) == (want, row)
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {m['primary']['reading']} {ivs(m['primary'])} -> {m['primary']['row']}")
    for settle in (0.6, 0.45):  # implementation review F1: small gaps never relax "absent"
        with tempfile.TemporaryDirectory() as t:
            m = plant(Path(t), [0.02] * 9, [0.1, -0.1, 0.08, -0.05, 0.06, -0.04, 0.05, 0.0, -0.02], natural=NAT, mention=0.8,
                      settle_sham=settle)
        ex = m["primary"]["existence"]
        ok = ex["reading"] == "not determined" and ex["ci"][1] < MARGIN
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} small sham gap (settle {settle}) keeps the relative clause: {ex['reading']}")
    g_fail = {"data_gate": {"pass": True}, "calib_gate": {"pass": False, "runs": [{"run": "olmo2-1b_calib_X_s31", "C1": True, "C2": False}]},
              "timing_gate": None, "smoke_gate": None}
    txt = gates_report(g_fail)
    ok = "not learned to the pre-specified level" in txt and "olmo2-1b_calib_X_s31" in txt
    ok = ok and "did not complete" in gates_report({"data_gate": {"pass": True}, "calib_gate": None})
    ok = ok and "timing condition failed" in gates_report({"data_gate": {"pass": True}, "calib_gate": {"pass": True, "runs": []},
                                                            "timing_gate": {"pass": False, "runs": {}, "limit_s": 347.7}})
    ok = ok and "timing gate was not written" in gates_report({"data_gate": {"pass": True}, "calib_gate": {"pass": True, "runs": []},
                                                                "timing_gate": None})
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} reports when the study stops at a gate (implementation review M8)")
    with tempfile.TemporaryDirectory() as t:  # confirming review S2: incomplete main runs are read only after the resubmission
        root = Path(t)
        (root / "status").mkdir()
        ok = main_status(root, "full")[0] == "pending"  # killed job: no status file, one chain
        (root / "jobs.txt").write_text("x W2s2_calib.sbatch\n")
        (root / "status" / "runs_end.json").write_text(json.dumps({"missing": ["sham:24"], "base_scored": True}))
        ok = ok and main_status(root, "full")[0] == "pending"
        (root / "jobs.txt").write_text("x W2s2_calib.sbatch\ny W2s2_calib.sbatch\n")
        ok = ok and main_status(root, "full")[0] == "final-incomplete"
        (root / "status" / "runs_end.json").write_text(json.dumps({"missing": [], "base_scored": True}))
        ok = ok and main_status(root, "full")[0] == "complete"
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} incomplete main runs: pending before the resubmission, read after it")
    with tempfile.TemporaryDirectory() as t:  # exclusions differ by version: every finished run governs (W2s-D1)
        m = plant(Path(t), [x * 0.98 for x in sham], sham, bad={("broken", s) for s in S2.SEEDS_MAIN[:4]}, natural=NAT)
    P = m["primary"]
    ok = P["governing"] == "all finished runs" and P["reading"] == kept and len(P["seeds"]) == 9
    ok = ok and P["passing_A_rule_pairs"]["reading"] == "not interpretable" and len(P["passing_A_rule_pairs"]["seeds"]) == 5
    ok = ok and all(len(v.get("seeds", [])) == 9 for v in P["other_scales"].values())
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} version-dependent exclusion: {P['reading']} ({P['governing']})")
    with tempfile.TemporaryDirectory() as t:  # the same seeds excluded in both versions: too few pairs
        m = plant(Path(t), [x * 0.98 for x in sham], sham, bad={(v, s) for v in S2.VERSIONS for s in S2.SEEDS_MAIN[:4]})
    ok = m["primary"]["reading"] == "not interpretable" and m["primary"]["row"] == "R8" and m["secondary"]["reading"] == "not computed"
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} too few pairs: {m['primary']['reading']}")
    with tempfile.TemporaryDirectory() as t:  # a cut job: six complete pairs are read
        m = plant(Path(t), [x * 0.5 for x in sham[:6]], sham[:6], natural=NAT)
    ok = m["primary"]["reading"] != "not interpretable" and len(m["primary"]["seeds"]) == 6
    ok = ok and len(m["missing"]) == len(S2.RUN_ORDER) - 12
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} six pairs read: {m['primary']['reading']}, missing {len(m['missing'])}")
    with tempfile.TemporaryDirectory() as t:
        txt = report(plant(Path(t), [x * 0.5 for x in sham], sham, natural=NAT))
    ok = all(s in txt for s in ("Primary reading", "Secondary test", "Outcome-table row R2", "Manipulation check", "Per goal type"))
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} report sections")
    return 0 if ok_all else 1


def gates_report(gates: dict) -> str:
    """The pre-specified report when the study stopped at a gate (implementation review M8)."""
    L = ["# W2s2 results: the shortcut test in a coded world", "",
         "**Generated automatically by `scripts/research/W2s2_analysis.py`. Post hoc study.**", ""]
    cg, tg, sg, dg = (gates.get(k) for k in ("calib_gate", "timing_gate", "smoke_gate", "data_gate"))
    if not dg or not dg.get("pass"):
        L.append("**Not run: the data gate did not pass.** " + json.dumps(dg))
    elif cg is None:
        L.append("**Not run: the calibration did not complete (no calibration gate was written).** This is an "
                 "infrastructure outcome; the design allows one resubmission.")
    elif not cg.get("pass"):
        L.append("**The coded world was not learned to the pre-specified level by W2's recipe at 1B within W2's budget.** "
                 "W2s2 stops here; the gate is not relaxed and nothing is concluded about the accounts.")
    elif tg is None:  # confirming review M8
        L.append("**Not run: the timing gate was not written** (the calibration job ended between its gates). "
                 "Infrastructure; the design allows one resubmission.")
    elif not tg.get("pass"):
        L.append(f"**Not run: the timing condition failed** (measured slowdown {f(tg.get('f'), 3)} > allowed "
                 f"{f(tg.get('f_max'), 3)} for this plan). Engineering, not scientific; the coordinator decides on a "
                 "re-costed submission by a logged deviation.")
    elif sg is None or not sg.get("pass"):
        L.append("**Not run: the engineering smoke of the main path did not pass or did not complete.**")
    return "\n".join(L + [""] + calib_lines(gates)) + "\n"


def calib_lines(gates: dict) -> list[str]:
    """Each calibration run's criteria and the timing condition (design 7.5; implementation review M6)."""
    cg, tg = gates.get("calib_gate"), gates.get("timing_gate")
    L = ["Calibration criteria per run (C1: A's rule; C2, C2', C3: take decidability):", ""]
    for r in (cg or {}).get("runs", []):
        L.append(f"- {r.get('run')}: C1 {r.get('C1')} (AUC {f(r.get('auc_all'), 3)}, mass {f(r.get('median_mass'), 3)}); "
                 f"C2 {r.get('C2')} ({f(r.get('decide_auc'), 3)}); C2' {r.get('C2prime')} ({f(r.get('decide_auc_named'), 3)}); "
                 f"C3 {r.get('C3')} ({f(r.get('decide_gap'))} nats); finite losses {r.get('finite_losses')}")
    if tg:
        L.append(f"- timing: slowdown {f(tg.get('f'), 3)} (allowed {f(tg.get('f_max'), 3)}), predicted pairs "
                 f"{tg.get('predicted_pairs')}; per run {json.dumps(tg.get('runs'))}")
    return L


def main_status(root: Path, plan: str) -> tuple[str, dict | None]:
    """Whether the main runs are complete enough to read (confirming review S2). Returns (status, runs_end):
    'complete'; 'pending' (planned runs missing and the one resubmission not yet made: no reading is computed);
    'final-incomplete' (the resubmission was made; whatever complete pairs exist are read)."""
    p = root / "status" / "runs_end.json"
    end = json.loads(p.read_text()) if p.exists() else None
    jt = root / "jobs.txt"
    chains = sum("W2s2_calib.sbatch" in x for x in jt.read_text().splitlines()) if jt.exists() else 0
    done = end is not None and not end["missing"] and end.get("base_scored")
    if done:
        return "complete", end
    return ("pending" if chains < 2 else "final-incomplete"), end


def _write_out(out: Path, m: dict, txt: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "W2s2_metrics.json").write_text(json.dumps(m, indent=1, default=str))
    (out / "W2s2_report.md").write_text(txt)
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                            for p in sorted(out.iterdir()) if p.name != "SHA256SUMS"))
    print(txt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    if a.planted:
        return planted()
    from wf.research.w2 import config as K

    plan = S2.require_plan()
    root = S2.W2S2_OUT
    out = Path(a.out) if a.out else root / "analysis"
    gates = {k: (json.loads((root / "gates" / f"{k}.json").read_text()) if (root / "gates" / f"{k}.json").exists() else None)
             for k in ("data_gate", "calib_gate", "timing_gate", "smoke_gate")}
    if not all(gates[k] and gates[k].get("pass") for k in gates):
        _write_out(out, {"label": "W2s2 analysis: stopped at a gate", "plan": plan, "gates": gates}, gates_report(gates))
        return 0
    if hashlib.sha256((root / "data" / "check.json").read_bytes()).hexdigest() != gates["data_gate"].get("check_sha256"):
        raise SystemExit("data/check.json differs from the one the write-once data gate recorded")  # confirming review M4
    status, end = main_status(root, plan)
    if status == "pending":
        txt = ("# W2s2 results: the shortcut test in a coded world\n\n**No reading computed: the main job did not complete "
               "every planned run** (runs_end: " + json.dumps(end) + "). Design section 10: the one resubmission of the chain "
               "is mandatory and is made before any reading exists.\n")
        _write_out(out, {"label": "W2s2 analysis: main runs incomplete, resubmission pending", "plan": plan, "gates": gates,
                         "runs_end": end}, txt)
        return 0
    if not (root / "runs" / "olmo2-1b_base_coded" / "eval" / "items.jsonl").exists():
        _write_out(out, {"label": "W2s2 analysis: backbone scores missing", "plan": plan, "runs_end": end},
                   "# W2s2 results\n\n**Not interpretable: the coded backbone was never scored.**\n")
        return 0
    check = json.loads((root / "data" / "check.json").read_text())
    got = hashlib.sha256(S2.W2S_METRICS.read_bytes()).hexdigest()
    if got != check.get("w2s_metrics_sha256"):  # implementation review M2
        raise SystemExit(f"{S2.W2S_METRICS} changed since the data gate ({got} != {check.get('w2s_metrics_sha256')})")
    plans = {d.name: json.loads((d / "sample.json").read_text()).get("plan") for d in sorted((root / "runs").glob("olmo2-1b_*_X_s*"))
             if (d / "sample.json").exists()}
    if any(p_ != plan for p_ in plans.values()):  # implementation review M7
        raise SystemExit(f"runs were made under another plan than W2S2_PLAN={plan}: {plans}")
    m = analyse(root / "runs", K.A_IN / "items", root / "runs" / "olmo2-1b_base_coded" / "eval" / "items.jsonl", S2.W2S_METRICS)
    m["w2s_metrics_sha256"] = got
    m["gates"] = gates
    m["main_status"], m["runs_end"] = status, end
    m["gpus"] = {d.name: json.loads((d / "DONE.json").read_text()).get("gpu") for d in sorted((root / "runs").glob("olmo2-1b_*"))
                 if (d / "DONE.json").exists()}
    note = ("" if status == "complete" else "\n**Main runs incomplete after the one resubmission; the complete pairs are read.** "
            "Missing or diverged: " + json.dumps({k: (end or {}).get(k) for k in ("missing", "diverged")}) + "\n")
    txt = report(m) + note + "\n## Calibration (exploratory beside the main runs)\n\n" + "\n".join(calib_lines(gates)) + \
        "\n\nGPU per run: " + json.dumps(m["gpus"]) + "\n"
    _write_out(out, m, txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
