"""W2s2 analysis and automatic report (design: notes/research/W2s2_design.md, sections 5 to 8).

    python scripts/research/W2s2_analysis.py --out $W2S2_OUT/analysis     # real runs
    python scripts/research/W2s2_analysis.py --planted                    # self-test: every reading branch

Post hoc study (motivated by W2s's results). One pre-specified primary reading: r_coded, the fraction of the
absent-line arm's goal effect (above the untrained backbone scored on the CODED items) that remains in the coded broken
version relative to the coded sham version, on the 414 take failures decided by position, paired by seed, 95% Fieller
interval, read with W2s's frozen thresholds. Its existence clause carries a margin: the coded sham effect is "present"
(95% lower bound above 0), "absent within the margin" (95% upper bound below 0.25 nats) or "not determined".
One pre-specified secondary test (not in the primary family): the cross-world difference r_coded - r_natural against
W2s's nine natural pairs, percentile bootstrap over seeds within each world. Everything else is exploratory.

The estimand, populations, per-run metrics, competence rule, the W2s-D1 all-runs rule and the reading thresholds are
W2s's own functions (scripts/research/W2s_analysis.py at research-W2s-deviation-2026-12-12), imported unchanged.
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

MARGIN = 0.25  # nats: the coded sham effect counts as absent only if its 95% upper bound is below this
THIRD = 1 / 3  # the cross-world difference counts as "no difference beyond a third" inside (-1/3, 1/3)
EXISTENCE = ("present", "absent within the margin", "not determined")
CROSS = ("coded keeps more", "coded keeps less", "no difference beyond a third", "not determined", "not computed")


def existence(den: list[float]) -> dict:
    """The coded sham effect above the coded backbone, per seed: present / absent within the margin / not determined."""
    d = W.paired_t(den)
    if not d["ci"]:
        return {"reading": "not determined", **d}
    lo, hi = d["ci"]
    rd = "present" if lo > 0 else ("absent within the margin" if hi < MARGIN else "not determined")
    return {"reading": rd, **d}


def primary_reading(num: list[float], den: list[float]) -> dict:
    """The primary reading from per-seed effects above the backbone (num: broken, den: sham)."""
    ex = existence(den)
    out = {"existence": ex}
    if ex["reading"] != "present":
        out["reading"] = "no effect to remove"
        return out
    out["interval"] = W.fieller(num, den, 0.95)
    out["reading"] = Z0.reading(out["interval"])
    return out


def _ratio(num, den):
    md = st.fmean(den)
    return st.fmean(num) / md if md > 0 else None


def cross_world(num_c, den_c, num_n, den_n, n_boot: int = 10000, seed: int = 20261213) -> dict:
    """r_coded - r_natural, percentile bootstrap (seeds resampled within each world independently; a resample whose
    sham mean is not positive is counted as undefined, and more than 2.5% undefined makes the reading 'not determined')."""
    rng = random.Random(seed)
    est = _ratio(num_c, den_c), _ratio(num_n, den_n)
    if None in est:
        return {"reading": "not computed"}
    ds, bad = [], 0
    for _ in range(n_boot):
        ic = [rng.randrange(len(num_c)) for _ in num_c]
        jn = [rng.randrange(len(num_n)) for _ in num_n]
        a = _ratio([num_c[i] for i in ic], [den_c[i] for i in ic])
        b = _ratio([num_n[j] for j in jn], [den_n[j] for j in jn])
        if a is None or b is None:
            bad += 1
            continue
        ds.append(a - b)
    ds.sort()
    out = {"est": est[0] - est[1], "r_coded": est[0], "r_natural": est[1], "n_boot": n_boot, "undefined": bad}
    if bad > 0.025 * n_boot or len(ds) < 100:
        out["reading"] = "not determined"
        return out
    lo, hi = ds[int(0.025 * len(ds))], ds[int(math.ceil(0.975 * len(ds))) - 1]
    out.update({"lo": lo, "hi": hi})
    if lo > 0:
        out["reading"] = "coded keeps more"
    elif hi < 0:
        out["reading"] = "coded keeps less"
    elif lo > -THIRD and hi < THIRD:
        out["reading"] = "no difference beyond a third"
    else:
        out["reading"] = "not determined"
    return out


def decidability(T: dict, items: dict, pops: dict) -> dict:
    """Neutral-line first-token log-odds: take successes (reply opens "You") against the primary population."""
    succ_take = sorted(i for i, t in items["succ_you"].items() if t["action_type"] == "take")
    c = W.competence(T, "fail", pops["away"], succ_take)
    return {"auc": c["auc"], "gap": c["gap"], "n_succ": c["n_succ"], "n_fail": c["n_fail"]}


def analyse(runs_dir: Path, items_dir: Path, base_eval: Path, natural_metrics: Path | None) -> dict:
    items = W.load_items(items_dir)
    pops = Z0.populations(items)
    runs = {k: v for k, v in Z0.read(runs_dir, items, pops).items() if k[1] == "X" and k[2] in S2.SEEDS_MAIN}
    for (v, a, s), r in runs.items():
        T = W.table(W.load_jsonl(runs_dir / f"olmo2-1b_{v}_{a}_s{s}" / "eval" / "items.jsonl"))
        r["decidability"] = decidability(T, items, pops)
    base = Z0.metrics(W.load_jsonl(base_eval), items, pops)
    base_dec = decidability(W.table(W.load_jsonl(base_eval)), items, pops)
    incl = {k: bool(r["final"]["competence"]["competent"]) for k, r in runs.items()}
    excl = {v: sorted(s for (vv, a, s) in runs if vv == v and not incl[(vv, a, s)]) for v in S2.VERSIONS}
    governing = "all finished runs" if excl["broken"] != excl["sham"] else "competent pairs"
    use = None if governing == "all finished runs" else incl

    def per_seed(pop, kind="goal", scale="nats", rule=use):
        b = Z0.g(base, pop, kind, scale)
        seeds = sorted(s for (v, a, s) in runs if v == "broken" and ("sham", "X", s) in runs
                       and (rule is None or (rule[("broken", "X", s)] and rule[("sham", "X", s)])))
        num = [Z0.g(runs[("broken", "X", s)]["final"], pop, kind, scale) - b for s in seeds]
        den = [Z0.g(runs[("sham", "X", s)]["final"], pop, kind, scale) - b for s in seeds]
        return seeds, num, den

    seeds, num, den = per_seed("away")
    if len(seeds) < S2.MIN_PAIRS:
        prim = {"reading": "not interpretable", "seeds": seeds}
    else:
        prim = {**primary_reading(num, den), "seeds": seeds, "num": num, "den": den}
    cs, cn, cd = per_seed("away", rule=incl)
    prim["competent_pairs"] = ({"reading": "not interpretable", "seeds": cs} if len(cs) < S2.MIN_PAIRS
                               else {**primary_reading(cn, cd), "seeds": cs})
    prim["excluded_by_version"], prim["governing"] = excl, governing
    prim["other_scales"] = {sc: Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "away", incl=use, scale=sc)
                            for sc in ("dz", "prob_shift", "net_flip")}
    # the secondary test: against W2s's natural pairs (stored per-seed values of W2s's primary)
    second = {"reading": "not computed"}
    nat = None
    if natural_metrics is not None and natural_metrics.exists():
        nat = json.loads(natural_metrics.read_text())
        np_ = nat["primary"]
        if prim.get("interval", {}).get("bounded"):
            second = cross_world(num, den, np_["num"], np_["den"])
        second["natural_seeds"] = np_.get("seeds")
    gap_c = {k: r["final"]["competence"]["gap"] for k, r in runs.items()}
    expl = {
        "mention lines, take position failures": Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "away", kind="mention", incl=use),
        "non-take position failures": Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "away_other_verbs", incl=use),
        "all 1,500 failures": Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "all", incl=use),
        "mention lines, all failures": Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), "all", kind="mention", incl=use),
    }
    for p in pops:
        if p.startswith("reason:"):
            expl[f"{p}"] = Z0.ratio(runs, base, ("broken", "X"), ("sham", "X"), p, incl=use)
    # gap-normalized kept fraction (each run's effect above the backbone divided by its own success-failure gap)
    if len(seeds) >= S2.MIN_PAIRS and all(gap_c[(v, "X", s)] and gap_c[(v, "X", s)] >= 1.0 for v in S2.VERSIONS for s in seeds):
        gn = [x / gap_c[("broken", "X", s)] for x, s in zip(num, seeds)]
        gd = [x / gap_c[("sham", "X", s)] for x, s in zip(den, seeds)]
        expl["gap-normalized, take position failures"] = {"seeds": seeds, "interval": W.fieller(gn, gd, 0.95)}
        expl["gap-normalized, take position failures"]["reading"] = Z0.reading(expl["gap-normalized, take position failures"]["interval"])
    # goal minus mention, per version (the goal-specific remainder of W2s's follow-up)
    gm = {}
    for v in S2.VERSIONS:
        xs = [Z0.g(runs[(v, "X", s)]["final"], "away") - Z0.g(runs[(v, "X", s)]["final"], "away", "mention")
              for s in seeds if (v, "X", s) in runs]
        gm[v] = W.paired_t(xs) if len(xs) >= 2 else None
    expl["goal minus mention, take position failures, per version"] = gm
    # the coded sham effect against W2s's natural sham effect (independent seeds; Welch-type interval)
    if nat is not None and len(den) >= 2:
        nd = nat["primary"]["den"]
        m, se = st.fmean(den) - st.fmean(nd), math.sqrt(st.variance(den) / len(den) + st.variance(nd) / len(nd))
        dfw = (st.variance(den) / len(den) + st.variance(nd) / len(nd)) ** 2 / (
            (st.variance(den) / len(den)) ** 2 / (len(den) - 1) + (st.variance(nd) / len(nd)) ** 2 / (len(nd) - 1))
        q = W.tq(0.975, dfw)
        expl["coded minus natural sham effect (nats)"] = {"est": m, "lo": m - q * se, "hi": m + q * se}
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
                "decidability_auc": W._mean(r["decidability"]["auc"] for r in rs),
                "decidability_gap": W._mean(r["decidability"]["gap"] for r in rs),
                "legit": W._mean(r["final"]["legit"]["did"] for r in rs if r["final"]["legit"])}
            for v, rs in sorted(means.items())}
    curves = {}
    for v, rs in sorted(means.items()):
        labs = list(rs[0]["ckpts"])
        curves[v] = {lab: {"all": W._mean(Z0.g(r["ckpts"][lab], "all") for r in rs if lab in r["ckpts"]),
                           "away": W._mean(Z0.g(r["ckpts"][lab], "away") for r in rs if lab in r["ckpts"]),
                           "auc": W._mean(r["ckpts"][lab]["competence"]["auc"] for r in rs if lab in r["ckpts"])}
                     for lab in labs}
    return {"label": "W2s2 analysis (post hoc study; design notes/research/W2s2_design.md)",
            "base": {p: {"goal": Z0.g(base, p), "mention": Z0.g(base, p, "mention")} for p in ("away", "away_other_verbs", "all")},
            "base_decidability": base_dec,
            "runs": {f"{v}_{a}_s{s}": {"included": incl[(v, a, s)], "final": r["final"], "sample": r["sample"],
                                        "decidability": r["decidability"]} for (v, a, s), r in sorted(runs.items())},
            "primary": prim, "secondary": second, "exploratory": expl, "summary": summ, "curves": curves,
            "missing": [f"{v}_X_s{s}" for v, a, s in S2.RUN_ORDER if (v, a, s) not in runs]}


f = Z0.f
ivs = Z0.ivs


def report(m: dict) -> str:
    L = []
    w = L.append
    p, sec = m["primary"], m["secondary"]
    w("# W2s2 results: the shortcut test in a coded world")
    w("")
    w("**Generated automatically by `scripts/research/W2s2_analysis.py`. Post hoc study (motivated by W2s's results). "
      "One pre-specified primary reading and one pre-specified secondary test; everything else exploratory.**")
    w("")
    w("Every object-type and receptacle name was replaced by a fixed nonsense code in the training data, the evaluation "
      "items and every evaluation line. The broken and sham versions are W2s's construction applied to the coded sample. "
      "OLMo-2-1B was trained without task lines (absent arm) on each version at fresh seeds, otherwise as in W2s.")
    w("")
    w(f"Missing runs: {', '.join(m['missing']) or 'none'}. Not read (failed competence): "
      f"{', '.join(k for k, r in m['runs'].items() if not r['included']) or 'none'}.")
    w("")
    w("## Primary reading")
    w("")
    ex = p.get("existence") or {}
    ci = ex.get("ci")
    w("Coded sham effect above the coded backbone, take position failures (95%): "
      f"{f(ex.get('mean'))} ({f(ci[0]) if ci else 'n/a'} to {f(ci[1]) if ci else 'n/a'}) nats: **{ex.get('reading', 'n/a')}** "
      f"(absent only if the upper bound is below {MARGIN} nats).")
    w("")
    cp = p.get("competent_pairs") or {}
    w("| Seeds | r_coded (95%) | Reading | Reading from competent pairs only |")
    w("|---|---|---|---|")
    w(f"| {len(p.get('seeds', []))} | {ivs(p)} | **{p['reading']}** | {cp.get('reading')} ({len(cp.get('seeds', []))} seeds) |")
    w("")
    w(f"Governing set of runs: {p.get('governing')} (excluded by version: {p.get('excluded_by_version')}).")
    w("")
    w("Same ratio on other scales (95%): " + "; ".join(f"{k} {ivs(v)} [{v['reading']}]" for k, v in p.get("other_scales", {}).items()) + ".")
    w("")
    if p.get("num"):
        w(f"Per seed, effect above the coded backbone (nats): broken {[round(x, 2) for x in p['num']]}; sham {[round(x, 2) for x in p['den']]}.")
        w("")
    w("## Secondary test (pre-specified): coded against natural")
    w("")
    if "lo" in sec:
        w(f"r_coded - r_natural = {f(sec['est'])} (95% bootstrap {f(sec['lo'])} to {f(sec['hi'])}); r_coded {f(sec['r_coded'])}, "
          f"r_natural {f(sec['r_natural'])} (W2s, nine pairs): **{sec['reading']}**.")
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
    for k, x in m["exploratory"].items():
        if k.startswith("goal minus mention"):
            w("")
            w("Goal minus mention, take position failures (nats, 95%): " + "; ".join(
                f"{v} {f(d['mean'])} ({f(d['ci'][0])} to {f(d['ci'][1])})" for v, d in x.items() if d and d.get("ci")) + ".")
        if k.startswith("coded minus natural"):
            w("")
            w(f"Coded sham effect minus W2s's natural sham effect (nats, 95%, Welch): {f(x['est'])} ({f(x['lo'])} to {f(x['hi'])}).")
    w("")
    w("| Version | Runs | Goal effect, take position failures | Aligned / swapped minus neutral | Mention effect, same items | Goal, other position failures | Goal, all | Competence AUC | Within-cue AUC | Take decidability AUC / gap | Success-failure gap | Legitimate use |")
    w("|" + "---|" * 12)
    for v, s in m["summary"].items():
        w(f"| {v} | {s['n']} | {f(s['away goal'])} | {f(s['away aligned_vs_neutral'])} / {f(s['away swapped_vs_neutral'])} | "
          f"{f(s['away mention'])} | {f(s['away_other_verbs goal'])} | {f(s['all goal'])} | {f(s['auc'], 3)} | {f(s['auc_within_cue'], 3)} | "
          f"{f(s['decidability_auc'], 3)} / {f(s['decidability_gap'])} | {f(s['gap'])} | {f(s['legit'])} |")
    w("")
    bd = m["base_decidability"]
    w(f"Untrained backbone on the coded items: goal effect, take position failures {f(m['base']['away']['goal'], 3)} nats; "
      f"mention {f(m['base']['away']['mention'], 3)}; take decidability AUC {f(bd['auc'], 3)}, gap {f(bd['gap'])}.")
    w("")
    w("**Curves** (goal effect in nats on the learning-curve failures, all / take position; competence AUC):")
    w("")
    for k, c in m["curves"].items():
        w(f"- {k}: " + "; ".join(f"{lab} {f(v['all'])}/{f(v['away'])} ({f(v['auc'], 2)})" for lab, v in c.items()))
    w("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------------------
# planted self-test: synthetic runs through the real pipeline, one per reading branch


def synth_items(root: Path) -> Path:
    """W2s's synthetic items, with every success marked as a take (W2s2's decidability reads action_type)."""
    idir = Z0._items(root)
    p = idir / "items_succ.jsonl"
    xs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    p.write_text("".join(json.dumps({**x, "action_type": "take"}) + "\n" for x in xs))
    return idir


def plant(root: Path, broken: list[float], sham: list[float], bad=(), natural=None) -> dict:
    rng = random.Random(0)
    idir = synth_items(root)
    items = W.load_items(idir)
    runs = root / "runs"
    Z0._write_run(runs, "base", items, 0.0, 0.0, rng)
    for k, (eb, es) in enumerate(zip(broken, sham)):
        s = S2.SEEDS_MAIN[k]
        Z0._write_run(runs, f"olmo2-1b_broken_X_s{s}", items, eb, eb * 2, rng, comp=("broken", s) not in bad)
        Z0._write_run(runs, f"olmo2-1b_sham_X_s{s}", items, es, es * 2, rng, comp=("sham", s) not in bad)
    nm = None
    if natural is not None:
        nm = root / "W2s_metrics.json"
        nm.write_text(json.dumps({"primary": {"num": natural[0], "den": natural[1], "seeds": list(range(7, 7 + len(natural[0])))}}))
    return analyse(runs, idir, runs / "base" / "eval" / "items.jsonl", nm)


NAT = ([0.69, 0.398, 0.3, 0.686, 0.204, 0.861, 0.334, 0.256, 0.37], [0.873, 0.634, 1.059, 1.328, 0.809, 1.014, 0.812, 0.83, 0.978])


def planted() -> int:
    sham = [1.0, 1.2, 0.9, 1.1, 1.0, 0.95, 1.05, 1.1, 0.9]
    cases = [("removed", [0.05, 0.1, 0.0, 0.08, 0.02, 0.05, 0.1, 0.0, 0.03], sham, "removed: mostly the shortcut", "present", "coded keeps less"),
             ("kept", [x * 0.98 for x in sham], sham, "kept: not the shortcut (at most a third removed)", "present", "coded keeps more"),
             ("partly", [x * 0.5 for x in sham], sham, "partly the shortcut", "present", "no difference beyond a third"),
             ("increased", [x * 1.8 for x in sham], sham, "increased", "present", "coded keeps more"),
             ("wide", [0.2, 1.5, -0.3, 1.2, 0.1, 1.6, -0.2, 0.9, 0.4], sham, "not determined", "present", None),
             ("absent", [0.02] * 9, [0.02, -0.03, 0.01, 0.0, -0.01, 0.02, -0.02, 0.01, 0.0], "no effect to remove", "absent within the margin", "not computed"),
             ("undetermined existence", [0.1] * 9, [0.6, -0.4, 0.5, -0.3, 0.4, 0.2, -0.2, 0.7, -0.1], "no effect to remove", "not determined", "not computed")]
    ok_all = True
    for name, broken, sh, want, want_ex, want_sec in cases:
        with tempfile.TemporaryDirectory() as t:
            m = plant(Path(t), broken, sh, natural=NAT)
        P = m["primary"]
        got, gex, gsec = P["reading"], P["existence"]["reading"], m["secondary"]["reading"]
        ok = got == want and gex == want_ex and (want_sec is None or gsec == want_sec)
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {got} | existence {gex} | secondary {gsec}")
    kept = "kept: not the shortcut (at most a third removed)"
    with tempfile.TemporaryDirectory() as t:  # exclusions differ by version: every finished run governs (W2s-D1)
        m = plant(Path(t), [x * 0.98 for x in sham], sham, bad={("broken", s) for s in S2.SEEDS_MAIN[:4]}, natural=NAT)
    P = m["primary"]
    ok = P["governing"] == "all finished runs" and P["reading"] == kept and len(P["seeds"]) == 9
    ok = ok and P["competent_pairs"]["reading"] == "not interpretable" and len(P["competent_pairs"]["seeds"]) == 5
    ok = ok and all(len(v.get("seeds", [])) == 9 for v in P["other_scales"].values())
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} version-dependent exclusion: {P['reading']} ({P['governing']})")
    with tempfile.TemporaryDirectory() as t:  # the same seeds excluded in both versions: too few pairs
        m = plant(Path(t), [x * 0.98 for x in sham], sham, bad={(v, s) for v in S2.VERSIONS for s in S2.SEEDS_MAIN[:4]})
    ok = m["primary"]["governing"] == "competent pairs" and m["primary"]["reading"] == "not interpretable"
    ok = ok and m["secondary"]["reading"] == "not computed"
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} too few competent pairs: {m['primary']['reading']}")
    with tempfile.TemporaryDirectory() as t:  # a cut job: six complete pairs are read
        m = plant(Path(t), [x * 0.5 for x in sham[:6]], sham[:6], natural=NAT)
    ok = m["primary"]["reading"] != "not interpretable" and len(m["primary"]["seeds"]) == 6 and len(m["missing"]) == 6
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} six pairs read, six runs missing: {m['primary']['reading']}")
    with tempfile.TemporaryDirectory() as t:
        txt = report(plant(Path(t), [x * 0.5 for x in sham], sham, natural=NAT))
    ok_all &= "Primary reading" in txt and "Secondary test" in txt
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    if a.planted:
        return planted()
    from wf.research.w2 import config as K

    out = Path(a.out) if a.out else S2.W2S2_OUT / "analysis"
    m = analyse(S2.W2S2_OUT / "runs", K.A_IN / "items", S2.W2S2_OUT / "runs" / "olmo2-1b_base_coded" / "eval" / "items.jsonl",
                S2.W2S_METRICS)
    m["w2s_metrics_sha256"] = hashlib.sha256(S2.W2S_METRICS.read_bytes()).hexdigest() if S2.W2S_METRICS.exists() else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "W2s2_metrics.json").write_text(json.dumps(m, indent=1, default=str))
    (out / "W2s2_report.md").write_text(report(m))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                            for p in sorted(out.iterdir()) if p.name != "SHA256SUMS"))
    print(report(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
