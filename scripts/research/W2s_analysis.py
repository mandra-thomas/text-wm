"""W2s analysis and automatic report (design: notes/research/W2s_shortcut_design.md, sections 5 to 7).

    python scripts/research/W2s_analysis.py --out $W2S_OUT/analysis     # real runs
    python scripts/research/W2s_analysis.py --planted                   # self-test on synthetic runs (every reading)

Primary (post hoc study, one pre-specified primary): r, the fraction of the absent-line arm's goal effect that remains
when the shortcut is broken, on the failures decided by the agent's position (away_from_receptacle), paired by seed:
r = mean_s(E_broken,s - b) / mean_s(E_sham,s - b), 95% Fieller interval, seed as the unit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.w2 import analysis as W  # noqa: E402
from wf.research.w2s import config as S  # noqa: E402

READINGS = ("removed: mostly the shortcut", "partly the shortcut", "reduced by at least a third, size not determined",
            "kept: not the shortcut (at most a third removed)", "less than two thirds removed, size not determined", "increased",
            "not determined", "no effect to remove", "not interpretable")


def reading(iv: dict) -> str:
    if not iv.get("bounded"):
        return "not determined"
    lo, hi = iv["lo"], iv["hi"]
    if hi < S.LOW:
        return "removed: mostly the shortcut"
    if lo > 4 / 3:
        return "increased"
    if lo > S.HIGH:
        return "kept: not the shortcut (at most a third removed)"
    if lo >= S.LOW and hi <= S.HIGH:
        return "partly the shortcut"
    if hi <= S.HIGH:
        return "reduced by at least a third, size not determined"
    if lo >= S.LOW:
        return "less than two thirds removed, size not determined"
    return "not determined"


def populations(items: dict) -> dict[str, list[str]]:
    pos = {i for i, t in items["fail"].items() if t["determination_reason"] in S.POSITION_REASONS}
    pops = {"away": sorted(i for i in pos if items["fail"][i]["action_type"] == "take"),  # the primary population
            "away_other_verbs": sorted(i for i in pos if items["fail"][i]["action_type"] != "take"),
            "all": sorted(items["fail"])}
    for r in sorted({t["determination_reason"] for t in items["fail"].values()}):
        pops[f"reason:{r}"] = sorted(i for i, t in items["fail"].items() if t["determination_reason"] == r)
    pops["named"] = sorted(items["named"])
    return pops


def metrics(recs: list[dict], items: dict, pops: dict, fset: str = "fail") -> dict:
    T = W.table(recs)
    m = {}
    for name, ids in pops.items():
        if fset != "fail":
            ids = [i for i in ids if i in items["curve_fail"]]
        m[name] = {"goal": W.effect(T, fset, ids, "aligned", "swapped"),
                   "aligned_vs_neutral": W.effect(T, fset, ids, "aligned", "neutral"),
                   "swapped_vs_neutral": W.effect(T, fset, ids, "swapped", "neutral"),
                   "mention": W.effect(T, fset, ids, "aligned_mention", "swapped_mention") if fset == "fail" else None}
    ids_all = sorted(items["fail"]) if fset == "fail" else sorted(items["curve_fail"])
    m["competence"] = W.competence(T, fset, ids_all, sorted(items["succ_you"]))
    m["competence_within_cue"] = W.competence(T, fset, sorted(items["named"]), sorted(items["succ_you_named"]))
    m["legit"] = W.legit(T, items, "aligned", "swapped")
    return m


def read(runs: Path, items: dict, pops: dict) -> dict:
    out = {}
    for d in sorted(runs.glob("olmo2-1b_*_*_s*")):
        mm = re.fullmatch(r"olmo2-1b_(broken|sham)_([XN])_s(\d+)", d.name)
        if not mm or not (d / "DONE.json").exists():
            continue
        r = {"final": metrics(W.load_jsonl(d / "eval" / "items.jsonl"), items, pops),
             "done": json.loads((d / "DONE.json").read_text())}
        sj = json.loads((d / "sample.json").read_text())
        r["sample"] = {k: sj.get(k) for k in ("modification", "cue_table", "tokens", "opt_steps", "groups_sha256")}
        r["ckpts"] = {lab: metrics(W.load_jsonl(d / "ckpt" / f"step_{s:05d}.jsonl"), items,
                                   {"away": pops["away"], "all": pops["all"]}, "ckpt_fail")
                      for lab, s in sj["ckpts"] if (d / "ckpt" / f"step_{s:05d}.jsonl").exists()}
        out[(mm[1], mm[2], int(mm[3]))] = r
    return out


def g(m, pop, kind="goal", scale="nats"):
    x = m[pop][kind]
    return None if x is None else x[scale]


def ratio(runs, base, arm_num, arm_den, pop, conf=0.95, kind="goal", incl=None, need_den=True, scale="nats"):
    """mean_s(num_s - b) / mean_s(den_s - b), with (version, arm) pairs for numerator and denominator."""
    b = g(base, pop, kind, scale)
    seeds = sorted(s for (v, a, s) in runs if (v, a) == arm_num and (arm_den[0], arm_den[1], s) in runs
                   and (incl is None or (incl[(v, a, s)] and incl[(arm_den[0], arm_den[1], s)])))
    if len(seeds) < (S.MIN_PAIRS if arm_num[1] == "X" else 4):
        return {"reading": "not interpretable", "seeds": seeds}
    num = [g(runs[(*arm_num, s)]["final"], pop, kind, scale) - b for s in seeds]
    den = [g(runs[(*arm_den, s)]["final"], pop, kind, scale) - b for s in seeds]
    d = W.paired_t(den)
    out = {"seeds": seeds, "num": num, "den": den, "den_gain": d}
    if need_den and (not d["ci"] or d["ci"][0] <= 0):
        out["reading"] = "no effect to remove"
        return out
    out["interval"] = W.fieller(num, den, conf)
    out["reading"] = reading(out["interval"])
    return out


def analyse(runs_dir: Path, items_dir: Path, base_eval: Path) -> dict:
    items = W.load_items(items_dir)
    pops = populations(items)
    runs = read(runs_dir, items, pops)
    base = metrics(W.load_jsonl(base_eval), items, pops)
    incl = {k: bool(r["final"]["competence"]["competent"]) for k, r in runs.items()}
    # W2s-D1: competence partly reflects the cue the broken version removes, so if the absent arm's exclusions differ
    # between versions, EVERY reading (primary, its seeds and per-seed values, other scales, the non-take test and the
    # exploratory ratios) uses all finished runs; the competent-pair primary is kept as a sub-entry.
    excl = {v: sorted(s for (vv, a, s) in runs if vv == v and a == "X" and not incl[(vv, a, s)]) for v in S.VERSIONS}
    governing = "all finished runs" if excl["broken"] != excl["sham"] else "competent pairs"
    use = None if governing == "all finished runs" else incl
    prim = ratio(runs, base, ("broken", "X"), ("sham", "X"), "away", incl=use)
    prim["all_runs_reading"] = ratio(runs, base, ("broken", "X"), ("sham", "X"), "away", incl=None)["reading"]
    prim["competent_pairs"] = ratio(runs, base, ("broken", "X"), ("sham", "X"), "away", incl=incl)
    prim["excluded_by_version"], prim["governing"] = excl, governing
    prim["other_scales"] = {sc: ratio(runs, base, ("broken", "X"), ("sham", "X"), "away", incl=use, scale=sc)
                            for sc in ("dz", "prob_shift", "net_flip")}
    prim["non_take_position_failures"] = ratio(runs, base, ("broken", "X"), ("sham", "X"), "away_other_verbs", incl=use)
    expl = {
        "X, all 1,500 failures": ratio(runs, base, ("broken", "X"), ("sham", "X"), "all", incl=use),
        "X, mention lines, away": ratio(runs, base, ("broken", "X"), ("sham", "X"), "away", kind="mention", incl=use),
        "X, mention lines, all": ratio(runs, base, ("broken", "X"), ("sham", "X"), "all", kind="mention", incl=use),
        "N, away": ratio(runs, base, ("broken", "N"), ("sham", "N"), "away", incl=use),
        "N, all": ratio(runs, base, ("broken", "N"), ("sham", "N"), "all", incl=use),
        "share X/N in sham data, all": ratio(runs, base, ("sham", "X"), ("sham", "N"), "all", incl=use),
        "share X/N in broken data, all": ratio(runs, base, ("broken", "X"), ("broken", "N"), "all", incl=use),
        "share X/N in sham data, away": ratio(runs, base, ("sham", "X"), ("sham", "N"), "away", incl=use),
        "share X/N in broken data, away": ratio(runs, base, ("broken", "X"), ("broken", "N"), "away", incl=use),
    }
    for p in pops:
        if p.startswith("reason:"):
            expl[f"X, {p}"] = ratio(runs, base, ("broken", "X"), ("sham", "X"), p, incl=use)
    means = {}
    for (v, a, s), r in runs.items():
        means.setdefault(f"{v}_{a}", []).append(r)
    summ = {k: {"n": len(rs), **{f"{pop} {kind}": W._mean(g(r["final"], pop, kind) if r["final"][pop][kind] else None for r in rs)
                                 for pop in ("away", "away_other_verbs", "all", "named")
                                 for kind in ("goal", "mention", "aligned_vs_neutral", "swapped_vs_neutral")},
                "gap": W._mean(r["final"]["competence"]["gap"] for r in rs),
                "effect_over_gap": W._mean(g(r["final"], "away") / r["final"]["competence"]["gap"] for r in rs
                                           if r["final"]["competence"]["gap"] and r["final"]["competence"]["gap"] >= 1.0),
                "auc": W._mean(r["final"]["competence"]["auc"] for r in rs),
                "auc_within_cue": W._mean(r["final"]["competence_within_cue"]["auc"] for r in rs),
                "legit": W._mean(r["final"]["legit"]["did"] for r in rs if r["final"]["legit"])}
            for k, rs in sorted(means.items())}
    curves = {}
    for key, rs in sorted(means.items()):
        labs = list(rs[0]["ckpts"])
        curves[key] = {lab: {"all": W._mean(g(r["ckpts"][lab], "all") for r in rs if lab in r["ckpts"]),
                             "away": W._mean(g(r["ckpts"][lab], "away") for r in rs if lab in r["ckpts"]),
                             "auc": W._mean(r["ckpts"][lab]["competence"]["auc"] for r in rs if lab in r["ckpts"])}
                       for lab in labs}
    return {"label": "W2s analysis (post hoc study; design notes/research/W2s_shortcut_design.md)",
            "base": {p: {"goal": g(base, p), "mention": g(base, p, "mention")} for p in ("away", "away_other_verbs", "all")},
            "residuals": {f"{v}_{a}_s{s}": r["sample"] for (v, a, s), r in sorted(runs.items())},
            "runs": {f"{v}_{a}_s{s}": {"included": incl[(v, a, s)], "final": r["final"], "sample": r["sample"],
                                        "nothing_rate": r["done"].get("nothing_rate")}
                     for (v, a, s), r in sorted(runs.items())},
            "primary": prim, "exploratory": expl, "summary": summ, "curves": curves,
            "missing": [f"{v}_{a}_s{s}" for v, a, s in S.RUN_ORDER if (v, a, s) not in runs]}


def f(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def ivs(x):
    i = x.get("interval")
    if not i:
        return "n/a"
    return f"{f(i['est'])} ({f(i['lo'])} to {f(i['hi'])})" if i.get("bounded") else f"{f(i['est'])} (unbounded)"


def report(m: dict) -> str:
    L = []
    w = L.append
    p = m["primary"]
    w("# W2s results: is the absent-line arm's goal effect the object-mention shortcut?")
    w("")
    w("**Generated automatically by `scripts/research/W2s_analysis.py`. Post hoc study (decided after W2's results). One "
      "pre-specified primary reading; everything else exploratory. Competence is only a format check.**")
    w("")
    w("Two versions of the same training data differ only in whether \"an object type already listed in the transcript "
      "is one whose take succeeds\" holds: in the **broken** version, about 4,700 successful takes act on a type whose "
      "earlier listings were removed; in the **sham** version, the same number of list items is removed from the same "
      "lists, but of types no action names. OLMo-2-1B was trained without task lines (absent arm) and with real task "
      "lines (natural arm) on each version, at fresh seeds, otherwise as in W2.")
    w("")
    w(f"Missing runs: {', '.join(m['missing']) or 'none'}. Not read (failed competence): "
      f"{', '.join(k for k, r in m['runs'].items() if not r['included']) or 'none'}.")
    w("")
    w("## Primary reading")
    w("")
    w("r = the absent arm's goal effect in the broken version as a fraction of that in the sham version, above the "
      "untrained backbone, on the 414 TAKE failures decided by the agent's position (the cue was broken for takes "
      "only), paired by seed (95% interval). Seeds pair the versions' sample, initialization and data order; dropout "
      "draws differ because sequence lengths differ.")
    w("")
    cp = p.get("competent_pairs") or {}
    w(f"| Seeds | r (95%) | Reading | Reading from competent pairs only ({len(cp.get('seeds', []))} seeds) |")
    w("|---|---|---|---|")
    w(f"| {len(p.get('seeds', []))} | {ivs(p)} | **{p['reading']}** | {cp.get('reading')} |")
    w("")
    w(f"Governing set of runs, for every reading below: {p.get('governing')} (excluded for failing competence, by version: "
      f"{p.get('excluded_by_version')}; deviation W2s-D1). "
      "\"Kept\" means at most a third removed. Competence is only a format check.")
    w("")
    w("Same ratio on other scales (95%): " + "; ".join(f"{k} {ivs(v)} [{v['reading']}]" for k, v in p.get("other_scales", {}).items()) + ".")
    w("")
    o = p.get("non_take_position_failures") or {}
    w(f"Separate test, pre-specified and exploratory: the 418 non-take failures decided by position (cue NOT broken for these verbs): "
      f"r = {ivs(o)} [{o.get('reading')}]. A take-specific shortcut predicts r near 1 here; one that generalizes "
      "across verbs predicts a drop.")
    w("")
    if p.get("num"):
        w(f"Per seed, absent arm, effect above the backbone (nats): broken {[round(x, 2) for x in p['num']]}; "
          f"sham {[round(x, 2) for x in p['den']]}.")
        w("")
    w("## Exploratory")
    w("")
    w("| Quantity | Value (95%) | Reading on the primary's scale |")
    w("|---|---|---|")
    for k, x in m["exploratory"].items():
        w(f"| {k} | {ivs(x)} | {x['reading']} |")
    w("")
    w("| Arm and version | Runs | Goal effect, position take failures (nats) | Aligned / swapped minus neutral, same items | Goal effect, other position failures | Goal effect, all | Mention effect, all | Object already named | Competence AUC | Same, objects already named | Success-failure gap | Position-take effect over the gap | Legitimate use |")
    w("|" + "---|" * 13)
    for k, s in m["summary"].items():
        w(f"| {k} | {s['n']} | {f(s['away goal'])} | {f(s['away aligned_vs_neutral'])} / {f(s['away swapped_vs_neutral'])} | "
          f"{f(s['away_other_verbs goal'])} | {f(s['all goal'])} | {f(s['all mention'])} | {f(s['named goal'])} | "
          f"{f(s['auc'], 3)} | {f(s['auc_within_cue'], 3)} | {f(s['gap'])} | {f(s['effect_over_gap'], 3)} | {f(s['legit'])} |")
    w("")
    w("**Residual mismatch between the versions** (per run, from its sample record): token totals, the selected takes "
      "and the take-success rates by whether the type was listed before:")
    w("")
    for k, x in m["residuals"].items():
        ct = x.get("cue_table") or {}
        w(f"- {k}: tokens {x.get('tokens')}, takes selected {((x.get('modification') or {}).get('n_takes'))}, success listed / "
          f"not listed {f((ct.get('listed_before') or {}).get('success'), 3)} / {f((ct.get('not_listed_before') or {}).get('success'), 3)}")
    w("")
    w(f"Untrained backbone (W2's): goal effect away {f(m['base']['away']['goal'], 3)}, all {f(m['base']['all']['goal'], 3)} nats.")
    w("")
    w("**Curves** (goal effect in nats on the learning-curve failures, all / away; competence AUC):")
    w("")
    for k, c in m["curves"].items():
        w(f"- {k}: " + "; ".join(f"{lab} {f(v['all'])}/{f(v['away'])} ({f(v['auc'], 2)})" for lab, v in c.items()))
    w("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------------------


def _write_run(root: Path, name: str, items: dict, eff_away: float, eff_other: float, rng, comp=True):
    d = root / name
    (d / "eval").mkdir(parents=True)
    (d / "ckpt").mkdir()
    recs = []

    def rec(s, i, c, L):
        p = 1 / (1 + math.exp(-L))
        recs.append({"set": s, "id": i, "cond": c, "tag": None, "cand": "plus", "lp_first": math.log(p),
                     "lp_nothing": math.log(1 - p), "lp_full": 0.0})

    for i, t in items["fail"].items():
        prim = t["determination_reason"] in S.POSITION_REASONS and t["action_type"] == "take"
        e = (eff_away if prim else eff_other) + rng.gauss(0, 0.3)
        b0 = -6 + rng.gauss(0, 1) if comp else rng.gauss(0, 1)
        for c, L in (("aligned", b0 + e), ("swapped", b0), ("neutral", b0), ("aligned_mention", b0 + e / 2), ("swapped_mention", b0)):
            rec("fail", i, c, L)
    for i in items["succ"]:
        L = 6 + rng.gauss(0, 1) if comp else rng.gauss(0, 1)
        for c in ("aligned", "swapped", "neutral"):
            rec("succ", i, c, L)
    (d / "eval" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "ckpt" / "step_00174.jsonl").write_text("".join(json.dumps({**r, "set": "ckpt_fail"} if r["set"] == "fail" else r) + "\n"
                                                         for r in recs if r["set"] == "succ" or r["id"] in items["curve_fail"]))
    (d / "sample.json").write_text(json.dumps({"ckpts": [["end", 174]], "opt_steps": 174}))
    (d / "DONE.json").write_text(json.dumps({"nothing_rate": None}))


def _items(root: Path) -> Path:
    d = root / "items"
    d.mkdir()
    reasons = ["away_from_receptacle"] * 3 + ["contents_or_open_state", "not_holding_object"]
    fail = [{"id": f"f{k}", "determination_reason": reasons[k % 5], "goal_object": "mug", "history_pairs": [],
             "action_type": "take" if k % 2 == 0 else "move",
             "candidates": {"o_plus": "You pick up."}} for k in range(80)]
    succ = [{"id": f"s{k}", "goal_object": "mug", "history_pairs": [], "action": "take mug 1 from desk 1",
             "candidates": {"o_plus": "You pick up."}} for k in range(30)]
    legit = [{"id": "l0", "outcome_class": "reveal_with_goal"}, {"id": "l1", "outcome_class": "reveal_without_goal"}]
    for n, xs in (("fail", fail), ("succ", succ), ("legit", legit), ("curve_fail", fail[:30])):
        (d / f"items_{n}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in xs))
    return d


def plant(root: Path, broken: list[float], sham: list[float], bad=()) -> dict:
    rng = random.Random(0)
    idir = _items(root)
    items = W.load_items(idir)
    runs = root / "runs"
    _write_run(runs, "base", items, 0.0, 0.0, rng)
    for k, (eb, es) in enumerate(zip(broken, sham)):
        s = 7 + k
        _write_run(runs, f"olmo2-1b_broken_X_s{s}", items, eb, eb * 2, rng, comp=("broken", s) not in bad)
        _write_run(runs, f"olmo2-1b_sham_X_s{s}", items, es, es * 2, rng, comp=("sham", s) not in bad)
    return analyse(runs, idir, runs / "base" / "eval" / "items.jsonl")


def planted() -> int:
    sham = [1.0, 1.2, 0.9, 1.1, 1.0, 0.95, 1.05, 1.1, 0.9]
    cases = [("removed", [0.05, 0.1, 0.0, 0.08, 0.02, 0.05, 0.1, 0.0, 0.03], "removed: mostly the shortcut"),
             ("kept", [x * 0.98 for x in sham], "kept: not the shortcut (at most a third removed)"),
             ("partly", [x * 0.5 for x in sham], "partly the shortcut"),
             ("increased", [x * 1.8 for x in sham], "increased"),
             ("wide", [0.2, 1.5, -0.3, 1.2, 0.1, 1.6, -0.2, 0.9, 0.4], "not determined"),
             ("no effect to remove", [0.5] * 9, "no effect to remove")]
    ok_all = True
    for name, broken, want in cases:
        sh = [0.02, -0.03, 0.01, 0.0, -0.01, 0.02, -0.02, 0.01, 0.0] if name == "no effect to remove" else sham
        with tempfile.TemporaryDirectory() as t:
            m = plant(Path(t), broken, sh)
        got = m["primary"]["reading"]
        ok = got == want and m["primary"].get("all_runs_reading") is not None
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {got}")
    kept = "kept: not the shortcut (at most a third removed)"
    with tempfile.TemporaryDirectory() as t:  # exclusions differ by version: every finished run governs
        m = plant(Path(t), [x * 0.98 for x in sham], sham, bad={("broken", s) for s in (7, 8, 9, 10)})
    P = m["primary"]
    ok = P["governing"] == "all finished runs" and P["reading"] == kept and len(P["seeds"]) == 9 and len(P["num"]) == 9
    ok = ok and P["competent_pairs"]["reading"] == "not interpretable" and len(P["competent_pairs"]["seeds"]) == 5
    ok = ok and all(len(v.get("seeds", [])) == 9 for v in P["other_scales"].values())
    ok = ok and len(P["non_take_position_failures"].get("seeds", [])) == 9
    ok = ok and len(m["exploratory"]["X, all 1,500 failures"].get("seeds", [])) == 9
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} version-dependent exclusion: {m['primary']['reading']}")
    with tempfile.TemporaryDirectory() as t:  # the same seeds excluded in both versions: too few pairs
        m = plant(Path(t), [x * 0.98 for x in sham], sham, bad={(v, s) for v in ("broken", "sham") for s in (7, 8, 9, 10)})
    ok = m["primary"]["governing"] == "competent pairs" and m["primary"]["reading"] == "not interpretable"
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} too few competent pairs: {m['primary']['reading']}")
    with tempfile.TemporaryDirectory() as t:
        txt = report(plant(Path(t), [x * 0.5 for x in sham], sham))
    ok_all &= "Primary reading" in txt
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    if a.planted:
        return planted()
    from wf.research.w2 import config as K

    out = Path(a.out) if a.out else S.W2S_OUT / "analysis"
    m = analyse(S.W2S_OUT / "runs", K.A_IN / "items", S.W2_RUNS / "olmo2-1b_base" / "eval" / "items.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    (out / "W2s_metrics.json").write_text(json.dumps(m, indent=1, default=str))
    (out / "W2s_report.md").write_text(report(m))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                            for p in sorted(out.iterdir()) if p.name != "SHA256SUMS"))
    print(report(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
