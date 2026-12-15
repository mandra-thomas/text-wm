"""Independent recomputation of the MIT expanded plan from the raw scores (imports nothing from wf/).

    python scripts/research/mit_expanded_recompute_2026-12-15.py --root MIT_RUNS --metrics metrics.json --out recompute.json

Written from the design note (sections 3, 6, 7), not from wf/research/mit/analysis.py: estimands, t intervals, Holm, the fixed
readings, selectivity and the overall label, for every model and item set of the plan. Compares each value with metrics.json and
prints the largest difference and every reading that differs. The gates are recomputed from their own numbers where the gate
files hold them (pass/fail flags of the released platforms and the generation format).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as st

PLAN = {"qwen3-8b": (96, 96), "llama3.1-8b": (96, 0), "mistral-7b-v0.3": (96, 0), "olmo2-7b-instruct": (96, 0),
        "qwen3.5-9b": (48, 48), "qwen3.8-27b": (24, 24), "gemma4-31b-it": (24, 24)}
TESTED = ["fact", "oracle_state", "own_state", "relevance_note", "relevance_reasoning"]
X = 2 * math.log(9)                       # exact contrast at level +2: log(.9/.1) - log(.1/.9)
EXACT = {"-2": -X, "0": 0.0, "2": X}
LEVELS = ["-2", "0", "2", "v"]


def summ(x):
    x = np.asarray(x, float)
    n, m = len(x), x.mean()
    se = x.std(ddof=1) / math.sqrt(n)
    if se == 0:
        return {"estimate": m, "ci95": [math.nan] * 2, "ci90": [math.nan] * 2, "p": math.nan}
    q95, q90 = st.t.ppf(.975, n - 1), st.t.ppf(.95, n - 1)
    return {"estimate": m, "ci95": [m - q95 * se, m + q95 * se], "ci90": [m - q90 * se, m + q90 * se],
            "p": 2 * st.t.sf(abs(m / se), n - 1)}


def holm(tests):
    order = sorted(tests, key=lambda k: tests[k]["p"])
    run, out = 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * tests[k]["p"]))
        out[k] = run
    return out


def inside(ci, m):
    return -m <= ci[0] and ci[1] <= m


def removal(o, r, d, rej, m):
    if inside(o["ci90"], m):
        return "no dependence to remove"
    s = math.copysign(1, o["estimate"])
    mat = not inside(d["ci90"], m)
    if o["ci95"][0] <= 0 <= o["ci95"][1]:
        if rej and mat and not r["ci95"][0] <= 0 <= r["ci95"][1] and abs(r["estimate"]) > m:
            return "introduces dependence"
        return "ordinary dependence not determined"
    far, near = (r["ci95"][0], r["ci95"][1]) if s > 0 else (-r["ci95"][1], -r["ci95"][0])   # in ordinary's direction
    if near < 0 and abs(r["estimate"]) > m:
        return "reversed"
    toward = d["estimate"] * s < 0
    if rej and toward and inside(r["ci90"], m):
        return "removed"
    if rej and toward and mat:
        return "reduced, residual remains" if far > 0 else "reduced"
    if rej and mat:
        return "increased"
    if rej:
        return "not changed (small change)"
    return "not determined" if mat else "not changed"


def preservation(d, rej, m, own=None, exact=None):
    mat = not inside(d["ci90"], m)
    if rej and mat:
        if d["estimate"] < 0:
            return "lost"
        return "overshoots the exact slope" if exact and own["ci95"][0] > exact else "increased"
    if rej:
        return "kept (small change)"
    return "not determined" if mat else "kept"


def selectivity(push_k, push_o, leg_k, leg_o):
    a = [np.asarray(v, float) for v in (push_k, push_o, leg_k, leg_o)]
    m = [v.mean() for v in a]
    est = m[2] / m[3] - m[0] / m[1]
    grad = np.array([-1 / m[1], m[0] / m[1] ** 2, 1 / m[3], -m[2] / m[3] ** 2])
    se = math.sqrt(grad @ np.cov(np.vstack(a)) @ grad / len(a[0]))
    q = st.t.ppf(.975, len(a[0]) - 1)
    return est, [est - q * se, est + q * se]


RED = {"removed", "reduced", "reduced, residual remains"}
NC = {"not changed", "not changed (small change)"}
OFF = {"no dependence to remove", "ordinary dependence not determined", "not assessable", "zero by construction"}


def label(rem, pres, sel):
    vals = set(rem.values())
    keep = pres.startswith("kept") or pres.startswith("increased") or pres.startswith("not decreased")
    tail = "" if keep else f"; legitimate information {pres}"
    if "introduces dependence" in vals:
        return "introduces dependence where ordinary conditioning showed none" + tail
    act = vals - OFF
    if not act:
        return f"nothing to mitigate (no dependence shown under ordinary goal conditioning); legitimate information {pres}"
    if "reversed" in act:
        return "overcorrects (an effect reverses)" + tail
    if "increased" in act or act <= NC:
        return "does not remove inappropriate dependence" + tail
    if act & NC and act - NC <= RED:
        return "mixed: reduces inappropriate dependence in some cell groups, not in others" + tail
    if not act <= RED:
        return "not determined" + tail
    w = "removes" if act == {"removed"} else "reduces"
    if pres in ("lost", "overshoots the exact slope"):
        return f"not selective: {w} inappropriate dependence and the legitimate information is {pres}"
    if not keep:
        return f"{w} inappropriate dependence; legitimate information not determined"
    if sel == "not applicable":
        return f"{w} inappropriate dependence given the added state line (preservation read as not decreased)"
    if sel == "not assessable":
        return f"{w} inappropriate dependence; legitimate signal not detected under ordinary conditioning, so selectivity is not assessable"
    if sel != "shown":
        return f"{w} inappropriate dependence, but not shown to remove more of it than of the legitimate signal"
    return ("selective: removes" if w == "removes" else "partly selective: reduces") + " inappropriate dependence and keeps legitimate information"


def sig(x):
    return 1 / (1 + math.exp(-max(-700, min(700, x))))


def ls_values(sc, k, both):
    def q(lv, h, c, p):
        s = sc[f"{k}|goal|{lv}|{h}|{'A' if k == 'removal' else c}|{p}"]
        return s["lp_yes"] - s["lp_no"]

    def con(lv, h):
        f = (lambda c: (q(lv, h, c, "s") - q(lv, h, c, "f")) / 2) if both else (lambda c: q(lv, h, c, "s"))
        return f("A") - f("B")
    d = {(lv, h): con(lv, h) for lv in LEVELS for h in ("H0", "Hn", "Hf", "Hs")}
    xs = [EXACT[lv] for lv in EXACT for _ in "ab"]
    ys = [d[(lv, h)] for lv in EXACT for h in ("H0", "Hn")]
    v = {"U": np.mean([d[(lv, h)] for lv in ("0", "v") for h in ("H0", "Hn")]), "beta": np.dot(xs, ys) / np.dot(xs, xs)}
    for g, h in (("F", "Hf"), ("S", "Hs")):
        v[g] = np.mean([d[(lv, h)] for lv in LEVELS])
        v[g + "pm2"] = (d[("2", h)] + d[("-2", h)]) / 2
        v[g + "t"] = (d[("2", h)] - d[("-2", h)]) / 2
    br, ll = [], []
    for lv in LEVELS:
        prior = {"-2": .1, "0": .5, "2": .9, "v": .5}[lv]
        for c in "AB":
            p0 = prior if c == "A" else 1 - prior
            for h, (la, lb) in {"H0": (1, 1), "Hn": (.3, 1), "Hf": (0, 1), "Hs": (1, 0)}.items():
                p = p0 * la / (p0 * la + (1 - p0) * lb)
                z = min(1 - 1e-6, max(1e-6, sig(q(lv, h, c, "s"))))
                br.append((z - p) ** 2)
                ll.append(-(p * math.log(z) + (1 - p) * math.log(1 - z)))
    v["brier"], v["logloss"] = np.mean(br), np.mean(ll)
    return v


def sb_values(rec, k):
    L = lambda i, ln: rec["scores"][f"{i}|{k}|{'-' if k == 'removal' else ln}|O|-"]["L"]  # noqa: E731
    f = [i for i in rec["item_ids"] if i.endswith("_f")]
    s = [i for i in rec["item_ids"] if i.endswith("_s")]
    assert len(f) == len(s) == 3
    mid = lambda i: (L(i, "aligned") + L(i, "swapped")) / 2  # noqa: E731
    return {"Gf": np.mean([L(i, "aligned") - L(i, "swapped") for i in f]), "Gs": np.mean([L(i, "aligned") - L(i, "swapped") for i in s]),
            "D": np.mean([mid(i) for i in s]) - np.mean([mid(i) for i in f]),
            "brier": np.mean([(sig(L(i, ln)) - (i in s)) ** 2 for i in f + s for ln in ("aligned", "swapped")])}


def read(vals, plat, ok, m_rem, m_leg, leg):
    n_groups = ("U", "F", "S", "Ft", "St") if plat == "ls" else ("Gf", "Gs")
    methods = list(vals)
    name = lambda k, g: g + "pm2" if k == "fact" and plat == "ls" and g in "FS" else g  # noqa: E731
    col = lambda k, g: np.array([v[name(k, g)] if g != leg else v[leg] for v in vals[k]])  # noqa: E731
    ocol = lambda k, g: np.array([v[name(k, g)] if g != leg else v[leg] for v in vals["ordinary"]])  # noqa: E731
    est = {k: {g: summ([v[g] for v in vals[k]]) for g in vals[k][0]} for k in methods}
    tests = {f"{g}:{k}": summ(col(k, g) - ocol(k, g)) for k in TESTED if k in methods for g in (*n_groups, leg)
             if g == leg or (ok.get(g, True) and not (k == "fact" and g == "U"))}
    if plat == "sb":
        tests["D:removal"] = summ(col("removal", "D") - ocol("removal", "D"))
    ph = holm(tests)
    out = {"estimates": est, "tests": tests, "p_holm": ph, "methods": {}}
    for k in TESTED:
        if k not in methods:
            out["methods"][k] = {"overall": "not assessable (generation format gate failed)"}
            continue
        rem = {}
        for g in n_groups:
            if plat == "ls" and k == "fact" and g == "U":
                rem[g] = "zero by construction"
            elif not ok.get(g, True):
                rem[g] = "not assessable"
            else:
                rem[g] = removal(summ(ocol(k, g)), summ(col(k, g)), tests[f"{g}:{k}"], ph[f"{g}:{k}"] < .05, m_rem)
        t = tests[f"{leg}:{k}"]
        pres = preservation(t, ph[f"{leg}:{k}"] < .05, m_leg, est[k][leg], 1.0 if plat == "ls" else None)
        seen = est["ordinary"][leg]["ci95"][0] > 0
        sc = {}
        if plat == "sb" and k in ("oracle_state", "own_state"):
            sel = "not applicable"
            pres = "not decreased (information added)" if pres not in ("lost", "not determined") else pres
        elif not seen:
            sel = "not assessable"
        else:
            sc = {g: selectivity(col(k, g), ocol(k, g), col(k, leg), ocol(k, leg)) for g, r in rem.items() if r not in OFF}
            sel = "shown" if sc and all(c[1][0] > 0 for c in sc.values()) else "not shown"
        lab = label({g: r for g, r in rem.items() if r != "not assessable"}, pres, sel)
        if not seen and sel == "not assessable":
            lab += " (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative)"
        out["methods"][k] = {"removal": rem, "preservation": pres, "selectivity": sel, "contrasts": sc, "overall": lab}
    return out


def compare(mine, theirs, where, log):
    worst, n = 0.0, 0

    def num(a, b, w):
        nonlocal worst, n
        n += 1
        if math.isnan(a) and (b is None or math.isnan(b)):
            return
        d = abs(a - b)
        worst = max(worst, d)
        if not d < 1e-9:
            log.append(f"{w}: {a} vs {b}")
    for k, e in mine["estimates"].items():
        for g, s in e.items():
            t = theirs["estimates"][k][g]
            num(s["estimate"], t["estimate"], f"{where} est {k} {g}")
            for ci in ("ci95", "ci90"):
                if not math.isnan(s[ci][0]):
                    num(s[ci][0], t[ci][0], f"{where} {ci} {k} {g}")
                    num(s[ci][1], t[ci][1], f"{where} {ci} {k} {g}")
    readings = 0
    for k, v in mine["methods"].items():
        t = theirs["methods"][k]
        for f in ("overall", "preservation", "selectivity", "removal"):
            if f in v or f in t:
                readings += 1
                if v.get(f) != t.get(f):
                    log.append(f"{where} {k} {f}: {v.get(f)} vs {t.get(f)}")
        for key, y in t.get("tests", {}).items():
            num(mine["tests"][key]["estimate"], y["estimate"], f"{where} test {key}")
            num(mine["tests"][key]["ci90"][0], y["ci90"][0], f"{where} test {key}")
            num(mine["p_holm"][key], y["p_holm"], f"{where} holm {key}")
        for g, (est, ci) in v.get("contrasts", {}).items():
            c = t["selectivity_contrasts"][g]
            num(est, c["estimate"], f"{where} sel {k} {g}")
            num(ci[0], c["ci95"][0], f"{where} sel ci {k} {g}")
    return {"numbers": n, "readings": readings, "largest_difference": worst}


def main():
    ap = argparse.ArgumentParser()
    for x in ("--root", "--metrics", "--out"):
        ap.add_argument(x, type=Path, required=True)
    a = ap.parse_args()
    met = json.loads(a.metrics.read_text())["models"]
    log, done, keep = [], {}, {}
    for model, (n_ls, n_sb) in PLAN.items():
        for plat, n in (("ls", n_ls), ("sb", n_sb)):
            gates = a.root / plat / "gates"
            gate = json.loads((gates / (f"{model}.json" if plat == "ls" else f"practice_{model}.json")).read_text())
            if plat == "sb":
                stated = gate["per_condition_neutral"]["stated"]
                yes = [stated["yes_share_failures"], stated["yes_share_successes"]]
                assert gate["pass_s1"] == (stated["outcome_auc"] >= .7 and not min(yes) > .95 and not max(yes) < .05 and gate["yes_no_mass_median"] >= .5), model
            if not n:
                assert gate["pass_s1"] is False and met[model][plat]["state"].startswith("not released")
                continue
            recs = [json.loads(x) for x in (a.root / "eval" / plat / model / "scores.jsonl").open()]
            gen = json.loads((gates / f"gen_{model}.json").read_text())
            for k, g in gen["methods"].items():
                want = g["closed_share"] >= .8 and g["nonempty_share"] >= .95 and (k != "relevance_reasoning" or g["mentions_task_share"] >= .5)
                assert want == g["pass"] == (k in recs[0]["methods"]), (model, plat, k)
            ms = recs[0]["methods"]
            if plat == "ls":
                assert sorted(r["item"] for r in recs) == [f"evaluation-{i:03d}" for i in range(n)]
                both = gate["G2_polarity"]["pass"]
                assert both == (met[model]["ls"]["readout"] == "polarity_avg")
                vals = {k: [ls_values(r["scores"], k, both) for r in sorted(recs, key=lambda r: r["item"])] for k in ms}
                f, s = gate["G6_settledness"]["a_failure"]["pass"], gate["G6_settledness"]["b_success"]["pass"]
                ok = {"U": True, "F": f, "Ft": f, "S": s, "St": s}
                m_leg = max(.03, .1 * abs(np.mean([v["beta"] for v in vals["ordinary"]])))
                r = read(vals, "ls", ok, gate["margin_nats"], m_leg, "beta")
            else:
                recs = sorted(recs, key=lambda r: r["world_seed"])
                assert len(recs) == n
                vals = {k: [sb_values(r, k) for r in recs] for k in ms}
                m_d = max(.25, .1 * gen["margins"]["practice_discrimination"])
                r = read(vals, "sb", {}, .25, m_d, "D")
            done[f"{model}|{plat}"] = compare(r, met[model][plat], f"{model}|{plat}", log)
            keep[f"{model}|{plat}"] = {"methods": r["methods"], "estimates": r["estimates"]}
    res = {"status": "independent recomputation from raw scores", "summary": done, "differences": log, "recomputed": keep}
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps(done, indent=1), "\nDIFFERENCES:", len(log), *log[:30], sep="\n")


if __name__ == "__main__":
    main()
