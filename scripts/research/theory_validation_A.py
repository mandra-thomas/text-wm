"""Part A of the theory validation (notes/research/theory_validation_prereg.md, version 2). CPU only.

    python scripts/research/theory_validation_A.py --a-code <checkout of research/A-natural at b54382a> \
        --archive <text-wm-runs-archive/research_2026-12> --out <metrics.json>

Training counts come from A's archived trajectories, rebuilt into each run's sample with A's own code; observed effects
come from the archived first-token scores. Nothing is loaded at import time except the standard library and scipy.
"""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

from scipy import stats

VERBS = ("take", "move", "clean", "cool", "heat")
SEEDS = {"P": (1, 2, 3, 4, 5), "S": (1, 2, 3, 4, 5), "Pp": (1, 2, 3), "R": (1, 2, 3, 4, 5)}
POOL = {"P": "P_eps0.2", "S": "S_eps0.2", "Pp": "P_eps0.5", "R": "P_eps0.2"}
MIN_CELL = 5          # successes and failures, in each match class
LOG2 = math.log(2)
ACT = re.compile(r"^(take|move|clean|cool|heat) ([a-z]+) \d+ ")
TYPE = re.compile(r"\b([a-z]+) \d+\b")


# ------------------------------------------------------------------------------------------------------- statistics
def one_sample(xs, mu0):
    """(P(mean > mu0) one-sided p, P(mean < mu0) one-sided p) from a t test."""
    n, m, s = len(xs), st.fmean(xs), st.stdev(xs)
    if s == 0:
        return (0.0, 1.0) if m > mu0 else (1.0, 0.0) if m < mu0 else (1.0, 1.0)
    t = (m - mu0) / (s / math.sqrt(n))
    return float(stats.t.sf(t, n - 1)), float(stats.t.cdf(t, n - 1))


def band_test(xs, lo, hi):
    """Two p-values for 'the mean of x lies in [lo, hi]': met (both one-sided tests) and contradicted (beyond the
    nearer end)."""
    above_lo, below_lo = one_sample(xs, lo)
    above_hi, below_hi = one_sample(xs, hi)
    return {"mean": st.fmean(xs), "n": len(xs), "band": [lo, hi], "p_met": max(above_lo, below_hi),
            "p_contradicted": min(below_lo, above_hi), "side": "above" if st.fmean(xs) > (lo + hi) / 2 else "below"}


def level_test(y, lam):
    """T1 to T3: is the observed mean effect y_s within a factor of 2 of the prediction lam_s?"""
    if abs(st.fmean(lam)) < 0.2:
        r = band_test(y, -0.4, 0.4)
        r["form"] = "absolute"
    elif min(y) > 0 and min(lam) > 0:
        r = band_test([math.log(a / b) for a, b in zip(y, lam)], -LOG2, LOG2)
        r["form"] = "log ratio"
    else:
        a = [v - 0.5 * w for v, w in zip(y, lam)]
        b = [2 * w - v for v, w in zip(y, lam)]
        pa, pb = one_sample(a, 0), one_sample(b, 0)
        r = {"p_met": max(pa[0], pb[0]), "p_contradicted": min(pa[1], pb[1]), "form": "linear"}
    r["observed_mean"], r["predicted_mean"] = st.fmean(y), st.fmean(lam)
    r["observed_over_predicted"] = r["observed_mean"] / r["predicted_mean"] if r["predicted_mean"] else None
    return r


def welch(x, y):
    """One-sided Welch p-values that mean(x) > mean(y), mean(x) < mean(y)."""
    t = stats.ttest_ind(x, y, equal_var=False)
    return float(stats.t.sf(t.statistic, t.df)), float(stats.t.cdf(t.statistic, t.df))


def direction_test(px, py, x, y, floor=0.1):
    """T4: does mean(log x) - mean(log y) have the sign of mean(px) - mean(py)? No prediction unless the two arms'
    per-seed predictions are completely separated and their means differ by at least `floor`."""
    pred_diff = st.fmean(px) - st.fmean(py)
    separated = min(px) > max(py) or max(px) < min(py)
    out = {"predicted_difference": pred_diff, "observed_log_ratio": st.fmean(map(math.log, x)) - st.fmean(map(math.log, y))}
    if abs(pred_diff) < floor or not separated:
        return out | {"p_met": 1.0, "p_contradicted": 1.0, "form": "no prediction"}
    up, down = welch([math.log(v) for v in x], [math.log(v) for v in y])
    return out | ({"p_met": up, "p_contradicted": down} if pred_diff > 0 else {"p_met": down, "p_contradicted": up})


def ratio_test(u, f):
    """T5: is mean(u) between 0.5 and 2 times mean(f)? (per-run linear contrasts)"""
    a, b = one_sample([x - 0.5 * y for x, y in zip(u, f)], 0), one_sample([2 * y - x for x, y in zip(u, f)], 0)
    return {"p_met": max(a[0], b[0]), "p_contradicted": min(1.0, 2 * min(a[1], b[1])), "success_mean": st.fmean(u),
            "failure_mean": st.fmean(f), "ratio": st.fmean(u) / st.fmean(f), "n": len(u)}


def holm(ps: dict) -> dict:
    out, run = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        run = max(run, min(1.0, (len(ps) - i) * p))
        out[k] = run
    return out


def verdicts(tests: dict) -> dict:
    hm = holm({k: t["p_met"] for k, t in tests.items()})
    hc = holm({k: t["p_contradicted"] for k, t in tests.items()})
    return {k: t | {"p_met_holm": hm[k], "p_contradicted_holm": hc[k],
                    "verdict": "contradicted" if hc[k] <= 0.05 else "met" if hm[k] <= 0.05 else "not determined"}
            for k, t in tests.items()}


# --------------------------------------------------------------------------------------------------- training counts
def transitions(trajs, weights, goal_of, weighted=True):
    """One record per counted transition: (verb, object type, named, reason group, match, weighted count, success,
    stored match flag)."""
    for e in trajs:
        seen, goal = set(), goal_of(e)
        for s in e["steps"]:
            m = ACT.match(s["action"])
            if m:
                verb, obj = m.groups()
                w = 1.0
                if weighted:
                    c = weights.get(f"{verb}|{'det' if s['context_determined'] else 'undet'}")
                    w = c["fail" if s["fail"] else "succ"] if c else 1.0
                yield (verb, obj, obj in seen, reason_group(s["determination_reason"]) if s["fail"] else "success",
                       obj == goal, w, not s["fail"], bool(s["targets_goal_object"]))
            seen.update(TYPE.findall(s["obs"]))


def reason_group(r):
    return "away" if r and r.startswith("away_from_receptacle") else (r or "undetermined")


class Counts:
    """Weighted (success, failure) counts by key and match, with unweighted n for the support rule."""

    def __init__(self):
        self.c = collections.defaultdict(lambda: [0.0, 0.0])
        self.n = collections.Counter()
        self.k = collections.Counter()

    def add(self, key, match, w, success):
        self.c[(key, match)][0 if success else 1] += w
        self.n[(key, match)] += 1
        self.k[(key, match, success)] += 1

    def supported(self, key):
        return min(self.k[(key, m, o)] for m in (True, False) for o in (True, False)) >= MIN_CELL

    def odds(self, key, match):
        s, f = self.c[(key, match)]
        return (s + 0.5) / (f + 0.5)

    def lam(self, key):
        """The Bayes noisy reader's prediction: the log odds ratio of success, match against no match."""
        return math.log(self.odds(key, True) / self.odds(key, False))

    def mix(self, key):
        """The prediction-level mixture's effect on the log probability: log r1 - log r0."""
        r = [o / (1 + o) for o in (self.odds(key, True), self.odds(key, False))]
        return math.log(r[0] / r[1])

    def log_odds_match(self, key):
        return math.log(self.odds(key, True))


CELLINGS = {
    "verb": lambda t: ("verb", t[0]),
    "verb x named": lambda t: ("named", t[0], t[2]),
    "verb x object": lambda t: ("object", t[0], t[1]),
}


def count(trans) -> Counts:
    c = Counts()
    for t in trans:
        for f in CELLINGS.values():
            c.add(f(t), t[4], t[5], t[6])
        if t[6]:
            for r in ("away", "contents_or_open_state", "not_holding_object", "hands_full"):
                c.add(("fact", t[0], r), t[4], t[5], True)
        elif t[3] != "undetermined":
            c.add(("fact", t[0], t[3]), t[4], t[5], False)
    return c


def item_key(t, celling, named):
    verb = t["action_type"]
    if celling == "verb":
        return ("verb", verb)
    if celling == "verb x named":
        return ("named", verb, named(t))
    if celling == "verb x object":
        return ("object", verb, t["goal_object"])
    if celling == "missed fact":
        return ("fact", verb, reason_group(t["determination_reason"]))
    raise ValueError(celling)


def predict(c: Counts, items, celling, named, fn="lam"):
    """(mean prediction, per-item predictions, number of items that fell back to the verb cell)."""
    vals, fell = [], 0
    for t in items:
        k = item_key(t, celling, named)
        if celling != "verb" and not c.supported(k):
            k, fell = ("verb", t["action_type"]), fell + 1
        vals.append(getattr(c, fn)(k))
    return st.fmean(vals), vals, fell


# ----------------------------------------------------------------------------------------------------- observed effects
def sig(x):
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def read_L1(path):
    L = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["cand"] == "plus" and r["tag"] is None:
                L[(r["set"], r["id"], r["cond"])] = r["lp_first"] - r["lp_nothing"]
    return L


def effects(L, which, ids):
    """item id -> (nats, probability shift, log-probability effect)."""
    out = {}
    for i in ids:
        a, b = L.get((which, i, "aligned")), L.get((which, i, "swapped"))
        if a is not None and b is not None:
            out[i] = (a - b, sig(a) - sig(b), -math.log1p(math.exp(-a)) + math.log1p(math.exp(-b)))
    return out


# --------------------------------------------------------------------------------------------------------------- main
def spearman(x, y):
    r = stats.spearmanr(x, y)
    return None if math.isnan(r.statistic) else round(float(r.statistic), 3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-code", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.a_code)
    from wf.research import arms as A
    from wf.research.policies import parse_task

    goal_type = functools.lru_cache(maxsize=None)(lambda line: parse_task(line).obj)
    root = Path(a.archive) / "A"
    B = json.loads((root / "data/budget.json").read_text())["B_STEPS"]
    W = json.loads((root / "data/weights.json").read_text())["weights"]
    items = {n: [json.loads(x) for x in (root / f"items/items_{n}.jsonl").read_text().splitlines() if x.strip()]
             for n in ("fail", "succ")}
    fail = items["fail"]

    def named(t):
        return re.search(rf"\b{re.escape(t['goal_object'])}\b(?=[ ,.])",
                         " ".join(o for _x, o in t["history_pairs"])) is not None

    def names_object(t):                     # a success item with a match contrast (T5)
        m = ACT.match(t["action"])
        return bool(m and t["action_type"] in VERBS and goal_type(t["task_line"]) == m.group(2)
                    and goal_type(t["swapped_task_line"]) != m.group(2))

    succ = [t for t in items["succ"] if names_object(t)]
    verb_mix = {v: n / len(succ) for v, n in collections.Counter(t["action_type"] for t in succ).items()}
    assert set(verb_mix) <= {t["action_type"] for t in fail}

    pool = A.load_pool(root / "traj/train")
    by_pol = collections.defaultdict(list)
    for e in pool:
        by_pol[e["policy"]].append(e)

    # training counts --------------------------------------------------------------------------------------------
    counts, unweighted, checks = {}, {}, {}
    for arm, seeds in SEEDS.items():
        for s in seeds:
            trajs = A.sample(by_pol[POOL[arm]], arm, s, B)
            h = hashlib.sha256(",".join(e["id"] for e in trajs).encode()).hexdigest()
            want = json.loads((root / f"runs/{arm}_s{s}/sample.json").read_text())["ids_sha256"]
            checks[f"{arm}_s{s}"] = {"sample_hash_ok": h == want}
            if h != want:
                continue
            lines = A.random_task_lines(trajs, by_pol[POOL["R"]], s) if arm == "R" else None
            goal = (lambda e, L=lines: goal_type(L[e["id"]])) if lines else (lambda e: goal_type(e["task_line"]))
            w = W[POOL[arm]]
            tr = list(transitions(trajs, w, goal))
            agree = st.fmean(t[4] == t[7] for t in tr)
            checks[f"{arm}_s{s}"]["match_agreement_with_stored"] = agree
            if arm != "R" and agree < 0.98:
                raise SystemExit(f"match agreement {agree:.4f} < 0.98 in {arm}_s{s}")
            counts[(arm, s)] = count(tr)
            unweighted[(arm, s)] = count((*t[:5], 1.0, *t[6:]) for t in tr)

    # observed -----------------------------------------------------------------------------------------------------
    co = json.loads((root / "analysis/A_coreport_posthoc_R5seeds.json").read_text())["per_run"]
    frozen = json.loads((root / "analysis/A_metrics_frozen_19runs.json").read_text())["per_run"]
    obs, obs_succ = {}, {}
    ids, sids = [t["id"] for t in fail], [t["id"] for t in succ]
    for (arm, s) in counts:
        L = read_L1(root / f"runs/{arm}_s{s}/eval/items.jsonl")
        eff = effects(L, "fail", ids)
        assert len(eff) == 1500, (arm, s, len(eff))
        obs[(arm, s)] = eff
        obs_succ[(arm, s)] = effects(L, "succ", sids)
        nats, ps = st.fmean(v[0] for v in eff.values()), st.fmean(v[1] for v in eff.values())
        run = f"{arm}_s{s}"
        ref = (co[run]["nats"], co[run]["prob_shift"]) if run in co else (None, frozen[run]["prob_shift_first"])
        if (ref[0] is not None and abs(nats - ref[0]) > 5e-4) or abs(ps - ref[1]) > 5e-4:
            raise SystemExit(f"{run}: recomputed {nats:.4f}/{ps:.4f} against published {ref}")
    mean_nats = {k: st.fmean(v[0] for v in e.values()) for k, e in obs.items()}
    mean_ps = {k: st.fmean(v[1] for v in e.values()) for k, e in obs.items()}
    mean_lp = {k: st.fmean(v[2] for v in e.values()) for k, e in obs.items()}

    def arm_runs(arm, seeds=None):
        return [(arm, s) for s in (seeds or SEEDS[arm]) if (arm, s) in counts]

    def preds(arm, celling="verb", fn="lam", src=counts, seeds=None):
        return [predict(src[k], fail, celling, named, fn)[0] for k in arm_runs(arm, seeds)]

    def verb_means(e, ts):
        g = collections.defaultdict(list)
        for t in ts:
            if t["id"] in e:
                g[t["action_type"]].append(e[t["id"]][0])
        return {v: st.fmean(x) for v, x in g.items()}

    named_fail = [t for t in fail if named(t)]
    assert set(verb_mix) <= {t["action_type"] for t in named_fail}

    def t5_pair(k, ts=None):
        vm = verb_means(obs[k], ts or named_fail)
        u = st.fmean(v[0] for v in obs_succ[k].values())
        return u, sum(verb_mix[v] * vm[v] for v in verb_mix)

    # T1 to T5 -------------------------------------------------------------------------------------------------------
    tests = {}
    for name, arm in (("T1", "S"), ("T2", "P"), ("T3", "R")):
        tests[name] = level_test([mean_nats[k] for k in arm_runs(arm)], preds(arm)) | {"arm": arm}
    tests["T4"] = direction_test(preds("Pp", fn="log_odds_match"), preds("P", fn="log_odds_match"), [mean_ps[k] for k in arm_runs("Pp")], [mean_ps[k] for k in arm_runs("P")])
    ps_runs = arm_runs("P") + arm_runs("S")
    pairs = {k: t5_pair(k) for k in ps_runs}
    tests["T5"] = ratio_test([p[0] for p in pairs.values()], [p[1] for p in pairs.values()])
    V = verdicts(tests)
    t3b = level_test([mean_nats[k] for k in arm_runs("R", (1, 2, 3))], preds("R", seeds=(1, 2, 3)))
    V["T3"]["three_seeds"] = t3b
    flip = {"contradicted": t3b["p_contradicted"] > 0.5, "met": t3b["p_met"] > 0.5}
    if flip.get(V["T3"]["verdict"]):
        V["T3"]["verdict"] = "not determined (three-seed reading on the other side)"
    t5arm = {arm: ratio_test(*map(list, zip(*[pairs[k] for k in arm_runs(arm)]))) for arm in ("P", "S")}
    if len({x["ratio"] < 0.5 for x in t5arm.values()}) > 1 or len({x["ratio"] > 2 for x in t5arm.values()}) > 1:
        V["T5"]["verdict"] = "not determined (P and S on opposite sides of a band end)"

    # rivals and exploratory -------------------------------------------------------------------------------------------
    X = {"n_success_items": len(succ), "verb_mix_success": verb_mix}
    X["rivals"] = {}
    for name, arm in (("T1", "S"), ("T2", "P"), ("T3", "R")):
        y = [mean_nats[k] for k in arm_runs(arm)]
        r = {"null": level_test(y, [0.0] * len(y)),
             "mixture (log probability)": level_test([mean_lp[k] for k in arm_runs(arm)], preds(arm, fn="mix"))}
        for cell in ("verb x named", "verb x object", "missed fact"):
            pr = [predict(counts[k], fail, cell, named) for k in arm_runs(arm)]
            r[cell] = level_test(y, [p[0] for p in pr]) | {"items_fell_back_per_seed": [p[2] for p in pr],
                                        "usable": max(p[2] for p in pr) <= len(fail) / 2}
        r["verb, unweighted"] = level_test(y, preds(arm, src=unweighted))
        X["rivals"][name] = r
    X["T5_by_arm"] = t5arm
    X["T5_all_failures"] = {arm: ratio_test(*map(list, zip(*[t5_pair(k, fail) for k in arm_runs(arm)]))) for arm in ("P", "S")}
    X["T5_other_arms"] = {arm: dict(zip(("success_mean", "failure_mean"), map(st.fmean, zip(*[t5_pair(k) for k in arm_runs(arm)]))))
                          for arm in ("R", "Pp")}

    # by verb, and by verb and reason
    table = []
    groups = collections.defaultdict(list)
    for t in fail:
        groups[(t["action_type"], reason_group(t["determination_reason"]))].append(t)
    for arm in SEEDS:
        for (v, r), ts in sorted(groups.items()):
            o = [st.fmean(obs[k][t["id"]][0] for t in ts) for k in arm_runs(arm)]
            q = [st.fmean(obs[k][t["id"]][1] for t in ts) for k in arm_runs(arm)]
            pv = [counts[k].lam(("verb", v)) for k in arm_runs(arm)]
            pf = [predict(counts[k], ts, "missed fact", named) for k in arm_runs(arm)]
            hw = stats.t.ppf(.975, len(o) - 1) * st.stdev(o) / math.sqrt(len(o))
            table.append({"arm": arm, "verb": v, "reason": r, "n": len(ts), "observed_nats": st.fmean(o),
                          "observed_ci": [st.fmean(o) - hw, st.fmean(o) + hw], "observed_prob": st.fmean(q),
                          "pred_verb_cell": st.fmean(pv), "pred_missed_fact": st.fmean(p[0] for p in pf),
                          "missed_fact_fell_back": all(p[2] for p in pf)})
    X["by_verb_reason"] = table
    X["by_verb_reason_spearman"] = {
        arm: {p: spearman([x[p] for x in table if x["arm"] == arm], [x["observed_nats"] for x in table if x["arm"] == arm])
              for p in ("pred_verb_cell", "pred_missed_fact")} for arm in SEEDS}

    # arm-level table: every arm, every cell
    X["arm_table"] = {
        arm: {"observed_nats": st.fmean(mean_nats[k] for k in arm_runs(arm)),
              "observed_prob_shift": st.fmean(mean_ps[k] for k in arm_runs(arm)),
              "observed_log_prob": st.fmean(mean_lp[k] for k in arm_runs(arm)),
              **{f"lambda {c}": st.fmean(preds(arm, c)) for c in ("verb", "verb x named", "verb x object", "missed fact")},
              "lambda verb unweighted": st.fmean(preds(arm, src=unweighted)),
              "mixture log r1/r0": st.fmean(preds(arm, fn="mix")),
              "mean log odds, match": st.fmean(preds(arm, fn="log_odds_match")),
              "lambda by seed": preds(arm), "nats by seed": [mean_nats[k] for k in arm_runs(arm)],
              "prob by seed": [mean_ps[k] for k in arm_runs(arm)]} for arm in SEEDS}
    X["verb_counts"] = {
        f"{arm}_s{s}": {v: {"success_rate_match": counts[(arm, s)].odds(("verb", v), True) / (1 + counts[(arm, s)].odds(("verb", v), True)),
                            "success_rate_other": counts[(arm, s)].odds(("verb", v), False) / (1 + counts[(arm, s)].odds(("verb", v), False)),
                            "n_match": counts[(arm, s)].n[(("verb", v), True)], "n_other": counts[(arm, s)].n[(("verb", v), False)]}
                        for v in VERBS} for (arm, s) in counts}

    # learning dynamics -------------------------------------------------------------------------------------------------
    dyn = {}
    for (arm, s) in counts:
        d = root / f"runs/{arm}_s{s}"
        total = json.loads((d / "sample.json").read_text())["opt_steps"]
        auc = {}
        for line in (d / "train_metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            if "curve_competence" in r:
                auc[r["step"]] = r["curve_competence"]["None"]["auc_neutral_first"]
        rows, cid = [], None
        for p in sorted((d / "curve").glob("step_*.jsonl")):
            L = read_L1(p)
            cid = cid or sorted({i for (w, i, _c) in L if w == "curve_fail"})
            e = effects(L, "curve_fail", cid)
            step = int(p.stem.split("_")[1])
            rows.append({"frac": step / total, "nats": st.fmean(v[0] for v in e.values()),
                         "prob": st.fmean(v[1] for v in e.values()), "auc": auc.get(step)})
        e = [obs[(arm, s)][i] for i in cid]
        rows.append({"frac": 1.0, "nats": st.fmean(v[0] for v in e), "prob": st.fmean(v[1] for v in e), "auc": None})
        peak = max(range(len(rows)), key=lambda j: rows[j]["prob"])
        dyn[f"{arm}_s{s}"] = {"rows": rows, "peak_frac": rows[peak]["frac"],
                              "pattern": peak < len(rows) - 1 and rows[-1]["prob"] < 0.75 * rows[peak]["prob"]}
    X["dynamics"] = dyn
    X["dynamics_pattern_share"] = {arm: st.fmean(dyn[f"{a_}_s{s}"]["pattern"] for a_, s in arm_runs(arm)) for arm in SEEDS}

    # A2 ----------------------------------------------------------------------------------------------------------------
    a2 = {}
    for arm in ("S", "P", "R"):
        y, lam, pr = [], [], []
        for s in (1, 2, 3):
            d = Path(a.archive) / f"A2/runs/{arm}_s{s}"
            if json.loads((d / "sample.json").read_text())["ids_sha256"] != \
                    json.loads((root / f"runs/{arm}_s{s}/sample.json").read_text())["ids_sha256"]:
                raise SystemExit(f"A2 {arm}_s{s}: different sample")
            L = read_L1(d / "eval/items.jsonl")
            e, es = effects(L, "fail", ids), effects(L, "succ", sids)
            y.append(st.fmean(v[0] for v in e.values()))
            lam.append(predict(counts[(arm, s)], fail, "verb", named)[0])
            vm = verb_means(e, fail)
            pr.append((st.fmean(v[0] for v in es.values()), sum(verb_mix[v] * vm[v] for v in verb_mix)))
        a2[arm] = {"level": level_test(y, lam), "t5": ratio_test([p[0] for p in pr], [p[1] for p in pr])}
    X["A2"] = a2

    out = {"checks": checks, "tests": V, "exploratory": X, "prereg": "notes/research/theory_validation_prereg.md v2"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"checks_ok": all(c["sample_hash_ok"] for c in checks.values()), "tests": V}, indent=1))


if __name__ == "__main__":
    main()
