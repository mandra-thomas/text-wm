"""Outcome release, exact policy checks, and paired game-level losses."""
import numpy as np
from scipy.special import expit

from wf.conditional_forecast import B, SEED, publish

from .common import (ARMS, MODELS, PAIRS, TARGETS, Data, digest, fields, identity, local_targets,
                     outcome, read_pin, require, select, sha, validate)
from .correction import apply, within
from .predict import verify_prior


def interval(estimate, draws, support):
    good = draws[np.isfinite(draws)]
    reason = None
    if estimate is None:
        reason = "undefined point estimate or missing class"
    elif support < 5:
        reason = "fewer than five supporting games"
    elif len(good) < .95*len(draws):
        reason = "fewer than 95 percent valid draws"
    elif np.ptp(good) <= 8*np.spacing(max(float(np.max(abs(good))), abs(estimate))):
        reason = "effectively constant contrast"
    return dict(estimate=estimate, games=int(support), invalid_draws=len(draws)-len(good),
                interval=None if reason else np.quantile(good, [.025, .975]).tolist(), suppressed=reason)


def divide(a, b):
    return np.divide(a, b, out=np.full(np.shape(b), np.nan), where=b > 0)


class Summary:
    def __init__(self, games):
        names, self.group = np.unique(games, return_inverse=True)
        self.names = names.tolist()
        self.ng = len(names)
        ids = np.random.Generator(np.random.PCG64(SEED)).integers(self.ng, size=(B, self.ng))
        self.draws = np.zeros((B, self.ng))
        np.add.at(self.draws, (np.arange(B)[:, None], ids), 1)
        self.sufficient = {}
        self._cache = {}

    def totals(self, x):
        return np.bincount(self.group, weights=np.asarray(x, float), minlength=self.ng)

    def measure(self, name, x, valid=None, *, total=False, pooled=False):
        x = np.asarray(x, float)
        require(name not in self.sufficient and np.isfinite(x).all(), "invalid or duplicate summary")
        mask = np.ones(x.shape, bool) if valid is None else np.asarray(valid, bool)
        require(x.shape == mask.shape and len(x) == len(self.group), "summary shape mismatch")
        num, den = x*mask, mask.astype(float)
        if x.ndim == 2:
            num, den = num.sum(1), den.sum(1)
        num, den = self.totals(num), self.totals(den)
        support = den > 0
        self.sufficient[name] = dict(sum=num.tolist(), n=den.tolist(), total=total, pooled=pooled)
        if not pooled:
            if not total:
                num = np.divide(num, den, out=np.zeros_like(num), where=support)
            den = support.astype(float)
        key = den.tobytes()
        if key not in self._cache:
            self._cache[key] = np.einsum("ij,j->i", self.draws, den)
        result = interval(float(num.sum()/den.sum()) if support.any() else None,
                          divide(np.einsum("ij,j->i", self.draws, num), self._cache[key]), support.sum())
        return dict(**result, observations=int(mask.sum()))

    def pooled_auc(self, name, scores, y):
        # For each pair of games, count every positive-versus-negative comparison.
        # Multiplying their multiplicities in each draw exactly reproduces pooled AUROC.
        g = np.repeat(self.group, 5)
        labels = y.ravel()
        s = scores.ravel()
        pos, neg = g[labels], g[~labels]
        same = np.zeros((self.ng, self.ng))
        for i in range(self.ng):
            values = np.sort(s[labels & (g == i)])
            left = np.searchsorted(values, s[~labels], "left")
            right = np.searchsorted(values, s[~labels], "right")
            same[i] = np.bincount(neg, weights=len(values)-.5*(left+right), minlength=self.ng)
        a, b = (np.bincount(z, minlength=self.ng) for z in (pos, neg))
        self.sufficient[name] = dict(concordances=same.tolist(), positives=a.tolist(), negatives=b.tolist())
        samples = divide(((self.draws @ same)*self.draws).sum(1), (self.draws @ a)*(self.draws @ b))
        point = float(same.sum()/(len(pos)*len(neg))) if len(pos) and len(neg) else None
        return interval(point, samples, self.ng), samples


def reliability(y, p, w):
    require(y.shape == p.shape and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(),
            "bad event predictions")
    bins = np.minimum((5*p).astype(int), 4)
    return [dict(bin=j, menus=int(mask.sum()), predicted=float(np.average(p[mask], weights=w[mask]))
                 if mask.any() else None, observed=float(np.average(y[mask], weights=w[mask]))
                 if mask.any() else None) for j in range(5) for mask in (bins == j,)]


def forecasts(summary, data, prospective, current, line, ref, tau):
    pair = line+"-"+ref
    targets = local_targets(data, line, ref, tau)
    records = {}
    for name in (prospective, current):
        fields(name["forecasts"][pair]["targets"], TARGETS)
    for t, y in targets.items():
        key = pair+"/"+t+"/"
        p, c = [v["forecasts"][pair]["targets"][t] for v in (prospective, current)]
        rec = records[t] = dict(events=int(y.sum()) if t != "cost" else None,
                                evaluation_classes=int(len(np.unique(y))) if t != "cost" else None,
                                observed=summary.measure(key+"observed", y), menus=len(y))
        require(p["rate"] == c["rate"], "development target drift")
        if "unavailable" in p or "unavailable" in c:
            require(p == c, "inconsistent unavailable targets")
            rec["unavailable"] = p
            continue
        z = {**p["estimates"], **c["estimates"]}
        required = {"mean", "margin", "structure", "donor_shifts", "donor_geometry",
                    "observed_shifts", "observed_geometry"}
        if t == "cost":
            required.update(("zero", "observed_zero_same"))
        elif t == "switch":
            required.add("reconstruction")
            require(np.array_equal(y, z["reconstruction"]), "switch reconstruction failed")
        fields(z, required)
        losses = {}
        for method, values in z.items():
            v = np.array(values, float)
            require(v.shape == y.shape and np.isfinite(v).all(), "bad forecast vector")
            if t == "cost":
                losses[method] = dict(mse=(v-y)**2, mae=abs(v-y), bias=v-y)
            else:
                losses[method] = dict(brier=(v-y)**2)
                rec.setdefault("reliability", {})[method] = reliability(y, v, data.weights)
        for method, err in losses.items():
            result = rec.setdefault("methods", {})[method] = {}
            compare = ["mean", "structure"]
            if t == "cost":
                compare.append("zero")
            if method == "donor_geometry":
                compare.append("donor_shifts")
            if method == "observed_geometry":
                compare.append("donor_geometry")
            for metric, vals in err.items():
                path = key+method+"/"+metric
                result[metric] = summary.measure(path, vals)
                for base in compare:
                    if base != method:
                        result[metric+"_minus_"+base] = summary.measure(
                            path+"-"+base, vals-losses[base][metric])
    return records


def policies(summary, d, line, correction, tau):
    methods = correction["methods"][line]
    check = apply(d, line, correction["calibration"], correction["mixture"],
                  correction["thresholds"], tau)
    require(sha(methods) == sha(check), "committed correction scores or decisions changed")
    i = np.arange(d.n)
    results, vectors = {}, {}
    mention = d.mention[line].astype(bool)
    for name, method in methods.items():
        pre = "policy/"+line+"/"+name+"/"
        accept = np.asarray(method["accepted"])
        chosen = select(accept)
        require(np.array_equal(chosen, method["picks"]), "committed pick mismatch")
        work, cost = d.y[i, chosen], d.cost[i, chosen]
        item = results[name] = {}
        item["failure_sum_per_game"] = summary.measure(pre+"failures", ~work, total=True)
        item["regret"] = summary.measure(pre+"regret", cost)
        item["fallback"] = summary.measure(pre+"fallback", ~accept.any(1))
        item["false_positive"] = summary.measure(pre+"false_positive", accept, ~d.y, pooled=True)
        item["working_nonmention_acceptance"] = summary.measure(
            pre+"working_nonmention", accept, d.y & ~mention, pooled=True)
        auc, mixed = None, None
        if method["scores"] is not None:
            s = np.asarray(method["scores"])
            auc, mixed = within(s, d.y)
            item["ranking"] = summary.measure(pre+"ranking", auc, mixed)
            # A native raw Yes/No score is an oriented binary log odds.
            prob = s if method["probability"] else expit(s)
            require(np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all(), "invalid probability")
            item["brier"] = summary.measure(pre+"brier", (prob-d.y)**2)
        else:
            item["ranking"] = item["brier"] = {"unavailable": "acceptance-only method"}
        if method["alpha"] is not None:
            a = np.asarray(method["alpha"])
            for f, flag in (("mention", mention), ("seen", d.seen.astype(bool))):
                for value in (False, True):
                    key = f+"_"+str(value)
                    item[key] = summary.measure(pre+key, a, flag == value)
            item["below_05"] = summary.measure(pre+"below_05", a < .05)
            item["above_95"] = summary.measure(pre+"above_95", a > .95)
        vectors[name] = chosen, work, cost, auc, mixed
    for name, (chosen, ok, cost, auc, mixed) in vectors.items():
        for base in ("omitted", "context"):
            if base == name:
                continue
            j, other, other_cost, other_auc, _ = vectors[base]
            pre = "policy/"+line+"/"+name+"-"+base+"/"
            bad, good = other & ~ok, ~other & ok
            result = results[name]["minus_"+base] = {}
            for key, v in (("corruption", bad), ("correction", good), ("switch", chosen != j),
                           ("regret", cost-other_cost)):
                result[key] = summary.measure(pre+key, v)
            result["failure_sum_per_game"] = summary.measure(pre+"net", bad.astype(int)-good, total=True)
            if auc is not None:
                result["ranking"] = summary.measure(pre+"ranking", auc-other_auc, mixed)
    return results


def detection(summary, data, det, tau):
    y = (data.s["aware"] > tau["aware"]) != data.y
    if "unavailable" in det:
        return det
    fields(det, ("two_scores", "disagreement"))
    result = {"errors": int(y.sum()), "candidates": int(y.size)}
    draws, loss = {}, {}
    for name, record in det.items():
        v = np.array(record["predictions"])
        require(v.shape == y.shape and np.isfinite(v).all() and ((0 <= v) & (v <= 1)).all(),
                "invalid detector predictions")
        auc, draws[name] = summary.pooled_auc("detector/"+name+"/auc", v, y)
        loss[name] = (v-y)**2
        result[name] = dict(auc=auc, brier=summary.measure("detector/"+name+"/brier", loss[name]))
    a, b = (result[k]["auc"]["estimate"] for k in ("disagreement", "two_scores"))
    result["auc_increment"] = interval(a-b if a is not None else None,
                                       draws["disagreement"]-draws["two_scores"], summary.ng)
    result["brier_increment"] = summary.measure("detector/increment", loss["disagreement"]-loss["two_scores"])
    return result


def analyze(view, results, fit_pin, prior, out):
    panel = read_pin(*view)
    test = validate(panel, "current")
    locks, pins = verify_prior("evaluate", panel, fit_pin, prior)
    # Only after all three external commitments and their score views are checked.
    y = read_pin(*results)
    fields(y, ("rows", "identity", "role", "synthetic"))
    require(y["identity"] == identity() and y["role"] == "outcomes"
            and y["synthetic"] is panel["synthetic"] and len(y["rows"]) == len(test),
            "wrong outcome release")
    joined = []
    for row, rec in zip(test, y["rows"], strict=True):
        fields(rec, ("id", "outcome"))
        require(row["id"] == rec["id"], "wrong or reordered outcome")
        outcome(rec["outcome"])
        joined.append({**row, "outcome": rec["outcome"]})
    metrics = dict(identity=identity(), synthetic=panel["synthetic"], pins=pins, fit_sha256=fit_pin,
                   outcome_sha256=results[1], seed=SEED, draws=B, models={})
    per_game = dict(synthetic=panel["synthetic"], models={})
    for model in MODELS:
        d = Data(joined, model, True)
        summary = Summary(d.games)
        curr = locks["current"]["models"][model]
        tau = curr["tau"]
        require(locks["blind"]["models"][model]["tau"] == locks["neutral"]["models"][model]["tau"]
                == tau, "cutoff drift")
        corr = curr["correction"]
        metrics["models"][model] = dict(
            games=summary.ng, menus=d.n, candidates=5*d.n, tau=tau,
            prediction={a+"-"+b: forecasts(summary, d, locks[b]["models"][model], curr, a, b, tau)
                        for a, b in PAIRS},
            correction={a: policies(summary, d, a, corr, tau) for a in ("aware", "swapped")},
            detector=detection(summary, d, corr["detector"], tau),
            blocked_maps=corr["blocked_maps"], mixture=corr["mixture"])
        per_game["models"][model] = dict(games=summary.names, statistics=summary.sufficient)
    out.mkdir(parents=True, exist_ok=False)
    publish(out/"metrics.json", metrics)
    publish(out/"per_game.json", per_game)
    (out/"report.md").write_text(report(metrics))
    (out/"SHA256SUMS").write_text("".join(digest((out/n).read_bytes())+"  "+n+"\n"
                                          for n in ("metrics.json", "per_game.json", "report.md")))
    return metrics


def report(metrics):
    def show(x):
        if x is None or x.get("estimate") is None:
            return "unavailable"
        bounds = x["interval"]
        return f"{x['estimate']:+.5f} " + (f"[{bounds[0]:+.5f}, {bounds[1]:+.5f}]" if bounds
                                         else "(interval suppressed)")
    lines = ["# CED-Craft local-cost prediction and correction", "",
             ("Synthetic validation only. No empirical model evidence." if metrics["synthetic"] else
              "Exploratory reuse of previously opened menus. No executed episode or confirmation claim."),
             "", "The forecast comparison is the change in mean squared prediction error for signed "
             "one-step regret. Negative values favor the named predictor. The contemporaneous model "
             "sees both scores. The donor model sees the reference only at evaluation.",
             "", "Correction differences use a frozen true-task policy, also applied to misleading "
             "task lines. The component called context uses that transfer rule. Its own recalibrated "
             "swapped comparator is reported separately in the metrics. Lower regret and higher "
             "within-menu AUROC favor the correction. Intervals are pointwise game resamples conditional "
             "on fits. Full loss comparisons, gross selection events, detector results, supports and "
             "control methods are in the metrics file."]
    for model, rec in metrics["models"].items():
        lines.extend(["", "## "+model, "", f"{rec['games']} games with {rec['menus']} logged menus.",
                      "", "| Directed comparison | Donor minus structure | Donor minus zero | Current minus donor |",
                      "|---|---:|---:|---:|"])
        for pair, item in rec["prediction"].items():
            m = item["cost"]["methods"]
            lines.append("| "+" | ".join([pair, show(m["donor_geometry"]["mse_minus_structure"]),
                                         show(m["donor_geometry"]["mse_minus_zero"]),
                                         show(m["observed_geometry"]["mse_minus_donor_geometry"])])+" |")
        for line, methods in rec["correction"].items():
            if "learned" not in methods:
                lines.extend(["", line+" learned method unavailable. See the fit diagnostics."])
                continue
            r = methods["learned"]
            lines.extend(["", f"For {line}, learned-minus-omitted regret was {show(r['minus_omitted']['regret'])} "
                          f"and learned-minus-context regret was {show(r['minus_context']['regret'])}. "
                          f"The corresponding ranking changes were {show(r['minus_omitted']['ranking'])} "
                          f"and {show(r['minus_context']['ranking'])}."])
    return "\n".join(lines)+"\n"
