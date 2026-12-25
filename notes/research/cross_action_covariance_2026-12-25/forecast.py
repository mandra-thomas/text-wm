"""Fit from the admitted learner and reference-only panels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from wf.conditional_forecast import digest, fit_predict, publish, require
from wf.research.ced_craft.common import Data, MODELS, PAIRS, local_targets, read_pin, threshold, validate, weights
from wf.research.ced_craft.forecast import geometry, structural
from wf.research.ced_craft.predict import verify_prior

HERE = Path(__file__).resolve().parent
PAIRS = tuple(sorted(PAIRS, key=lambda p: p != ("aware", "blind")))
J, K = np.triu_indices(5, 1)
GAUSS = ("independent", "covariance", "equicorrelation")
ARMS = (*GAUSS, "empirical", "empirical_independent")
RIVALS = ("mean", "structure", "donor_shifts", "donor_geometry")
TARGETS = ("worse", "better", "cost")
PRIMARY = "aware-blind"
PINS = json.loads((HERE / "input_pins.json").read_text())["pins"]
PARENT_LOCKS = {"blind": "786d124a456b70745ffd98672d924f126b63b4a11e34e7e38f819fe92d30ac79",
                "neutral": "b749dac053e9ba4b6172b602f440be69c2cc7bfcd292a0871654f02a36cb7e80"}


def history_groups(rows):
    links = {r["game"]: r["game"] for r in rows}
    previous = {}
    def root(game):
        while game != links[game]:
            game = links[game]
        return game
    for row in rows:
        a = root(row["game"])
        b = root(previous.setdefault(row["history_sha"], row["game"]))
        links[max(a, b)] = min(a, b)
    return np.array([root(r["game"]) for r in rows])


def folds(groups):
    order = sorted(set(groups), key=lambda g: digest(f"ced-covariance|{g}".encode()))
    require(len(order) >= 4, "fewer than four independent fold groups")
    labels = {g: i % 4 for i, g in enumerate(order)}
    return np.array([labels[g] for g in groups])


def cell_means(shifts, games, verbs, mentions, dst_verb, dst_mention):
    values = np.stack((shifts, abs(shifts)), axis=-1)
    ids = np.broadcast_to(games[:, None], shifts.shape)
    estimate = np.empty((*dst_verb.shape, 2))
    overall = np.ones(shifts.shape, bool)
    for j in range(5):
        for verb, mention in set(zip(dst_verb[:, j], dst_mention[:, j])):
            query = (dst_verb[:, j] == verb) & (dst_mention[:, j] == mention)
            rank = np.arange(5) == j
            for eligible in ((verbs == verb) & (mentions == mention) & rank, verbs == verb, overall):
                if eligible.any():
                    _, inv, n = np.unique(ids[eligible], return_inverse=True, return_counts=True)
                    estimate[query, j] = np.average(values[eligible], axis=0, weights=1 / n[inv])
                    break
    return np.column_stack((estimate[:, :, 0], estimate[:, :, 1]))


def moments(residual, w):
    bias = w @ residual
    constant = np.ptp(residual, axis=0) == 0
    bias[constant] = residual[0, constant]
    centered = residual - bias
    sample = (centered.T * w) @ centered
    diagonal = np.diag(sample.diagonal())
    scales = np.sqrt(sample.diagonal())
    outer = np.outer(scales, scales)
    corr = np.divide(sample, outer, out=np.zeros_like(sample), where=outer > 0)
    support = outer[J, K] > 0
    rho = np.clip(corr[J[support], K[support]].mean() if support.any() else 0., -.25, 1.)
    pair = pair_variance(sample)
    require(np.allclose(pair, w @ (centered[:, J] - centered[:, K])**2), "pair variance identity")
    return bias, centered, (diagonal, .9 * sample + .1 * diagonal, diagonal + rho * (outer - diagonal))


def pair_variance(matrix):
    diag = matrix.diagonal()
    return diag[J] + diag[K] - 2 * matrix[J, K]


def square_root(matrix):
    eig, rotation = np.linalg.eigh(matrix)
    require(eig.min() >= -1e-10 * max(1., eig.max()), "non-PSD covariance")
    root = (rotation * np.sqrt(np.maximum(eig, 0))) @ rotation.T
    zero = matrix.diagonal() == 0
    root[zero, :] = root[:, zero] = 0.
    return root


def swap_covariance(recipient, donor):
    scales = np.sqrt(recipient.diagonal())
    sd = np.sqrt(donor.diagonal())
    outer = np.outer(sd, sd)
    corr = np.divide(donor, outer, out=np.zeros_like(donor), where=outer > 0)
    np.fill_diagonal(corr, 1.)
    return corr * np.outer(scales, scales)


def independent_rank(center, sd):
    z = np.divide(center, sd, out=np.zeros_like(center), where=sd > 0)
    p = np.where(sd > 0, ndtr(z), center > 0)
    prev = np.column_stack((np.ones(len(p)), np.cumprod(1-p, axis=1)))
    rank = p * prev[:, :5]
    rank[:, 0] += prev[:, 5]
    return rank


def uniforms(power):
    return qmc.Sobol(5, scramble=True, seed=2026122511).random_base2(power)


def empirical_independent(centered, w, u):
    sort = np.argsort(centered, axis=0, kind="stable")
    cdf = np.cumsum(w[sort], axis=0)
    cdf[-1] = 1.
    return np.column_stack([centered[sort[np.searchsorted(cdf[:, j], u[:, j]), j], j] for j in range(5)])


def features(ref, center, draw, w, cut0, cut1):
    """Nine CED geometry features, followed by separate all-reject mass."""
    rows = []
    for start in range(0, len(ref), 12):
        s = ref[start:start+12]
        after = center[start:start+12, None, :] + draw
        old_pass, new_pass = s > cut0, after > cut1
        before, after_pick = old_pass.argmax(1), new_pass.argmax(2)
        rank = np.stack([(after_pick == j) @ w for j in range(5)], axis=1)
        switch = 1 - rank[np.arange(len(s)), before]
        cross = (new_pass != old_pass[:, None, :]).mean(2) @ w
        old_order = np.sign(s[:, J] - s[:, K])[:, None, :]
        new_order = np.sign(after[:, :, J] - after[:, :, K])
        reversal = (new_order * old_order < 0).mean(2) @ w
        ties = ((new_order == 0) | (old_order == 0)).mean(2) @ w
        fallback = (~new_pass.any(2)) @ w
        rows.append(np.clip(np.column_stack((rank, switch, cross, reversal, ties, fallback)), 0., 1.))
    result = np.concatenate(rows)
    require(np.allclose(result[:, :5].sum(1), 1., atol=1e-10), "rank mass")
    return result


def two_action_probability(margin, variance, tie_coin):
    """Predict B winning, conditional on the parent's shared coin favoring B."""
    require(variance >= 0 and tie_coin in (0, 1), "invalid pair input")
    if np.sqrt(variance) <= 1e-12:
        return float(tie_coin if abs(margin) < 1e-12 else margin < 0)
    return float(ndtr(-margin / np.sqrt(variance)))


class Pair:
    def __init__(self, learner, future, groups, target, reference, tau):
        self.n = learner.n
        self.groups, self.games = groups, learner.games
        self.shift = learner.s[target] - learner.s[reference]
        self.y = local_targets(learner, target, reference, tau)
        self.verb = np.r_[learner.verb, future.verb]
        self.mention = np.r_[learner.mention[target], future.mention[target]]
        self.ref = np.r_[learner.s[reference], future.s[reference]]
        self.base = np.r_[structural(learner, target, reference, tau)["structure"],
                          structural(future, target, reference, tau)["structure"]]
        self.cut0, self.cut1 = tau[reference], tau[target]
        self.future = np.arange(self.n, len(self.ref))
        self.cache = {}

    def mean(self, src, dst):
        return cell_means(self.shift[src], self.games[src], self.verb[src], self.mention[src],
                          self.verb[dst], self.mention[dst])

    def dependence(self, src):
        key = tuple(src)
        if key not in self.cache:
            fold = folds(self.groups[src])
            raw = np.empty((len(src), 10))
            for j in range(4):
                hold = fold == j
                raw[hold] = self.mean(src[~hold], src[hold])
            residual = self.shift[src] - raw[:, :5]
            w = weights(self.games[src])
            bias, centered, matrices = moments(residual, w)
            self.cache[key] = bias, centered, matrices, w
        return self.cache[key]

    def forecast(self, src, dst, power, chosen=ARMS, swap=None):
        bias, residual, matrices, w = self.dependence(src)
        raw = self.mean(src, dst)
        mu = raw[:, :5] + bias
        s, center = self.ref[dst], self.ref[dst] + mu
        u = uniforms(power)
        z = ndtri(u)
        wq = np.full(len(z), 1/len(z))
        geom = {}
        for name in chosen:
            if name == "empirical":
                draw, mass = residual, w
            elif name == "empirical_independent":
                empirical_sample = empirical_independent(residual, w, u)
                draw, mass = empirical_sample, wq
            else:
                matrix = swap if name == "swap" else matrices[GAUSS.index(name)]
                draw, mass = z @ square_root(matrix), wq
            geom[name] = features(s, center, draw, mass, self.cut0, self.cut1)
        diagnostics = {}
        if "independent" in geom:
            analytic = independent_rank(center - self.cut1, np.sqrt(matrices[0].diagonal()))
            diagnostics["independent_analytic_max"] = float(np.max(abs(geom["independent"][:, :5] - analytic)))
        if "empirical_independent" in geom:
            sampled_mean = wq @ empirical_sample
            sampled_sd = np.sqrt(wq @ (empirical_sample - sampled_mean)**2)
            diagnostics.update(empirical_marginal_mean_error=sampled_mean.tolist(),
                               empirical_marginal_sd_error=(sampled_sd-np.sqrt(matrices[0].diagonal())).tolist())
        return np.column_stack((self.base[dst], raw, mu)), geom, mu, diagnostics

    def learner_features(self, src, chosen=ARMS):
        fold = folds(self.groups[src])
        base = np.empty((len(src), self.base.shape[1]+15))
        geo = {a: np.empty((len(src), 10)) for a in chosen}
        for j in range(4):
            mask = fold == j
            xb, gg, _, _ = self.forecast(src[~mask], src[mask], 11, chosen)
            base[mask] = xb
            for a in geo:
                geo[a][mask] = gg[a]
        return base, geo

    def rival_features(self, src, dst):
        base = self.base[dst]
        shift, geom = [], []
        for index in dst:
            # For learner rows exclude the entire connected history component.
            donor = src if index >= self.n else src[self.groups[src] != self.groups[index]]
            shift.append(self.mean(donor, np.array([index]))[0])
            geom.append(geometry(self.ref[index], self.cut0, self.cut1, self.shift[donor],
                                 weights(self.games[donor])))
        return {"structure": base, "donor_shifts": np.column_stack((base, shift)),
                "donor_geometry": np.column_stack((base, shift, geom))}


def fit(x, y, w, z, event, minimum=None, games=None):
    if minimum is not None:
        if len(set(games)) < minimum:
            return None, {"unavailable": "fewer than five conditional learner games"}
        counts = [len(set(games[y == j])) for j in (0, 1)]
        if min(counts) < minimum:
            return np.full(len(z), np.average(y, weights=w)), {"constant": True, "class_games": counts}
    if event and np.unique(y).size == 1:
        return None, {"unavailable": "single learner class"}
    return fit_predict(x, y, w/w.sum(), z, event)


def factorized(pair, src, tr, ev, gtr, gev):
    x = np.column_stack((tr, gtr[:, [5, 9]]))
    z = np.column_stack((ev, gev[:, [5, 9]]))
    sw = pair.y["switch"][src].astype(bool)
    nz = pair.y["cost"][src] != 0
    g = pair.games[src]
    w = weights(g)
    terms, fits = {}, {}
    for label, y, mask in (("switch", sw, np.ones(len(src), bool)),
                           ("nonzero", nz, sw), ("increases", pair.y["worse"][src], sw & nz)):
        terms[label], fits[label] = fit(x[mask], y[mask].astype(float), w[mask], z, True, 5, g[mask])
    if all(x is not None for x in terms.values()):
        n = terms["switch"] * terms["nonzero"]
        p = terms["increases"]
        terms.update(worse=n*p, better=n*(1-p), cost=n*(2*p-1))
    return {k: v for k, v in terms.items() if v is not None}, fits


def regress(pair, src, tr, ev, gtr, gev, extras=None):
    predictions, fits = {}, {}
    w = weights(pair.games[src])
    for target in TARGETS:
        y = pair.y[target][src]
        predictions[target], fits[target] = {}, {}
        for name in gev:
            x = np.column_stack((tr, gtr[name][:, :9]))
            zz = np.column_stack((ev, gev[name][:, :9]))
            if extras and name in extras:
                zz = np.r_[zz, np.column_stack((ev, extras[name][:, :9]))]
            p, fitted = fit(x, y, w, zz, target != "cost")
            if p is not None:
                predictions[target][name] = p[:len(ev)]
                if len(p) > len(ev):
                    predictions[target][name+"_alternate"] = p[len(ev):]
            fits[target][name] = fitted
        if "independent" in gtr and "covariance" in gtr:
            both = lambda x, g: np.concatenate([np.column_stack((x, g[a][:, :9])) for a in GAUSS[:2]])
            pred, fitted = fit(both(tr, gtr), np.tile(y, 2), np.tile(w/2, 2), both(ev, gev), target != "cost")
            if pred is not None:
                for arm, values in zip(GAUSS[:2], np.split(pred, 2), strict=True):
                    predictions[target]["shared_"+arm] = values
            fits[target]["shared"] = fitted
    return predictions, fits


def full(pair, prior, primary, other):
    src = np.arange(pair.n)
    dst = pair.future
    fold = folds(pair.groups)
    tr, tg = pair.learner_features(src)
    ev, eg, mu, numeric = pair.forecast(src, dst, 13)
    bias, residual, mats, w = pair.dependence(src)
    extras = {}
    high = None
    if primary:
        _, high, _, high_checks = pair.forecast(src, dst, 15, GAUSS[:2])
        numeric["high"] = high_checks
        extras = high
        donor = other.dependence(np.arange(other.n))[2][1]
        swapped = swap_covariance(mats[1], donor)
        numeric["swap_support"] = {"recipient_positive_scale_ranks": np.flatnonzero(mats[1].diagonal() > 0)+1,
                                   "donor_positive_scale_ranks": np.flatnonzero(donor.diagonal() > 0)+1}
        _, swg, _, _ = pair.forecast(src, dst, 13, ("swap",), swapped)
        tg["swap"] = tg["covariance"]
        eg["swap"] = swg["swap"]
    p, fits = regress(pair, src, tr, ev, tg, eg, extras)
    factor, factor_fits = {}, {}
    for a in GAUSS[:2]:
        factor[a], factor_fits[a] = factorized(pair, src, pair.base[src], pair.base[dst], tg[a], eg[a])
    rivals = {}
    for target in TARGETS:
        record = prior["targets"][target]
        rivals[target] = {n: record["estimates"][n] for n in RIVALS if "estimates" in record}
        if target == "cost":
            rivals[target]["zero"] = [0.]*len(dst)
    refits, cv_preds, cv_sets, fold_moments = [], {}, {}, []
    for j in range(4):
        sub, hold = src[fold != j], src[fold == j]
        # Parent competitors are selected using learner-only data, with their original donor inputs.
        br, bt = pair.rival_features(sub, sub), pair.rival_features(sub, hold)
        y = pair.y["worse"][sub]
        ww = weights(pair.games[sub])
        current = {"mean": np.full(len(hold), ww @ y)}
        for name in RIVALS[1:]:
            z, _ = fit(br[name], y, ww, bt[name], True)
            if z is not None:
                current[name] = z
        for name, pred in current.items():
            cv_sets.setdefault(name, np.full(pair.n, np.nan))[hold] = pred
        # Reduced-fit sensitivity and development precision are prespecified for primaries.
        if primary:
            x, g = pair.learner_features(sub, GAUSS[:2])
            z, gz, _, _ = pair.forecast(sub, np.r_[hold, dst], 11, GAUSS[:2])
            q, _ = regress(pair, sub, x, z, g, gz)
            refits.append({a: pred[len(hold):] for a, pred in q["worse"].items() if a in GAUSS[:2]})
            for a, pred in q["worse"].items():
                if a in GAUSS[:2]:
                    cv_preds.setdefault(a, np.full(pair.n, np.nan))[hold] = pred[:len(hold)]
        b, _, covs, _ = pair.dependence(sub)
        fold_moments.append({"bias": b, "covariance": covs[1]})
    y = pair.y["worse"]
    cv = {n: float(w @ (v-y)**2) for n, v in cv_sets.items() if np.isfinite(v).all() and n in rivals["worse"]}
    precision = None
    if len(cv_preds) == 2 and all(np.isfinite(v).all() for v in cv_preds.values()):
        diff = (cv_preds["independent"]-y)**2 - (cv_preds["covariance"]-y)**2
        means = np.array([diff[pair.games == g].mean() for g in sorted(set(pair.games))])
        sample = np.random.default_rng(2026122512).choice(means, (4000, 81)).mean(1)
        precision = {"gain": float(means.mean()), "projected_interval": np.quantile(sample, [.0125, .9875])}
    dispersion = {}
    margin = pair.ref[src]-pair.cut0
    for name, mask in {"craft": pair.verb[src].astype(bool), "mention": pair.mention[src],
                       "higher_margin": margin > np.median(margin, axis=0)}.items():
        dispersion[name] = [[{"menus": int(m.sum()), "games": len(set(pair.games[m])),
                              "centered_second_moment": float(weights(pair.games[m]) @ residual[m, j]**2)
                              if m.any() else None}
                             for j, m in enumerate(group.T)] for group in (~mask, mask)]
    chosen = min((n for n in RIVALS if n in cv), key=cv.__getitem__, default=None)
    return dict(pred=p, fits=fits, rivals=rivals, rival_cv=cv, selected=chosen,
                factorized=factor, factor_fits=factor_fits, refits=refits, projected_precision=precision,
                geometry=eg, high_geometry=high, numeric=numeric, mu=mu, covariance=mats,
                residual_bias=bias, residual_second_moment_by_features=dispersion,
                effective_menu_n=1/(w@w), fold_moments=fold_moments, fold=fold,
                eig=[np.linalg.eigvalsh(m) for m in mats])


def serial(value):
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def run(fit_panel, panels, priors):
    base = validate(fit_panel, "fit")
    roster = fit_panel["roster"]
    cal_rows, learn_rows = ([r for r in base if r["game"] in roster[p]] for p in ("calibration", "learner"))
    sets = {b: validate(v, b) for b, v in panels.items()}
    ids = [r["id"] for r in sets["blind"]]
    for rs in sets.values():
        require([r["id"] for r in rs] == ids, "reference identity drift")
        for k in ("game", "state", "history_sha"):
            require({r[k] for r in rs}.isdisjoint(r[k] for r in base), "training overlap: " + k)
    require({r["history_sha"] for r in cal_rows}.isdisjoint(r["history_sha"] for r in learn_rows),
            "calibration and learner histories overlap")
    groups = history_groups(learn_rows)
    results = {m: {} for m in MODELS}
    datasets = {}
    for m in MODELS:
        cal, learn = (Data(rows, m, True) for rows in (cal_rows, learn_rows))
        tau = {a: threshold(s, cal.y) for a, s in cal.s.items()}
        require(all(tau == p["models"][m]["tau"] for p in priors.values()), "parent cutoff mismatch")
        results[m]["tau"] = tau
        datasets[m] = (learn, {b: Data(rows, m) for b, rows in sets.items()})
    for a, b in PAIRS:
        key = a + "-" + b
        options = {m: Pair(l, f[b], groups, a, b, results[m]["tau"]) for m, (l, f) in datasets.items()}
        for m, pair in options.items():
            print(f"Fitting {m} {key}", flush=True)
            other = next(v for k, v in options.items() if k != m)
            prior = priors[b]["models"][m]["forecasts"][key]
            results[m][key] = full(pair, prior, key == PRIMARY, other)
    return serial(dict(ids=ids, models=results, roster=roster,
                       views={b: PINS[b] for b in sets}, parent_locks=PARENT_LOCKS, fit=PINS["fit"],
                       evaluation_history_counts={k: priors["blind"][k] for k in
                           ("repeated_evaluation_history_count", "histories_shared_across_evaluation_games")},
                       freeze=digest((HERE/"freeze.sha256").read_bytes()),
                       learner_components=dict(zip((r["game"] for r in learn_rows), groups))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "blind", "neutral", "blind-lock", "neutral-lock", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    panel = read_pin(args.fit, PINS["fit"])
    views = {b: read_pin(getattr(args, b), PINS[b]) for b in PARENT_LOCKS}
    previous = []
    priors = {}
    for b, pin in PARENT_LOCKS.items():
        path = getattr(args, b+"_lock")
        locks, _ = verify_prior(b, views[b], PINS["fit"], previous, panel["roster"])
        require(list(locks) == list(priors), "parent lock order")
        record = read_pin(path, pin)
        require(record["view_sha256"] == PINS[b], "parent reference hash mismatch")
        priors[b] = record
        previous.append((path, pin))
    sha = publish(args.out, run(panel, views, priors))
    args.out.chmod(0o400)
    print(sha, flush=True)


if __name__ == "__main__":
    main()
