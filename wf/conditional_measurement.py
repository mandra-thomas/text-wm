"""Paired, fixed-state measurement for one model, instrument and comparison.

See notes/research/conditional_campaign_2026-12-23/measurement.md for units,
weighting, conditional inference and the limits of each transformation.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
import json
from math import fsum, isfinite, log, sqrt, ulp
from numbers import Real
from statistics import stdev

import numpy as np
from scipy.stats import t


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _float(x):
    _check(isinstance(x, Real) and not isinstance(x, bool) and isfinite(x), "expected finite number")
    return float(x)


def proper_regret(predicted, exact):
    """Bernoulli expected Brier loss and regrets. Infinite log regret is explicit."""
    q, p = _float(predicted), _float(exact)
    _check(0 <= p <= 1 and 0 <= q <= 1, "probabilities must lie in [0, 1]")
    d = p-q
    out = dict(brier_regret=d*d, expected_brier=p*(1-p)+d*d)
    if (q == 0. and p > 0.) or (q == 1. and p < 1.):
        return dict(**out, log_regret=None, infinite_log_regret=True)

    def term(a, b, gap):
        # Generalized relative entropy. Retain small differences even when
        # forming the complementary probabilities rounds them to equality.
        if gap == 0.:
            return 0.
        if a == 0.:
            return b
        if abs(gap) <= .125*b:
            r = gap/b
            return b*fsum((-r)**k/(k*(k-1)) for k in range(2, 25))
        return a*(log(a)-log(b))-gap

    loss = fsum((term(p, q, d), term(1-p, 1-q, -d)))
    return dict(**out, log_regret=loss, infinite_log_regret=False)


def _mean(xs):
    return fsum(xs) / len(xs)


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Candidate:
    action: str
    kind: str
    reference: float
    contextual: float
    feasible: bool | None = None
    cost: float | None = None
    evidence: float | None = None


@dataclass(frozen=True)
class Menu:
    family: str
    state: str
    candidates: tuple[Candidate, ...]
    cutoff: float
    contextual_cutoff: float | None = None
    optimal_cost: float | None = None


@dataclass(frozen=True)
class Neutral:
    model: str
    instrument: str
    family: str
    item: str
    score: float
    outcome: float | None = None
    evidence: float | None = None
    split: str = "development"
    reference: str = "neutral"


@dataclass(frozen=True)
class FrozenMap:
    kind: str
    model: str
    instrument: str
    families: tuple[str, ...]
    data_sha256: str
    x: tuple[float, ...]
    y: tuple[float, ...]
    diagnostics: tuple[tuple[str, object], ...]

    def validate(self, model, instrument, evaluation_families, kind):
        _check((self.model, self.instrument, self.kind) == (model, instrument, kind),
               "map has different model, instrument or purpose")
        _check(set(self.families).isdisjoint(evaluation_families), "development family leakage")
        _check(len(self.x) == len(self.y) >= 2 and all(map(isfinite, self.x + self.y))
               and all(a < b for a, b in zip(self.x, self.x[1:])), "invalid map domain")
        if kind == "evidence":
            _check(all(a < b for a, b in zip(self.y, self.y[1:])), "noninvertible map")
        else:
            _check(all(0 <= a <= b <= 1 for a, b in zip(self.y, self.y[1:])), "invalid probability map")

    def _at(self, value):
        if self.x[0] <= value <= self.x[-1]:
            return float(np.interp(value, self.x, self.y))
        return None

    def equivalent(self, evidence, shift):
        """Invert the shift of the fitted neutral mean at a given evidence value."""
        _check(self.kind == "evidence", "requires evidence map")
        base = self._at(_float(evidence))
        if base is None:
            return None
        # Translate the ordinate before inversion to retain very small shifts.
        offsets = tuple(y - base for y in self.y)
        shift = _float(shift)
        if not offsets[0] <= shift <= offsets[-1]:
            return None
        if shift == 0:
            return 0.
        return float(np.interp(shift, offsets, np.subtract(self.x, evidence)))


def _training(rows):
    rows = list(rows)
    _check(rows, "empty development data")
    model, instrument = rows[0].model, rows[0].instrument
    ids, families = set(), set()
    data = []
    for r in rows:
        _check(all(map(_text, (model, instrument, r.family, r.item))) and
               (r.model, r.instrument, r.split, r.reference) ==
               (model, instrument, "development", "neutral"), "requires one neutral development instrument")
        key = (r.family, r.item)
        _check(key not in ids, "duplicate development item")
        ids.add(key)
        families.add(r.family)
        data.append((*key, _float(r.score), None if r.outcome is None else float(r.outcome),
                     None if r.evidence is None else _float(r.evidence)))
    _check(len(families) >= 2, "need independent development families")
    return rows, (model, instrument, tuple(sorted(families)), _digest(sorted(data)))


def fit_calibration(rows):
    """Isotonic least squares on neutral development scores, one vote per family."""
    rows, source = _training(rows)
    groups = defaultdict(list)
    for r in rows:
        _check(isinstance(r.outcome, (Real, np.bool_)) and r.outcome in (0, 1),
               "calibration requires binary labels")
        groups[r.family].append(r)
    tied = defaultdict(list)
    for group in groups.values():
        for r in group:
            tied[float(r.score)].append((1 / len(group), float(r.outcome) / len(group)))
    x = tuple(sorted(tied))
    _check(len(x) > 1 and {int(r.outcome) for r in rows} == {0, 1}, "uninformative development data")
    blocks = []
    for score in x:
        w, wy = zip(*tied[score])
        blocks.append((fsum(w), fsum(wy), 1))
        while len(blocks) >= 2:
            a, b = blocks[-2:]
            if a[1] / a[0] <= b[1] / b[0]:
                break
            blocks[-2:] = [tuple(c + d for c, d in zip(a, b))]
    y = tuple(wy / w for w, wy, n in blocks for _ in range(n))
    diagnostics = (("rows", len(rows)), ("distinct_outputs", len(set(y))))
    return FrozenMap("calibration", *source, x, y, diagnostics)


def fit_evidence(rows, *, qualified, gate_digest, min_slope, alpha=.05):
    """Piecewise linear neutral fit on a complete common evidence grid.

    A failed external qualification or any weakly resolved step blocks inversion.
    """
    rows, source = _training(rows)
    _check(qualified is True, "evidence sensitivity not qualified")
    _check(_text(gate_digest) and len(gate_digest) == 64 and
           all(c in "0123456789abcdef" for c in gate_digest), "missing qualification digest")
    _check(_float(min_slope) > 0 and 0 < _float(alpha) < 1, "require positive slope floor and valid alpha")
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[r.family][_float(r.evidence)].append(float(r.score))
    x = tuple(sorted(next(iter(cells.values()))))
    _check(len(x) >= 3 and x[0] < 0 < x[-1] and 0. in x and
           all(set(g) == set(x) for g in cells.values()), "need complete paired evidence grid")
    multiplicity = {len(v) for g in cells.values() for v in g.values()}
    _check(len(multiplicity) == 1, "unbalanced evidence cells")
    family_values = [[_mean(cells[f][k]) for k in x] for f in source[2]]
    y = tuple(_mean(z) for z in zip(*family_values))
    n = len(cells)
    critical = float(t.isf(alpha / (len(x)-1), n-1))
    lower = []
    for j, (left, right) in enumerate(zip(x, x[1:])):
        slopes = [(z[j+1]-z[j])/(right-left) for z in family_values]
        lower.append(_mean(slopes)-critical*stdev(slopes)/sqrt(n))
    _check(all(l > min_slope for l in lower) and all(a < b for a, b in zip(y, y[1:])),
           "unresolved or flat neutral evidence response")
    diagnostics = (("rows", len(rows)), ("gate_sha256", gate_digest), ("alpha", float(alpha)),
                   ("min_slope", float(min_slope)), ("slope_lower", tuple(lower)))
    return FrozenMap("evidence", *source, x, y, diagnostics)


def _choice(scores, cutoff, policy):
    if policy == "argmax":
        return scores.index(max(scores)), False, len(scores)
    for j, score in enumerate(scores):
        if score > cutoff:
            return j, False, j + 1
    return 0, True, len(scores)


def _replay(m, policy, reference, calibration, evidence):
    _check(_text(m.family) and _text(m.state) and m.candidates, "need family, state and candidates")
    group = dict(family=m.family, state=m.state)
    candidates = m.candidates
    actions = [c.action for c in candidates]
    _check(all(map(_text, actions)) and len(set(actions)) == len(actions), "invalid candidate identities")
    a = [_float(c.reference) for c in candidates]
    b = [_float(c.contextual) for c in candidates]
    tau = _float(m.cutoff)
    new_tau = tau if m.contextual_cutoff is None else _float(m.contextual_cutoff)
    _check(policy != "argmax" or m.contextual_cutoff is None, "argmax has no cutoff change")
    opts = [None if c.cost is None else _float(c.cost) for c in candidates]
    best = None if m.optimal_cost is None else _float(m.optimal_cost)
    _check(all(v is None for v in opts) if best is None else
           all(v is not None and v >= best for v in opts), "incomplete or invalid global cost benchmark")
    labels = [c.feasible for c in candidates]
    _check(all(v is None for v in labels) or all(isinstance(v, (bool, np.bool_)) for v in labels),
           "require either complete Boolean feasibility or none")
    truth = [None if v is None else bool(v) for v in labels]
    items = []
    for j, c in enumerate(candidates):
        _check(_text(c.kind), "missing candidate type")
        d = _float(b[j]-a[j])
        margin = _float(a[j]-tau) if policy == "first_above" else None
        p = calibration._at(a[j]) if calibration else None
        q = calibration._at(b[j]) if calibration else None
        supported = p is not None and q is not None
        e = None if c.evidence is None else _float(c.evidence)
        items.append(dict(**group, action=c.action, kind=c.kind, position=j, feasible=truth[j],
                          cost=opts[j], reference=a[j], contextual=b[j], delta=d,
                          margin=margin, margin_ratio=(_float(d/abs(margin)) if margin and
                                                       reference == "neutral" else None),
                          evidence=e, equivalent=(evidence.equivalent(e, d) if evidence else None),
                          reference_probability=p, contextual_probability=q,
                          probability_shift=q-p if supported else None,
                          reference_brier=(p-truth[j])**2 if supported and truth[j] is not None else None,
                          contextual_brier=(q-truth[j])**2 if supported and truth[j] is not None else None))
    pairs = []
    for i, j in combinations(range(len(a)), 2):
        gap = _float(a[i]-a[j])
        new_gap = _float(b[i]-b[j])
        sign = int(gap > 0)-int(gap < 0)
        new_sign = int(new_gap > 0)-int(new_gap < 0)
        mixed = truth[i] != truth[j]
        direction = 1 if truth[i] else -1
        won, wins = sign*direction > 0, new_sign*direction > 0
        pairs.append(dict(**group, earlier=actions[i], later=actions[j], reference_gap=gap,
                          contextual_gap=new_gap, differential=_float(new_gap-gap),
                          order_changed=sign != new_sign, strict_reversal=sign*new_sign < 0,
                          tie_transition=(sign == 0) != (new_sign == 0),
                          reference_win=won if mixed else None, contextual_win=wins if mixed else None,
                          corruption=won and not wins if mixed else None,
                          correction=wins and not won if mixed else None))
    ref, _, _ = _choice(a, tau, policy)
    result = dict(**group, optimal_cost=best, cutoff=tau if policy == "first_above" else None,
                  contextual_cutoff=new_tau if policy == "first_above" else None)
    for name, scores, threshold in (("reference", a, tau), ("scores_only", b, tau),
                                    ("cutoff_only", a, new_tau), ("joint", b, new_tau)):
        k, fallback, count = _choice(scores, threshold, policy)
        ok, new_ok = truth[ref], truth[k]
        result[name] = dict(action=actions[k], position=k, examined=count, fallback=fallback,
                            feasible=new_ok, changed=k != ref, cost=opts[k],
                            regret=None if best is None else _float(opts[k]-best),
                            cost_change=None if best is None else _float(opts[k]-opts[ref]),
                            corruption=None if ok is None else ok and not new_ok,
                            correction=None if ok is None else not ok and new_ok,
                            net_harm=None if ok is None else int(ok)-int(new_ok))
        for j, item in enumerate(items):
            item[name+"_examined"] = j < count
            if policy == "first_above":
                item[name+"_accepted"] = scores[j] > threshold
                item[name+"_crossed"] = (a[j] > tau) != (scores[j] > threshold)
                old_right = (a[j] > tau) == truth[j]
                new_right = (scores[j] > threshold) == truth[j]
                item[name+"_corruption"] = old_right and not new_right if truth[j] is not None else None
                item[name+"_correction"] = new_right and not old_right if truth[j] is not None else None
                item[name+"_net_harm"] = int(old_right)-int(new_right) if truth[j] is not None else None
    return items, pairs, result


def _average(rows, field, weighting):
    groups = defaultdict(list)
    for r in rows:
        if r[field] is not None:
            groups[r["family"]].append(float(r[field]))
    n = sum(map(len, groups.values()))
    if not n:
        return None
    if weighting == "family":
        return _mean([_mean(z) for z in groups.values()])
    return fsum(fsum(z) for z in groups.values()) / n


def _distortion(rows, field, weighting):
    valid = [dict(family=r["family"], x=r[field], absolute=abs(r[field]),
                  pos=max(r[field], 0.), neg=min(r[field], 0.)) for r in rows if r[field] is not None]
    signed, magnitude, positive, negative = [_average(valid, name, weighting)
                                             for name in ("x", "absolute", "pos", "neg")]
    return dict(n=len(valid), families=len({r["family"] for r in valid}), signed=signed,
                absolute=magnitude, positive=positive, negative=negative,
                cancellation=1-abs(signed)/magnitude if magnitude else None)


def _summarize(items, pairs, menus, weighting, reference, policy):
    summary = {name: _distortion(items, name, weighting)
               for name in ("delta", "probability_shift", "margin_ratio", "equivalent")}
    avg = lambda rows, name: _average(rows, name, weighting)
    summary["outcome"] = {}
    for label, truth in (("success", True), ("failure", False)):
        subset = [r for r in items if r["feasible"] is truth]
        summary["outcome"][label] = _distortion(subset, "delta", weighting)
        summary["outcome"][label].update({k: avg(subset, k) for k in ("reference", "contextual")})
    pos, neg = summary["outcome"].values()
    separation = {name: None if not pos["n"] or not neg["n"] else pos[name]-neg[name]
                  for name in ("reference", "contextual", "signed")}
    summary["separation"] = separation
    scale = separation["reference"]
    for r in items:
        r["separation_ratio"] = (_float(r["delta"]/scale)
                                 if reference == "neutral" and scale is not None and scale > 0 else None)
    summary["separation_ratio"] = _distortion(items, "separation_ratio", weighting)
    summary["calibration"] = {k: avg(items, k) for k in ("reference_brier", "contextual_brier")}
    summary["calibration"]["n_labeled_pairs"] = sum(r["reference_brier"] is not None for r in items)
    summary["ranking"] = {k: avg(pairs, k) for k in
                          ("order_changed", "strict_reversal", "tie_transition", "reference_win",
                           "contextual_win", "corruption", "correction")}
    summary["ranking"].update(n=len(pairs), mixed=sum(p["reference_win"] is not None for p in pairs))
    summary["decisions"] = {}
    summary["candidate_decisions"] = {}
    for arm in ("reference", "scores_only", "cutoff_only", "joint"):
        flat = [dict(family=m["family"], **m[arm]) for m in menus]
        rates = {k: avg(flat, k) for k in
                 ("changed", "fallback", "feasible", "cost", "regret", "cost_change",
                  "corruption", "correction", "net_harm")}
        rates.update(n=len(flat), n_labeled=sum(r["feasible"] is not None for r in flat),
                     n_cost=sum(r["cost"] is not None for r in flat))
        if policy == "first_above":
            rates["crossing"] = avg(items, arm+"_crossed")
            exposed = [i for i in items if i["reference_examined"] or i[arm+"_examined"]]
            rates["exposed_crossing"] = avg(exposed, arm+"_crossed")
            rates["n_exposed"] = len(exposed)
            transitions = {name: avg(items, arm+"_"+name)
                           for name in ("accepted", "crossed", "corruption", "correction", "net_harm")}
            transitions.update(n=len(items), n_labeled=sum(i["feasible"] is not None for i in items))
            summary["candidate_decisions"][arm] = transitions
        summary["decisions"][arm] = rates
    return summary


def analyze(menus, *, model, instrument, reference, context, split,
            policy="first_above", weighting="pooled", calibration=None, evidence=None):
    """Analyze one fully paired comparison, retaining all replay rows and denominators."""
    _check(all(map(_text, (model, instrument, context))) and context != reference, "invalid comparison")
    _check(reference in ("neutral", "omitted"), "specify neutral or omitted reference")
    _check(split in ("exploration", "evaluation", "synthetic"), "require an evaluation split")
    _check(weighting in ("pooled", "family") and policy in ("first_above", "argmax"),
           "unknown weighting or policy")
    menus = list(menus)
    ids = {(m.family, m.state) for m in menus}
    _check(menus and len(ids) == len(menus), "empty panel or duplicate family/state")
    families = {m.family for m in menus}
    for fitted, purpose in ((calibration, "calibration"), (evidence, "evidence")):
        if fitted is not None:
            fitted.validate(model, instrument, families, purpose)
    _check(evidence is None or reference == "neutral", "evidence units need neutral reference")
    items, pairs, states = [], [], []
    for menu in menus:
        a, b, replay = _replay(menu, policy, reference, calibration, evidence)
        items.extend(a)
        pairs.extend(b)
        states.append(replay)
    provenance = dict(model=model, instrument=instrument, reference=reference, context=context,
                      split=split, policy=policy, weighting=weighting, n_families=len(families),
                      calibration=asdict(calibration) if calibration else None,
                      evidence=asdict(evidence) if evidence else None)
    summary = _summarize(items, pairs, states, weighting, reference, policy)
    scale = summary["separation"]["reference"]
    reasons = dict(
        probability_shift="no neutral development calibration" if calibration is None else
                          "one or both scores outside calibration support",
        equivalent="no qualified neutral evidence map" if evidence is None else
                   "starting evidence or shifted endpoint outside support",
        separation_ratio="requires neutral reference" if reference != "neutral" else
                         "missing outcome class" if scale is None else "nonpositive neutral separation",
        margin_ratio="requires neutral reference" if reference != "neutral" else
                     "policy has no cutoff" if policy == "argmax" else "zero neutral margin")
    summary["scale_status"] = {
        k: dict(supported=summary[k]["n"], total=len(items),
                exclusion_reason=reason if summary[k]["n"] < len(items) else None)
        for k, reason in reasons.items()}
    return dict(provenance=provenance, items=items, pairs=pairs, menus=states, summary=summary)


def common_support(reports, field):
    """Intersect support by paired item identity and return retained raw and scaled shifts."""
    _check(field in ("margin_ratio", "probability_shift", "equivalent", "separation_ratio"), "unsupported scale")
    reports = list(reports)
    _check(len(reports) >= 2, "need multiple reports")
    keys = ("instrument", "reference", "context", "split", "policy", "weighting")
    first = reports[0]["provenance"]
    panels = {}
    for report in reports:
        p = report["provenance"]
        _check(all(p[k] == first[k] for k in keys) and p["model"] not in panels, "incompatible panels")
        panel = {(r["family"], r["state"], r["action"]): r for r in report["items"]}
        _check(len(panel) == len(report["items"]), "duplicate item key")
        panels[p["model"]] = panel
    union = set.union(*(set(z) for z in panels.values()))
    shared = set.intersection(*(set(z) for z in panels.values()))
    for key in shared:
        _check(len({tuple(rows[key][k] for k in ("kind", "position", "feasible", "evidence"))
                    for rows in panels.values()}) == 1, "items differ across models")
    valid = sorted(k for k in shared if all(rows[k][field] is not None for rows in panels.values()))
    result = {}
    for model, rows in panels.items():
        retained = [rows[k] for k in valid]
        result[model] = dict(total=len(rows), supported=sum(r[field] is not None for r in rows.values()),
                             raw=_distortion(retained, "delta", first["weighting"]),
                             transformed=_distortion(retained, field, first["weighting"]))
    return dict(field=field, union=len(union), shared=len(shared), retained=len(valid),
                retained_sha256=_digest(valid), models=result)


def bootstrap(report, *, draws=4000, seed=2026122401):
    """Pointwise percentile intervals conditional on the fitted development maps."""
    p = report["provenance"]
    _check(p["split"] != "synthetic", "synthetic fixtures have no sampling intervals")
    _check(type(draws) is int and draws > 0, "need a positive draw count")
    items, menus, summary = report["items"], report["menus"], report["summary"]
    families = sorted({r["family"] for r in menus})
    n = len(families)
    index = {f: j for j, f in enumerate(families)}
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws)

    def mean(rows, getter):
        groups = [[] for _ in families]
        for r in rows:
            v = getter(r)
            if v is not None:
                groups[index[r["family"]]].append(float(v))
        sums = np.array([fsum(g) for g in groups])
        sizes = np.array(list(map(len, groups)))
        if p["weighting"] == "family":
            sums /= np.maximum(1, sizes)
            sizes = (sizes > 0).astype(int)
        den = weights @ sizes
        # Repeated non-binary fractions can acquire spurious variation when
        # multiplied and divided by different resampled family counts.
        first = next((g[0] for g in groups if g), None)
        if first is not None and all(v == first for g in groups for v in g):
            values = np.where(den > 0, first, np.nan)
        else:
            values = np.divide(weights @ sums, den, out=np.full(draws, np.nan), where=den > 0)
        return values, int((sizes > 0).sum())

    result = {}

    def put(name, estimate, values, support):
        valid = values[np.isfinite(values)]
        reason = None
        if estimate is None:
            reason = "undefined"
        elif support < 5:
            reason = "fewer than five contributing families"
        elif len(valid) < .95*draws:
            reason = "insufficient valid draws"
        elif np.ptp(valid) == 0:
            reason = "zero empirical spread"
        elif np.ptp(valid) <= 8 * ulp(float(np.max(np.abs(valid)))):
            # A relative machine-scale check covers nearly identical family
            # means assembled from different rows. There is no absolute floor.
            reason = "spread unresolved at floating-point precision"
        lo, hi = (None, None) if reason else map(float, np.quantile(valid, [.025, .975]))
        result[name] = dict(estimate=estimate, lower=lo, upper=hi, valid_draws=len(valid),
                            contributing_families=support, reason=reason)

    signed, count = mean(items, lambda r: r["delta"])
    absolute, _ = mean(items, lambda r: abs(r["delta"]))
    cancellation = 1-np.divide(abs(signed), absolute, out=np.full(draws, np.nan), where=absolute > 0)
    for name, values in (("signed", signed), ("absolute", absolute), ("cancellation", cancellation)):
        put(name, summary["delta"][name], values, count)
    for field in ("margin_ratio", "probability_shift", "equivalent"):
        values, support = mean(items, lambda r: None if r[field] is None else abs(r[field]))
        put(field+"_absolute", summary[field]["absolute"], values, support)
    for field in ("corruption", "correction", "net_harm", "cost_change", "regret", "changed"):
        values, support = mean(menus, lambda r: r["joint"][field])
        if field in ("corruption", "correction", "changed"):
            support = min(len({r["family"] for r in menus if r["joint"][field] is truth})
                          for truth in (True, False))
        elif field in ("net_harm", "cost_change"):
            support = len({r["family"] for r in menus if r["joint"][field]})
        put(field, summary["decisions"]["joint"][field], values, support)
    if p["policy"] == "first_above":
        values, support = mean(items, lambda r: r["joint_crossed"])
        support = min(len({r["family"] for r in items if r["joint_crossed"] is truth})
                      for truth in (True, False))
        put("crossing", summary["decisions"]["joint"]["crossing"], values, support)
        for field in ("corruption", "correction", "net_harm"):
            values, support = mean(items, lambda r: r["joint_"+field])
            if field == "net_harm":
                support = len({r["family"] for r in items if r["joint_net_harm"]})
            else:
                support = min(len({r["family"] for r in items if r["joint_"+field] is truth})
                              for truth in (True, False))
            put("candidate_"+field, summary["candidate_decisions"]["joint"][field], values, support)
    for field in ("corruption", "correction"):
        pairs = report["pairs"]
        values, _ = mean(pairs, lambda r: r[field])
        support = min(len({r["family"] for r in pairs if r[field] is truth}) for truth in (True, False))
        put("pair_"+field, summary["ranking"][field], values, support)
    for field, name in (("delta", "separation_change"), ("reference", "neutral_scale")):
        pos, n1 = mean(items, lambda r: r[field] if r["feasible"] is True else None)
        neg, n0 = mean(items, lambda r: r[field] if r["feasible"] is False else None)
        if name == "separation_change":
            put(name, summary["separation"]["signed"], pos-neg, min(n0, n1))
        else:
            scale = pos-neg
            ratio = np.divide(absolute, scale, out=np.full(draws, np.nan), where=scale > 0)
            if p["reference"] != "neutral":
                ratio[:] = np.nan
            put("separation_ratio_absolute", summary["separation_ratio"]["absolute"],
                ratio, min(n0, n1))
    return dict(draws=draws, seed=seed, confidence=.95, unit="family", metrics=result)


def numerical_audit(primary, rescore, *, tolerance):
    """Compare paired forward paths before interpreting a raw score or decision difference."""
    _check(_float(tolerance) >= 0, "invalid numerical tolerance")
    _check(primary["provenance"] == rescore["provenance"], "mismatched scoring design")
    keys = ("family", "state", "action", "position", "kind", "feasible", "cost", "evidence")
    state_keys = ("family", "state", "optimal_cost", "cutoff", "contextual_cutoff")
    for rows, fields in (("items", keys), ("menus", state_keys)):
        _check([tuple(r[k] for k in fields) for r in primary[rows]] ==
               [tuple(r[k] for k in fields) for r in rescore[rows]], "unpaired numerical comparison")
    delta = [abs(i["delta"]-j["delta"]) for i, j in zip(primary["items"], rescore["items"])]
    changed = {field: sum(i[field]["action"] != j[field]["action"]
                          for i, j in zip(primary["menus"], rescore["menus"]))
               for field in ("reference", "scores_only", "cutoff_only", "joint")}
    shifts = {}
    for field in ("margin_ratio", "equivalent", "probability_shift", "separation_ratio"):
        matched = [(i[field], j[field]) for i, j in zip(primary["items"], rescore["items"])]
        shifts[field] = dict(
            coverage_changes=sum((x is None) != (y is None) for x, y in matched),
            max_difference=max((abs(x-y) for x, y in matched if x is not None and y is not None),
                               default=None))
    return dict(n=len(delta), tolerance=float(tolerance), max_delta_difference=max(delta),
                n_exceeding=sum(d > tolerance for d in delta), changed_choices=changed,
                scales=shifts, scope="Paired recorded paths only. Apply the study's frozen gates.")


def planted():
    """Deterministic examples of measurement behavior, with no sampled model outcomes."""
    train = [Neutral("fixture", "sensor", f"train-{f}", str(z), score, int(z > 0), z)
             for f in range(8) for z, score in ((-1., -2.), (0., 0.), (1., 1.))]
    opts = dict(model="fixture", instrument="sensor", context="matching",
                reference="neutral", split="synthetic")
    curve = fit_evidence(train, qualified=True, gate_digest=_digest("synthetic gate"), min_slope=.1)
    cal = fit_calibration(train)
    baseline = (-.25, .25, -1.)
    alternatives = {"early": (.25, .25, -1.), "late": (-.25, .25, -.5),
                    "cancel": (.25, -.25, -1.), "zero": baseline, "cutoff_only": baseline}
    cases = {}
    for name, scores in alternatives.items():
        candidates = tuple(Candidate(f"a{j}", "tool", a, b, j == 1, [4., 0., 2.][j], 0.)
                           for j, (a, b) in enumerate(zip(baseline, scores)))
        menu = Menu("held-out", "state", candidates, 0., .25 if name == "cutoff_only" else None, 0.)
        rep = analyze([menu], **opts, calibration=cal, evidence=curve)
        cases[name] = rep
    assert cases["early"]["summary"]["delta"]["absolute"] == cases["late"]["summary"]["delta"]["absolute"]
    assert cases["early"]["menus"][0]["joint"]["cost_change"] == 4.
    assert cases["late"]["menus"][0]["joint"]["cost_change"] == 0.
    assert cases["cancel"]["summary"]["delta"]["cancellation"] == 1.
    assert cases["zero"]["summary"]["delta"]["cancellation"] is None
    assert cases["cutoff_only"]["menus"][0]["scores_only"]["changed"] is False
    assert cases["cutoff_only"]["menus"][0]["cutoff_only"]["changed"] is True
    return dict(synthetic=True, scope="Programmed examples only. No empirical estimates or sampling intervals.",
                compression=dict(negative_start=curve.equivalent(-.5, .5),
                                 positive_start=curve.equivalent(.5, .5),
                                 unsupported=curve.equivalent(.5, .75)), cases=cases)


def _write_examples(directory):
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    data = planted()
    (directory/"metrics.json").write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n")
    lines = ["# Programmed checks of fixed-state measurements", "",
             "All inputs are invented. These checks supply no model estimates or sampling intervals. "
             "The first action is infeasible, the second succeeds and the third is infeasible. "
             "The planner takes the first score strictly above zero and defaults to the first action "
             "if none exceed the cutoff. The reference chooses the second action.", "",
             "| Change | Mean shift | Mean absolute shift | Corruption | Additional cost |",
             "|---|---:|---:|---:|---:|"]
    for label, row in data["cases"].items():
        d = row["summary"]["delta"]
        policy = row["summary"]["decisions"]["joint"]
        lines.append(f'| {label} | {d["signed"]:.3f} | {d["absolute"]:.3f} | '
                     f'{policy["corruption"]:.0%} | {policy["cost_change"]:.1f} |')
    lines += ["", "A half-unit increase on the first candidate causes four units of regret. "
              "The same increase on the third candidate has no effect. In the cancellation case "
              "the first and second scores move in opposite directions. The mean is zero even "
              "though the selected action becomes infeasible. In the cutoff-only case all scores "
              "are unchanged and the cutoff rises to 0.25. Equality fails the strict test and "
              "the planner falls back to the first proposal.", "",
              "The programmed neutral response is twice as steep below zero as above it. "
              "An increase of 0.5 score units corresponds to 0.25 evidence units from an initial "
              "evidence value of −0.5 and 0.5 units from +0.5. A larger request that would exceed "
              "the observed range is left undefined. These are properties of the constructed map.", ""]
    (directory/"report.md").write_text("\n".join(lines))
    (directory/"SHA256SUMS").write_text("".join(
        f"{sha256((directory/f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md")))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Write deterministic measurement fixtures to a fresh directory")
    parser.add_argument("--out", required=True)
    _write_examples(parser.parse_args().out)
