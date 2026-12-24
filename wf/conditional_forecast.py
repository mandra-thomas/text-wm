"""Sealed forecast writer and separate outcome join for paired policy comparisons."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

LOCAL_EVENTS = ("cost_changed", "cost_worsened", "cost_improved", "corruption", "correction")
EVENTS = ("candidate_flip", "selection_switch", *LOCAL_EVENTS)
COSTS = ("local_cost_change", "episode_cost_change")
B = 4000
SEED = 2026122404
PENALTY = .01


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def digest(blob):
    return sha256(blob).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def fields(row, names):
    require(type(row) is dict and row.keys() == set(names), "missing or forbidden field")


def number(v):
    require(type(v) in (int, float) and math.isfinite(v), "nonfinite or nonnumeric input")
    return float(v)


def valid_id(v):
    return type(v) is str and v == v.strip() and bool(v)


def is_hash(v):
    return type(v) is str and re.fullmatch("[0-9a-f]{64}", v) is not None


def read(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "require a regular input file")
    raw = path.read_bytes()
    obj = json.loads(raw, object_pairs_hook=unique)
    encode(obj)  # refuse NaN and infinity, including overflow from numeric literals
    return obj, digest(raw)


def publish(path, data):
    path = Path(path)
    raw = encode(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(raw)
    # Exclusive publication, also if two callers race. Keep failed attempts.
    path.hardlink_to(handle.name)
    Path(handle.name).unlink()
    return digest(raw)


def manifest(obj):
    fields(obj, ("model", "instrument", "reference", "context", "target", "mode",
                 "generator_sha256", "synthetic", "cutoff", "nuisance", "roster"))
    require(all(valid_id(obj[k]) for k in ("model", "instrument", "context"))
            and obj["reference"] in ("omitted", "neutral")
            and obj["context"] != obj["reference"] and is_hash(obj["generator_sha256"])
            and type(obj["synthetic"]) is bool, "invalid provenance")
    require(obj["target"] in EVENTS+COSTS and obj["mode"] in ("prospective", "contemporaneous")
            and type(obj["nuisance"]) is bool, "invalid target or mode")
    require(not obj["nuisance"] or obj["mode"] == "contemporaneous", "prospective variants forbidden")
    number(obj["cutoff"])
    keys, families, histories = {}, {}, {}
    require(type(obj["roster"]) is list, "missing roster")
    for r in obj["roster"]:
        fields(r, ("family", "state", "history_sha256", "split", "actions", "focal"))
        seq = r["actions"]
        require(type(seq) is list and seq and all(map(valid_id, seq)) and len(set(seq)) == len(seq),
                "invalid ordered actions")
        require(valid_id(r["state"]) and valid_id(r["family"]) and is_hash(r["history_sha256"]),
                "invalid family, state or history")
        require((r["focal"] in seq if obj["target"] == "candidate_flip" else r["focal"] is None),
                "focal candidate mismatch")
        require(r["split"] in ("development", "evaluation"), "invalid split")
        require(families.setdefault(r["family"], r["split"]) == r["split"], "family overlap")
        require(histories.setdefault(r["history_sha256"], r["split"]) == r["split"],
                "history overlap")
        key = (r["family"], r["state"], r["focal"])
        require(key not in keys, "duplicate key")
        keys[key] = r
    require(all(list(families.values()).count(s) >= 2 for s in ("development", "evaluation")),
            "need disjoint family panels")
    # Multiple focal predictions for a menu must bind to the same ordered roster.
    menus = {}
    for r in keys.values():
        content = (r["history_sha256"], r["actions"])
        require(menus.setdefault((r["family"], r["state"]), content) == content,
                "inconsistent candidate roster")
    return {digest(encode(r)): r for r in keys.values()}


def panel(rows, spec, roster, split, labels=False):
    fields(rows, ("panel_sha256", "split", "rows"))
    require(rows["panel_sha256"] == digest(encode(spec)) and rows["split"] == split,
            "different panel or split")
    require(type(rows["rows"]) is list, "missing rows")
    expected = {k for k, r in roster.items() if r["split"] == split}
    result = {}
    names = ["reference"]
    if spec["mode"] == "contemporaneous":
        names.append("context")
        if spec["nuisance"]:
            names.append("variant")
    shared = {}
    for row in rows["rows"]:
        fields(row, ("id", "value") if labels else ("id", "actions", *names))
        key = row["id"]
        require(is_hash(key) and key in expected and key not in result, "duplicate or unexpected row")
        r = roster[key]
        if labels:
            value = number(row["value"])
            require(spec["target"] in COSTS or value in (0., 1.), "nonbinary event")
            result[key] = value
            continue
        require(row["actions"] == r["actions"], "ordered menu changed")
        for k in names:
            require(type(row[k]) is list and len(row[k]) == len(r["actions"]), "incomplete scores")
            for v in row[k]:
                number(v)
        content = [row[k] for k in names]
        require(shared.setdefault((r["family"], r["state"]), content) == content,
                "conflicting repeated menu")
        result[key] = row
    require(result.keys() == expected, "missing expected row")
    return result


def pick(margins):
    return next((j for j, x in enumerate(margins) if x > 0), 0)


def features(row, r, cutoff):
    a = np.asarray(row["reference"], float)
    m = a-cutoff
    chosen = pick(m)
    focal = chosen if r["focal"] is None else r["actions"].index(r["focal"])
    x = dict(size=len(m), focal_rank=focal+1, accepted=int(sum(m > 0)),
             fallback=int(not np.any(m > 0)), first_rank=chosen+1,
             top_gap=np.ptp(np.sort(a)[-2:]))
    def add(name, values):
        x.update({name+"_"+suffix: float(v) for suffix, v in
                  (("focal", values[focal]), ("selected", values[chosen]),
                   ("mean", np.mean(values)), ("min", min(values)), ("max", max(values)))})
    add("score", a)
    add("margin", m)
    add("distance", abs(m))
    levels = {"margin":dict(x)}
    if "context" in row:
        b = np.asarray(row["context"], float)
        add("shift", b-a)
        levels["signed"] = dict(x)
        add("magnitude", abs(b-a))
        levels["absolute"] = dict(x)
        x["crossed"] = np.mean((a > cutoff) != (b > cutoff))
        x["changed_pick"] = int(chosen != pick(b-cutoff))
        add("relative_shift", (b-a)-(b[chosen]-a[chosen]))
        levels["geometry"] = dict(x)
        if "variant" in row:
            v = np.asarray(row["variant"], float)
            add("variant", v)
            levels["raw_variant"] = dict(x)
            add("disagreement", abs(v-a))
            levels["nuisance"] = dict(x)
    return levels


def fit_predict(x, y, w, test, event):
    center = np.einsum("i,ij->j", w, x)
    scale = np.sqrt(np.einsum("i,ij->j", w, (x-center)**2))
    keep = (np.ptp(x, axis=0) > 0) & (scale > 0)
    def design(z):
        return np.column_stack([np.ones(len(z)), (z[:, keep]-center[keep])/scale[keep]])
    a, b = design(x), design(test)
    if event:
        def objective(beta):
            logits = np.einsum("ij,j->i", a, beta)
            val = math.fsum(w*np.logaddexp(0., (1-2*y)*logits)) + PENALTY * math.fsum(beta[1:]**2)
            grad = np.einsum("ij,i->j", a, w*(expit(logits)-y))
            grad[1:] += 2*PENALTY*beta[1:]
            return val, grad
        opt = minimize(objective, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B",
                       options={"ftol":1e-13, "gtol":1e-9, "maxiter":1000})
        require(opt.success and np.max(abs(opt.jac)) < 1e-6, "optimizer failed to converge")
        beta = opt.x
    else:
        penalty = np.diag([0.]+[PENALTY]*(a.shape[1]-1))
        beta = np.linalg.solve(np.einsum("ij,ik,i->jk", a, a, w)+penalty,
                               np.einsum("ij,i->j", a, w*y))
    logits = np.einsum("ij,j->i", b, beta)
    require(np.isfinite(logits).all(), "nonfinite prediction")
    return (expit(logits) if event else logits), dict(center=center.tolist(), scale=scale.tolist(),
        keep=keep.tolist(), coefficients=beta.tolist())


def freeze(spec_path, dev_visible, dev_outcomes, eval_visible, out):
    """There is deliberately no evaluation-outcome argument on this path."""
    paths = [Path(p) for p in (spec_path, dev_visible, dev_outcomes, eval_visible)]
    require(len({(p.stat().st_dev, p.stat().st_ino) for p in paths}) == 4, "linked input panels")
    (spec, sd), (dv, vd), (dy, yd), (ev, ed) = map(read, paths)
    roster = manifest(spec)
    train = panel(dv, spec, roster, "development")
    labels = panel(dy, spec, roster, "development", True)
    test = panel(ev, spec, roster, "evaluation")
    ids, future = sorted(train), sorted(test)
    switch = None
    if spec["mode"] == "contemporaneous":
        check_local(spec["target"], [labels[k] for k in ids],
                    [switched(train[k], spec["cutoff"]) for k in ids])
        switch = [switched(test[k], spec["cutoff"]) for k in future]
        if spec["target"] in ("candidate_flip", "selection_switch"):
            for k in ids:
                require(labels[k] == reconstruct(spec, train[k], roster[k]), "development replay mismatch")
    y = np.array([labels[k] for k in ids])
    event = spec["target"] in EVENTS
    require(not event or len(set(y)) == 2, "single development event class")
    groups = Counter(roster[k]["family"] for k in ids)
    w = np.array([1/len(groups)/groups[roster[k]["family"]] for k in ids])
    sizes = np.array([len(roster[k]["actions"]) for k in ids])
    rate = float(np.average(y, weights=w))
    rates = size_rates(y, sizes, w)
    estimates = {"constant":[rate]*len(future),
                 "size":[rates.get(len(roster[k]["actions"]), rate) for k in future]}
    fits = {"constant":rate, "size":rates}
    if not event:
        estimates["zero"] = [0.]*len(future)
    X = {k: features(row, roster[k], spec["cutoff"]) for k,row in {**train, **test}.items()}
    for level in X[ids[0]]:
        names = sorted(X[ids[0]][level])
        def matrix(keys):
            return np.asarray([[X[k][level][name] for name in names] for k in keys], float)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            pred, fit = fit_predict(matrix(ids), y, w, matrix(future), event)
        estimates[level] = pred.tolist()
        fits[level] = dict(fit, names=names)
    if spec["mode"] == "contemporaneous" and spec["target"] in ("candidate_flip","selection_switch"):
        estimates["reconstruction"] = [reconstruct(spec, test[k], roster[k]) for k in future]
    forecast = dict(spec=spec, selected_action_changed=switch, fits=fits, fit_sha256=digest(encode(fits)),
                    inputs=dict(spec=sd, development=vd, labels=yd, evaluation=ed),
                    code_sha256=digest(Path(__file__).read_bytes()), penalty=PENALTY, ids=future,
                    predictions=estimates, prediction_sha256=digest(encode(estimates)))
    return publish(out, forecast)


def size_rates(y, sizes, w):
    """Condition the original family-weighted distribution on each menu size."""
    return {int(n):float(np.average(y[sizes == n], weights=w[sizes == n])) for n in sorted(set(sizes))}


def switched(row, cutoff):
    return pick(np.asarray(row["reference"])-cutoff) != pick(np.asarray(row["context"])-cutoff)


def check_local(target, values, switch):
    if target in (*LOCAL_EVENTS, "local_cost_change"):
        require(len(values) == len(switch) and all(flip or value == 0 for value, flip in zip(values, switch)),
                "same selected action requires zero local change")


def reconstruct(spec, row, r):
    a, b = [np.asarray(row[k], float)-spec["cutoff"] for k in ("reference","context")]
    if spec["target"] == "selection_switch":
        return int(pick(a) != pick(b))
    j = r["actions"].index(r["focal"])
    return int((a[j] > 0) != (b[j] > 0))


def evaluate(frozen, expected_sha256, outcomes, out):
    """Validate the pre-outcome commitment before reading the evaluation labels."""
    result, observed = read(frozen)
    require(is_hash(expected_sha256) and observed == expected_sha256, "forecast commitment changed")
    spec = result["spec"]
    roster = manifest(spec)
    predictions, ids = result["predictions"], result["ids"]
    require(digest(encode(result["fits"])) == result["fit_sha256"]
            and digest(encode(predictions)) == result["prediction_sha256"]
            and result["code_sha256"] == digest(Path(__file__).read_bytes()), "fit, predictions or code changed")
    require(ids == sorted(k for k,r in roster.items() if r["split"] == "evaluation"), "incomplete IDs")
    event = spec["target"] in EVENTS
    for values in predictions.values():
        require(len(values) == len(ids) and all(math.isfinite(number(x)) and
                (not event or 0 <= x <= 1) for x in values), "invalid predictions")
    switch = result["selected_action_changed"]
    if spec["mode"] == "contemporaneous":
        require(type(switch) is list and len(switch) == len(ids) and all(type(v) is bool for v in switch),
                "missing switch reconstruction")
    else:
        require(switch is None, "prospective target access")
    labels, ld = read(outcomes)
    actual = panel(labels, spec, roster, "evaluation", True)
    y = np.array([actual[k] for k in ids])
    if switch is not None:
        check_local(spec["target"], y, switch)
    if "reconstruction" in predictions:
        require(np.array_equal(y, predictions["reconstruction"]), "evaluation replay mismatch")
    families = sorted({roster[k]["family"] for k in ids})
    index = np.asarray([families.index(roster[k]["family"]) for k in ids])
    n = len(families)
    counts = np.bincount(index)
    weights = np.random.default_rng(SEED).multinomial(n, [1/n]*n, size=B)
    def means(v):
        return np.bincount(index, weights=v)/counts
    def ci(v):
        estimate = float(v.mean())
        bounds = None
        if n >= 5 and np.ptp(v) > 8*math.ulp(float(np.max(abs(v)))):
            bounds = np.quantile(np.einsum("ij,j->i", weights, v) / n, [.025, .975]).tolist()
        return dict(mean=estimate, ci95=bounds)
    losses, calibration, impossible = {}, {}, {}
    for name, vals in predictions.items():
        z = np.asarray(vals, float)
        if event:
            p = np.where(y == 1, z, 1-z)
            impossible[name] = int(sum(p == 0))
            loss = {"brier":means((z-y)**2)}
            if not impossible[name]:
                terms = np.empty_like(z)
                terms[y == 1] = -np.log(z[y == 1])
                terms[y == 0] = -np.log1p(-z[y == 0])
                loss["log"] = means(terms)
            bins = np.minimum((5*z).astype(int), 4)
            calibration[name] = []
            for j in sorted(set(bins)):
                mask = bins == j
                rw = 1/counts[index[mask]]
                calibration[name].append(dict(bin=int(j), rows=int(sum(mask)),
                    forecast=float(np.average(z[mask],weights=rw)),
                    observed=float(np.average(y[mask],weights=rw))))
        else:
            loss = {"mae":means(abs(z-y)), "mse":means((z-y)**2), "bias":means(z-y)}
        losses[name] = loss
    summary = {}
    for name, loss in losses.items():
        comparisons = {}
        for base in ("constant", "size", "margin", "zero"):
            if base in losses and base != name:
                comparisons[base] = {k:ci(v-losses[base][k]) for k,v in loss.items()
                                     if k in losses[base]}
        summary[name] = dict(losses={k:ci(v) for k,v in loss.items()}, minus=comparisons)
    data = dict(forecast_sha256=observed, outcomes_sha256=ld, target=spec["target"],
        mode=spec["mode"], synthetic=spec["synthetic"], model=spec["model"],
        instrument=spec["instrument"], reference=spec["reference"], context=spec["context"],
        families=n, units=len(ids), bootstrap_draws=B, seed=SEED, summary=summary,
        observed_mean=float(means(y).mean()), events=int(y.sum()) if event else None,
        single_evaluation_class=event and len(set(y)) == 1,
        impossible_event_predictions=impossible, calibration=calibration)
    return publish(out, data)


def example(mode="prospective", target="corruption", nuisance=False):
    """Controlled ordered menus, with private development and evaluation values separated."""
    synthetic = dict(model="fixture", instrument="scripted", context="true", reference="omitted",
                     generator_sha256=digest(b"scripted-menu-v1"), synthetic=True, target=target,
                     mode=mode, cutoff=0., nuisance=nuisance, roster=[])
    data = defaultdict(list)
    for j in range(48):
        split = "development" if j < 32 else "evaluation"
        for h in range(1+j%3):
            actions = ["first", "second", "third"]
            r = dict(family=f"f{j}", state=f"s{h}", history_sha256=digest(encode([j,h])),
                     split=split, actions=actions, focal="first" if target == "candidate_flip" else None)
            synthetic["roster"].append(r)
            k = digest(encode(r))
            a = np.array([((j*3+h)%7-3)/2, .25, -1.])
            b = a + [1 if (j+h)%2 else -1, 0, 0]
            i, l = pick(a), pick(b)
            good = [bool((j//2+h)%2), not bool((j//2+h)%2), True]
            values = dict(candidate_flip=(a[0] > 0) != (b[0] > 0), selection_switch=i != l,
                          cost_changed=i != l, corruption=good[i] and not good[l],
                          correction=not good[i] and good[l])
            # A one-decision scripted episode. Each rendering is a separate visit.
            change = (int(good[i])-int(good[l]))*(1+j%3)
            values.update(local_cost_change=change, episode_cost_change=change,
                          cost_worsened=change > 0, cost_improved=change < 0)
            row = dict(id=k, actions=actions, reference=a.tolist())
            if mode == "contemporaneous":
                row["context"] = b.tolist()
                if nuisance:
                    row["variant"] = (a + [.125*(-1)**h, .25, -.25]).tolist()
            data[split].append(row)
            data[split+"_outcomes"].append(dict(id=k, value=int(values[target])))
    return synthetic, {k:dict(panel_sha256=digest(encode(synthetic)), split=k.split("_")[0], rows=v)
                       for k,v in data.items()}


def planted(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for mode in ("prospective", "contemporaneous"):
            for target in ("corruption", "selection_switch", "cost_worsened", "cost_improved", "episode_cost_change"):
                folder = root/(mode+"-"+target)
                spec, datasets = example(mode, target, mode == "contemporaneous")
                publish(folder/"spec", spec)
                for k in ("development", "development_outcomes", "evaluation"):
                    publish(folder/k, datasets[k])
                pin = freeze(folder/"spec", folder/"development", folder/"development_outcomes",
                             folder/"evaluation", folder/"frozen")
                publish(folder/"eval_labels", datasets["evaluation_outcomes"])
                evaluate(folder/"frozen", pin, folder/"eval_labels", folder/"result")
                checks[folder.name] = read(folder/"result")[0]
    publish(out/"metrics.json", dict(synthetic=True, runs=checks))
    text = """# Forecast contract validation

Every result is synthetic. The fixture creates 32 development and 16 evaluation families with one to three paired menus per family. Each menu defines a one-decision episode. The writer freezes ten panels, crossing prospective and contemporaneous inputs with selected-action corruption, selection switches, local cost increases, local cost decreases and signed episode cost. Outcomes are written separately after the prediction commitment.

All ten joins completed. Current contextual scores reconstruct switches exactly under the common cutoff. The prospective feature panel contains only reference scores and the ordered menu. The loss estimates and nominal paired family intervals in metrics.json exercise the evaluation calculations. They carry no evidence of predictive value, model competence, mitigation success or attainable precision in a real environment.
"""
    (out/"report.md").write_text(text)
    (out/"SHA256SUMS").write_text("".join(digest((out/name).read_bytes())+"  "+name+"\n"
                                            for name in ("metrics.json", "report.md")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, args in (("freeze", ("spec_path","dev_visible","dev_outcomes","eval_visible","out")),
                       ("evaluate", ("frozen","expected_sha256","outcomes","out")),
                       ("planted", ("out",))):
        cmd = commands.add_parser(name)
        for arg in args:
            cmd.add_argument(arg)
    args = vars(p.parse_args())
    task = args.pop("command")
    result = {"freeze":freeze,"evaluate":evaluate,"planted":planted}[task](**args)
    if result:
        print(result)


if __name__ == "__main__":
    main()
