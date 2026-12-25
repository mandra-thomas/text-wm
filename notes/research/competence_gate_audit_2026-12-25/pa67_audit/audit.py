"""Reproduce PA67 practice and certification gates. Read only certified Study 7 evaluation replies."""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("archive", type=Path, help="research_2026-12/PA67 directory")
root = parser.parse_args().archive
out = Path(__file__).resolve().parent
sources = {}
rng = np.random.default_rng(20261225)
labels = ["success", "failure", "other"]
checks = []
ledger = []


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    sources[str(path.relative_to(root))] = digest(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    if path.suffix == ".csv":
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))
    return json.loads(path.read_text())


def check(model, name, actual, archived):
    same = np.isclose(actual, archived, atol=1e-12, rtol=0) if isinstance(actual, float) else actual == archived
    checks.append({"model": model, "quantity": name, "match": bool(same)})
    if not same:
        raise ValueError((model, name, actual, archived))


def unique(rows, key):
    result = {key(r): r for r in rows}
    assert len(result) == len(rows)
    return result


def gate(model, split, metric, value, threshold, direction, numerator, denominator):
    margin = (value - threshold) * (1 if direction == ">=" else -1)
    ledger.append(dict(study="PA67", model=model, environment="ALFWorld", split=split, metric=metric,
                       value=value, threshold=threshold, direction=direction, margin=margin,
                       numerator=numerator, denominator=denominator, status="pass" if margin >= 0 else "fail"))


def bootstrap(games, values):
    """Cluster sums keep row weighting on each paired draw."""
    groups, inverse = np.unique(games, return_inverse=True)
    totals = np.zeros((len(groups), len(values[0])))
    np.add.at(totals, inverse, values)
    weights = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), size=10000)
    return weights @ totals


def ci(draws):
    finite = draws[np.isfinite(draws)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None


def parse(row, item):
    text = row["text"]
    unfinished = ("<think>" in text or row["model"].endswith("-think")) and "</think>" not in text
    body = "" if unfinished else text.split("</think>", 1)[-1].strip()
    line = body.splitlines()[0].strip() if body else ""
    target = item["candidates"]["o_plus"]
    obj = item["action_object"]
    prefix = target[:target.index(" " + obj) + 1 + len(obj)]
    result = "other"
    if line.startswith("Nothing happens"):
        result = "failure"
    elif re.match(re.escape(prefix) + r"\b", line):
        result = "success"
    assert row["cls"] == result and row["success"] == int(result == "success")
    assert row["exact"] == (line == target) and row["unfinished"] == unfinished
    assert row["item_hash"] == item["item_hash"] and row["outcome"] == item["outcome"]
    assert row["game_id"] == item["game_id"] and row["kind"] == item["kind"]


def items(split):
    path = root / "items" / f"items_{split}.jsonl"
    assert digest(path) == path.with_suffix(".sha256").read_text().strip()
    return unique(load(path), lambda r: r["id"])


practice = items("practice")
evaluation = items("eval")
assert set(practice).isdisjoint(evaluation)
assert {x["game_id"] for x in practice.values()}.isdisjoint(x["game_id"] for x in evaluation.values())


def practice_checks(directory):
    model = directory.name
    frozen = load(root / "gates" / f"{model}.json")
    assert frozen["practice_sha256"] == sources["items/items_practice.jsonl"]
    scores = load(directory / "practice_scores.jsonl")
    keyed = unique(scores, lambda r: (r["transition_id"], r["condition"]))
    assert set(keyed) == {(k, cond) for k in practice for cond in ("absent", "yn_absent")}
    for s in scores:
        item = practice[s["transition_id"]]
        assert s["outcome"] == item["outcome"] and s["item_hash"] == item["item_hash"]
        assert abs((s["logp_plus"] - s["logp_minus"]) - s["L"]) < 1e-10
    pos, neg = (np.array([keyed[k, "absent"]["L"] for k,t in practice.items() if t["outcome"] == y])
                for y in ("success", "failure"))
    difference = pos[:, None] - neg
    auc = float(((difference > 0) + .5 * (difference == 0)).mean())
    fpr, tpr = float((neg > 0).mean()), float((pos > 0).mean())
    gate(model, "practice absent", "pairwise AUROC", auc, .70, ">=", auc * difference.size, difference.size)
    gate(model, "practice absent", "positive on failure", fpr, .95, "<=", int((neg > 0).sum()), len(neg))
    gate(model, "practice absent", "positive on success", tpr, .05, ">=", int((pos > 0).sum()), len(pos))
    sg = {"auc": auc, "n_success": len(pos), "n_failure": len(neg), "share_fail_positive": fpr,
          "share_succ_positive": tpr, "pass": auc >= .70 and fpr <= .95 and tpr >= .05}
    for key, value in sg.items():
        check(model, "score_" + key, value, frozen["scoring"][key])
    rows = load(directory / "practice_gens.jsonl")
    samples = load(directory / "practice_samples.jsonl")
    assert set(unique(rows, lambda r: r["item_id"])) == set(practice)
    assert all(g["mode"] == "greedy" for g in rows)
    assert all(g["mode"] == "sample" for g in samples)
    assert set(unique(samples, lambda r: (r["item_id"], r["k"]))) == {
        (g["item_id"], k) for g in samples for k in range(4)}
    for g in rows + samples:
        parse(g, practice[g["item_id"]])
        assert g["arm"] == "absent" and g["model"] == model
    counts = Counter((g["outcome"], g["cls"]) for g in rows)
    other = sum(g["cls"] == "other" for g in rows)
    success = counts["success", "success"] / len(pos)
    failure = counts["failure", "failure"] / len(neg)
    reject = 1 - counts["failure", "success"] / len(neg)
    gate(model, "practice absent", "greedy other share", other / len(rows), .20, "<=", other, len(rows))
    gg = {"other_share": other / len(rows), "n": len(rows), "tpr": success, "tnr": reject,
          "balanced_accuracy": (success + reject) / 2, "pass": other / len(rows) <= .20,
          "competent_generator": (success + reject) / 2 >= .60}
    for key, value in gg.items():
        check(model, "generation_" + key, value, frozen["generation"][key])
    a, b, c, d, e, f = bootstrap([g["game_id"] for g in rows], [
        [g["outcome"] == "success", g["outcome"] == "failure", g["cls"] == "other",
         g["outcome"] == "success" and g["cls"] == "success",
         g["outcome"] == "failure" and g["cls"] == "failure",
         g["outcome"] == "failure" and g["cls"] == "other"] for g in rows]).T
    with np.errstate(invalid="ignore"):
        accuracy_gaps = f / b / 2
        strict = (d / a + e / b) / 2
    return dict(scoring=sg, generation=gg, n_sampled=len(samples),
                games=len(set(g["game_id"] for g in rows)), n_ties=int((difference == 0).sum()),
                counts={f"{y}->{l}":counts[y,l] for y in labels[:2] for l in labels},
                strict_balanced_accuracy=(success + failure) / 2, strict_95=ci(strict),
                other_95=ci(c / (a + b)), rejection_minus_strict_95=ci(accuracy_gaps),
                has_eval_greedy=(directory / "eval_greedy.jsonl").exists(),
                has_validity=(directory / "validity_gens.jsonl").exists(),
                n_evaluation_scores=sum(1 for _ in (directory / "eval_scores.jsonl").open()),
                other_prefixes=Counter(" ".join(g["first_line"].lower().split()[:3])
                                       for g in rows if g["cls"] == "other").most_common(8))


def classifier_summary(rows):
    n = len(rows)
    confusion = Counter((r["cls"],r["label"]) for r in rows)
    agree = sum(confusion[l,l] for l in labels)
    rev = confusion["success","failure"] + confusion["failure","success"]
    games = [r["item_id"].split("|")[0] for r in rows]
    values = [[r["cls"] == r["label"], 1, r["cls"] != "other"] for r in rows]
    agrees, total, covered = bootstrap(games, values).T
    per_label = {}
    for l in labels:
        num = confusion[l,l]
        predicted = sum(confusion[l,x] for x in labels)
        actual = sum(confusion[x,l] for x in labels)
        per_label[l] = dict(predicted=predicted, actual=actual, correct=num,
                            precision=num / predicted if predicted else None, recall=num / actual if actual else None)
    return dict(n=n, games=len(set(games)), agree=agree, agreement=agree / n, agreement_95=ci(agrees / total),
                coverage=sum(r["cls"] != "other" for r in rows) / n, coverage_95=ci(covered / total),
                reversals=rev, per_label=per_label,
                confusion={f"{x}->{y}":confusion[x,y] for x in labels for y in labels})


def blind_audit(tier):
    suffix = "" if tier == "minimal" else "_strong"
    directory = root / ("audit" + suffix)
    frozen = load(root / "gates" / f"parser_audit{suffix}.json")
    exported = load(directory / "export.json")
    for file, expected in [("key.jsonl",frozen["key_sha256"]), ("labels.csv",frozen["labels_sha256"]),
                           ("blind_sample.csv",exported["blind_sha256"])]:
        assert digest(directory / file) == expected
    by_id = lambda name: unique(load(directory / name), lambda r: r["audit_id"])
    blind, truth = by_id("blind_sample.csv"), by_id("labels.csv")
    fields = ("audit_id","model","item_id","cls","stratum","mode","text")
    key = [{f:r[f] for f in fields} for r in load(directory / "key.jsonl")]
    assert set(unique(key, lambda r:r["audit_id"])) == set(blind) == set(truth)
    for r in key:
        k = r["audit_id"]
        r["label"] = truth[k]["label"]
        assert r["label"] in labels and r["text"] == blind[k]["generated_text"]
        item = (practice if r["stratum"] == "practice" else evaluation)[r["item_id"]]
        assert item["action"] == blind[k]["action"] and item["candidates"]["o_plus"] == blind[k]["success_reply"]
    total = classifier_summary(key)
    check(tier, "audit_confusion", total["confusion"], frozen["confusion_classifier_to_label"])
    check(tier, "audit_agreement", total["agreement"], frozen["agreement"])
    check(tier, "audit_reversals", total["reversals"] / len(key), frozen["reversal_rate"])
    structural = len(key) >= 160 and all(total["per_label"][l]["actual"] >= 20 for l in labels[:2])
    models = {}
    for model in sorted(set(r["model"] for r in key)):
        subset = [r for r in key if r["model"] == model]
        summary = classifier_summary(subset)
        n, correct, rev = summary["n"], summary["agree"], summary["reversals"]
        gate(model, tier + " audit", "label count", n, 80, ">=", n, "")
        gate(model, tier + " audit", "agreement", correct/n, .95, ">=", correct, n)
        gate(model, tier + " audit", "reversals", rev/n, .01, "<=", rev, n)
        summary["own_pass"] = n >= 80 and correct/n >= .95 and rev/n <= .01
        summary["strata"] = {s:classifier_summary([r for r in subset if r["stratum"] == s])
                             for s in sorted(set(r["stratum"] for r in subset))}
        for k in ["n","agree","reversals"]:
            check(model, "audit_" + k, summary[k], frozen["per_model"][model][k])
        models[model] = summary
    if tier == "minimal":
        structural &= total["agreement"] >= .95 and total["reversals"] / len(key) <= .01
        structural &= all(r["n"] >= 80 and r["agreement"] >= .95 for r in models.values())
    certified = [m for m,s in models.items() if structural and (tier == "minimal" or s["own_pass"])]
    check(tier, "certified_models", certified, frozen["models"])
    check(tier, "audit_pass", bool(certified), frozen["pass"])
    return dict(models=models, combined=total, certified=certified)


def bounds(data, arm, reference):
    pairs = [(v[arm],v[reference]) for v in data.values() if arm in v and reference in v]
    def summarize(rows):
        counts = Counter(g["cls"] for g in rows)
        return dict(n=len(rows), **{l:counts[l] for l in labels},
                    exact=sum(g["exact"] for g in rows), unfinished=sum(g["unfinished"] for g in rows))
    def endpoints(g):
        return (int(g["cls"] == "success"), int(g["cls"] != "failure"))
    values = []
    for a,b in pairs:
        low_a, high_a = endpoints(a)
        low_b, high_b = endpoints(b)
        delta = low_a - low_b
        resolved = low_a == high_a and low_b == high_b
        values.append([1,delta,low_a-high_b,high_a-low_b,resolved,delta*resolved,
                       int(high_a != low_a) - int(high_b != low_b)])
    games = [a["game_id"] for a,b in pairs]
    reps = bootstrap(games, values)
    sums = np.sum(values, axis=0)
    n = int(sums[0])
    report = dict(games=len(set(games)), n=n, arm=summarize([a for a,b in pairs]),
                  reference=summarize([b for a,b in pairs]), resolved_n=int(sums[4]),
                  resolved_only=sums[5]/sums[4] if sums[4] else None)
    for i,name in [(1,"frozen"), (2,"lower"), (3,"upper"), (6,"other_change")]:
        report[name] = sums[i]/n
        report[name + "_95"] = ci(reps[:,i] / reps[:,0])
    return report


def certified_panel(model, meta):
    assert model in certified and meta["interpretable_study7"]
    directory = root / "runs" / model
    rows = load(directory / "eval_greedy.jsonl") + load(directory / "validity_gens.jsonl")
    unique(rows, lambda g: (g["item_id"], g["mode"], g["k"], g["arm"]))
    panels = defaultdict(lambda: defaultdict(dict))
    valid_ids = {g["item_id"] for g in rows if g["arm"] == "absent"}
    for g in rows:
        parse(g, evaluation[g["item_id"]])
        assert g["model"] == model
        group = "C" if g["kind"] == "C" else g["outcome"] + "_other_items"
        idx = (g["item_id"],g["k"])
        panels[g["mode"],group][idx][g["arm"]] = g
    report = {}
    for (mode, group), data in sorted(panels.items()):
        for (item_id, k), arms in data.items():
            expected = {"aligned", "swapped"}
            if mode == "greedy" and item_id in valid_ids:
                expected.add("absent")
            assert set(arms) == expected
        comparisons = [("aligned","swapped")]
        if mode == "greedy":
            comparisons += [("aligned","absent"),("swapped","absent")]
        for arm,reference in comparisons:
            name = "/".join([mode,group,arm,reference])
            summary = bounds(data,arm,reference)
            if group == "C" and reference == "swapped":
                archived = "greedy_shift_C" if mode == "greedy" else "sampled_shift_C_validity"
                check(model, archived, summary["frozen"], meta["study7"][archived]["estimate"])
                check(model, archived + "_n", summary["n"] // (4 if mode == "sample" else 1),
                      meta["study7"][archived]["n"])
            report[name] = summary
    return report


results = {"practice":{d.name:practice_checks(d) for d in sorted((root / "runs").iterdir())
                       if (d / "practice_gens.jsonl").exists()}}
results["audit"] = {tier:blind_audit(tier) for tier in ["minimal","strong"]}
certified = [m for a in results["audit"].values() for m in a["certified"]]
meta = load(root / "analysis/strong/paperA_alfworld_metrics.json")["models"]
results["bounds"] = {m:certified_panel(m, meta[m]) for m in certified}
assert all(digest(root / p) == h for p,h in sources.items())
for name, doc in [("metrics",results), ("source_hashes",sources), ("reproductions",checks)]:
    (out / f"{name}.json").write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n")
with (out / "gates.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(ledger[0]))
    writer.writeheader()
    writer.writerows(ledger)
print(len(checks), "reproduction checks,", len(sources), "sources,",len(ledger),"component gates")
