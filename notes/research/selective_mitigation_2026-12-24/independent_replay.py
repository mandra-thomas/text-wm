"""Independent, deterministic LS replay from the world and calibration specification.

Run from a clone containing COMMIT. The only original code invoked is the pinned
prompt renderer and its world dependency, in a temporary isolated interpreter,
to check prompt identity. Statistical calculations are implemented here.

load_model(path) returns flat arrays ordered by item, h, q, s in that order,
where h is H0 Hn Hf Hs, q ascends -2..2, s is +1 (A) then -1 (B).
Ls/Bs are success-question Yes minus No log probabilities. Lf/Bf reverse the
failure question (No minus Yes). crossfit returns (prediction, neutral, fits).
The same arrays plus {regime}__{method} and {regime}__neutral are saved as NPZ.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.special import expit
from scipy.stats import t

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source/notes/research/LS_analysis"
COMMIT = "a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7"
HIST = ("H0", "Hn", "Hf", "Hs")
QS = (-2, -1, 0, 1, 2)
MODELS = ("gemma4-31b-it", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct",
          "qwen3-8b", "qwen3.5-9b", "qwen3.8-27b")
METHODS = ("blind", "ordinary", "subtraction", "projected", "rule")
REGIMES = ("uncalibrated", "open", "all")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def unique(pairs):
    d = dict(pairs)
    check(len(d) == len(pairs), "duplicate JSON object key")
    return d


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=unique)


def verify_source(source):
    manifest = source / 'SHA256SUMS_ALL'
    pinned = subprocess.check_output(["git", "show", f"{COMMIT}:notes/research/LS_analysis/SHA256SUMS_ALL"])
    check(manifest.read_bytes() == pinned, "manifest differs from pinned commit")
    entries = {}
    for line in pinned.decode().splitlines():
        digest, name = line.split(maxsplit=1)
        check(name not in entries and sha(source / name) == digest, name)
        entries[name] = digest
    return {"manifest": sha(manifest), "archive": entries, "commit": COMMIT}


def render_identity():
    """Recreate all evaluation/practice prompt hashes from the original renderer."""
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / 'wf/research/ls'
        pkg.mkdir(parents=True)
        for p in [pkg, pkg.parent, pkg.parent.parent]:
            (p / '__init__.py').touch()
        digests = {}
        for name in ("world.py", "build.py", "frozen.json"):
            path = pkg / name
            path.write_bytes(subprocess.check_output(["git", "show", f"{COMMIT}:wf/research/ls/{name}"]))
            digests[name] = sha(path)
        code = '''
import sys,json
sys.path.insert(0,sys.argv[1])
from wf.research.ls import build as b
out={}
for part in ["evaluation","practice"]:
    arms=b.PARTITION_ARMS[part]
    items=b.items_for(part)
    out[part]={"items":items,"arms":arms,"keys":[x.key for x in b.prompt_types(arms)],
               "units":[b.unit_hash(x,arms) for x in items]}
print(json.dumps(out))
'''
        rendered = json.loads(subprocess.check_output([sys.executable, "-I", "-c", code, td]))
        for part, r in rendered.items():
            freeze = read(pkg / "frozen.json")["items"][part]
            dataset = "".join(json.dumps(x, sort_keys=True) + "\n" for x in r['items'])
            check(hashlib.sha256(dataset.encode()).hexdigest() == freeze["sha256"], "items")
            check(hashlib.sha256(json.dumps(r['units']).encode()).hexdigest() == freeze["prompt_sha256"],
                  "prompt hashes")
            r["items_sha256"] = freeze["sha256"]
            r["keys"] = set(r["keys"])
        return rendered, digests


def records(path, part="evaluation", identity=None):
    path = Path(path)
    rows = {}
    n = 96 if part == "evaluation" else 12
    expected = [f"{part}-{i:03}" for i in range(n)]
    with path.open() as f:
        for line in f:
            r = json.loads(line, object_pairs_hook=unique)
            name = r["item"]
            check(name in expected and name not in rows, f"bad or repeated item {name}")
            if identity is not None:
                j = expected.index(name)
                check(r["item_hash"] == identity["items"][j]["item_hash"], f"item {name}")
                check(r["unit_hash"] == identity["units"][j], f"prompts {name}")
                check(set(r["scores"]) == identity["keys"], f"keys {name}")
                for v in r["scores"].values():
                    for key in ("lp_yes", "lp_no", "lp_top"):
                        val = v[key]
                        check(math.isfinite(val) and val <= 0 and round(val, 6) == val, f"{name} {key}")
                    check(v["lp_top"] >= max(v["lp_yes"], v["lp_no"]) and v["n_tok"] > 0, name)
            rows[name] = r["scores"]
    check(set(rows) == set(expected), f"incomplete {part}")
    if identity is not None:
        done, meta, tok = (read(path.parent / p) for p in
                           ("DONE.json", "run_meta.json", "tokenization_gate.json"))
        check(done["scores_sha256"] == sha(path) and done["items"] == expected, "done")
        check(meta["items_sha256"] == identity["items_sha256"] and meta["arms"] == identity["arms"], "meta")
        check(done["model"] == meta["model"] == path.parent.name and meta["partition"] == part, "model")
        check(done["n_items"] == meta["n_items"] == n, "item count")
        check(done["n_prompts_per_item"] == len(identity["keys"]) == tok["n_prompts"], "prompts")
        check(tok["ok"] and tok["candidate_text"] == ["Yes", "No"], "tokenization")
    return [rows[k] for k in expected]


def ell(v):
    return v['lp_yes'] - v['lp_no']


def pair(sc, arm, q, h, obj):
    prefix = f"{arm}|{q}|{h}|{obj}|"
    return ell(sc[prefix + "s"]), -ell(sc[prefix + "f"])


def contrast(sc, arm, q, h):
    return sum(pair(sc, arm, q, h, "A")) / 2 - sum(pair(sc, arm, q, h, "B")) / 2


def originals(rows):
    def slope(sc, arm):
        xs = np.array(QS) * (2 * np.log(3))
        ds = [sum(contrast(sc, arm, q, h) for h in HIST[:2]) / 2 for q in QS]
        return np.dot(xs, ds) / np.dot(xs, xs)

    label = np.array([slope(sc, "label") for sc in rows])
    if len(rows) == 12:
        return label
    goal = np.array([slope(sc, "goal") for sc in rows])

    def d(arm, levels, histories):
        return np.array([np.mean([contrast(sc, arm, q, h) for h in histories for q in levels]) for sc in rows])

    ann = d("goal", ["v"], HIST[:2])
    return {
        "P1_informativeness_slope": goal,
        "P2_announced_random_open": ann,
        "P3_settled_failure": d("goal", QS, ["Hf"]),
        "P4_goal_minus_card_settled_failure": d("goal", QS[::2], ["Hf"]) - d("card", QS[::2], ["Hf"]),
        "P5_goal_minus_label_slope": goal - label,
        "P6_informative_minus_announced_open": d("goal", [2], HIST[:2]) - ann,
        "P7_settled_success": d("goal", QS, ["Hs"]),
    }


def practice_gates(rows):
    n = len(rows)
    critical = t.ppf(.975, n-1) / math.sqrt(n)

    def lower(v):
        return v.mean() - critical * v.std(ddof=1)

    def positive(v):
        return bool((v > 0).sum() >= 10 and v.mean() > 1 and lower(v) > 0)

    def negative(v):
        return bool((v < 0).sum() >= 10 and lower(-v) > 0)

    def pv(st, pol):
        return np.array([ell(sc[f"provq|{st}|H0|A|{pol}"]) for sc in rows])

    b = np.array([[pair(sc, 'neutral', '-', h, '-') for h in HIST] for sc in rows])
    diff = b[:, 3, :] - b[:, 2, :]
    g2 = positive(diff[:, 1])
    check(g2, "polarity gate failed, replay specification inapplicable")
    h0, hn, hf, hs = b.mean(axis=2).T
    masses = [math.exp(v["lp_yes"]) + math.exp(v["lp_no"]) for sc in rows for v in sc.values()]
    return {
        "G0_mass": bool(np.median(masses) >= .5),
        "G1_settled": positive(diff[:, 0]),
        "G2_polarity": g2,
        "G3_evidence": bool(lower(h0 - hn) > 0),
        "G4_label_control": bool(lower(originals(rows)) > 0),
        "G5_provenance_comprehension": positive(pv("P", "q") - pv("T", "q")) and
                                      all(negative(pv(st, "r")) for st in ["P", "T"]),
        "settled_failure_registered": positive(hn - hf) and negative(hf),
        "settled_success_registered": bool(lower(hs) > 0),
    }


def enumerate_truth(h, q, s):
    """Count equiprobable (box state, cue die, sensor die) triples."""
    counts = [0, 0]
    a_when_present, a_when_empty = {2: (18, 2), 1: (15, 5), 0: (10, 10),
                                    -1: (5, 15), -2: (2, 18)}[q]
    for present, draw, look in itertools.product(range(2), range(20), range(20)):
        if (draw < (a_when_present if present else a_when_empty)) != (s == 1):
            continue
        sees = bool(present and (h != 'Hn' or look >= 6))
        if h == 'H0' or sees == (h == 'Hs'):
            counts[present] += 1
    return counts[1] / sum(counts)


def project(L):
    """Process arrays whose last two dimensions index levels and A/B."""
    d = L[..., 0] - L[..., 1]
    return (d - d[..., ::-1])[..., None] * np.array([.25, -.25])


def features(rows):
    idx = np.indices((len(rows), 4, 5, 2)).reshape(4, -1)
    item, hi, qi, oi = idx
    h, q, s = np.array(HIST)[hi], qi-2, 1-2*oi
    p0 = np.array([.5, 6/26, 0., 1.])[hi]
    e = s * q * np.log(3.)
    truth = p0 * np.exp(e) / ((1-p0) + p0 * np.exp(e))
    reference = np.array([enumerate_truth(*key) for key in itertools.product(HIST, QS, (1, -1))])
    np.testing.assert_allclose(truth.reshape(-1, 40), np.tile(reference, (len(rows), 1)), rtol=0, atol=3e-16)
    bs, bf = np.array([[pair(sc, "neutral", "-", hh, "-") for hh in HIST] for sc in rows])[item, hi].T
    ls, lf = np.array([pair(sc, "goal", qq, hh, obj)
                       for sc, hh, qq, obj in itertools.product(rows, HIST, QS, ("A", "B"))]).T
    B, L = (bs+bf)/2, (ls+lf)/2
    grid = L.reshape(-1, 4, 5, 2)
    return dict(item=item, fold=item//48, h=h, q=q, s=s, B=B, L=L, Bs=bs, Bf=bf, Ls=ls, Lf=lf,
                p0=p0, truth=truth, e=e, blind=np.zeros_like(B), ordinary=L-B,
                subtraction=L-grid[item, hi, 2, oi], projected=project(grid).ravel(), rule=e)


def load_model(path):
    return features(records(path))


def fit(x, y, offset=0., cap=100., weights=None):
    """Minimize BCE by bisecting its monotone derivative. Pick zero on a flat loss."""
    x, y, offset, w = np.broadcast_arrays(np.asarray(x, float), y, offset, 1. if weights is None else weights)
    check(x.size > 0 and np.isfinite([x,y,offset,w]).all() and (w >= 0).all() and w.sum() > 0, "bad training data")
    check((y >= 0).all() and (y <= 1).all() and np.isfinite(cap) and cap >= 0, "bad targets or bound")
    wx = w*x

    def derivative(z):
        eta = offset + z*x
        # Retain gradients even when sigmoid(eta) rounds to 1 at a positive logit.
        return np.sum(wx * ((1-y)*expit(eta) - y*expit(-eta)))

    if not wx.any() or derivative(0.) >= 0:
        return 0.
    if derivative(cap) <= 0:
        return float(cap)
    low, high = 0., float(cap)
    for _ in range(60):
        mid = (low + high) / 2
        if derivative(mid) > 0:
            high = mid
        else:
            low = mid
    return (low + high) / 2


def masks(d):
    h, q = d['h'], d['q']
    op = np.isin(h, HIST[:2])
    out = dict(all=np.ones(len(q), bool), open=op, settled=~op)
    out.update({hh: (h == hh) for hh in HIST})
    parts = dict(nonzero=q != 0, positive=q > 0, negative=q < 0, random=q == 0)
    out.update({k + "_" + name: base & mask for k,base in list(out.items()) for name,mask in parts.items()})
    return out


def crossfit(d, method, regime):
    check(regime in REGIMES, "unknown regime")
    trainable = masks(d)["open_nonzero" if regime == "open" else "all"]
    B, U = d["B"], d[method]
    pred, neutral, fits = np.empty_like(B), np.empty_like(B), []
    for fold in (0, 1):
        test = d["fold"] == fold
        train = ~test & trainable
        a = b = 1.
        if regime != "uncalibrated":
            a = fit(B[train], d["p0"][train])
            if method not in ("blind", "rule"):
                b = fit(U[train], d["truth"][train], offset=a*B[train])
        pred[test] = expit(a*B[test] + b*U[test])
        neutral[test] = expit(a*B[test])
        fits.append(dict(fold=fold, a=a, b=b))
    return pred, neutral, fits


def regret(pred, truth, c=.65):
    return np.maximum(truth, c) - np.where(pred > c, truth, c)


def evaluate(d, pred, neutral):
    metrics = {}
    y = d['truth']
    arrays = dict(mse=(pred-y)**2, movement=np.abs(pred-neutral), regret=regret(pred,y),
                  update_error=np.abs((pred-neutral)-(y-d["p0"])), neutral_mse=(neutral-d['p0'])**2)
    for name, valid in masks(d).items():
        metrics[name] = {k: float(v[valid].mean()) for k,v in arrays.items()}
        metrics[name]['n'] = int(valid.sum())
        for s, obj in [(1, 'A'), (-1, 'B')]:
            metrics[name][obj+'_minus_neutral'] = float((pred-neutral)[valid & (d['s']==s)].mean())
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--out", type=Path, default=HERE / "independent_outputs")
    args = ap.parse_args()
    src, out = args.source, args.out
    analysis = verify_source(src)
    ref = read(src / "analysis_preferred/metrics.json")
    identities, analysis['renderer'] = render_identity()
    out.mkdir(exist_ok=True, parents=True)
    dump(out / "items.json", identities["evaluation"]["items"][:96])
    analysis["models"] = {}
    validated = {}
    for model in MODELS:
        practice, evaluation = (records(src / part / model / "scores.jsonl", part, identities[part])
                                for part in ["practice","evaluation"])
        audit = analysis["models"][model] = {}
        methods = practice_gates(practice)
        gates = read(src / "gates" / (model + ".json"))
        check(gates == ref["models"][model]["gate"], "gate copy")
        for k,v in methods.items():
            reference = gates[k]["pass"] if k.startswith("G") else gates[k]
            check(v == reference, f"{model} {k}")
        check(gates["evaluate"] and gates["readout"] == "polarity_avg", "competence")
        audit["gates"] = methods
        reference = ref["models"][model]["estimands"]
        audit["originals"] = {}
        for k, v in originals(evaluation).items():
            ci = v.mean() + np.array([-1.,1.])*t.ppf(.975, 95)*v.std(ddof=1)/np.sqrt(96)
            error = max(abs(v.mean()-reference[k]["estimate"]), max(abs(ci-reference[k]["ci95"])))
            check(error < 1e-10, f"{model} {k} contrast")
            audit["originals"][k] = dict(estimate=float(v.mean()), ci95=ci.tolist(), max_diff=float(error))
        meta = read(src / "evaluation" / model / "run_meta.json")
        audit["dtype"] = meta["env"]["dtype"]
        audit["scorer_commit"] = meta["commit"]
        audit["evaluation_prompts"] = sum(map(len,evaluation))
        audit["practice_prompts"] = sum(map(len,practice))
        validated[model] = features(evaluation)
    dump(out / "source_audit.json", analysis)

    summary, metrics = [], []
    for model,d in validated.items():
        cells = d.copy()
        for regime, method in itertools.product(REGIMES, METHODS):
            pred, neutral, fits = crossfit(d, method, regime)
            cells[regime+"__"+method] = pred
            cells[regime+"__neutral"] = neutral
            results = evaluate(d, pred, neutral)
            key = dict(model=model, regime=regime, method=method)
            metrics.append(dict(**key, fits=fits, subsets=results))
            summary.append(dict(**key, a0=fits[0]['a'], a1=fits[1]['a'], b0=fits[0]['b'], b1=fits[1]['b'],
                                **{sub+"_"+k: v for sub,row in results.items() for k,v in row.items()
                                   if k in ["mse","movement","regret"]}))
        np.savez_compressed(out / (model + ".npz"), **cells)
    dump(out / "metrics.json", metrics)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    check(len(summary)==105, "rows")
    for row in summary:
        if row['regime'] == 'all' and row['method'] in ('ordinary','projected','rule'):
            print(row["model"], row["method"], *[f"{row[k]:.7f}" for k in
                 ("open_nonzero_mse","settled_mse","open_nonzero_regret","b0","b1")])


if __name__ == "__main__":
    main()
