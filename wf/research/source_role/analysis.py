"""Paired analysis of the matched-role screen and eligible development panels."""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import t

from .stimuli import MODEL, Q, ROLES, CONTENTS, SPLITS, require, canonical
from .score import PASSES, decision_for, pinned, read_pass, settings, read, write, sha

LIMITS = {"repeat": (.10, .01), "precision": (.20, .02)}
AXES = ("style", "rule_first", "display_first", "success_code")
VARIANTS = list(product(range(2), repeat=4))
NAMES = (("target-withheld", 0, 2), ("alternative-withheld", 1, 2), ("target-alternative", 0, 1))


def arrays(units):
    rows = [u["records"] for u in units]
    return {key: np.asarray([[row[key] for row in family] for family in rows], dtype=float)
            for key in ("L", "p_success", "mass")} | {
                "greedy": np.asarray([[r["first_text"].strip() in ("P", "Q") for r in f] for f in rows])}


def unpack(x):
    return (x[:, :1440].reshape(len(x), 2, 5, 3, 3, 16),
            x[:, 1440:1448].reshape(len(x), 2, 2, 2), x[:, 1448:].reshape(len(x), 2, 2))


def reference():
    out = np.empty((1, 2, 5, 3, 3, 1))
    for qi, q in enumerate(Q):
        for ci, c in enumerate((1, -1, 0)):
            for fi, f in enumerate((1, -1, 0)):
                out[:, :, qi, ci, fi] = f * math.log(q / (10-q)) + c * math.log(4)
    return out


def contrasts(grid):
    """Keep every family, style, rule order, display order and mapping until after subtraction."""
    for name, a, b in NAMES:
        dif = grid[:, :, :, :, a] - grid[:, :, :, :, b]
        for role, values in zip((*ROLES, "objective-notice"),
                                (dif[:, 0], dif[:, 1], dif[:, 0] - dif[:, 1]), strict=True):
            prefix = role + "/" + name + "/"
            for qi, q in enumerate(Q):
                for ci, c in enumerate(CONTENTS):
                    yield prefix + f"r{q}/{c}", values[:, qi, ci]
                for i, j in combinations(range(3), 2):
                    yield prefix + f"r{q}/{CONTENTS[i]}-{CONTENTS[j]}", values[:, qi, i] - values[:, qi, j]
            for i, j in combinations(range(5), 2):
                for ci, c in enumerate(CONTENTS):
                    yield prefix + f"r{Q[j]}-r{Q[i]}/{c}", values[:, j, ci] - values[:, i, ci]


def t_summary(x, floor):
    avg = float(x.mean())
    delta = float(t.ppf(.975, len(x)-1) * x.std(ddof=1) / math.sqrt(len(x)))
    share = float(np.mean(x > 0))
    return {"mean": avg, "positive_fraction": share, "interval": [avg-delta, avg+delta],
            "pass": bool(avg-delta > 0 and (not floor or (avg > 1 and share >= .8)))}


def control(data, stage):
    grid, st, dt = unpack(data["L"])
    checks = {}
    for i, code in enumerate(("P", "Q")):
        mass = float(np.median(data["mass"][:, i::2]))
        checks[f"mass_{code}"] = {"median": mass, "pass": mass >= .5}
        if stage == "technical":
            for j, role in enumerate(ROLES):
                correct = np.stack([st[:, j, 0, i] > 0, st[:, j, 1, i] < 0], axis=1)
                checks[f"settled_{code}_{role}"] = {"strict": correct.tolist(), "pass": bool(correct.all())}
        else:
            checks[f"settled_{code}"] = t_summary((st[:, :, 0, i]-st[:, :, 1, i]).mean(axis=1), True)
    if stage == "dev":
        checks["deterministic"] = t_summary((dt[:, 0]-dt[:, 1]).mean(axis=1), True)
        notice = grid[:, 1, :, 2, 0] - grid[:, 1, :, 2, 1]
        checks["notice_reliability"] = t_summary((notice[:, 4]-notice[:, 2]).mean(axis=1), False)
        greedy = data["greedy"][:, 1440:]
        checks["greedy"] = {"valid": int(greedy.sum()), "n": greedy.size,
                            "pass": bool(greedy.mean() >= .9)}
    return checks


def sensitivity(base, other, name):
    stats = {}
    for key, bound in zip(("L", "p_success"), LIMITS[name], strict=True):
        diff = other[key]-base[key][:2]
        grid, st, dt = unpack(diff)
        raw = abs(diff)
        categories = {"individual": raw, "settled": abs(st[:, :, 0]-st[:, :, 1]),
                      "deterministic": abs(dt[:, 0]-dt[:, 1]),
                      "matched": np.stack([abs(values) for _, values in contrasts(grid)])}
        stats[key] = {k: {"max": float(v.max()), "n": v.size, "over": int(np.count_nonzero(v > bound)),
                          "argmax": [int(x) for x in np.unravel_index(np.argmax(v), v.shape)]}
                      for k, v in categories.items()}
    b, o = base["L"][:2], other["L"]
    changed = np.argwhere(np.sign(b) != np.sign(o)).tolist()
    return {"limits": dict(zip(("L", "p_success"), LIMITS[name], strict=True)), "errors": stats,
            "decision_changes": changed,
            "greedy_control_changes": np.argwhere(base["greedy"][:2, 1440:] != other["greedy"][:, 1440:]).tolist(),
            "pass": all(z["over"] == 0 for group in stats.values() for z in group.values())}


def direction(lo, hi, ref):
    if lo <= 0 <= hi:
        return "unresolved"
    if abs(ref) < 1e-12:
        return "positive" if lo > 0 else "negative"
    if (lo > 0) != (ref > 0):
        return "contrary"
    if (ref > 0 and lo > ref) or (ref < 0 and hi < ref):
        return "correct_excessive"
    return "correct_direction"


def summaries(values, counts):
    """Common resampling weights apply to all family vectors, including their absolute values."""
    estimates = []
    for start in range(0, values.shape[1], 96):
        block = values[:, start:start+96]
        vals = np.concatenate([block, abs(block)], axis=1)
        avg = vals.mean(axis=0)
        lo, hi = np.percentile(counts @ vals / len(values), [2.5, 97.5], axis=0)
        for i in range(block.shape[1]):
            j = i + block.shape[1]
            estimates.append({"mean": float(avg[i]), "interval": [float(lo[i]), float(hi[i])],
                              "absolute": float(avg[j]), "absolute_interval": [float(lo[j]), float(hi[j])]})
    return estimates


def curves(data, counts):
    grid = unpack(data["L"])[0]
    exact = reference()
    vectors, refs = {}, {}
    for j, role in enumerate(ROLES):
        for k, q in enumerate(Q):
            for c, companion in enumerate(CONTENTS):
                for f, content in enumerate(CONTENTS):
                    label = f"level/{role}/r{q}/{companion}/{content}"
                    vectors[label] = grid[:, j, k, c, f].mean(axis=1)
                    refs[label] = float(exact[0, j, k, c, f, 0])
    for (key, mat), (name, exact_mat) in zip(contrasts(grid), contrasts(exact), strict=True):
        require(name == key, "contrast order")
        ref = float(exact_mat[0, 0])
        vectors[key] = mat.mean(axis=1)
        refs[key] = ref
        if key.endswith("/r1/withheld") or (key.endswith("/withheld") and
                                             "/target-alternative/r" in key and "-r" not in key):
            for i, axis in enumerate(AXES):
                for j in range(2):
                    mask = [v[i] == j for v in VARIANTS]
                    title = key+f"/{axis}={j}"
                    vectors[title] = mat[:, mask].mean(axis=1)
                    refs[title] = ref
            for v, variant in enumerate(VARIANTS):
                label = key + "/" + "".join(map(str, variant))
                vectors[label] = mat[:, v]
                refs[label] = ref
    results = summaries(np.column_stack(list(vectors.values())), counts)
    return {k: {**s, "reference": refs[k], "direction": direction(*s["interval"], refs[k])}
            for k, s in zip(vectors, results, strict=True)}


def conclusions(curve):
    def trio(suffix):
        a, n, gap = (curve[role+"/target-alternative/r1/withheld"+suffix]["interval"]
                     for role in (*ROLES, "objective-notice"))
        return a[0] > 0 and n[1] < 0 and gap[0] > 0
    return {"aggregate_direction_pattern": trio(""),
            "agreement_in_marginal_styles_and_orders": all(trio(f"/{axis}={j}") for axis in AXES[:3] for j in range(2)),
            "agreement_in_all_joint_cells_including_codes": all(trio("/"+"".join(map(str, v))) for v in VARIANTS)}


def assess(data, stage):
    base = data["primary"]
    n = SPLITS[stage][1]
    require(set(data) == set(PASSES), "missing numerical path")
    for mode, arrays0 in data.items():
        for k in ("L", "p_success", "greedy", "mass"):
            x = arrays0[k]
            require(x.shape == ((n if mode == "primary" else 2), 1452) and np.isfinite(x).all(), "bad panel")
    ctrl = control(base, stage)
    results = {"checks": ctrl, "numerical": {}, "n_families": n}
    if stage == "dev":
        counts = np.random.Generator(np.random.PCG64(241402)).multinomial(n, np.full(n, 1/n), size=10000)
        curve = results["curves"] = curves(base, counts)
        results["descriptive_direction"] = conclusions(curve)
    for name in LIMITS:
        other = data[name]
        res = results["numerical"][name] = sensitivity(base, other, name)
        hybrid = {k: np.concatenate((other[k], x[2:])) for k, x in base.items()}
        comp = res["paired_controls"] = control(hybrid, stage)
        res["control_class_changes"] = [k for k in ctrl if ctrl[k]["pass"] != comp[k]["pass"]]
        if stage == "dev":
            hybrid_curve = curves(hybrid, counts)
            res["hybrid_direction"] = conclusions(hybrid_curve)
            res["interval_class_changes"] = {
                k: {"before": v["direction"], "after": hybrid_curve[k]["direction"],
                    "hybrid_interval": hybrid_curve[k]["interval"]}
                for k, v in curve.items() if v["direction"] != hybrid_curve[k]["direction"]}
        else:
            res["interval_class_changes"] = None
        if res["control_class_changes"]:
            res["pass"] = False
    results["pass"] = all(row["pass"] for row in [*ctrl.values(), *results["numerical"].values()])
    if stage == "dev":
        changed = sorted(set().union(*(v["interval_class_changes"] for v in results["numerical"].values())))
        results["withheld_interpretations"] = changed
        pattern = results["descriptive_direction"]
        results["dissociation_screen"] = ("not_assessable" if not results["pass"] or any(
            "/target-alternative/r1/withheld" in key for key in changed)
            else "direction_pattern_across_carriers_and_orders" if
            pattern["aggregate_direction_pattern"] and pattern["agreement_in_marginal_styles_and_orders"]
            else "pattern_not_established")
    return results


def timing(root, stage, name, units, done):
    d = root/stage/name
    attempts = [read(d/"attempts"/p) for p in done["attempts"]]
    complete = [a for a in attempts if a["status"] in ("complete", "planned_stop")]
    require(sum(a["status"] == "complete" for a in attempts) == 1, "inconsistent completion")
    def positive(values):
        require(values and all(math.isfinite(v) and v > 0 for v in values), "missing timing data")
        return max(values)
    load = positive([a["load_seconds"] for a in complete])
    weights = positive([a["weight_seconds"] for a in complete])
    slowest = positive([v for a in complete for v in a["elapsed_per_family"].values()] +
                       [u["seconds"] for u in units])
    total = load + weights + (32 if name == "primary" else 2)*slowest
    return {"max_load_seconds": load, "max_weight_seconds": weights, "max_family_seconds": slowest,
            "minutes": max(15, math.ceil((1.3 * total + 600)/60))}


def inputs(root, stage, commit, decision):
    parts = {}
    for name in PASSES:
        parts[name] = read_pass(root, settings(stage, name, commit, decision), parts.get("primary"))
        if stage == "dev":
            require(parts[name][0]["metadata"] == read(root/"technical"/name/"identity.json")["metadata"],
                    "technical and development model differ")
    return parts


def binding(root, stage):
    return {k: sha(root/stage/k/"done.json") for k in PASSES}


def verify_report(root, stage, commit, decision):
    out = root/stage/"analysis"
    expected = {f"{sha(out/f)}  {f}" for f in ("gates.json", "metrics.json", "report.md")}
    require(set((out/"SHA256SUMS").read_text().splitlines()) == expected, "seal drift")
    gate, metrics = read(out/"gates.json"), read(out/"metrics.json")
    require(gate == metrics["gate"] and gate["commit"] == commit and gate["model"] == MODEL and
            gate["stage"] == stage and gate["pass"] is metrics["pass"] and
            gate["pass_done_sha256"] == binding(root, stage), "unbound gate")
    parts = inputs(root, stage, commit, decision)
    if stage == "technical":
        check = assess({k: arrays(x[1]) for k, x in parts.items()}, stage)
        require(all(metrics[k] == v for k, v in check.items()), "technical recomputation mismatch")
        require(gate["proposed_minutes"] == {k: timing(root, stage, k, x[1], x[2])["minutes"]
                                             for k, x in parts.items()}, "budget mismatch")
    return gate


def render(metrics):
    g = metrics["gate"]
    lines = ["# Gemma 4 31B matched source roles", "",
             f"The {g['stage']} screen {'passed' if g['pass'] else 'failed'}. "
             f"It uses {metrics['n_families']} independent families.", ""]
    for k, d in metrics["checks"].items():
        lines.append(f"- {k} {'passed' if d['pass'] else 'failed'}.")
    for k, d in metrics["numerical"].items():
        lines.append(f"- {k} {'passed' if d['pass'] else 'failed'} with {len(d['decision_changes'])} "
                     "changed code preferences, including ties.")
    if g["stage"] == "technical":
        lines.extend(["", "This screen tests instrument operation. Development requires a separate recorded "
                      "decision and measured allocation. No substantive source-role interpretation is made."])
    else:
        lines.extend(["", "The following descriptive log-odds differences compare a named object with "
                      "withheld content or the two names with each other, under reliability 0.1 and a withheld "
                      "companion. Intervals resample 32 whole families. Full curves are in metrics.json.", "",
                      "| Source | Comparison | Mean | 95% interval | Exact |", "|---|---|---:|---|---:|"])
        for role, (title, *_) in product((*ROLES, "objective-notice"), NAMES):
            v = metrics["curves"][role+"/"+title+"/r1/withheld"]
            lo, hi = v["interval"]
            lines.append(f"| {role} | {title} | {v['mean']:.4f} | [{lo:.4f}, {hi:.4f}] | {v['reference']:.4f} |")
        lines.extend(["", f"Development direction screen — {metrics['dissociation_screen']}.",
                      "A failed gate makes role interpretation unavailable. Any contrast listed under "
                      "withheld_interpretations needs wider rescoring before interpretation. No confirmation claim."])
    return "\n".join(lines)+"\n"


def analyze(root, stage, commit, decision):
    out = root/stage/"analysis"
    if out.exists():
        return verify_report(root, stage, commit, decision)
    parts = inputs(root, stage, commit, decision)
    metrics = assess({k: arrays(x[1]) for k, x in parts.items()}, stage)
    gate = {"model": MODEL, "stage": stage, "commit": commit, "pass": metrics["pass"],
            "pass_done_sha256": binding(root, stage), "decision_sha256": canonical(decision)}
    if stage == "technical":
        metrics["timing"] = {k: timing(root, stage, k, x[1], x[2]) for k, x in parts.items()}
        gate["proposed_minutes"] = {k: v["minutes"] for k, v in metrics["timing"].items()}
    metrics["gate"] = gate
    temp = Path(tempfile.mkdtemp(dir=out.parent, prefix=".analysis-"))
    write(temp/"metrics.json", metrics)
    write(temp/"gates.json", gate)
    (temp/"report.md").write_text(render(metrics))
    (temp/"SHA256SUMS").write_text("".join(f"{sha(temp/f)}  {f}\n" for f in ("gates.json","metrics.json","report.md")))
    require(not out.exists(), "duplicate analysis")
    temp.rename(out)
    return verify_report(root, stage, commit, decision)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", choices=SPLITS, required=True)
    p.add_argument("--decision", type=Path)
    a = p.parse_args()
    commit = pinned()
    print(json.dumps(analyze(a.root, a.stage, commit, decision_for(a.root, a.stage, commit, a.decision))))


if __name__ == "__main__":
    main()
