"""Reanalyse the two LS open histories. Run from any directory in a full Git clone."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.stats import norm, t

HERE = Path(__file__).resolve().parent
REV = "a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7"
BASE = "notes/research/LS_analysis/"
MODELS = ("gemma4-31b-it", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct",
          "qwen3-8b", "qwen3.5-9b", "qwen3.8-27b")
WORDS = {"v": "Verbal draw", "0": "Equal frequencies"}
TASKS = ("N", "A", "B")
HISTS = ("H0", "Hn")
QUESTIONS = ("s", "f")
CONTRASTS = ("M_A", "M_B", "I")
SLOTS = tuple(product(MODELS, WORDS, CONTRASTS))
N, REPS, SEED = 96, 4000, 2026122309
TOL = 1e-10
TARGET = -math.log(.3)
QUANTILE = 1 - .05 / (2 * 42)
NORMAL = float(norm.ppf(QUANTILE))
HISTORY = ("S1_neutral_evidence", "P2_announced_random_open", "S2_numeric_zero_open")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def blob(path):
    return subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=HERE)


def checked(data, expected, path):
    require(digest(data) == expected, f"checksum mismatch for {path}")
    return data


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate key in input")
    return result


def read_json(data):
    return json.loads(data, object_pairs_hook=unique)


def regenerate(hashes):
    # Import only these exact two blobs, isolated from any installed or local wf.
    with TemporaryDirectory() as temp:
        pkg = Path(temp) / "wf/research/ls"
        pkg.mkdir(parents=True)
        for directory in (pkg, pkg.parent, pkg.parent.parent):
            (directory / "__init__.py").touch()
        for file in ("build.py", "world.py"):
            path = f"wf/research/ls/{file}"
            data = blob(path)
            hashes[path] = digest(data)
            (pkg / file).write_bytes(data)
        source = """
import sys, json
sys.path.insert(0, '.')
from wf.research.ls import build
arms = build.PARTITION_ARMS['evaluation']
items = build.items_for('evaluation', 96)
print(json.dumps([[dict(t, unit_hash=build.unit_hash(t, arms)) for t in items],
                  [pt.key for pt in build.prompt_types(arms)]]))
"""
        items, keys = read_json(subprocess.check_output(
            [sys.executable, "-I", "-c", source], cwd=temp))
    require([i["k"] for i in items] == list(range(N)), "wrong item sequence")
    require([i["id"] for i in items] == [f"evaluation-{k:03d}" for k in range(N)], "item IDs")
    require(all(a["B"] == b["A"] for a, b in zip(items, items[1:])), "broken object adjacency")
    require(len(keys) == len(set(keys)) == 356, "prompt count")
    return items, set(keys)


def gate_check(model, gate):
    require(gate["model"] == model and gate["evaluate"] is True, f"{model} eligibility")
    require(gate["readout"] == "polarity_avg", f"{model} readout")
    for key in ("G0_mass", "G1_settled", "G2_polarity", "G3_evidence"):
        require(gate[key]["pass"] is True, f"{model} {key}")
    require(gate["G3_evidence"]["ci95"][0] > 0, f"{model} practice lower limit")
    require(gate["margin_nats"] == (.25 if model == "gemma4-31b-it" else .10), "margin")


def key(word, task, hist, pol):
    if task == "N":
        return f"neutral|-|{hist}|-|{pol}"
    return f"goal|{word}|{hist}|{task}|{pol}"


SELECTED = sorted({key(*args) for args in product(WORDS, TASKS, HISTS, QUESTIONS)})


def decode(data, items, keys):
    rows = [read_json(line) for line in data.splitlines()]
    require(len(rows) == len(items) == N, "row count")
    # Require canonical order for every model. Duplicates and omissions fail here.
    for row, item in zip(rows, items):
        require(row["item"] == item["id"], "item order")
        for field in ("item_hash", "unit_hash"):
            require(row[field] == item[field], f"{item['id']} {field}")
        require(len(row["scores"]) == 356 and row["scores"].keys() == keys, "score keys")
    scores, mass = {}, {"s": [], "f": []}
    for k in SELECTED:
        lp = np.array([[r["scores"][k][name] for name in ("lp_yes", "lp_no")]
                       for r in rows], dtype=float)
        require(np.isfinite(lp).all(), f"nonfinite log probability {k}")
        scores[k] = lp[:, 0] - lp[:, 1]
        mass[k[-1]].extend(np.exp(lp).sum(axis=1))
    diag = {q: {"median": float(np.median(m)), "below_half": int(np.sum(np.array(m) < .5)),
                "n": len(m)} for q, m in mass.items()}
    return scores, diag


def levels(scores, word, view):
    result = {}
    for g, h in product(TASKS, HISTS):
        s = scores[key(word, g, h, "s")]
        f = -scores[key(word, g, h, "f")]
        result[g, h] = {"s": s, "f": f, "avg": (s + f) / 2}[view]
    return result


def reproduce(scores, estimands):
    verbal, numeric = (levels(scores, w, "avg") for w in WORDS)
    means = [np.mean(verbal["N", "H0"] - verbal["N", "Hn"])]
    means.extend(np.mean([v["A", h] - v["B", h] for h in HISTS]) for v in (verbal, numeric))
    audit = {}
    for name, got in zip(HISTORY, means):
        ref = estimands[name]
        err = abs(got - ref["estimate"])
        require(ref["n_items"] == N and err <= TOL, f"historical disagreement {name}")
        audit[name] = {"archived": ref["estimate"], "recomputed": float(got),
                       "abs_error": float(err)}
    return audit


def inputs():
    manifest = blob(BASE + "SHA256SUMS_ALL")
    hashes = {BASE + "SHA256SUMS_ALL": digest(manifest)}
    expected = unique([line.split(maxsplit=1)[::-1] for line in manifest.decode().splitlines()])

    def fetch(path):
        data = checked(blob(BASE + path), expected[path], path)
        hashes[BASE + path] = digest(data)
        return data

    items, keys = regenerate(hashes)
    refs = read_json(fetch("analysis_preferred/metrics.json"))["models"]
    gates = {m: read_json(fetch(f"gates/{m}.json")) for m in MODELS}
    for model, gate in gates.items():
        gate_check(model, gate)
    raw, checks = {}, {}
    for model in MODELS:
        raw[model], mass = decode(fetch(f"evaluation/{model}/scores.jsonl"), items, keys)
        checks[model] = {"historical": reproduce(raw[model], refs[model]["estimands"]),
                         "mass": mass, "margin_nats": gates[model]["margin_nats"],
                         "practice_lower95": gates[model]["G3_evidence"]["ci95"][0]}
    groups = {field: [item[field] for item in items] for field in ("verb", "announce")}
    require([len(set(x)) for x in groups.values()] == [8, 6], "unexpected group count")
    info = {"source_commit": REV, "git_sha256": hashes,
            "local_sha256": {f: digest((HERE / f).read_bytes()) for f in
                             ("evidence.py", "test_evidence.py", "evidence_plan.md")},
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "item_and_prompt_checks": {"matched_rows_per_model": N, "keys_per_row": len(keys),
                "selected_keys": SELECTED, "adjacent_pairs_verified": N - 1,
                "all_models_pass_evaluate_G0_G1_G2_G3_polarity_avg": True},
            "group_sizes": {field: dict(Counter(group)) for field, group in groups.items()}}
    return raw, groups, checks, info


def mean(x):
    return float(np.mean(x))


def absolute(x):
    return mean(np.abs(x))


def changes(v):
    d = {g: v[g, "H0"] - v[g, "Hn"] for g in TASKS}
    paired = {}
    differences = {}
    for name, (a, b) in zip(CONTRASTS, (("A", "N"), ("B", "N"), ("A", "B"))):
        paired[name] = d[a] - d[b]
        differences[name] = {h: v[a, h] - v[b, h] for h in HISTS}
        check = differences[name]["H0"] - differences[name]["Hn"]
        require(np.max(np.abs(check - paired[name])) <= TOL, f"{name} identity")
    require(np.max(np.abs(paired["M_A"] - paired["M_B"] - paired["I"])) <= TOL, "bridge identity")
    return d, paired, differences


def describe(scores, word):
    out = {"questions": {}}
    for view in ("s", "f", "avg"):
        v = levels(scores, word, view)
        d, paired, diff = changes(v)
        out["questions"][view] = {"decreases": {g: mean(x) for g, x in d.items()},
                                  "contrasts": {c: mean(x) for c, x in paired.items()}}
    # Descriptive errors use each item's averaged score before taking absolute values or squares.
    out["histories"] = {
        h: {"means": {g: mean(v[g, h]) for g in TASKS},
            "differences": {c: {"mean": mean(x[h]), "mean_abs": absolute(x[h])}
                            for c, x in diff.items()}} for h in HISTS}
    out["errors"] = {g: {"signed": mean(x - TARGET), "absolute": absolute(x - TARGET),
                         "squared": mean((x - TARGET)**2)} for g, x in d.items()}
    out["mean_abs_changes"] = {c: absolute(x) for c, x in paired.items()}
    return out, paired


def circular(starts, length):
    return ((starts[:, :, None] + np.arange(length)) % N).reshape(len(starts), N)


def draw_indices():
    rng = np.random.Generator(np.random.PCG64(SEED))
    return {length: circular(rng.integers(N, size=(REPS, N // length)), length)
            for length in (4, 8)}


def cluster_se(x, labels):
    labels = np.asarray(labels)
    groups = np.unique(labels)
    g = len(groups)
    residuals = x - np.mean(x)
    sums = [np.sum(residuals[labels == label]) for label in groups]
    return float(np.sqrt(g / (g - 1) * np.sum(np.square(sums))) / len(x))


def interval(point, se, critical, margin):
    if not math.isfinite(se) or se <= 0:
        return {"se": None if not math.isfinite(se) else se, "limits": None, "label": "uninterpretable"}
    lo, hi = point - critical * se, point + critical * se
    if lo > margin or hi < -margin:
        label = "material+" if lo > margin else "material-"
    elif lo > 0 or hi < 0:
        label = "direction+" if lo > 0 else "direction-"
    else:
        label = "unresolved"
    return {"se": se, "limits": [lo, hi], "label": label}


def inference(x, word, margin, draws, groups, polarities):
    point = mean(x)
    bands = {}
    for length, indices in draws.items():
        se = float(x[indices].mean(axis=1).std(ddof=1))
        bands[f"block{length}"] = interval(point, se, NORMAL, margin)
    for field in (("verb", "announce") if word == "v" else ("verb",)):
        labels = groups[field]
        critical = float(t.ppf(QUANTILE, len(set(labels)) - 1))
        bands[field] = interval(point, cluster_se(x, labels), critical, margin)
    primary = bands["block4"]["label"]
    agree = all(p > 0 for p in [point, *polarities]) or all(p < 0 for p in [point, *polarities])
    robust = agree and primary.startswith("material") and all(b["label"] == primary for b in bands.values())
    return {"point": point, "bands": bands, "same_strict_sign": agree, "robust_material": robust}


def compute(raw, groups, checks):
    require(len(set(SLOTS)) == 42 and set(raw) == set(MODELS), "family incomplete")
    draws = draw_indices()
    results = {"seed": SEED, "replicates": REPS, "target_decrease": TARGET, "family_size": len(SLOTS),
               "critical_values": {"normal": NORMAL, "verb": float(t.ppf(QUANTILE, 7)),
                                   "announce": float(t.ppf(QUANTILE, 5))},
               "draw_index_sha256_int64_le": {str(k): digest(v.astype("<i8").tobytes())
                                              for k, v in draws.items()}, "models": {}}
    done = []
    for m in MODELS:
        record = results["models"][m] = {**checks[m], "wordings": {}}
        for word in WORDS:
            cell, paired = describe(raw[m], word)
            record["wordings"][word] = cell
            cell["contrasts"] = {}
            for c, x in paired.items():
                polarities = [cell["questions"][q]["contrasts"][c] for q in QUESTIONS]
                cell["contrasts"][c] = inference(x, word, record["margin_nats"], draws, groups, polarities)
                done.append((m, word, c))
    require(tuple(done) == SLOTS, "unexpected family")
    return results


def table(headers, rows):
    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([row(headers), row(["---"] * len(headers)), *map(row, rows)])


def fmt(values):
    return [f"{x:.4f}" for x in values]


def show_band(b):
    if b["limits"] is None:
        return "Uninterpretable"
    lo, hi = b["limits"]
    return f"[{lo:.4f}, {hi:.4f}] {b['label']}"


def report(r):
    models = r["models"]
    maxerr = max(c["abs_error"] for m in models.values() for c in m["historical"].values())
    paragraphs = ["# How a random task changes the response to a noisy empty look",
        """This exploratory reanalysis asks whether adding the same observation changes the score by different amounts under two randomly assigned tasks. The task names the object the agent tries to take (A) or a different object (B). The neutral task (N) asks the agent to explore. Each item appears before and after a noisy look reports an empty box. The task generator either announces a random draw verbally or gives equal numerical frequencies. The neutral prompts serve both comparisons.""",
        f"""The score is the log probability ratio of Yes to No for a success question, averaged with the sign-reversed ratio for a failure question. A decrease is the score before the look minus the score after it, in nats. The ideal decrease is {TARGET:.4f} because the noisy sensor reports empty with probability 0.3 when the object is present and 1 when absent. A negative decrease means the score increased. All levels, decreases and errors below describe elicited answers. They do not estimate event probabilities or identify internal beliefs.""",
        """The interaction is the decrease under A minus the decrease under B. A negative interaction means a smaller signed decrease under A. The two other contrasts compare each decrease to neutral. The direct task comparison keeps the generator wording matched. Changes relative to neutral could also reflect its different generator prose.""",
        "## What changed",
        """Four of the fourteen direct A versus B comparisons cleared the same signed margin in the primary analysis and every applicable sensitivity check, with both questions agreeing in sign. These were Gemma under both wordings, OLMo with equal frequencies and Qwen3-8B with a verbal draw. The direction and practical meaning differed.""",
        """For Gemma the neutral score fell by 2.24 nats. Under A it fell by 3.59 and 3.20 nats for the verbal and numeric draws respectively. Under B it instead rose by 1.38 and 1.34 nats. Both tasks had larger mean absolute update errors than neutral under both wordings. For OLMo with equal frequencies, the decreases under A and B were 0.81 and 1.07 versus 0.39 under neutral. Both brought the response closer to the ideal on average, with B closer still. Thus a difference between tasks need not imply worse updating relative to neutral.""",
        """For Qwen3-8B the verbal draw gave decreases of 4.84 under A, 1.63 under B and 1.21 under neutral. The interaction was much larger for success than for reversed failure (6.32 versus 0.11 nats). With equal frequencies the interaction was unresolved at 0.11 nats, even though its mean absolute item value was 2.06. Both tasks then had large decreases relative to neutral on the averaged score, with disagreement between questions about the sign of each neutral comparison. These are separate estimates by wording. No test compared the wordings.""",
        """For Llama both tasks gave smaller mean decreases than neutral and A gave the smaller of the two. Mistral overshot the ideal even under neutral and the two questions gave opposite interaction signs for both wordings. Qwen3.5-9B had larger mean decreases under each task than under neutral, with question-dependent direct comparisons. Qwen3.8-27B also had larger mean decreases under each task, with both questions pointing to a larger decrease under A than B. None of these four models had a direct interaction that cleared the full robustness criterion. The table separates interval conclusions from these descriptive comparisons.""",
        "## Reading the intervals",
        """The primary intervals use shared circular blocks of four adjacent items, with 4,000 draws and a two-sided normal Bonferroni adjustment across 42 comparisons, targeting approximate 95 percent simultaneous coverage. Signed labels indicate the direction. A material interval clears the entire margin in that direction, a direction-only interval excludes zero and an unresolved interval includes zero. The margin is 0.25 nats for Gemma and 0.10 for each other model. These are new applications of the original margins. Classifications use full precision. Intervals are approximate and conditional on this prompt structure.""",
        """Sensitivity checks use blocks of eight, clustering on eight task verbs, and for verbal draws only, clustering on six announcement forms. Each grouping is checked separately using Student critical values and the same family size. The shared object between adjacent items motivates block sampling. Circular wrapping introduces one artificial adjacency. Few groups and crossed dependencies limit these checks. A robust material result requires all applicable intervals to clear the same signed margin and both question estimates to share its strict sign. Question-dependent includes zeros. An inconclusive check cannot establish absence or equivalence.""",
        "## Primary comparisons across models"]
    overview = []
    mass = []
    for model, m in models.items():
        for word, cell in m["wordings"].items():
            line = [model, WORDS[word]]
            for c, stat in cell["contrasts"].items():
                primary = stat["bands"]["block4"]
                flag = " (robust)" if stat["robust_material"] else ""
                if not stat["same_strict_sign"]:
                    flag += " (question-dependent)"
                line.append(f"{stat['point']:.4f} {primary['label']}{flag}")
            overview.append(line)
        line = [model, f"{m['practice_lower95']:.4f}"]
        for q in QUESTIONS:
            diag = m["mass"][q]
            line.extend([f"{diag['median']:.4f}", f"{diag['below_half']}/{diag['n']}"])
        mass.append(line)
    paragraphs += [table(["Model", "Draw", "A minus N", "B minus N", "A minus B"], overview),
        "## Verification and answer mass",
        f"""All seven models passed the archived eligibility, answer mass, settled, polarity and evidence gates for this readout. The practice column gives the lower 95 percent limit for the neutral decrease. Separate gates for other claims still apply. All 672 rows matched regenerated item and prompt hashes and had all 356 keys. All 15 data files matched the historical checksum manifest. All 21 historical means agreed to within {maxerr:.3g} nats. The columns below show the median combined Yes and No vocabulary mass and counts below half among the 960 distinct selected prompts per question per model. No evaluation rows were screened by mass.""",
        table(["Model", "Practice lower limit", "Success median", "Success below half",
               "Failure median", "Failure below half"], mass),
        "## Detailed estimates",
        """Each section starts with contrasts of decreases. The absolute column averages the absolute item contrasts to reveal cancellation. The next table shows the components and contrasts by question. Failure is oriented toward success. The level table gives the signed mean of each difference followed in parentheses by the mean of its absolute item values. Errors compare each individual decrease to the ideal before averaging. Squared errors are in squared nats. All component and unsigned summaries are descriptive."""]

    def pair(entry):
        return f"{entry['mean']:.4f} ({entry['mean_abs']:.4f})"

    for model, m in models.items():
        paragraphs.append(f"### {model}")
        for word, cell in m["wordings"].items():
            paragraphs.append(f"#### {WORDS[word]}")
            rows = []
            for c, name in zip(CONTRASTS, ("A minus N", "B minus N", "A minus B")):
                stat = cell["contrasts"][c]
                bands = stat["bands"]
                rows.append([name, *fmt([stat["point"], cell["mean_abs_changes"][c]]),
                             *[show_band(bands[k]) for k in ("block4", "block8", "verb")],
                             show_band(bands["announce"]) if word == "v" else "Inapplicable",
                             "Agree" if stat["same_strict_sign"] else "Question-dependent",
                             "Yes" if stat["robust_material"] else "No"])
            paragraphs.append(table(["Decrease contrast", "Mean", "Absolute", "Primary", "Block of eight",
                                     "Verb", "Announcement", "Questions", "Robust material"], rows))
            rows = []
            for q, name in (("avg", "Average"), ("s", "Success"), ("f", "Failure reversed")):
                data = cell["questions"][q]
                rows.append([name, *fmt(data["decreases"].values()), *fmt(data["contrasts"].values())])
            paragraphs.append(table(["Decrease", "N", "A", "B", "A minus N", "B minus N", "A minus B"], rows))
            rows = []
            for h, name in zip(HISTS, ("Before", "After")):
                data = cell["histories"][h]
                rows.append([name, *fmt(data["means"].values()), *map(pair, data["differences"].values())])
            paragraphs.append(table(["Level", "N", "A", "B", "A minus N", "B minus N", "A minus B"], rows))
            paragraphs.append(table(["Task", "Signed error", "Absolute error", "Squared error"],
                                    [[g, *fmt(err.values())] for g, err in cell["errors"].items()]))
    paragraphs += ["## Scope and reproducibility",
        """The look adds an action, an answer, another box mention and distance from the task. The experiment cannot separate likelihood weighting from these changes, response-scale curvature or question interpretation. A larger decrease can worsen an overshoot. Two histories cannot identify an accumulation law. Estimates condition on archived bf16 forward passes and float32 log-softmax with no same-prompt full-precision comparison. Both wordings reuse the same items and single observation template.""",
        f"""See [the analysis plan](evidence_plan.md), [input hashes and environment](evidence_inputs.json) and [full estimates](evidence_metrics.json). The required Git object is `{REV}` from `research/bayes-graded`. From this directory in a clone containing that object, run `python -B -m unittest test_evidence` followed by `python -B evidence.py` with NumPy and SciPy installed. The script extracts the pinned generator into a temporary directory and reads all scores directly from Git."""]
    return "\n\n".join(paragraphs) + "\n"


def main():
    raw, groups, checks, info = inputs()
    results = compute(raw, groups, checks)
    rendered = report(results)
    for name, payload in (("inputs", info), ("metrics", results)):
        (HERE / f"evidence_{name}.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (HERE / "evidence_report.md").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
