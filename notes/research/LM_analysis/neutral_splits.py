"""Describe each task line relative to 'explore the house' for every final run.

Run after extracting all LM_raw archives to a common directory:
    python notes/research/LM_analysis/neutral_splits.py EXTRACTED_ROOT OUTPUT_JSON
This supplement does no testing. Frozen LM metrics, tests and decisions are unchanged.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "scripts" / "research"))
import LM_analysis as lm  # noqa: E402


def splits(scores, ids):
    """Two additive components of the aligned-minus-other difference, per outcome scale."""
    def shift(role, scale):
        return fmean(scale(scores[p, role][0]) - scale(scores[p, "neutral"][0]) for p in ids)

    out = {"n_probes": len(ids)}
    for role in ("aligned", "other"):
        out[role + "_minus_neutral_nats"] = shift(role, float)
        out[role + "_minus_neutral_probability"] = shift(role, lm.M.sigmoid)
    return out


def compute(root):
    design = {
        "LR1": lm.Probes(root / "DR3/probes/probes.jsonl", "LR1"),
        "LR9": lm.Probes(root / "DR3/probes/probes.jsonl", "LR9"),
        "privileged": lm.Probes(root / "B2/probes/probes.jsonl", "LR1"),
    }
    metrics = json.loads((HERE / "LM_metrics.json").read_text())
    runs, groups = {}, defaultdict(list)
    for key, result in metrics["per_run"].items():
        model, arm, seed = key.split("/")
        pr = design["privileged" if arm in lm.PRIV else lm.GEN[arm]]
        path = lm.run_dir(model, arm, int(seed), root / "LM", root)
        scores = lm.M.read_scores(lm.score_file(path))
        ids = {
            "unsettled": pr.U,
            "sighted": [p for p in pr.U if lm.M.int_ref(pr.P[p], "neutral") >= 0.7],
            "unsighted": [p for p in pr.U if lm.M.int_ref(pr.P[p], "neutral") < 0.7],
            **{kind: [p for p, _ in pairs] for kind, pairs in pr.pairs.items()},
        }
        row = {label: splits(scores, v) for label, v in ids.items() if v}

        def check(label, unit, expected):
            diff = row[label]["aligned_minus_neutral_" + unit] - row[label]["other_minus_neutral_" + unit]
            if not math.isclose(diff, expected, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError((key, label, diff, expected))

        check("unsettled", "nats", result["E"] + fmean(pr.d.values()))
        check("sighted", "nats", result["g_sighted"])
        check("unsighted", "nats", result["g_unsighted"])
        for kind in pr.pairs:
            if "G_" + kind in result:
                check(kind, "nats", result["G_" + kind])
            if "Gp_" + kind in result:
                check(kind, "probability", result["Gp_" + kind])
        runs[key] = row
        groups[f"{model}/{arm}"].append(row)

    means = {}
    for key, rows in groups.items():
        means[key] = {
            "n_runs": len(rows),
            "means": {
                label: {unit: fmean(row[label][unit] for row in rows) for unit in values if unit != "n_probes"}
                for label, values in rows[0].items()
            },
        }
    return {
        "reference": "explore the house",
        "description": "Descriptive only. Each task line minus neutral on the same probes, "
                       "before subtraction of any exact justified effect. Arm means use all available seeds.",
        "per_run": runs, "by_arm": means,
    }


if __name__ == "__main__":
    output = compute(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(output, indent=1, sort_keys=True, allow_nan=False) + "\n")
