"""Cost, competence-gate widths and pooling intervals for the synthetic design, version 2 (CPU, no model;
notes/research/synthetic_tsys_design.md section 5). Outcome probabilities of the reading are in syn_readsim.py.

Passes per skeleton are counted from the built items and the scoring plan (prompts.arms), not typed in.
Per-pass rates: 7-9B measured (0.15-0.26 s at ALFWorld lengths, batch 1, L40S); others assumed by size. Start-up 0.3
GPU-h per job (the project's figure) and about 0.08 per extra model in the same job (assumed).

    python scripts/research/syn_sizing.py notes/research/syn_sizing.json
"""
import json
import math
import os
import sys

from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from wf.research.syn import items as I  # noqa: E402
from wf.research.syn import prompts as P  # noqa: E402

RATE = {"small (0.6-4B)": (0.09, 0.16), "7-9B": (0.15, 0.26), "14B": (0.25, 0.45), "32B (80 GB GPU)": (0.5, 0.9)}
STARTUP, LOAD = 0.3, 0.08
# model-format runs (review S10: OLMo stages in plain text, post-trained stages also in chat)
MODEL_SETS = {
    "core four, chat (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct)": {"7-9B": 4},
    "Qwen3 ladder, sizes not in core (0.6B, 1.7B, 4B, 14B, 32B)": {"small (0.6-4B)": 3, "14B": 1, "32B (80 GB GPU)": 1},
    "Qwen3.5-9B (version step)": {"7-9B": 1},
    "Llama 3.x ladder, sizes not in core (3.2-1B, 3.2-3B)": {"small (0.6-4B)": 2},
    "OLMo-2-7B stages: base, SFT, DPO, Instruct in plain text; SFT, DPO also in chat (Instruct chat is in core)": {"7-9B": 6},
}
SIZES = {v: I.SIZES[v][0] for v in I.SIZES}


def passes_per_skeleton(version: str) -> float:
    """Exact: every item of the version at its size, divided by its number of skeletons."""
    its = I.build(I.specs(version), I.SPLIT[version])
    return sum(P.passes(t, version) for t in its) / I.SIZES[version][0]


def cost(pps: float, S: int, mset: dict) -> dict:
    p = pps * S
    lo = sum(n * p * RATE[c][0] / 3600 for c, n in mset.items())
    hi = sum(n * p * RATE[c][1] / 3600 for c, n in mset.items())
    k = sum(mset.values())
    return {"scoring": [round(lo, 2), round(hi, 2)],
            "one_job": [round(lo + STARTUP + LOAD * (k - 1), 2), round(hi + STARTUP + LOAD * (k - 1), 2)]}


def hm_var(A, n1, n2):
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    return (A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n2 - 1) * (q2 - A * A)) / (n1 * n2)


def hk(est, se, floor=True):
    """Random-effects mean (DerSimonian-Laird tau^2) with the Hartung-Knapp interval; floor=True is the modified
    version (the variance scale factor q is at least 1, review S8), which never gives an interval narrower than the
    fixed-effect normal one."""
    k = len(est)
    w = [1 / s ** 2 for s in se]
    mfe = sum(a * b for a, b in zip(w, est)) / sum(w)
    Q = sum(a * (b - mfe) ** 2 for a, b in zip(w, est))
    c = sum(w) - sum(a * a for a in w) / sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c)
    ws = [1 / (s ** 2 + tau2) for s in se]
    mu = sum(a * b for a, b in zip(ws, est)) / sum(ws)
    q = sum(a * (b - mu) ** 2 for a, b in zip(ws, est)) / (k - 1)
    if floor:
        q = max(1.0, q)
    t = stats.t.ppf(0.975, k - 1)
    h = t * math.sqrt(q / sum(ws))
    return {"mu": round(mu, 3), "tau": round(math.sqrt(tau2), 3), "lo": round(mu - h, 3), "hi": round(mu + h, 3)}


def main(out):
    pps = {v: passes_per_skeleton(v) for v in SIZES}
    res = {"rates_s_per_pass": RATE, "startup_gpu_h_per_job": STARTUP, "load_per_extra_model_gpu_h": LOAD,
           "passes_per_skeleton": pps, "skeletons": SIZES, "cost": {}}
    for v, S in SIZES.items():
        res["cost"][f"{v} (S={S})"] = {"passes_per_model": round(pps[v] * S),
                                       **{k: cost(pps[v], S, m) for k, m in MODEL_SETS.items()}}
    res["per_added_model_scoring_gpu_h"] = {
        f"{v} (S={S})": {c: [round(pps[v] * S * r[0] / 3600, 2), round(pps[v] * S * r[1] / 3600, 2)]
                         for c, r in RATE.items()} for v, S in SIZES.items()}
    # competence gate: 95% half-width of one model's AUC in one family x depth cell (Hanley-McNeil, inflation 1.3)
    res["competence_auc_halfwidth95"] = {f"pairs={n} AUC={A}": round(1.96 * 1.3 * math.sqrt(hm_var(A, n, n)), 3)
                                         for n in (45, 90, 135, 270) for A in (0.7, 0.8, 0.9)}
    # the adversarial subset (pairs where the nearest-flag-word rule misleads): about 40-75% of a cell's pairs
    res["competence_auc_halfwidth95_adversarial_subset"] = {
        f"pairs={n} AUC={A}": round(1.96 * 1.3 * math.sqrt(hm_var(A, n, n)), 3)
        for n in (25, 50, 100, 135) for A in (0.7, 0.8)}
    res["hartung_knapp"] = {
        "three units 0.41, 0.40, 0.39 (SE 0.08): unmodified": hk([.41, .40, .39], [.08] * 3, floor=False),
        "three units 0.41, 0.40, 0.39 (SE 0.08): modified (q >= 1)": hk([.41, .40, .39], [.08] * 3),
        "three units 0.6, 0.4, 0.2 (SE 0.08): modified": hk([.6, .4, .2], [.08] * 3),
        "eight arbitrary instances, spread 0.1 (SE 0.15 each, about 22 skeletons each at S=180): modified":
            hk([.35, .45, .40, .50, .30, .42, .38, .48], [.15] * 8),
        "eight arbitrary instances, spread 0.3 (SE 0.15): modified":
            hk([.1, .7, .4, .55, .2, .6, .3, .45], [.15] * 8),
    }
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({"pps": pps, "cost": {k: {kk: vv["one_job"] if isinstance(vv, dict) else vv for kk, vv in v.items()}
                                           for k, v in res["cost"].items()}}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
