"""Precision cost of the NGC4666 one-third sample, from stored per-item scores (design note section 2).

Usage (run from outside this folder and outside the data folder):
  python -I sample_precision.py --rq1-score <archive>/text-wm-fix12/runs/rq1_score \
      --items <this folder>/NGC4666_items.txt --out <this folder>/NGC4666_sample_precision.json

Reads the stored two-candidate scores L of run `rq1_score` (Qwen3-8B and Llama-3.1-8B, original stack) and computes,
on all 4,666 items and on the frozen sample, two stored shares of the reference effect G = mean(real - swapped):
  existence share  = mean(swapped + sentence about X  - swapped)            / G   (conditions swapped_plus, swapped)
  both-named share = mean(real + sentence about Y     - swapped + sentence about X) / G (aligned_plus, swapped_plus)
with 98.33% game-clustered percentile intervals (2,000 resamples of games, ratio recomputed in each resample).
The reported interval uses seed 0; seeds 0 to 4 are given to show Monte Carlo variation of the half-width.
These are context for the sample size only: both shares are secondary (re-measurements) in the design.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

MODELS = {"qwen3-8b-fewshot": "Qwen3-8B", "llama3.1-8b-fewshot": "Llama-3.1-8B"}
CONDS = ("aligned", "swapped", "aligned_plus", "swapped_plus")
LEVEL = 0.05 / 3
SEEDS = (0, 1, 2, 3, 4)
B = 2000


def load(run: Path):
    S = collections.defaultdict(dict)
    game_of = {}
    for f in sorted(run.glob("shard_*/scoring.jsonl")):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r["model"] in MODELS and r["condition"] in CONDS:
                    S[(r["model"], str(r["transition_id"]))][r["condition"]] = float(r["L"])
                    game_of[str(r["transition_id"])] = str(r["game_id"])
    return S, game_of


def shares(S, game_of, model, ids):
    ids = sorted(t for t in ids if all(c in S[(model, t)] for c in CONDS))
    games = sorted({game_of[t] for t in ids})
    gi = {g: i for i, g in enumerate(games)}
    gidx = np.array([gi[game_of[t]] for t in ids])
    v = {c: np.array([S[(model, t)][c] for t in ids]) for c in CONDS}
    cont = {"G": v["aligned"] - v["swapped"],
            "existence": v["swapped_plus"] - v["swapped"],
            "both_named": v["aligned_plus"] - v["swapped_plus"]}
    sums = {k: np.bincount(gidx, weights=x, minlength=len(games)) for k, x in cont.items()}
    cnt = np.bincount(gidx, minlength=len(games)).astype(float)
    out = {"n_items": len(ids), "n_games": len(games), "G_nats": float(cont["G"].mean())}
    for k in ("existence", "both_named"):
        est = float(cont[k].mean() / cont["G"].mean())
        per_seed = []
        for seed in SEEDS:
            draws = np.random.default_rng(seed).integers(0, len(games), (B, len(games)))
            n = cnt[draws].sum(1)
            r = (sums[k][draws].sum(1) / n) / (sums["G"][draws].sum(1) / n)
            lo, hi = np.percentile(r, [100 * LEVEL / 2, 100 * (1 - LEVEL / 2)])
            per_seed.append({"seed": seed, "lo": float(lo), "hi": float(hi), "half_width": float((hi - lo) / 2)})
        out[k] = {"estimate": est, "interval_seed0": [per_seed[0]["lo"], per_seed[0]["hi"]],
                  "half_width_seed0": per_seed[0]["half_width"],
                  "half_width_range_seeds0to4": [min(p["half_width"] for p in per_seed),
                                                 max(p["half_width"] for p in per_seed)],
                  "per_seed": per_seed}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq1-score", required=True, type=Path)
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    S, game_of = load(a.rq1_score)
    sample = [l.strip() for l in open(a.items) if l.strip()]
    res = {"level": 1 - LEVEL, "resamples": B, "seeds": list(SEEDS), "models": {}}
    for m, name in MODELS.items():
        full = shares(S, game_of, m, game_of.keys())
        samp = shares(S, game_of, m, sample)
        res["models"][name] = {"full": full, "sample": samp,
                               "point_shift": {k: samp[k]["estimate"] - full[k]["estimate"]
                                               for k in ("existence", "both_named")}}
        for k in ("existence", "both_named"):
            print(f"{name:13s} {k:10s} full {full[k]['estimate']:+.3f} hw {full[k]['half_width_seed0']:.3f} "
                  f"{full[k]['half_width_range_seeds0to4']}  sample(n={samp['n_items']}) {samp[k]['estimate']:+.3f} "
                  f"hw {samp[k]['half_width_seed0']:.3f} {samp[k]['half_width_range_seeds0to4']}  "
                  f"shift {samp[k]['estimate'] - full[k]['estimate']:+.3f}")
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
