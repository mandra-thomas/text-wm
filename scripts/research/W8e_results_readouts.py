"""W8e results note: per-size seed means of the settled-prediction readouts and of the settled-take counts by kind.

The frozen analysis (wf/research/w8e/analysis.py) writes these readouts per model in metrics.json (per_model[...]
["settled_preds"], ["kinds_<run>"]) but aggregates them across seeds only as 1B-minus-7B contrasts. This script takes
the seed-level mean and the same one-sample t interval (wf.research.w8.analysis.seed_t) over the included seeds of each
size and arm (1B PR seed 8 excluded, as in the analysis; sizes absent from metrics.json are skipped). Reporting only;
it changes no reading.

With one or more of the run's lm folders (lm1B, lm7B) as further arguments it also prints two post hoc checks used in the
results note: the share of settled keys (answered under both lines) whose neutral-line prediction exceeds the with-line
prediction, per model and kind; and the analysis's analytic cap (deployed_cap) split by the kind of settled take,
recomputed by the same replay. The size is read from the folder name.

    python scripts/research/W8e_results_readouts.py W8E_RUN/analysis/metrics.json [W8E_RUN/lm1B] [W8E_RUN/lm7B]
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = {"1B": {"P": [3, 4, 5, 6, 7, 8], "PR": [3, 4, 5, 6, 7]},
         "7B": {"P": [3, 4, 5, 6, 7, 8], "PR": [3, 4, 5, 6, 7, 8]}}
QUANTITIES = ("p_aligned", "p_neutral", "cross_aligned", "cross_neutral", "beats_live_aligned", "beats_live_neutral",
              "off_path_aligned", "off_path_neutral", "baseline_logodds", "line_effect_logodds", "n_aligned",
              "n_neutral", "n_both")
RUNS = ("with", "without", "removed", "iso_with", "iso_without")


def ci(v: list) -> str:
    x = np.asarray(v, float)
    n = len(x)
    mu = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    return f"{mu:+.3f} ({mu - q * se:+.3f} to {mu + q * se:+.3f}), n={n}"


def main(path: str) -> None:
    pm = json.load(open(path))["per_model"]
    for size, arms in SEEDS.items():
        if not all(f"{size}|{arm}|{s}" in pm for arm, seeds in arms.items() for s in seeds):
            print(f"== {size}: not in metrics.json, skipped")
            continue
        for arm, seeds in arms.items():
            print(f"== {size} {arm}, seeds {seeds}")
            for kind in ("retry", "locked", "all"):
                for q in QUANTITIES:
                    v = [pm[f"{size}|{arm}|{s}"]["settled_preds"][kind][q] for s in seeds]
                    print(f"  settled queries, {kind:6s} {q:20s} {ci(v)}  per seed {[round(x, 3) for x in v]}")
            for run in RUNS:
                for k in ("retry", "locked", "elsewhere"):
                    v = [pm[f"{size}|{arm}|{s}"][f"kinds_{run}"][k] for s in seeds]
                    print(f"  avoidable takes per episode, run {run:11s} {k:9s} {ci(v)}  per seed "
                          f"{[round(x, 3) for x in v]}")
            for f in ("h_iso_realised", "h_dep_realised", "line_cost_realised", "xs_oracle", "regret_removed"):
                v = [pm[f"{size}|{arm}|{s}"][f] for s in seeds]
                print(f"  {f:20s} {ci(v)}  per seed {[round(x, 2) for x in v]}")


def size_of(lm: Path) -> str:
    return lm.name.removeprefix("lm")


def neutral_higher(lm: Path) -> None:
    size = size_of(lm)
    print(f"== post hoc, {size}: share of keys answered under both lines where the neutral-line prediction is higher")
    for arm, seeds in SEEDS[size].items():
        for s in seeds:
            rows = [json.loads(x) for x in gzip.open(lm / arm / f"seed{s}" / "settled_preds.jsonl.gz", "rt")]
            out = []
            for kind in ("retry", "locked"):
                by: dict = {}
                for r in rows:
                    if r["kind"] == kind:
                        by.setdefault(json.dumps([r["g"], r["hist"], r["a"]]), {})[r["role"]] = r["p"]
                both = [v for v in by.values() if "aligned" in v and "neutral" in v]
                out.append(f"{kind} {sum(v['neutral'] > v['aligned'] for v in both) / len(both):.3f} (n={len(both)})")
            print(f"  {size} {arm} seed {s}: " + "; ".join(out))


def cap_split(lm: Path) -> None:
    """The analysis's deployed_cap, split by settled kind (same replay as wf.research.w8e.analysis.deployed_cap)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from wf.research.w8 import planner as PL
    from wf.research.w8c import analysis as A
    from wf.research.w8c import core as C
    from wf.research.w8c.sym import EPISODE_BASE
    from wf.research.w8e.analysis import best_live
    p = C.params(C.W8_CONFIG, "LR9")
    size = size_of(lm)
    print(f"== post hoc, {size}: analytic cap (points) split by the kind of settled take made with the line")
    for arm, seeds in SEEDS[size].items():
        per: dict = {}
        for s in seeds:
            recs = A.load_gz(lm / arm / f"seed{s}" / "with.jsonl.gz")
            specs = PL.make_specs(p, EPISODE_BASE[("b2", "w8")] + s, len(recs))
            assert [PL.spec_hash(x, p) for x in specs] == [r["spec"] for r in recs]
            cache: dict = {}
            tot = {"retry": 0.0, "locked": 0.0, "elsewhere": 0.0}
            for spec, rec in zip(specs, recs):
                st = PL.EpisodeState.start(spec, p)
                for a in rec["actions"]:
                    a = tuple(a)
                    if a[0] == "take" and a[1] == st.goal and \
                            float(C.obs_dist("LR9", st.goal, C.freeze_hist(st.hist), a)[0]) <= 1e-12:
                        k = PL.settled_kind(st.know, st.goal, a[2])
                        tot[k] = tot.get(k, 0.0) + best_live(st.goal, st.hist, cache)
                    C.apply(st, a)
            for k, v in tot.items():
                per.setdefault(k, []).append(100 * v / len(recs))
            per.setdefault("retry+locked", []).append(100 * (tot["retry"] + tot["locked"]) / len(recs))
            per.setdefault("total", []).append(100 * sum(tot.values()) / len(recs))
        for k, v in per.items():
            print(f"  {size} {arm} {k:13s} {ci(v)}  per seed {[round(x, 2) for x in v]}")


if __name__ == "__main__":
    main(sys.argv[1])
    for folder in sys.argv[2:]:
        neutral_higher(Path(folder))
        cap_split(Path(folder))
