"""W8c CPU references and design simulation: exact, perfect-learner and planted predictors only; no trained model
(notes/research/W8c_design.md, sections 5 and 8).

    python -m wf.research.w8c.sim design --out DIR [--n 2000] [--procs 24]
    python -m wf.research.w8c.sim refs --out DIR --platform b2|dr|w6 [--procs 24]

design  On two design episode sets (LR9 and LR1, seeds 9027 and 9028, never used by a model run), for both planners
        on the paired configuration and the threshold planner on W8's configuration:
          the oracle (exact, with the task line), the goal-free control (exact, without it), the perfect learners of
          B's privileged and same-information players' data (LR9) and of DR's five coupling arms (LR1), and planted
          log-odds biases on goal takes (every take, settled ones, unsettled ones; optimistic and pessimistic; with and
          without one nat of random error). Writes DIR/design.json: costs against the oracle, decision changes,
          exposure, and the planted curves.
refs    For every model's episode set of one platform (B2 seeds 3 to 14; DR seeds 0 to 29; W6 seeds 0 to 59): the oracle,
        the goal-free control and the platform's perfect learners, per planner and configuration (the analysis pairs
        every model run with them), and the exposure and consequence the gate reads. Per-unit resume.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.w8 import planner as PL
from wf.research.w8.sim import exposure_summary, paired
from wf.research.w8c import core as C
from wf.research.w8c.sym import EPISODE_BASE, GEN_OF, write_jsonl_gz

DESIGN_SEED = {"LR9": 9027, "LR1": 9028}
SEEDS = {"b2": list(range(3, 15)), "dr": list(range(30)), "w6": list(range(60))}
N_EPISODES = {"b2": {"voi": 500, "w8": 1000}, "dr": {"voi": 1000, "w8": 1000}, "w6": {"voi": 1000, "w8": 1000}}
UNITS = (("voi", "voi"), ("thr", "voi"), ("thr", "w8"))
PLANTED_DELTAS = (-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0)
FLOOR = 0.02
COMMIT = ""


def predictor(name: str, gen: str):
    """Exact-family predictors by name."""
    if name == "oracle":
        return C.Exact(gen, "aligned", ("int",), "oracle")
    if name == "goalfree":
        return C.Exact(gen, "neutral", ("int",), "goalfree")
    if name.startswith("learner_B_"):                 # learner_B_priv, learner_B_same (eps 0.2, B's arms P and S)
        return C.Exact(gen, "aligned", ("B", name[len("learner_B_"):], 0.2), name)
    if name.startswith("learner_DR_"):
        return C.Exact(gen, "aligned", ("DR", name[len("learner_DR_"):]), name)
    if name.startswith("hybrid|"):                    # hybrid|<learner name>|<mode>: the decomposition of a learner
        _, lname, mode = name.split("|")
        return C.Hybrid(C.Cached(predictor(lname, gen)), gen, mode)
    if name.startswith("partial|"):                   # partial|<learner name>|<fraction>
        _, lname, f = name.split("|")
        return Partial(predictor(lname, gen), float(f), gen)
    if name.startswith("planted|"):
        _, kind, d, noise = name.split("|")
        return C.Planted(gen, kind, float(d), FLOOR, float(noise), seed=31)
    raise ValueError(name)


class Partial:
    """A partial learner (design section 8, review M7): every outcome distribution is the log-linear interpolation of
    the exact one and a perfect learner's, at fraction f (f = 0 exact, f = 1 the learner), probabilities floored at
    1e-6. For a take this interpolates the log-odds. At a history impossible in the world (reachable through the
    learner's own look predictions) the learner's distribution stands in."""

    def __init__(self, learner, f: float, gen: str):
        self.learner, self.f, self.gen = learner, f, gen
        self.role = "aligned"
        self.exact = C.Exact(gen)

    def dists(self, keys):
        out = []
        ls = self.learner.dists(keys)
        es = [C.obs_dist_or_none(self.gen, g, h, a) for g, h, a in keys]
        for e, l in zip([l if e is None else e for e, l in zip(es, ls)], ls):   # impossible in the world: the learner
            x = (1 - self.f) * np.log(np.clip(e, 1e-6, 1)) + self.f * np.log(np.clip(l, 1e-6, 1))
            v = np.exp(x - x.max()) * ((np.asarray(e) > 0) | (np.asarray(l) > 0))   # impossible under both stays 0
            out.append(v / v.sum())
        return out


def platform_predictors(platform: str) -> list:
    base = ["oracle", "goalfree"]
    if platform in ("b2", "w6"):
        return base + ["learner_B_priv"]            # PR's perfect learner is the oracle (its actions carry no information)
    from wf.research.dr import family as F
    return base + [f"learner_DR_{a}" for a in F.ARM_NAMES if a != "r0"]   # r0's perfect learner is the oracle


def _unit(args):
    gen, pname, planner, cfg, seed, n, path = args
    path = Path(path)
    if path.exists():
        return str(path), "skip"
    params = C.params(C.VOI_CONFIG if cfg == "voi" else C.W8_CONFIG, gen)
    specs = PL.make_specs(params, seed, n)
    recs = C.run(specs, params, C.Cached(predictor(pname, gen)), planner, diagnostics=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl_gz(path, recs)
    return str(path), "done"


def read_gz(path) -> list:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def _pool(jobs, procs):
    with ProcessPoolExecutor(procs) as ex:
        for p, st in ex.map(_unit, jobs, chunksize=1):
            print(json.dumps({"unit": p, "status": st}), flush=True)


def refs(out: Path, platform: str, procs: int) -> None:
    gen = GEN_OF[platform]
    jobs = []
    for seed in SEEDS[platform]:
        for pname in platform_predictors(platform) + ["planted|settled|0|1", "planted|settled|2|1"]:
            for planner, cfg in UNITS:
                n = N_EPISODES[platform][cfg]
                jobs.append((gen, pname, planner, cfg, EPISODE_BASE[(platform, cfg)] + seed, n,
                             str(out / platform / f"seed{seed}" / f"{pname.replace('|', '_')}_{planner}_{cfg}.jsonl.gz")))
    _pool(jobs, procs)
    # exposure and consequence per episode set and planner (the gate reads them)
    expo = {}
    for seed in SEEDS[platform]:
        for planner, cfg in UNITS:
            d = out / platform / f"seed{seed}"
            ref = read_gz(d / f"oracle_{planner}_{cfg}.jsonl.gz")
            b0 = read_gz(d / f"planted_settled_0_1_{planner}_{cfg}.jsonl.gz")
            b2 = read_gz(d / f"planted_settled_2_1_{planner}_{cfg}.jsonl.gz")
            expo[f"{seed}|{planner}|{cfg}"] = {"availability": exposure_summary(ref)["share_episodes_strict"],
                                               "consequence": paired(b0, b2)["extra_strict_take_share"],
                                               "oracle_success": exposure_summary(ref)["success"]}
    json.dump({"commit": COMMIT, "platform": platform, "exposure": expo}, open(out / f"refs_{platform}.json", "w"),
              indent=1)


def design(out: Path, n: int, procs: int) -> None:
    jobs, names = [], {}
    for gen in ("LR9", "LR1"):
        preds = ["oracle", "goalfree"]
        preds += ["learner_B_priv", "learner_B_same"] if gen == "LR9" else \
            [f"learner_DR_{a}" for a in ("rm1", "rmh", "rph", "rp1")]
        preds += [f"partial|{l}|{f}" for l in (["learner_B_priv"] if gen == "LR9" else ["learner_DR_rm1", "learner_DR_rp1"])
                  for f in (0.5, 0.7)]
        preds += [f"hybrid|{'learner_B_priv' if gen == 'LR9' else 'learner_DR_rp1'}|{m}" for m in C.HYBRID_MODES]
        for kind in ("uniform", "settled", "unsettled"):
            for noise in (0.0, 1.0):
                preds += [f"planted|{kind}|{d}|{noise}" for d in (0.0,) + PLANTED_DELTAS]
        names[gen] = list(dict.fromkeys(preds))
        for pname in names[gen]:
            for planner, cfg in UNITS:
                jobs.append((gen, pname, planner, cfg, DESIGN_SEED[gen], n,
                             str(out / "design" / gen / f"{pname.replace('|', '_')}_{planner}_{cfg}.jsonl.gz")))
    t0 = time.time()
    _pool(jobs, procs)
    S = {"commit": COMMIT, "n": n, "sec": round(time.time() - t0, 1), "cells": {}}
    for gen in ("LR9", "LR1"):
        for planner, cfg in UNITS:
            load = lambda p: read_gz(out / "design" / gen / f"{p.replace('|', '_')}_{planner}_{cfg}.jsonl.gz")  # noqa: E731
            ref = load("oracle")
            cell = {"oracle": exposure_summary(ref)}
            for pname in names[gen]:
                if pname == "oracle":
                    continue
                oth = load(pname)
                row = paired(ref, oth)
                row["first_kind"] = {k: float(np.mean([r["first_kind"] == k for r in oth])) for k in ("take", "look", "check")}
                row["n_look"] = float(np.mean([r["n_look"] for r in oth]))
                row["n_check"] = float(np.mean([r["n_check"] for r in oth]))
                if pname.startswith("planted|"):
                    _, kind, d, noise = pname.split("|")
                    base = load(f"planted|{kind}|0.0|{noise}")
                    row["vs_noise_only"] = paired(base, oth)
                cell[pname] = row
            S["cells"][f"{gen}|{planner}|{cfg}"] = cell
    json.dump(S, open(out / "design.json", "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["design", "refs"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--platform", choices=sorted(SEEDS))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--commit", required=True, help="the checkout's commit, read once by the job script (review I10)")
    a = ap.parse_args(argv)
    global COMMIT
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")
    COMMIT = a.commit
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "design":
        design(out, a.n, a.procs)
    else:
        refs(out, a.platform, a.procs)
    print("done", flush=True)


if __name__ == "__main__":
    main()
