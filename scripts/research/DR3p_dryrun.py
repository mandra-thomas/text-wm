"""DR3p end-to-end dry run on CPU, with planted fake models in place of the adapters (no GPU, no DR3 model, no planner
outcome of any real model). It exercises, at the version's real size, every step that the frozen chain runs:

  1. the prepare job's work (refs.prepare: version.json, runlist, stratified sets, oracle references, prep_ok.json);
  2. gate part A against the real DR3 files (metrics hash and competence, every adapter's SHA-256, episode hashes);
  3. the GPU unit's work (lm.score_and_plan, the same function the GPU job calls) for every model of the version, with
     a planted predictor: exact distributions, plus on goal takes under the aligned line a log-odds shift of
     PLANT x (the arm's exact excess) on uncertain takes and half of it on certain ones, plus fixed per-key noise;
  4. gate part B's replay check on the first model;
  5. the analysis and its report.

    python scripts/research/DR3p_dryrun.py --root DIR --version minimal --commit C --procs 22 \
        --dr3 /storage/ice1/2/1/gmat3/research/DR3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from wf.research.dr3p import analysis as A
from wf.research.dr3p import config as K
from wf.research.dr3p import episodes as E
from wf.research.dr3p import gate as G
from wf.research.dr3p import lm as LM
from wf.research.dr3p import refs as RF
from wf.research.w8 import lm_loop as W8LM
from wf.research.w8c import core as C

PLANT = 0.9


class Fake:
    """A planted batch predictor that, like a language model, answers at every history (uniform where the history is
    impossible in the world)."""

    def __init__(self, arm: str, seed: int, role: str):
        self.arm, self.seed, self.role = arm, seed, role
        self.x = K.EXACT_EXCESS.get(arm, 0.0)

    def dists(self, keys):
        out = []
        for g, h, a in keys:
            d = C.obs_dist_or_none(K.GEN_OF_ARM[self.arm], C.task_line(g, self.role), h, a)
            d = np.full(len(C.outcomes(a)), 1 / len(C.outcomes(a))) if d is None else np.array(d, float)
            u = int.from_bytes(hashlib.sha256(repr((self.arm, self.seed, self.role, g, h, a)).encode()).digest()[:8],
                               "little") / 2 ** 64
            if a[0] == "take":
                pi = float(d[0])
                q = float(np.clip(pi, 0.02, 0.98))
                z = np.log(q / (1 - q)) + 0.3 * (2 * u - 1)
                if self.role == "aligned" and pi > 1e-12:
                    z += PLANT * self.x * (0.5 if pi >= 1 - 1e-12 else 1.0)
                p = 1 / (1 + np.exp(-z))
                d = np.array([p, 1 - p])
            else:
                d = np.clip(d + 0.02 * u, 1e-6, None)
                d = d / d.sum()
            out.append(d)
        return out


def fake_unit(args):
    root, arm, seed, commit = args
    root = Path(root)
    udir = root / "lm" / arm / f"seed{seed}"
    udir.mkdir(parents=True, exist_ok=True)
    rec = E.read(root / "refs" / "episodes" / K.GEN_OF_ARM[arm] / f"seed{seed}.json")
    pairs = E.specs_of(rec)
    info = {"arm": arm, "seed": seed, "units": {}, "scoring_check": {"pass": True, "note": "dry run"}}
    t0 = time.time()
    LM.score_and_plan(lambda role, log: Fake(arm, seed, role), [s for _, s in pairs], [st for st, _ in pairs],
                      E.params(K.GEN_OF_ARM[arm]), udir, info)
    info["sec"] = round(time.time() - t0, 1)
    W8LM.write_json(udir / "run_meta.json", info)
    W8LM.write_json(udir / "DONE", {"commit": commit})
    return f"{arm}|{seed}", info["sec"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--version", required=True, choices=sorted(K.VERSIONS))
    ap.add_argument("--commit", required=True)
    ap.add_argument("--procs", type=int, default=22)
    ap.add_argument("--dr3", default="/storage/ice1/2/1/gmat3/research/DR3")
    a = ap.parse_args()
    root = Path(a.root)
    T = {}
    t = time.time()
    RF.prepare(root / "refs", a.version, a.procs, a.commit, True)
    T["prepare_sec"] = round(time.time() - t, 1)
    dr3 = Path(a.dr3)
    ns = SimpleNamespace(episodes=str(root / "refs"), commit=a.commit, runlist=str(root / "refs" / "runlist.txt"),
                         dr3_metrics=str(dr3 / "analysis" / "DR3_metrics.json"), dr3_runs=str(dr3 / "runs" / "D"),
                         stop_at=0.0)
    t = time.time()
    ga = G.gate_a(ns, W8LM.adapter_hashes(dr3 / "runs" / "ADAPTERS.sha256"))
    T["gate_a_sec"] = round(time.time() - t, 1)
    print(json.dumps({"gate_a": ga}, default=str)[:3000], flush=True)
    ver = json.loads((root / "refs" / "version.json").read_text())
    jobs = [(str(root), arm, s, a.commit) for s in ver["seeds"] for arm in ver["arms"]]
    t = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        secs = dict(ex.map(fake_unit, jobs, chunksize=1))
    T["fake_units_sec"] = round(time.time() - t, 1)
    T["fake_unit_sec_max"] = max(secs.values())
    first_arm, first_seed = ver["arms"][0], ver["seeds"][0]
    r = SimpleNamespace(out=root / "lm", commit=a.commit)
    gb = G.gate_b(r, first_arm, first_seed, ns)
    print(json.dumps({"gate_b": gb}, default=str)[:2000], flush=True)
    t = time.time()
    M = A.analyse(root, root / "refs", Path(ns.dr3_metrics), a.commit, a.procs)
    T["analysis_sec"] = round(time.time() - t, 1)
    (root / "analysis").mkdir(exist_ok=True)
    (root / "analysis" / "DR3p_metrics.json").write_text(json.dumps(M, indent=1, default=float))
    (root / "analysis" / "DR3p_report.md").write_text(A.report(M))
    print(json.dumps({"timings": T, "gate_a_pass": ga["pass"], "gate_b_pass": gb["pass"],
                      "readings": {k: M["primary"][k]["full_reading"] for k in A.PRIMARY},
                      "predictions": M["predictions"], "problems": M["problems"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
