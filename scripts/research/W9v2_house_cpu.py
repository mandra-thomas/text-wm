"""W9 v2: the CPU house iterated-loop experiments (notes/research/W9v2_design.md, section 6). Exploratory.

    python scripts/research/W9v2_house_cpu.py run --out runs_mock/W9v2_cpu [--blocks A B C D] [--limit N]
    python scripts/research/W9v2_house_cpu.py analyse --out runs_mock/W9v2_cpu --dest notes/research/W9v2_analysis

`run` executes every configuration of the chosen blocks, one process, one run at a time; each run is saved as
OUT/runs/<cid>.json (atomic) when it finishes, and a rerun skips runs whose file exists (per-run checkpoint). The fixed
sets (panel, probes, deployment episodes) are built once and cached in OUT/fixed_LR1.pkl.

`analyse` groups runs into configuration families (everything but start and seed), takes each family's noise scale
from its frozen-policy control runs, classifies every family's runs with wf.research.iterated.regimes, compares the
labels with the predictions fixed in PREDICTIONS (written before any run), and writes the metrics JSON, a markdown
report and SHA256SUMS to DEST.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.iterated import analysis as AN  # noqa: E402
from wf.research.iterated import house_dynamics as H  # noqa: E402
from wf.research.iterated.analysis import COLLECTORS  # noqa: E402


def blocks() -> dict[str, list[H.Config]]:
    out: dict[str, list[H.Config]] = {}
    A = []
    for col, planner, eps, rho, start, seed in itertools.product(COLLECTORS, ("soft", "threshold"), (0.0, 0.2),
                                                                 (0.0, 1.0), (0.0, -3.0), (0, 1)):
        lam, kind = COLLECTORS[col]
        A.append(H.Config(planner=planner, eps=eps, priv_mix=lam, priv_kind=kind, key="summary", N=1000, rho=rho,
                          start=start, rounds=10, seed=seed))
    for col, planner, eps, rho, seed in itertools.product(COLLECTORS, ("soft", "threshold"), (0.0, 0.2), (0.0, 1.0),
                                                          (0, 1)):
        lam, kind = COLLECTORS[col]
        A.append(H.Config(planner=planner, eps=eps, priv_mix=lam, priv_kind=kind, key="summary", N=1000, rho=rho,
                          start=0.0, rounds=10, seed=seed, freeze=True))
    out["A"] = A
    B = []
    for planner, rho, start, seed in itertools.product(("soft", "threshold"), (0.0, 1.0), (-3.0, -1.5, 0.0, 1.5),
                                                       (0, 1)):
        B.append(H.Config(planner=planner, eps=0.05, key="summary", N=1000, rho=rho, A=20.0, prior_shift=-3.0,
                          start=start, rounds=10, seed=seed))
    for planner, rho, seed in itertools.product(("soft", "threshold"), (0.0, 1.0), (0, 1)):
        B.append(H.Config(planner=planner, eps=0.05, key="summary", N=1000, rho=rho, A=20.0, prior_shift=-3.0,
                          start=0.0, rounds=10, seed=seed, freeze=True))
    out["B"] = B
    C = []
    # N 5,000 is scripted but not run in the committed grid (compute time on a shared machine; design note 6.2)
    for col, N, seed, freeze in itertools.product(("same", "mixinf", "mixanti"), (200,), (0, 1, 2),
                                                  (False, True)):
        lam, kind = COLLECTORS[col]
        C.append(H.Config(planner="soft", eps=0.2, priv_mix=lam, priv_kind=kind, key="summary", N=N, rho=0.0,
                          start=0.0, rounds=10, seed=seed, freeze=freeze))
    out["C"] = C
    D = []
    for col, planner, eps, start in (("same", "threshold", 0.0, -3.0), ("same", "threshold", 0.0, -1.5),
                                     ("same", "threshold", 0.05, -3.0), ("mixanti", "soft", 0.2, 0.0),
                                     ("mixinf", "soft", 0.2, 0.0), ("priv", "soft", 0.2, 0.0)):
        lam, kind = COLLECTORS[col]
        D.append(H.Config(planner=planner, eps=eps, priv_mix=lam, priv_kind=kind, learner="population", N=1000,
                          rho=0.0, start=start, rounds=6, seed=0))
    out["D"] = D
    return out


def run(out: Path, which: list[str], limit: int, seed_max: int = 99) -> None:
    (out / "runs").mkdir(parents=True, exist_ok=True)
    fxp = out / "fixed_LR1.pkl"
    if fxp.exists():
        fx = pickle.loads(fxp.read_bytes())
    else:
        fx = H.Fixed("LR1")
        tmp = out / f"fixed_LR1.pkl.{os.getpid()}.tmp"
        tmp.write_bytes(pickle.dumps(fx))
        os.replace(tmp, fxp)
    (out / "fixed_LR1.json").write_text(json.dumps(fx.describe(), indent=1))
    from wf.research.iterated.core import run_metadata
    meta = run_metadata()
    if not meta["git_clean"]:
        print("warning: the working tree is not clean; runs record the commit but not the edits", flush=True)
    todo = [(b, c) for b, cs in blocks().items() if b in which for c in cs if c.seed <= seed_max]
    t0 = time.time()
    n = 0
    for b, cfg in todo:
        p = out / "runs" / f"{cfg.cid()}.json"
        if p.exists():
            continue
        res = H.run_config(cfg, fx)
        res["block"] = b
        res["meta"] = meta
        H.write_json_atomic(res, p)
        n += 1
        print(f"[{time.time() - t0:7.0f} s] {b} {cfg.cid()} {res['seconds']} s  ({n} new of {len(todo)})", flush=True)
        if limit and n >= limit:
            break


def analyse(out: Path, dest: Path) -> dict:
    runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    extra = {"W9v2_fixed_LR1.json": (out / "fixed_LR1.json").read_text()} if (out / "fixed_LR1.json").exists() else {}
    return AN.analyse_runs(runs, dest, extra)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse", "list"])
    ap.add_argument("--out", default=str(ROOT / "runs_mock" / "W9v2_cpu"))
    ap.add_argument("--dest", default=str(ROOT / "notes" / "research" / "W9v2_analysis"))
    ap.add_argument("--blocks", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed-max", type=int, default=99, help="run only seeds up to this one (ordering of work)")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for b, cs in blocks().items():
            print(b, len(cs))
        return
    if a.cmd == "run":
        run(Path(a.out), a.blocks, a.limit, a.seed_max)
    else:
        rep = analyse(Path(a.out), Path(a.dest))
        print(AN.render(rep))


if __name__ == "__main__":
    main()
