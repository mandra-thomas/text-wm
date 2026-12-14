"""W9 v2 follow-up F1 (POST HOC, after the frozen CPU grid's results were read): more seeds and a weaker prior.
Readings fixed in notes/research/W9v2_design.md, section 13, before this script was run.

    python scripts/research/W9v2_followup.py run --out OUT [--workers 24] [--smoke]
    python scripts/research/W9v2_followup.py analyse --out OUT --dest OUT/analysis

F1a  same-information collector, soft planner, the four families of block A (exploration 0 or 0.2, fresh or kept
     data), starts exact and -3, seeds 0 to 7 (seeds 0 and 1 repeat the frozen grid's runs); frozen controls seeds 0-3.
F1b  block B with a weaker prior: 5 pseudo-counts centred 3 nats pessimistic, same-information collector,
     exploration 0.05, planner (soft, threshold) x retention (fresh, kept) x N (1,000, 5,000) x start (-3, -1.5, 0,
     +1.5) x seeds 0 and 1; frozen controls seeds 0 and 1.
Every run is the frozen code's house_dynamics.run_config, unchanged; each is saved as OUT/runs/<cid>.json (atomic) and
skipped if present (resumable). Runs are spread over a process pool.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.iterated import analysis as AN  # noqa: E402
from wf.research.iterated import house_dynamics as H  # noqa: E402
from wf.research.iterated import regimes as RG  # noqa: E402


def configs() -> dict[str, list[H.Config]]:
    a = []
    for eps, rho, start, seed in itertools.product((0.0, 0.2), (0.0, 1.0), (0.0, -3.0), range(8)):
        a.append(H.Config(planner="soft", eps=eps, key="summary", N=1000, rho=rho, start=start, rounds=10, seed=seed))
    for eps, rho, seed in itertools.product((0.0, 0.2), (0.0, 1.0), range(4)):
        a.append(H.Config(planner="soft", eps=eps, key="summary", N=1000, rho=rho, start=0.0, rounds=10, seed=seed,
                          freeze=True))
    b = []
    for planner, rho, N, start, seed in itertools.product(("soft", "threshold"), (0.0, 1.0), (1000, 5000),
                                                          (-3.0, -1.5, 0.0, 1.5), (0, 1)):
        b.append(H.Config(planner=planner, eps=0.05, key="summary", N=N, rho=rho, A=5.0, prior_shift=-3.0,
                          start=start, rounds=10, seed=seed))
    for planner, rho, N, seed in itertools.product(("soft", "threshold"), (0.0, 1.0), (1000, 5000), (0, 1)):
        b.append(H.Config(planner=planner, eps=0.05, key="summary", N=N, rho=rho, A=5.0, prior_shift=-3.0,
                          start=0.0, rounds=10, seed=seed, freeze=True))
    return {"F1a": a, "F1b": b}


_FX = None


def _init(fxp: str):
    global _FX
    _FX = pickle.loads(Path(fxp).read_bytes())


def _one(block: str, cfg: H.Config, path: str, meta: dict) -> tuple[str, float]:
    t0 = time.time()
    res = H.run_config(cfg, _FX)
    res["block"] = block
    res["meta"] = meta
    H.write_json_atomic(res, Path(path))
    return cfg.cid(), time.time() - t0


def run(out: Path, workers: int, smoke: bool) -> None:
    from wf.research.iterated.core import run_metadata
    (out / "runs").mkdir(parents=True, exist_ok=True)
    fxp = out / "fixed_LR1.pkl"
    if not fxp.exists():
        tmp = out / f"fixed_LR1.pkl.{os.getpid()}.tmp"
        tmp.write_bytes(pickle.dumps(H.Fixed("LR1")))
        os.replace(tmp, fxp)
    _init(str(fxp))
    H.write_json_atomic(_FX.describe(), out / "fixed_LR1.json")
    meta = run_metadata({"followup": "F1", "smoke": smoke})
    todo = []
    for block, cs in configs().items():
        if smoke:                                   # a code-path check only: three short runs, small N
            cs = [replace(c, N=100, rounds=6) for c in cs[:3]]
        for c in cs:
            p = out / "runs" / f"{c.cid()}.json"
            if not p.exists():
                todo.append((block, c, str(p)))
    print(f"{len(todo)} runs to do, {workers} workers", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(fxp),)) as ex:
        futs = [ex.submit(_one, b, c, p, meta) for b, c, p in todo]
        for f in as_completed(futs):
            cid, sec = f.result()
            n += 1
            print(f"[{time.time() - t0:7.0f} s] {cid} {sec:.1f} s ({n} of {len(todo)})", flush=True)


def seed_summary(runs: list) -> dict:
    """Pre-specified secondary reading for F1a (design note 13.2): per family and start, the change in error size
    from the one-update value to the late mean, |L| - |x1|, across seeds: mean, standard deviation, and a two-sided 90%
    t interval."""
    from statistics import NormalDist  # noqa: F401  (t quantiles below are tabulated)
    t90 = {3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833}
    groups: dict = {}
    for r in runs:
        c = r["config"]
        if r["block"] != "F1a" or c["freeze"]:
            continue
        key = f"eps{c['eps']:g}_{'kept' if c['rho'] else 'fresh'}_start{c['start']:+g}"
        x, _ = H.trajectory(r, "error_seen")
        groups.setdefault(key, []).append(abs(float(np.mean(x[-4:]))) - abs(float(x[1])))
    out = {}
    for k, v in sorted(groups.items()):
        v = np.array(v)
        m, sd = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        h = t90.get(len(v) - 1, 1.645) * sd / np.sqrt(len(v)) if len(v) > 1 else float("nan")
        out[k] = {"n": len(v), "mean_size_change": m, "sd": sd, "ci90": [m - h, m + h],
                  "reading": ("growth" if m - h > 0 else "shrinkage" if m + h < 0 else "not determined")}
    return out


def analyse(out: Path, dest: Path) -> None:
    runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    extra = {"W9v2_F1_fixed_LR1.json": (out / "fixed_LR1.json").read_text()} if (out / "fixed_LR1.json").exists() else {}
    for block in ("F1a", "F1b"):
        sub = [r for r in runs if r["block"] == block]
        if sub:
            AN.analyse_runs(sub, dest, extra, prefix=f"W9v2_{block}")
    ss = seed_summary(runs)
    (dest / "W9v2_F1a_seed_summary.json").write_text(json.dumps(ss, indent=1))
    # refresh the checksums to cover every file
    import hashlib
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(dest.glob("*"))
             if p.name != "SHA256SUMS"]
    (dest / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps(ss, indent=1))
    print("params", RG.Params())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse", "list"])
    ap.add_argument("--out", default="")
    ap.add_argument("--dest", default="")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for b, cs in configs().items():
            print(b, len(cs))
    elif a.cmd == "run":
        run(Path(a.out), a.workers, a.smoke)
    else:
        analyse(Path(a.out), Path(a.dest or Path(a.out) / "analysis"))


if __name__ == "__main__":
    main()
