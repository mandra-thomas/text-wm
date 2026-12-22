"""Pace of the parts of a unit that the calibration of 2026-12-16 did not time (CPU, no contrast is computed or kept).

    python scripts/research/PB_COR_timing.py --refs DESIGN_DIR --cache NODE_LOCAL_DIR --out FILE.json --procs 24

1. procs parallel prep_unit("data") at n_train 80000 and NEP 64 (exact propensities, soft targets, exact trees);
2. procs parallel plan_readings + probe_measures of an untrained model on those caches (MIXTAG's tag on half of them).
Only seconds are written; the untrained model's readings are discarded."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbcor import run as RUN  # noqa: E402

GENS = ("LR1", "LR9")


def _prep(a):
    cfg, g, s = a
    import torch
    torch.set_num_threads(1)
    t = time.time()
    RUN.prep_unit(cfg, g, s, "data")
    return g, s, time.time() - t


def _read(a):
    cfg, g, s, tag = a
    import torch
    from wf.research.pbcor import train as T
    torch.set_num_threads(1)
    m = T.new_model(s).eval()
    bos = RUN.TAG if tag else None
    t = time.time()
    RUN.plan_readings(cfg, m, g, s, bos)
    t1 = time.time()
    RUN.probe_measures(cfg, m, g, bos)
    return g, s, t1 - t, time.time() - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=24); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    sha = {g: json.load(open(Path(a.refs) / "design_learners.json"))[f"probes_sha_{g}"] for g in GENS}
    cfg = dict(eps=0.5, n_train=80000, episode_seed=60000, n_episodes=64, refs=a.refs, probes_sha=sha, root=a.root, cache=a.cache,
               commit="timing")
    jobs = [(cfg, GENS[i % 2], 5000 + i // 2) for i in range(a.procs)]
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        prep = list(ex.map(_prep, jobs))
        t1 = time.time()
        read = list(ex.map(_read, [(c, g, s, i % 4 >= 2) for i, (c, g, s) in enumerate(jobs)]))
    t2 = time.time()
    res = {"procs": a.procs, "n_train": 80000, "n_episodes": 64, "prep_wall": t1 - t0, "read_wall": t2 - t1,
           "prep_sec": [x[2] for x in prep], "plan_sec": [x[2] for x in read], "probe_sec": [x[3] for x in read]}
    for k in ("prep_sec", "plan_sec", "probe_sec"):
        res[k + "_max"] = max(res[k]); res[k + "_mean"] = sum(res[k]) / len(res[k])
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
