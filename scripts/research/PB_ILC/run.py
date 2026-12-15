"""PB-ILC runs: one resumable process pool. The smoke uses its own seeds (900000 and up), never those of the main runs.
    python scripts/research/PB_ILC/run.py --out OUT --workers 24 --minutes 200 [--smoke] [--max-mb 250]
One compressed file per task (atomic rename; existing files are skipped). No episode is stored: each round's episodes
are a function of (arm configuration, seed, round), and every growth file holds a hash of its counts."""
import argparse
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from wf.research.ilc import basins as BA, cycles as CY, growth as G, popkey as PK, runs as R  # noqa: E402
from wf.research.iterated import house_dynamics as H, learners as LR  # noqa: E402

BASINS = (("only_low", 2000.0), ("both", 25.0), ("only_high", 0.05))


def tasks(smoke: bool) -> list:
    """(file name, kind, arguments), in the order they are started."""
    t = []
    fam = [(e, r) for e in (0.0, 0.2) for r in (0.0, 1.0)]
    nb, bs = (100, 10) if not smoke else (1, 1)
    for i in range(nb):                                                  # seeds 1000-1999, every family in step
        for e, r in fam:
            t.append((f"G_e{e:g}_r{r:g}_{i:03d}", "growth", dict(eps=e, rho=r, N=1000 if not smoke else 100, rounds=10,
                      seeds=list(range(1000 + i * bs, 1000 + (i + 1) * bs)) if not smoke else [900000, 900001],
                      arms=["loop", "frozen", "recode"])))
    sd = range(5000, 5010) if not smoke else (900000,)
    N, rb = (50000, 12) if not smoke else (200, 6)
    for s in sd:                                                         # seeds 5000-5009
        for name, A in BASINS:
            for st in BA.STARTS:
                t.append((f"B_{name}_{st:+g}_{s}", "basin", dict(N=N, A=A, start=st, seed=s, rounds=rb, freeze=False)))
            if s < 5004 or smoke:
                t.append((f"B_{name}_frozen_{s}", "basin", dict(N=N, A=A, start=0.0, seed=s, rounds=rb, freeze=True)))
    t.append(("X_exact", "exact", dict(rounds=60 if not smoke else 3, bump=0.0)))
    t.append(("X_bumped", "exact", dict(rounds=40 if not smoke else 3, bump=1e-3)))
    for N, n in (((1000, 50), (20000, 10)) if not smoke else ((1000, 2),)):   # seeds 4000-4049
        for s in range(4000 if not smoke else 900000, (4000 if not smoke else 900000) + n):
            for pl in ("soft", "threshold"):
                for fz in (False, True):
                    t.append((f"O_{pl}_N{N}_{'frozen' if fz else 'loop'}_{s}", "cycle",
                              dict(planner=pl, N=N, seed=s, rounds=30 if not smoke else 6, freeze=fz)))
    if not smoke:
        for i in range(40):                                              # seeds 2000-2199, 40 rounds
            for e, r in fam:
                t.append((f"L_e{e:g}_r{r:g}_{i:03d}", "growth", dict(eps=e, rho=r, N=1000, rounds=40,
                          seeds=list(range(2000 + i * 5, 2005 + i * 5)), arms=["loop_only", "frozen"])))
        for i in range(50):                                              # seeds 3000-3099, 5,000 episodes
            for e, r in fam:
                t.append((f"M_e{e:g}_r{r:g}_{i:03d}", "growth", dict(eps=e, rho=r, N=5000, rounds=10,
                          seeds=[3000 + 2 * i, 3001 + 2 * i], arms=["loop_only", "frozen"])))
    return t


_FX = None


def init(path):
    global _FX
    _FX = pickle.loads(Path(path).read_bytes())


def one(path: str, kind: str, a: dict) -> float:
    t0 = time.time()
    if kind == "growth":
        out: dict = {"seeds": np.array(a["seeds"])}
        for arm in a["arms"]:
            rs = [G.run(arm, a["eps"], a["rho"], a["N"], a["rounds"], s, _FX["readouts"]) for s in a["seeds"]]
            out[arm] = np.stack([r["x"] for r in rs])
            out[arm + "_sha"] = np.array([r["data_sha"][:16] for r in rs])
            if arm == "loop":
                out["shadow"] = np.stack([r["shadow"] for r in rs])
    elif kind == "basin":
        out = R.basin_run(path=_FX["path"], panel=_FX["readouts"]["panel"], specs=_FX["specs"], **a)
    elif kind == "cycle":
        out = R.cycle_run(panel=_FX["readouts"]["panel"], **a)
    else:
        X = CY.ExactLoop(_FX["points"])
        if a["bump"]:
            X.q[(0, ())] = X.q[(0, ())] + a["bump"] * np.eye(6)[0]
        q = [np.array([X.q[p] for p in X.points])]
        for _ in range(a["rounds"]):
            X.step()
            q.append(np.array([X.q[p] for p in X.points]))
        out = {"q": np.array(q), "points": np.array([repr(p) for p in X.points])}
    LR._SUMMARY.clear()
    tmp = path + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, seconds=time.time() - t0, **out)
    os.replace(tmp, path)
    return time.time() - t0


def fixed(out: Path) -> Path:
    p = out / "fixed.pkl"
    if not p.exists():
        panel = H.build_panel("LR1")
        seen = [c for c in panel if c["seen"]]
        lat = PK.Lattice("LR1", [(c["task"], c["hist"]) for c in seen])
        ro = G.build_readouts("LR1", seen, lat)
        fx = {"readouts": ro, "sha": G.readout_hash(ro), "path": BA.path_readout()[0],
              "points": CY.decision_points(panel), "specs": H.behaviour_specs("LR1", 300)}
        tmp = out / f"fixed.{os.getpid()}.tmp"
        tmp.write_bytes(pickle.dumps(fx))
        os.replace(tmp, p)
    return p


def size_mb(out: Path) -> float:
    return sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--minutes", type=float, default=200)
    ap.add_argument("--max-mb", type=float, default=150)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    fxp = fixed(out)
    T = tasks(a.smoke)
    todo = [(str(out / "runs" / f"{n}.npz"), k, v) for n, k, v in T if not (out / "runs" / f"{n}.npz").exists()]
    print(f"{len(T)} tasks, {len(todo)} to do, {a.workers} workers", flush=True)
    t0, n, bad = time.time(), 0, 0
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver"), initializer=init, initargs=(str(fxp),),
                             max_tasks_per_child=6) as ex:
        live: dict = {}
        while todo or live:
            stop = (time.time() - t0) / 60 > a.minutes or size_mb(out) > a.max_mb
            while todo and not stop and len(live) < a.workers:
                p, k, v = todo.pop(0)
                live[ex.submit(one, p, k, v)] = p
            if not live:
                break
            done, _ = wait(live, return_when=FIRST_COMPLETED)
            for f in done:
                p = live.pop(f)
                n += 1
                try:
                    print(f"[{(time.time() - t0) / 60:6.1f} min] {Path(p).stem} {f.result():.0f} s ({n} done, {len(todo)} waiting)",
                          flush=True)
                except Exception as e:                                   # noqa: BLE001
                    bad += 1
                    print(f"FAILED {Path(p).stem}: {e!r}", flush=True)
    missing = sum(not (out / "runs" / f"{n}.npz").exists() for n, _, _ in T)
    print(f"finished: {missing} of {len(T)} tasks missing, {bad} failed, {size_mb(out):.1f} MB", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
