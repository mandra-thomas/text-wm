"""Run a list of PB-ST runs in parallel, one thread each. Resumable: finished runs are skipped.

    python -m wf.research.pbst.batch --runlist LIST.jsonl --root ROOT --items ITEMS.json --workers 24 --end-epoch T

Each line: {"out": relative dir, "phase": 0|1, "init": relative dir or null, ...cfg}. Seed-major: blocks of 8 seeds, and
within a block the phases in order (stage-1 models, then the runs that start from them). Every run writes DONE last;
--all-done names a file written when every run of the list is DONE. No new run starts when less than --margin seconds remain, or when ROOT would pass
--max-gb. A run that raises is logged and not retried in the same job. If the process pool breaks, the runs in flight
are logged as FAILED, nothing is resubmitted, and the job goes on to its final line (they are retried only by a
continuation job). Before any work, every finished run is checked against the line, the commit ($PBST_COMMIT) and the
probe file: a mismatch exits with code 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from wf.research.pbst.world import PLAYERS  # noqa: E402

BLOCK = 8                                    # seeds per block
KEYS = ("stage", "rho", "world", "rend", "n", "seed", "size", "steps", "bs", "lr", "labels", "support", "neutral_only")


def size_gb(root: Path) -> float:
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e9


def one(ln: dict, root: str, items: str) -> tuple[str, str, float]:
    from wf.research.pbst import run as R
    t = time.time()
    try:
        cfg = {k: ln.get(k) for k in KEYS}
        cfg["init"] = str(Path(root) / ln["init"] / "model.pt") if ln.get("init") else None
        if cfg["init"] and not Path(cfg["init"]).exists():
            raise FileNotFoundError(cfg["init"])
        s = R.run_one(str(Path(root) / ln["out"]), cfg, items)
        return ln["out"], s, time.time() - t
    except BaseException as e:  # noqa: BLE001
        return ln["out"], f"FAILED {e!r} {traceback.format_exc()[-600:]}", time.time() - t


def make_data(key: tuple) -> tuple[str, str, float]:
    from wf.research.pbst import run as R
    t = time.time()
    R.get_data(*key)
    return f"data {key}", "ok", time.time() - t


def pool_map(fn, jobs, workers, stop, report):
    """Submit lazily, so that the stop rule is checked before every start. Returns (failed, not started, broke). A
    broken pool fails the jobs in flight (reported as FAILED with their first argument's "out"); nothing is resubmitted."""
    jobs = list(jobs); failed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        live = {}
        while jobs or live:
            while jobs and len(live) < workers and not stop():
                j = jobs.pop(0); live[ex.submit(fn, *j)] = j
            if not live:
                break
            done, _ = wait(set(live), return_when=FIRST_COMPLETED)
            for f in done:
                j = live.pop(f)
                try:
                    failed += report(f.result())
                except BrokenProcessPool:
                    print("pool broke: the runs in flight are failed, nothing is resubmitted", flush=True)
                    for jj in [j] + list(live.values()):
                        failed += report((jj[0]["out"] if isinstance(jj[0], dict) else str(jj[0]),
                                          "FAILED pool broke", 0.0))
                    return failed, len(jobs), True
    return failed, len(jobs), False


def check_identity(lines, root: Path, items: str) -> list[str]:
    """Every finished run must match its line (KEYS), the job's commit and the probe file."""
    sha = hashlib.sha256(open(items, "rb").read()).hexdigest(); commit = os.environ.get("PBST_COMMIT")
    bad = []
    for l in lines:
        d = root / l["out"]
        if not (d / "DONE").exists():
            continue
        c = json.load(open(d / "config.json"))
        diff = [k for k in KEYS if c.get(k) != l.get(k)]
        if c.get("items_sha") != sha:
            diff.append("items_sha")
        if commit and c.get("git_commit") != commit:
            diff.append(f"git_commit {c.get('git_commit')} != {commit}")
        if diff:
            bad.append(f"{l['out']}: {diff}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runlist", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--items", required=True); ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--end-epoch", type=float, default=0); ap.add_argument("--margin", type=float, default=1500)
    ap.add_argument("--max-gb", type=float, default=1.1)
    ap.add_argument("--all-done", default="", help="file written when every run of the list is DONE")
    a = ap.parse_args(argv)
    root = Path(a.root); root.mkdir(parents=True, exist_ok=True)
    lines = [json.loads(l) for l in open(a.runlist) if l.strip()]
    state = {"gb": size_gb(root), "t": time.time()}

    def stop():
        if time.time() - state["t"] > 120:
            state.update(gb=size_gb(root), t=time.time())
        return (a.end_epoch and time.time() > a.end_epoch - a.margin) or state["gb"] > a.max_gb

    def report(r):
        print(f"{time.strftime('%m-%d %H:%M:%S')} {r[1].splitlines()[0][:300]} {r[2]:.0f}s {r[0]}", flush=True)
        return r[1].startswith("FAILED")

    mism = check_identity(lines, root, a.items)
    if mism:
        print("finished runs do not match the run list, commit or probe file; no work done:", *mism[:20], sep="\n",
              flush=True)
        return 2
    bad = left = broke = 0
    todo = [l for l in lines if not (root / l["out"] / "DONE").exists()]
    print(f"{len(todo)} of {len(lines)} runs to run; {state['gb']:.2f} GB", flush=True)
    # seed-major: blocks of BLOCK seeds outer, phases inner, so that finished seeds are complete (every run of a seed)
    # before the next block starts, and the episode cache of a block is dropped before the next
    seeds = sorted({l["seed"] for l in todo}, key=[l["seed"] for l in todo].index)
    for i in range(0, len(seeds), BLOCK):
        blk = [l for l in todo if l["seed"] in seeds[i:i + BLOCK]]
        keys = {(l["stage"], l["rho"], l["n"], l["seed"], l["rend"], l["world"]) for l in blk}
        keys |= {("ft", r, l["n"], l["seed"], l["rend"], g) for l in blk if l["stage"] != "pre" for r, g in PLAYERS}
        keys = sorted(keys, key=str)
        t = time.time()
        if not stop() and not broke:
            _, _, b = pool_map(make_data, [(k,) for k in keys], a.workers, stop, report)
            broke += b
            print(f"block {i // BLOCK}: data for {len(keys)} keys in {time.time() - t:.0f}s", flush=True)
        for ph in sorted({l["phase"] for l in blk}):
            js = [(l, a.root, a.items) for l in blk if l["phase"] == ph and not (root / l["out"] / "DONE").exists()]
            if broke:                                  # after a pool break nothing more starts in this job
                left += len(js); continue
            f, n, b = pool_map(one, js, a.workers, stop, report)
            bad += f; left += n; broke += b
        print(f"block {i // BLOCK}: seeds {seeds[i:i + BLOCK]}, {len(blk)} runs in {time.time() - t:.0f}s", flush=True)
        cache = os.environ.get("PBST_CACHE")
        if cache:
            for f in Path(cache).glob("*.npz"):
                f.unlink()
    done = sum((root / l["out"] / "DONE").exists() for l in lines)
    print(f"finished: {done} of {len(lines)} done, {bad} failed, {left} not started, {broke} pool breaks; "
          f"{size_gb(root):.3f} GB", flush=True)
    if done == len(lines) and a.all_done:
        Path(a.all_done).parent.mkdir(parents=True, exist_ok=True)
        Path(a.all_done).write_text(f"{done} runs {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return 0 if done == len(lines) else 1


if __name__ == "__main__":
    sys.exit(main())
