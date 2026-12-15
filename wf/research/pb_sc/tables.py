"""Enumerate every box-blind class of at most 5 events, for every goal relation, exactly (PB_SC design, section 2).

    python -m wf.research.pb_sc.tables --out TABLES.pkl --workers 24

TABLES.pkl: {"sources": names, "c2": {C2 class: (sources, 2) array of (Z, S)}}. C1 and C0 sums follow by adding.
"""
from __future__ import annotations

import argparse
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

from wf.research.pb_sc import coarse as K

TYPES = tuple(("L", a, b) for a in (0, 1) for b in (0, 1)) + tuple((k, r) for k in "TUC" for r in (0, 1))
MAX_EVENTS = 5


def all_c1(max_events: int = MAX_EVENTS) -> list:
    return [(rel, tuple(sorted(ev))) for n in range(max_events + 1)
            for ev in itertools.combinations_with_replacement(sorted(TYPES), n) for rel in "AON"]


def build(workers: int, max_events: int = MAX_EVENTS) -> dict:
    cs = all_c1(max_events)
    cs.sort(key=lambda c: -len(set(c[1])) - 10 * len(c[1]))            # longest first
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(K.enumerate_c1, cs, chunksize=4):
            out.update(r)
    return {"sources": K.SOURCES, "c2": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    ap.add_argument("--max-events", type=int, default=MAX_EVENTS)
    a = ap.parse_args(argv)
    t = time.time()
    tab = build(a.workers, a.max_events)
    with open(a.out + ".tmp", "wb") as f:
        pickle.dump(tab, f, protocol=4)
    os.replace(a.out + ".tmp", a.out)
    print(f"{len(tab['c2'])} box-aware classes in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
