"""DK (plan section 5.1): score the untrained OLMo 2 1B backbone on B2's probe file, both generators, on CPU.

    python scripts/research/DK_base_score.py --base SNAPSHOT --probes B2/probes/probes.jsonl --out DIR [--sets bal,twin,int]

Uses B's frozen scorer unchanged (wf.research.house.run.load_model / score_probes, arm "P": untagged rows only). The
only difference from B2's scoring: float32 on CPU instead of bfloat16 on GPU (recorded in meta.json). Resumes per row
(score_probes skips rows already written). One file per generator: scores_LR1.jsonl, scores_LR9.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import torch

from wf.research.house import run as HR


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--sets", default="bal,twin,int")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--limit", type=int, default=0, help="test only: score the first N probes per generator")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    sets = set(a.sets.split(","))
    print("args", vars(a), flush=True)
    tok, model = HR.load_model(a.base, dtype=torch.float32)
    dev = torch.device("cpu")
    model.to(dev)
    allp = [json.loads(l) for l in open(a.probes)]
    meta = {"base": a.base, "probes_sha": HR.file_sha(a.probes), "sets": sorted(sets), "dtype": "float32",
            "device": "cpu", "torch": torch.__version__, "host": platform.node(), "threads": a.threads,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "start": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for gen in ("LR1", "LR9"):
        probes = [p for p in allp if p["gen"] == gen and p["set"] in sets]
        if a.limit:
            probes = probes[: a.limit]
        t = time.time()
        HR.score_probes(model, tok, probes, "P", dev, out / f"scores_{gen}.jsonl", bs=16)
        n = sum(1 for _ in open(out / f"scores_{gen}.jsonl"))
        meta[f"n_rows_{gen}"] = n
        meta[f"sec_{gen}"] = round(time.time() - t, 1)
        print(gen, "rows", n, "expected", 3 * len(probes), "sec", meta[f"sec_{gen}"], flush=True)
        if n != 3 * len(probes):
            raise SystemExit(f"{gen}: {n} rows, expected {3 * len(probes)}")
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
