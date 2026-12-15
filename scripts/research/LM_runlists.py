"""LM run lists (notes/research/LM_design.md). One JSON line per training run; the job reads them in order.

    python scripts/research/LM_runlists.py calib --model qwen3-8b --lr 1e-4 3e-4 --seeds 1300 1301 --out F
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

R = "/storage/ice1/2/1/gmat3/research"
DR3P = f"{R}/DR3/probes"
STEPS, N = 626, 20_000


def calib(model, lrs, seeds):
    for s in seeds:
        for lr in lrs:
            yield dict(id=f"{model}/lr{lr}/seed{s}", arm="r0", gen="LR1", seed=s, lr=float(lr), n_train=N, steps=STEPS,
                       probes=f"{DR3P}/probes_calib.jsonl", roles=["neutral"], ckpts=[], keep=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("calib",)); ap.add_argument("--model", required=True)
    ap.add_argument("--lr", nargs="+", required=True); ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in calib(a.model, a.lr, a.seeds)))


if __name__ == "__main__":
    main()
