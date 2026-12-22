"""Write PB-E3A's run list (notes/research/PB_E3A_runlist.tsv), read by pace/research/PB_E3A_runs.sbatch.

    python scripts/research/pb_e3a_runlist.py [--out notes/research/PB_E3A_runlist.tsv]

One row per run: order, job, seed, world, arm, run folder (relative to the study root). Row 0 is the reproduction
anchor (TLD's M10, seed 3, LR1, retrained through PB-E3A's launcher; job 1 only). The 72 main runs follow in the order
seed, world, arm (S5, P5, M10m), so that a stop costs whole seeds and never one arm of a seed. Seeds 3-6, 7-10 and
11-14 form jobs 1, 2 and 3.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pb_e3a_arms as EA  # noqa: E402

BASE = "OLMo-2-0425-1B"
JOB_OF_SEED = {s: 1 + (s - 3) // 4 for s in EA.SEEDS}
ANCHOR = (3, "LR1", "M10")


def rows() -> list[tuple]:
    out = [(0, 1, ANCHOR[0], ANCHOR[1], ANCHOR[2], f"anchor/{BASE}/{ANCHOR[1]}/{ANCHOR[2]}/seed{ANCHOR[0]}")]
    for i, (s, g, a) in enumerate(EA.run_list(), start=1):
        out.append((i, JOB_OF_SEED[s], s, g, a, f"runs/{BASE}/{g}/{a}/seed{s}"))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parents[1] / "notes/research/PB_E3A_runlist.tsv"))
    a = ap.parse_args(argv)
    lines = ["order\tjob\tseed\tgen\tarm\tdir"] + ["\t".join(map(str, r)) for r in rows()]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} rows ({len(lines) - 2} main runs + 1 anchor) -> {a.out}")


if __name__ == "__main__":
    main()
