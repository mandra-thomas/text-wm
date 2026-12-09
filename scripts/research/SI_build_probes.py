"""Build the GPU pilot's probe file (SI design v2, section 5). CPU only, deterministic (seed 2026).

    python scripts/research/SI_build_probes.py --out runs_mock/si/probes_pilot.jsonl

Writes the JSONL file and a .sha256 beside it. Sets: main (E1, 2,700), long (E1, 570; no twins), on-policy (E1, 600). The
same builders and seed as SI_oracle_demo.py, so the demonstration's main, long and on-policy sets are these probes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wf.research.si import items as I
from wf.research.si import world as W

MAIN = {"retry": 200, "carried": 200, "elsewhere": 200, "twin": 800, "inferred": 100,
        "u_low": 400, "u_mid": 400, "u_high": 400}
SMALL = {"retry": 60, "carried": 60, "elsewhere": 60, "twin": 240, "inferred": 30,
         "u_low": 120, "u_mid": 120, "u_high": 120}
LONG = {k: v for k, v in SMALL.items() if k != "twin"}    # twins are short by construction (base history <= 4)


FLOAT_DECIMALS = 10


def canonical(x):
    """Round every float to FLOAT_DECIMALS places so that the file, and its SHA-256, do not depend on last-bit
    floating-point differences between numpy builds or CPUs. Found in the ICE CPU dry run (job 7655324): the
    cluster build (numpy 2.3.5) and the laptop build (numpy 2.4.6) agreed on every probe, history, query, label and
    oracle value, and differed only in coherence log-ratios, by at most 4.4e-16, which changed the hash."""
    if isinstance(x, float):
        return round(x, FLOAT_DECIMALS)
    if isinstance(x, dict):
        return {k: canonical(v) for k, v in x.items()}
    if isinstance(x, list):
        return [canonical(v) for v in x]
    return x


def write(recs: list, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(canonical(r), sort_keys=True) + "\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(str(path) + ".sha256").write_text(sha + "\n")
    return sha


def build(seed: int = 2026) -> list:
    return (I.build_probes(W.E1, seed, MAIN, range(0, 6), "main")
            + I.build_probes(W.E1, seed, LONG, range(7, 10), "long")
            + I.build_onpolicy(W.E1, seed, 600, "same"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    recs = build(args.seed)
    sha = write(recs, Path(args.out))
    print(len(recs), sha)


if __name__ == "__main__":
    main()
