"""Build the GPU pilot's probe file (SI design v2, section 5). CPU only, deterministic (seed 2026).

    python scripts/research/SI_build_probes.py --out runs_mock/si/probes_pilot.jsonl

Writes the JSONL file and a .sha256 beside it. Sets: main (E1, 2,700), long (E1, 570; no twins), on-policy (E1, 600). The
same builders and seed as SI_oracle_demo.py, so the demonstration's main, long and on-policy sets are these probes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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


COARSE_DECIMALS = 6


def coarse_digest(path: Path) -> str:
    """SHA-256 of the file's content with every float rounded to 6 decimals: equal for two builds that differ only
    by a rounding-boundary flip at the 10th decimal (confirming review m3)."""
    h = hashlib.sha256()
    for line in open(path):
        r = json.loads(line)
        h.update(json.dumps(_round(r, COARSE_DECIMALS), sort_keys=True).encode())
    return h.hexdigest()


def _round(x, nd):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    return x


def check(path: Path, expected_path: Path) -> bool:
    """True if the file's SHA-256 equals the committed expectation, or, failing that, its coarse content digest does
    (printed, so the run record shows which)."""
    exp = json.load(open(expected_path))
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if sha == exp["sha256"]:
        print("probe file: SHA-256 matches", sha)
        return True
    cd = coarse_digest(Path(path))
    print("probe file: SHA-256", sha, "differs; coarse digest", cd, "expected", exp["coarse_digest"])
    return cd == exp["coarse_digest"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--check", help="compare an existing probe file with --expected and exit 0/1")
    ap.add_argument("--expected", help="JSON with sha256 and coarse_digest (committed in the frozen tree)")
    ap.add_argument("--write-expected", help="write the expectation JSON for --out after building")
    args = ap.parse_args(argv)
    if args.check:
        sys.exit(0 if check(Path(args.check), Path(args.expected)) else 1)
    recs = build(args.seed)
    sha = write(recs, Path(args.out))
    print(len(recs), sha)
    if args.write_expected:
        json.dump({"n": len(recs), "seed": args.seed, "sha256": sha, "coarse_digest": coarse_digest(Path(args.out))},
                  open(args.write_expected, "w"), indent=1)


if __name__ == "__main__":
    main()
