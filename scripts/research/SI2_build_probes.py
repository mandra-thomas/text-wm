"""Build the SI2 probe file (SI2 design, section 5). CPU only, deterministic (seed 2027; the pilot used 2026).

    python scripts/research/SI2_build_probes.py --out PATH [--write-expected pace/research/probes_si2.expected.json]
    python scripts/research/SI2_build_probes.py --check PATH --expected pace/research/probes_si2.expected.json

Floats are rounded to 10 decimals before hashing and a 6-decimal content digest is also checked (SI's fix for
last-bit differences between numpy builds; `SI_build_probes.canonical`, `coarse_digest`, `check`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from wf.research.si2 import probes2 as P

_spec = importlib.util.spec_from_file_location("SI_build_probes", Path(__file__).with_name("SI_build_probes.py"))
SB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SB)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--check")
    ap.add_argument("--expected")
    ap.add_argument("--write-expected")
    a = ap.parse_args(argv)
    if a.check:
        sys.exit(0 if SB.check(Path(a.check), Path(a.expected)) else 1)
    recs = P.build_all(a.seed)
    sha = SB.write(recs, Path(a.out))
    print(len(recs), sha)
    if a.write_expected:
        json.dump({"n": len(recs), "seed": a.seed, "sha256": sha, "coarse_digest": SB.coarse_digest(Path(a.out))},
                  open(a.write_expected, "w"), indent=1)


if __name__ == "__main__":
    main()
