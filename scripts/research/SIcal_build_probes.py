"""Build or check SIcal's three competence probe files (SIcal design, section 4). CPU only, deterministic.

    python scripts/research/SIcal_build_probes.py --out-dir DIR --si2 PROBES_SI2.jsonl [--write-expected F]
    python scripts/research/SIcal_build_probes.py --check-dir DIR --expected pace/research/probes_sical.expected.json

F1 and F2: SI2's builder (`probes2.build_sup`) at fresh seeds 3101 and 3102, twins dropped. S: the non-twin supported
probes of SI2's frozen file (its SHA-256 is checked first). Floats are rounded and hashed as SI's writer does
(`SI_build_probes.write`, `coarse_digest`, `check`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from wf.research.sical import probes_cal as PC

_spec = importlib.util.spec_from_file_location("SI_build_probes", Path(__file__).with_name("SI_build_probes.py"))
SB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SB)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir")
    ap.add_argument("--si2")
    ap.add_argument("--write-expected")
    ap.add_argument("--check-dir")
    ap.add_argument("--expected")
    a = ap.parse_args(argv)
    if a.check_dir:
        exp = json.load(open(a.expected))
        ok = True
        for f in PC.FILES:
            p = Path(a.check_dir) / f"comp_{f}.jsonl"
            good = p.exists() and check_one(p, exp[f])
            if good:
                PC.load(p)                       # only competence probes, SI2's quotas
            ok &= bool(good)
        sys.exit(0 if ok else 1)
    if hashlib.sha256(Path(a.si2).read_bytes()).hexdigest() != PC.SI2_SHA:
        sys.exit("SI2's probe file differs from its frozen SHA-256: refused")
    out = Path(a.out_dir)
    exp = {}
    for f in PC.FILES:
        recs = PC.build_fresh(PC.FRESH[f]) if f in PC.FRESH else PC.derive_si2(Path(a.si2))
        p = out / f"comp_{f}.jsonl"
        sha = SB.write(recs, p)
        exp[f] = {"n": len(recs), "seed": PC.FRESH.get(f, 2027), "sha256": sha, "coarse_digest": SB.coarse_digest(p)}
        print(f, len(recs), sha)
    if a.write_expected:
        json.dump(exp, open(a.write_expected, "w"), indent=1)


def check_one(p: Path, entry: dict) -> bool:
    """SI's check (`SI_build_probes.check`) against one entry: the SHA-256, or failing that the coarse digest."""
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha == entry["sha256"]:
        print(p.name, "SHA-256 matches", sha)
        return True
    cd = SB.coarse_digest(p)
    print(p.name, "SHA-256", sha, "differs; coarse digest", cd, "expected", entry["coarse_digest"])
    return cd == entry["coarse_digest"]


if __name__ == "__main__":
    main()
