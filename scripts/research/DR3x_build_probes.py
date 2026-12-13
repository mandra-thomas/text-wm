"""Build DR3x's fresh LR1 probe file with B2's frozen builder (through DR2's build_probes, unchanged). No model.

    python scripts/research/DR3x_build_probes.py OUT_DIR
writes OUT_DIR/probes_DR3x.jsonl (probe seed 2033, LR1) and prints its SHA-256. Probe ids are renamed DR3x-<gen>-...
(DR2's builder names them DR2-...); nothing else changes. About 40 s on one laptop core.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from wf.research.dr2 import data as DD
from wf.research.dr3x import config as C


def build(seed=C.PROBE_SEED, gens=(C.GEN,)):
    probes = DD.build_probes(seed=seed, gens=gens)
    for r in probes:
        r["probe_id"] = r["probe_id"].replace("DR2-", "DR3x-", 1)
    return probes


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    probes = build()
    path = out / "probes_DR3x.jsonl"
    with open(path, "w") as f:
        for r in probes:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, flush=True)
    print(Counter((r["gen"], r["set"], r.get("b2_type")) for r in probes), flush=True)
