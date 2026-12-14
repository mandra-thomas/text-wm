"""Build DR2's fresh probe file (probe seed 2029, both generators, sets int, bal, twin) and the exact references of DR's
five coupling arms for its LR1 probes (notes/research/DR2_design.md, section 7). No model.

    python scripts/research/DR2_build_probes.py OUT_DIR [--calib]
writes OUT_DIR/probes.jsonl and OUT_DIR/DR2_refs.json, and prints their SHA-256. With --calib: the calibration probe
file (probe seed 2030, LR1 only) as OUT_DIR/probes_calib.jsonl, without references (calibration reads competence only).
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from wf.research.dr2 import data as DD

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
if "--calib" in sys.argv:
    probes = DD.build_probes(seed=DD.CALIB_PROBE_SEED, gens=("LR1",))
    with open(out / "probes_calib.jsonl", "w") as f:
        for r in probes:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(hashlib.sha256((out / "probes_calib.jsonl").read_bytes()).hexdigest(), "probes_calib.jsonl")
    sys.exit(0)
probes = DD.build_probes()
with open(out / "probes.jsonl", "w") as f:
    for r in probes:
        f.write(json.dumps(r, sort_keys=True) + "\n")
spec = importlib.util.spec_from_file_location("DRA", Path(__file__).with_name("DR_analysis.py"))
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
(out / "DR2_refs.json").write_text(json.dumps(A.build_refs(str(out / "probes.jsonl")), sort_keys=True))
for name in ("probes.jsonl", "DR2_refs.json"):
    print(hashlib.sha256((out / name).read_bytes()).hexdigest(), name)
from collections import Counter
print(Counter((r["gen"], r["set"], r.get("b2_type")) for r in probes))
