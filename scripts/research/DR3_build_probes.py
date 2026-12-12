"""Build DR3's three fresh probe files with B2's frozen builder (through DR2's build_probes, unchanged), and the exact
references of DR's five coupling arms for the main file's LR1 probes (notes/research/DR3_design.md, section 8). No model.

    python scripts/research/DR3_build_probes.py OUT_DIR
writes OUT_DIR/probes_timing.jsonl (probe seed 2039, LR1; the timing smoke only), OUT_DIR/probes_calib.jsonl (2031,
LR1; calibration only), OUT_DIR/probes.jsonl (2032, LR1 and LR9; main only) and OUT_DIR/DR3_refs.json, and prints
their SHA-256. Probe ids are renamed DR3-<gen>-<seed>-<i> (DR2's builder names them DR2-...); nothing else changes.
"""
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

from wf.research.dr2 import data as DD
from wf.research.dr3 import config as C


def build(seed, gens):
    probes = DD.build_probes(seed=seed, gens=gens)
    for r in probes:
        r["probe_id"] = r["probe_id"].replace("DR2-", "DR3-", 1)
    return probes


def write(probes, path):
    with open(path, "w") as f:
        for r in probes:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(hashlib.sha256(Path(path).read_bytes()).hexdigest(), Path(path).name, flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    write(build(C.TIMING_PROBE_SEED, ("LR1",)), out / "probes_timing.jsonl")
    write(build(C.CALIB_PROBE_SEED, ("LR1",)), out / "probes_calib.jsonl")
    main = build(C.MAIN_PROBE_SEED, ("LR1", "LR9"))
    write(main, out / "probes.jsonl")
    print(Counter((r["gen"], r["set"], r.get("b2_type")) for r in main), flush=True)
    spec = importlib.util.spec_from_file_location("DRA", Path(__file__).with_name("DR_analysis.py"))
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    (out / "DR3_refs.json").write_text(json.dumps(A.build_refs(str(out / "probes.jsonl")), sort_keys=True))
    print(hashlib.sha256((out / "DR3_refs.json").read_bytes()).hexdigest(), "DR3_refs.json", flush=True)
