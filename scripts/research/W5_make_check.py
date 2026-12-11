"""Check probes and B's stored scores on them, for the rescoring reproduction check (design section 7.2).

The check probes are the first 32 of B's LR9 'int' set in file order: B scored them first, so their 96 rows fill the same
three batches of 32 here as there, and only the GPU type can differ.
    python scripts/research/W5_make_check.py B_PROBES.jsonl B_RUNS_ROOT OUT_DIR
Writes OUT_DIR/check_probes.jsonl and OUT_DIR/check_expected.jsonl (arm, seed, probe_id, role, L_full).
"""
import json, sys
from pathlib import Path
ARMS = ("rand", "S", "P", "P5", "PR", "Q", "M25", "M50", "M75")
bprobes, runs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
ints = [json.loads(l) for l in open(bprobes) if '"gen": "LR9"' in l and '"set": "int"' in l]
ints = [r for r in ints if r["gen"] == "LR9" and r["set"] == "int"]
chk = ints[:32]
ids = {r["probe_id"] for r in chk}
with open(out / "check_probes.jsonl", "w") as fh:
    for r in chk:
        fh.write(json.dumps(r, sort_keys=True) + "\n")
n = 0
with open(out / "check_expected.jsonl", "w") as fh:
    for arm in ARMS:
        for s in (0, 1, 2):
            for line in open(runs / "OLMo-2-0425-1B" / "LR9" / arm / f"seed{s}" / "scores_final.jsonl"):
                r = json.loads(line)
                if r["probe_id"] in ids and r["tag_mode"] == "none":
                    fh.write(json.dumps({"arm": arm, "seed": s, "probe_id": r["probe_id"], "role": r["role"],
                                         "L_full": r["L_full"]}) + "\n"); n += 1
assert n == len(ARMS) * 3 * 3 * len(chk), n
print(len(chk), "check probes;", n, "expected rows")
