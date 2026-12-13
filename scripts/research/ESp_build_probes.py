"""Build ESp's probe file and exact references (notes/research/ESp_design.md, sections 5 and 6). No model.

    python scripts/research/ESp_build_probes.py OUT_DIR [--check]
writes OUT_DIR/probes.jsonl and OUT_DIR/refs.json and prints their SHA-256. With --check, exits 3 unless both match
notes/research/ESp_probes.sha256. About 10 s on one core.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.esp import probes as PB  # noqa: E402
from wf.research.esp import refs as RF  # noqa: E402

PINNED = ROOT / "notes" / "research" / "ESp_probes.sha256"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = PB.build()
    with open(out / "probes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    (out / "refs.json").write_text(json.dumps(RF.build_refs(rows), sort_keys=True))
    got = {"probes.jsonl": sha(out / "probes.jsonl"), "refs.json": sha(out / "refs.json")}
    for k, v in got.items():
        print(f"{v}  {k}", flush=True)
    if "--check" in sys.argv:
        want = dict(reversed(line.split()) for line in open(PINNED) if line.strip())
        if want != got:
            print(f"hash mismatch against {PINNED}: {want}", flush=True)
            sys.exit(3)
        print("hashes match the pinned file", flush=True)
