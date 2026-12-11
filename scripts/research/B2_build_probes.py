"""Build B2's probe file (both generators).  python scripts/research/B2_build_probes.py OUT.jsonl"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.b2 import probes as P  # noqa: E402

out = Path(sys.argv[1])
rows = [r for gen in ("LR1", "LR9") for r in P.build(gen)]
out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
print(len(rows), hashlib.sha256(out.read_bytes()).hexdigest())
