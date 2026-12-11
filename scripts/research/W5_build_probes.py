"""Build the W5 query sets (design section 4).   python scripts/research/W5_build_probes.py OUT_DIR"""
import hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.w5 import probes as PB  # noqa: E402
N_DEP, N_HIST = 250, 300
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); t = time.time()
rows = PB.build_all("LR9", N_DEP, N_HIST)
p = out / "w5_probes_LR9.jsonl"
p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
meta = {"n": len(rows), "n_dep": N_DEP, "n_hist": N_HIST, "seed": PB.PROBE_SEED, "gen": "LR9",
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
(out / "w5_probes_meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta), round(time.time() - t), "s")
