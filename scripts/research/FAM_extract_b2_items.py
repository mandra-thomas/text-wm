"""Item-level quantity FAM's spread condition 5 needs for OLMo-2-1B's positive control (FAM_design.md, section 6):
per B2 run, the mean goal effect over retry items the run itself registers, and their number, computed with FAM's
own function from B2's frozen score files. Read only; CPU; run once before the FAM freeze. Writes only these two
quantities per type (no dissociated share: DK reports OLMo's).

    python scripts/research/FAM_extract_b2_items.py B2_RUNS_ROOT PROBES.jsonl OUT.json
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import FAM_analysis as F  # noqa: E402

root, probes_p, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
probes = F.A.load_probes(probes_p)
res = {"source": str(root), "probes_sha": hashlib.sha256(open(probes_p, "rb").read()).hexdigest(), "runs": {}}
for gen in ("LR1", "LR9"):
    for arm in ("P", "PR", "S", "PRm"):
        for d in sorted((root / "OLMo-2-0425-1B" / gen / arm).glob("seed*")):
            if not (d / "DONE").exists():
                continue
            dm = F.dissociation(F.A.read_jsonl(d / "scores_final.jsonl"), probes)
            res["runs"][f"{gen}|{arm}|{int(d.name[4:])}"] = {k: v for k, v in dm.items()
                                                            if k.startswith(("Greg_", "Nreg_"))}
json.dump(res, open(out, "w"), indent=1, sort_keys=True)
print(len(res["runs"]), "runs")
