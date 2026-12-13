"""The OLMo block (never exercised by the tests): synthetic score files for olmo7 and olmo1, through analyze() and report()."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/research")
import ESp_analysis as EA
from wf.research.esp import probes as PB, refs as RF, config as C, study as S
probes = PB.build(); refs = RF.build_refs(probes)
root = Path(tempfile.mkdtemp()) / "R"; (root / "probes").mkdir(parents=True)
with open(root / "probes/probes.jsonl", "w") as f:
    for r in probes: f.write(json.dumps(r, sort_keys=True) + "\n")
(root / "probes/refs.json").write_text(json.dumps(refs))
rng = np.random.default_rng(9)
def lg(p):
    return None if p <= 0 or p >= 1 else np.log(p) - np.log1p(-p)
for plat in ("olmo7", "olmo1"):
    for m in C.models(plat):
        d = root / "scores" / plat / m["key"]; d.mkdir(parents=True)
        if plat == "olmo1" and m["key"] == "LR9/P/seed5":
            (d / "DONE").write_text(json.dumps({"status": "repro_failed", "commit": "x"})); continue
        with open(d / "scores.jsonl", "w") as f:
            for p in probes:
                ref = refs[p["probe_id"]][m["ref"]]
                vals = {}
                for role in PB.ROLES:
                    v = lg(ref[role]); v = (-6.0 - 3 * rng.random()) if v is None else v
                    vals[role] = v + rng.normal(0, 0.3)
                for role, v in vals.items():
                    f.write(json.dumps({"probe_id": p["probe_id"], "role": role, "tag_mode": "none", "L_full": v}) + "\n")
        (d / "DONE").write_text(json.dumps({"status": "ok", "commit": "x"}))
m = EA.clean(EA.analyze(root))
o = m["olmo"]
print("arms", list(o["arms"]))
print("expectations", {k: v["outcome"] for k, v in o["expectations"].items()})
print("paired", {k: (round(v["mean"], 3) if v["mean"] is not None else None, v["n"]) for k, v in o["paired_7B_minus_1B_LR9_P"].items()})
rep = S.report(m)
print(rep[rep.find("## OLMo"):][:1500])
