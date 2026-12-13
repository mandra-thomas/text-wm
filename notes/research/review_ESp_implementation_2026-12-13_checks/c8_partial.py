"""Analysis robustness: a time-budget stop after 18 seeds (whole seeds, additive learners) and an all-error platform."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/research")
import ESp_analysis as EA
from wf.research.esp import probes as PB, refs as RF, config as C, planted as PL, study as S
probes = PB.build(); refs = RF.build_refs(probes)
ex_int = {p["probe_id"]: RF.logit(refs[p["probe_id"]]["int|LR1"]["neutral"]) for p in probes}
def world(root, keep_seed, status_fn=lambda m: "ok"):
    (root / "probes").mkdir(parents=True)
    with open(root / "probes/probes.jsonl", "w") as f:
        for r in probes: f.write(json.dumps(r, sort_keys=True) + "\n")
    (root / "probes/refs.json").write_text(json.dumps(refs))
    rng = np.random.default_rng(3)
    for m in C.models("qwen"):
        if not keep_seed(m["seed"]): continue
        d = root / "scores/qwen" / m["key"]; d.mkdir(parents=True)
        st = status_fn(m)
        if st != "ok":
            (d / "DONE").write_text(json.dumps({"status": st, "commit": "x"})); continue
        u = rng.normal(0, 0.1); g_arm = PL.EXACT[m["arm"]]["L0"]
        with open(d / "scores.jsonl", "w") as f:
            for p in probes:
                n = ex_int[p["probe_id"]]
                if n is None: n = {"ELSE": -4.43, "LOCK": -4.0, "RETRY": -11.4}[p["cell"]]
                n += rng.normal(0, 0.3); g = g_arm + u + rng.normal(0, 0.3)
                for role, v in (("aligned", n + g), ("other", n), ("neutral", n)):
                    f.write(json.dumps({"probe_id": p["probe_id"], "role": role, "tag_mode": "none", "L_full": v}) + "\n")
        (d / "DONE").write_text(json.dumps({"status": "ok", "commit": "x"}))
for label, keep, stf in (("all 23 seeds", lambda s: True, lambda m: "ok"),
                         ("stopped after 18 seeds", lambda s: s < 1418, lambda m: "ok"),
                         ("all errors", lambda s: True, lambda m: "error")):
    root = Path(tempfile.mkdtemp()) / "R"; world(root, keep, stf)
    try:
        m = EA.clean(EA.analyze(root)); d = m["dr3"]
        print(label, "| rm1|ELSE", d["block_I"]["rm1|ELSE"]["row"], "clamp", round(d["block_I"]["rm1|ELSE"]["context"]["clamp_share"], 3),
              "gate_valid", d["block_I"]["rm1|ELSE"]["context"]["gate_valid"], "| II", d["block_II"]["row"], "| repro_ok", d["repro_ok"])
        S.report(m)
    except Exception as e:
        import traceback; traceback.print_exc(); print(label, "CRASH", repr(e))
