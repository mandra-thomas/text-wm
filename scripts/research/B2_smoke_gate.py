"""Machine-checked smoke gate of B2 (notes/research/B2_design.md, section 10). Pipeline facts only: no goal effect and
no contrast between arms is computed.

    python scripts/research/B2_smoke_gate.py SMOKE_ROOT PROBES.jsonl PROBES_SHA256_FILE GATE.json
"""
import hashlib
import json
import math
import sys
from pathlib import Path

root, probes_p, sha_p, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
crit = {}
crit["probe_file_sha_matches_commit"] = (hashlib.sha256(probes_p.read_bytes()).hexdigest()
                                         == sha_p.read_text().split()[0])
probes = [json.loads(l) for l in open(probes_p)]
p9 = [p for p in probes if p["gen"] == "LR9"]
n_mid = sum(p["set"] in ("bal", "twin") for p in p9)
informed = {}
for arm in ("P", "PR", "S", "Q", "PRm"):
    d = root / arm
    c = {"done": (d / "DONE").exists()}
    if c["done"]:
        fin = [json.loads(l) for l in open(d / "scores_final.jsonl")]
        mid = [json.loads(l) for l in open(d / "scores_mid.jsonl")]
        c["final_rows"] = len(fin) == 3 * len(p9)
        c["final_keys_unique"] = len({(r["probe_id"], r["role"]) for r in fin}) == len(fin)
        c["mid_rows"] = len(mid) == 3 * n_mid
        c["finite"] = all(math.isfinite(r["L_full"]) for r in fin + mid)
        c["no_straddle"] = not any(r["straddle"] for r in fin + mid)
        tm = json.load(open(d / "train_meta.json"))
        c["no_training_straddle"] = tm["straddle_tokens"] == 0
        c["clean_tree"] = json.load(open(d / "run_meta.json"))["git_dirty"] is False
        c["float32_adapter_removed"] = not (d / "adapter_final").exists()
        if arm in ("P", "PR", "Q"):
            informed[arm] = tm["informed_share"]
    crit[arm] = c
crit["kept_adapter_present"] = (root / "P" / "adapter_final_bf16" / "adapter_model.safetensors").exists()
crit["same_policy_draws_P_PR_Q"] = len(informed) == 3 and len(set(informed.values())) == 1
try:                # B's frozen runner and B2's runner must train to the same validation loss on the same small job
    b = json.load(open(root / "P_frozenB" / "val.json"))["val_loss_per_token"]
    n = json.load(open(root / "P" / "val.json"))["val_loss_per_token"]
    step = lambda r: [json.loads(l) for l in open(root / r / "train_log.jsonl")][-1]["loss"]      # noqa: E731
    b8, n8 = step("P_frozenB"), step("P")
    crit["val_loss_and_last_step_loss_frozen_vs_b2"] = [b, n, b8, n8]
    crit["trainer_matches_frozen_B"] = abs(b - n) <= 0.005 * b and abs(b8 - n8) <= 0.005 * b8
except Exception as e:  # noqa: BLE001
    crit["trainer_matches_frozen_B"] = False
    crit["error"] = repr(e)
ok = all(v if isinstance(v, bool) else all(v.values()) for k, v in crit.items()
         if isinstance(v, (bool, dict)))
json.dump({"pass": bool(ok), "criteria": crit}, open(out, "w"), indent=1)
print(json.dumps({"pass": bool(ok), "criteria": crit}, indent=1))
sys.exit(0 if ok else 1)
