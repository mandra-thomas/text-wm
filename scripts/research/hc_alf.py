"""Items A and B(ii) of notes/research/harm_causal_plan.md (CPU; archived inputs, read-only).

    python scripts/research/hc_alf.py --archive ../text-wm-runs-archive --out notes/research/hc_analysis

Writes OUT/hc_alf_metrics.json (SHA256SUMS is written separately after all analyses). Gate first: the natcons task-caused settled-failing
executions per episode for Qwen3-8B must reproduce Paper A (d)'s 0.112 (log-odds 0) and 0.030 (common threshold)
within 0.0005; otherwise the script stops before any item A or B number is computed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.hc import alf_harm as H  # noqa: E402


def gate(data: dict) -> dict:
    model = "qwen3-8b"
    tau = H.common_threshold(data, model)
    out = {}
    for name, t in (("logodds0", 0.0), ("common", tau)):
        per = {g: 0 for g in data["games"]}
        for g, _t, cs in H.state_sets(data):
            if len(cs) == 1 or any(c.L[model].get("aware") is None for c in cs):
                continue
            ea = H.execute(cs, [c.L[model]["aware"] for c in cs], "pv", t)
            eb = H.execute(cs, [c.L[model]["blind"] for c in cs], "pv", t)
            per[g] += int(cs[ea].sfg) - int(cs[eb].sfg)
        out[name] = float(np.mean(list(per.values())))
    out["expected"] = {"logodds0": 0.112, "common": 0.030}
    out["passed"] = abs(out["logodds0"] - 0.112) < 0.0005 and abs(out["common"] - 0.030) < 0.0005
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = H.load(a.archive)
    res = {"plan": "notes/research/harm_causal_plan.md sections 1-3", "oracle": H.oracle_validation(data)}
    res["gate"] = gate(data)
    print("gate", res["gate"], flush=True)
    if not res["gate"]["passed"]:
        (a.out / "hc_alf_metrics.json").write_text(json.dumps(res, indent=1) + "\n")
        sys.exit("reproduction gate failed; nothing else computed")
    W = H.boot_weights(data["games"])
    res["models"] = {}
    for m in H.MODELS:
        print("model", m, round(time.time() - t0), flush=True)
        res["models"][m] = {"A": H.item_a(data, m, W), "A_decisions": H.decision_swaps(data, m),
                            "B": H.item_b(data, m),
                            "posthoc_swapped": H.posthoc_swapped(data, m, W),
                            "posthoc_a4_within_state": H.posthoc_a4_within_state(data, m, W)}
    res["inputs_sha256"] = {str(Path(f).relative_to(a.archive)): sha(Path(f)) for f in data["inputs"]["labels"]}
    import glob as _g
    from wf.research.natcons import archive as NA
    for m in H.MODELS:
        for f in sorted(_g.glob(str(a.archive / NA.S1B_SCORE.format(model=m) / "shard_*/scoring.jsonl"))):
            res["inputs_sha256"][str(Path(f).relative_to(a.archive))] = sha(Path(f))
    res["inputs_sha256"]["ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl"] = sha(
        a.archive / "ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl")
    p = a.out / "hc_alf_metrics.json"
    p.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
