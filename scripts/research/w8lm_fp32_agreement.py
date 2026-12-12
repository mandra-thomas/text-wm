"""W8LM deviation D1, diagnostic (not a gate): does the cached, batched scorer agree with whole-prompt scoring when the
model runs in float32? If the smoke's bf16 disagreement (up to 1 nat for Qwen3-8B) is bf16 arithmetic, fp32 agreement
should be near 1e-3 nats; a cache or padding bug would persist in fp32.

    python scripts/research/w8lm_fp32_agreement.py --run RUN --probes PROBES --model qwen3-8b --out FILE

Scores the same 48 probes as the smoke's agreement check (eval half, first 48, without the task line) in fp32, cached
and whole, and compares both with the smoke's stored bf16 scores. Writes FILE (JSON). Reads nothing from any closed loop.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wf.research.w8lm import compete as CO
from wf.research.w8lm import prompts as PR
from wf.research.w8lm.run import N_AGREE, load_probes, meta, prefix_samples
from wf.research.w8lm.scorer import ChatYesNo


def stats(a, b) -> dict:
    d = np.abs(np.asarray(a) - np.asarray(b))
    return {"median_abs": float(np.median(d)), "p95_abs": float(np.quantile(d, 0.95)), "max_abs": float(d.max()),
            "mean": float(np.mean(np.asarray(a) - np.asarray(b))), "pearson": float(np.corrcoef(a, b)[0, 1])}


def main():
    ap = argparse.ArgumentParser()
    for x in ("--run", "--probes", "--model", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args()
    probes = load_probes(a.probes)
    sc = ChatYesNo(a.model, device="cuda", dtype="fp32", bs=16)
    s = prefix_samples(probes)
    assert sc.readout_check(s)["ok"]
    sc.set_prefix(s)
    ag = [p for p in probes if CO.half(p["probe_id"]) == "eval"][:N_AGREE]
    msgs = [PR.probe_messages(p, "neutral") for p in ag]
    fast = [x[0] for x in sc.score(msgs)]
    ref = [x[0] for x in sc.reference_scores(msgs)]
    old = json.load(open(Path(a.run) / "smoke" / a.model / "agreement.json"))
    out = {"model": a.model, "n": len(msgs), "meta": meta(),
           "fp32_cached_vs_fp32_whole": stats(fast, ref),
           "bf16_cached_vs_bf16_whole (smoke)": stats(old["fast"], old["reference"]),
           "bf16_whole_vs_fp32_whole": stats(old["reference"], ref),
           "bf16_cached_vs_fp32_whole": stats(old["fast"], ref),
           "fp32_cached": fast, "fp32_whole": ref}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if "vs" in k}, indent=1))
    sc.close()


if __name__ == "__main__":
    main()
