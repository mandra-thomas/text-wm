"""DR3 timing smoke, data side (notes/research/DR3_design.md, section 10). Times the CPU work a DR3 GPU run does before
training: generating and tokenizing 20,000 episodes of the uncoupled arm r0 and of the LR9 arm, and 80,000 goal-free
stage-A episodes. No model is trained here and nothing is scored; the GPU side is a goal-free dr3.run stage-A run.

    python scripts/research/DR3_timing.py --base SNAP --out OUT.json
"""
import argparse
import json
import time

from wf.research.dr2 import data as DD
from wf.research.dr3 import config as C
from wf.research.house import run as HR

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(a.base)
res = {}
for name, fn in (("r0_20k", lambda: DD.stage_b_sequences("r0", 20000, C.TIMING_SEED)),
                 ("r0_LR9_20k", lambda: DD.stage_b_sequences("r0_LR9", 20000, C.TIMING_SEED)),
                 ("stageA_80k", lambda: DD.stage_a_sequences(80000, C.TIMING_SEED))):
    t = time.time(); seqs = fn(); g = time.time() - t
    t = time.time(); enc = [HR.encode(tok, s.text, s.spans, 512) for s in seqs]; e = time.time() - t
    res[name] = {"generate_sec": round(g, 1), "encode_sec": round(e, 1), "n": len(seqs),
                 "tokens": int(sum(len(x[0]) for x in enc)), "straddle": int(sum(x[2] for x in enc))}
    print(name, res[name], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
