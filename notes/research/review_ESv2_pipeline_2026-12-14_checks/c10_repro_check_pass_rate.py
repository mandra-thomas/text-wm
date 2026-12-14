"""Review check c10: how often would ES-v2's goal-line reproduction check fail a model whose behaviour did not change?

score.GoalScorer re-scores the first REPRO_N = 60 probes of a seed on the NEUTRAL line with the kept bfloat16 adapter
and compares them with the end-of-training neutral scores using W8's tolerance (score.agreement: median |d| <= 0.25,
95th percentile <= 1.0, Pearson >= 0.99, |mean| <= 0.15). A failure drops the seed from every arm.

The first 60 probes are cells base (24), s60 (24) and s30 (12). Their neutral log-odds differ only by cell (exactly
-ln f between cells), so their spread is small (about 0.45 nats at exact reading). ESp (ESp_results.md section 2.3)
found that Qwen rescoring changes a value by one bfloat16 grid step (typically 0.125 to 0.25 nats) for 1.4 to 1.8% of
per-line values in most DR3 arms and 17% in the LR9 arm r0_LR9, and that the Pearson criterion fails when the spread
is not large next to that step. This simulation plants exact cell means (from world.exact_p, null arm, neutral line)
times a reading slope, adds within-cell model variation, rounds to a 0.25 grid as ESp observed, then moves a fraction
of values by one grid step on "rescoring", and applies the real score.agreement.
Run from the repository root.
"""
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402

from wf.research.esv2 import config as C  # noqa: E402
from wf.research.esv2 import probes as P  # noqa: E402
from wf.research.esv2 import score as SC  # noqa: E402
from wf.research.esv2 import world as W  # noqa: E402

ps = P.probes(0)[: C.REPRO_N]
cells = [p["cell"] for p in ps]
exact = np.array([W.logit(W.exact_p("null", 2, p["history"], p["query"], 0, p["box"])) for p in ps])
print("first 60 probes' cells:", {c: cells.count(c) for c in dict.fromkeys(cells)})
print("exact neutral log-odds per cell:", {c: round(float(exact[[i for i, x in enumerate(cells) if x == c]].mean()), 3)
                                           for c in dict.fromkeys(cells)}, " SD over the 60:", round(float(exact.std()), 3))
rng = np.random.default_rng(5)
base = exact[0]
print("reading  within-SD  step   p_change  pass_rate  (2,000 simulated models each)")
for read in (1.0, 0.8):
    for within in (0.05, 0.15):
        for step in (0.25, 0.125):
            for pc in (0.015, 0.05, 0.10, 0.17):
                ok = 0
                for _ in range(2000):
                    true = base + read * (exact - base) + rng.normal(0, within, len(exact))
                    stored = np.round(true / 0.25) * 0.25
                    move = rng.random(len(exact)) < pc
                    new = stored + move * rng.choice([-step, step], len(exact))
                    ok += SC.agreement(list(new), list(stored))["pass"]
                print(f"{read:6.1f} {within:9.2f} {step:6.3f} {pc:9.3f} {ok / 2000:9.3f}")
