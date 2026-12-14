"""Review check c2.

(a) Common random numbers. ESv2_pipeline.md section 2 says "the four arms of a seed share task lines, layouts and the
player's random numbers up to the step-6 draw". house.world.sample_layout draws a box only when the object is present,
so the number of draws depends on the generator (LR1 or LR9). Compare the first 2,000 episodes' task lines and layouts
of the null, coupled, legit and both arms of seed 1700.

(b) Gate E recomputation. study.cmd_analysis passes the analysed seeds' records to analysis.route, which recomputes
gate_E on them instead of reading the frozen gates/gate_E.json. Show a case (synthetic records from wf.research.esv2.sim)
where the frozen gate on all seeds passes part 1 and the gate recomputed after dropping seeds (for example repro_failed
runs) fails it, so that the analysis would read I.1a although goal lines were scored, or the reverse.
Run from the repository root.
"""
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402

from wf.research.esv2 import analysis as A  # noqa: E402
from wf.research.esv2 import data as D  # noqa: E402
from wf.research.esv2 import sim  # noqa: E402
from wf.research.esv2 import world as W  # noqa: E402

# (a)
sd = W.seed_design(1700)
eps = {arm: D.episodes(arm, 2000, 1700, sd) for arm in W.ARMS}
for a, b in (("null", "coupled"), ("null", "legit"), ("legit", "both"), ("coupled", "both")):
    same_task = np.mean([x["task"] == y["task"] for x, y in zip(eps[a], eps[b])])
    same_layout = np.mean([x["layout"] == y["layout"] for x, y in zip(eps[a], eps[b])])
    first_div = next((i for i, (x, y) in enumerate(zip(eps[a], eps[b])) if x["task"] != y["task"]), None)
    print(f"(a) {a} vs {b}: same task line {same_task:.3f}, same layout {same_layout:.3f}, first differing task at "
          f"episode {first_div}")

# (b)
rng = np.random.default_rng(11)
flips = 0
trials = 0
example = None
for t in range(400):
    null = sim.arm(rng, 32, g0=0.0, read=0.76)
    full = A.gate_E(null)
    sub = null[:-4]                         # four seeds dropped after Gate E (any reason)
    again = A.route(sub, sim.arm(rng, 28), sim.arm(rng, 28, g0=0.663, sd_scale=0.9))["checks"]["gate_E"]
    trials += 1
    if full["part1"] != again["part1"]:
        flips += 1
        if example is None:
            example = (full["slope_lo95"], again["slope_lo95"], full["part1"], again["part1"])
print(f"(b) true evidence-use slope 0.76, 32 seeds gated, 4 dropped before the analysis: part 1 differs between the "
      f"frozen gate and route's recomputation in {flips}/{trials} studies; example (frozen lo95, recomputed lo95, "
      f"frozen part1, recomputed part1) = {example}")
