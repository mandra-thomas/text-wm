"""Independent check of the exact references against the real data generator (data.episodes -> world.run_episode,
env_step outcomes), not against world.sampled_p (which reuses obs_lik and tilt_rows). Matched template patterns
pooled over boxes and fillers; compares the empirical success rate per (cell, line) with world.exact_p."""
import sys, math
import numpy as np
sys.path.insert(0, "/home/user/text-wm")
from wf.research.esv2 import world as W, data as D, probes as P
n = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
for arm in ("coupled", "both"):
    sd = W.SeedDesign({"s60": 0.35, "s30": 0.35, "os": 0.30}, 0, {s: s for s in W.SENSORS})
    eps = D.episodes(arm, n, 777, sd)
    sup = D.support(eps, sd)
    for cell in ("s60", "s30", "os_open"):
        for line in ("aligned", "other", "neutral"):
            t = sup.get(f"{cell}|{line}|takes", 0); s = sup.get(f"{cell}|{line}|succ", 0)
            # exact: average over both objects for primary cells, the open object for os_open
            gs = (1,) if cell == "os_open" else (0, 1)
            ex = np.mean([W.exact_p(arm, P.line_task(line, g),
                                    P.history(cell, 1, g if cell != "os_open" else 0, "early", 0),
                                    ("take", g, 1), 0, 1) for g in gs])
            p = s / t if t else float("nan"); se = math.sqrt(ex * (1 - ex) / t) if t else float("nan")
            print(f"{arm:8s} {cell:8s} {line:8s} takes {t:6d} empirical {p:.4f} exact {ex:.4f} z {(p-ex)/se:+.2f}", flush=True)
