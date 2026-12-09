"""What the confirmatory sizing rule (section 10) would conclude if the LM's seed SDs equalled the toy's
data-resampling-only SDs (a lower bound by the design's own account). Components as in SI_toy_pilot.power_sim."""
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
delta = 0.0023
true = {"id": 0.0146, "loss": 0.0017 / delta, "fa": 0.0012 / delta}   # toy interactive, SEL-N paired
def power(n, sd_id, sd_loss, sd_fa, d_id=-0.03, fa=1.0, reps=20000):
    tc = stats.t.ppf(0.95, n - 1)
    def rej(v, thr, side):
        m, se = v.mean(1), v.std(1, ddof=1) / np.sqrt(n)
        return (m - thr) / se < -tc if side == "less" else (m - thr) / se > tc
    x1 = rng.normal(d_id, sd_id, (reps, n))
    r = rej(x1, 0, "less") & rej(rng.normal(0, sd_loss, (reps, n)), 1.0, "less") \
        & rej(rng.normal(fa, sd_fa, (reps, n)), 0, "greater") & rej(rng.normal(d_id, sd_id, (reps, n)), 0, "less") \
        & (x1.mean(1) <= -0.02)
    return r.mean()
for lab, q in (("one-sided 80% upper", 0.20), ("two-sided 80% (90% upper)", 0.10)):
    f = np.sqrt(2 / stats.chi2.ppf(q, 2))
    print(lab, "factor on SD from 3 seeds:", round(f, 2))
    # (a) pilot SDs equal to truth exactly
    for n in (5, 8, 12, 16):
        print("  pilot SD = toy SD exactly; n", n, "P(useful claim) at upper limits",
              round(power(n, true["id"] * f, true["loss"] * f, true["fa"] * f), 3),
              "| at true SDs", round(power(n, true["id"], true["loss"], true["fa"]), 3))
# (b) distribution over pilots: share of pilots whose rule says some n in {5,8,12,16} reaches 0.8
f = np.sqrt(2 / stats.chi2.ppf(0.20, 2))
ok = 0; P = 200
grid = {}
for i in range(P):
    s = {k: v * np.sqrt(rng.chisquare(2) / 2) for k, v in true.items()}
    hit = False
    for n in (5, 8, 12, 16):
        if power(n, s["id"] * f, s["loss"] * f, s["fa"] * f, reps=3000) >= 0.8:
            hit = True; break
    ok += hit
print("share of 3-seed pilots (true SD = toy SD) for which the rule permits a confirmatory stage:", ok / P)
