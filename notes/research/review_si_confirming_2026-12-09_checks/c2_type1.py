"""C2 recheck: type-I rate of the v2 matched-dependence comparator under a non-selective null, using the design's own
simulation logic (SI_toy_pilot.simulations, part a) and the committed toy output si_toy_pilot_v2.json.
Variants: (0) the design's settings, to reproduce the reported worst case; (1) null doses also between the GPU grid's
1/4 and 1 (the design only placed nulls between 1/16 and 1/4); (2) a fixed equivalence tolerance of 0.005 instead of a
quarter of the reduction; (3) the GPU grid with 1/8 and 1/2 added; (4) a synthetic 'identifiable H1' made from the
twin curves scaled to N's dependence of 0.06 (the toy's H1 is not identifiable, so its 0% is vacuous)."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "research"))
import numpy as np
from wf.research.si import metrics as M
import SI_toy_pilot as S
res = json.load(open(ROOT / "notes" / "research" / "si_toy_pilot_v2.json"))
cap = res["caps"]["interactive"]; am = cap["pilot_arm_means"]; pooled = cap["pooled"]
DOSES = S.DOSES; ld = np.log2(DOSES)
g_curve = np.array([am[f"NSEL@{d}"]["gain"] for d in DOSES])
def run(key, grid, null_doses, tolf, mults=(1.0, 2.0), ns=(8, 12), R=3000, scale=1.0, seed=5):
    rng = np.random.default_rng(seed)
    idc = scale * np.array([am[f"NSEL@{d}"][key] for d in DOSES]); id_n = scale * am["N"][key]
    sd_id_run = scale * pooled[key + "_6seeds"]["resid_sd"]; sd_g_run = pooled["gain_6seeds"]["resid_sd"]
    rows = []
    for mult in mults:
        for d0 in null_doses:
            x0 = np.log2(d0); id0, g0 = np.interp(x0, ld, idc), np.interp(x0, ld, g_curve)
            for n in ns:
                k = 0
                for _ in range(R):
                    e = lambda: rng.normal(0, mult * sd_id_run / np.sqrt(3))
                    gids = [np.interp(np.log2(d), ld, idc) + e() for d in grid]
                    ident = (id_n + e()) - gids[-1] >= M.MUE_ID
                    xs = np.log2(M.match_dose(grid, gids, id0 + e())["dose"])
                    idm, gm = np.interp(xs, ld, idc), np.interp(xs, ld, g_curve)
                    dg = (g0 - gm) + rng.normal(0, mult * sd_g_run * np.sqrt(2), (1, n))
                    di = (id0 - idm) + rng.normal(0, mult * sd_id_run * np.sqrt(2), (1, n))
                    r = bool(S._rej(dg, 0.0, "greater", n)[0]) and bool(S._equiv(di, tolf(id0 - id_n), n)[0]) and ident
                    k += r
                rows.append((mult, d0, n, k / R))
    return rows
def show(lab, rows):
    worst = max(rows, key=lambda r: r[3])
    print(f"{lab}: worst {worst[3]:.3f} (noise x{worst[0]}, null dose {worst[1]}, n {worst[2]}); "
          + ", ".join(f"[x{m} d{d} n{n}] {p:.3f}" for m, d, n, p in rows))
GPU = S.GPU_DOSES
show("0 design settings, twins", run("id_twins", GPU, (0.08, 0.125, 0.18), M.match_tolerance))
show("1 nulls between 1/4 and 1, twins", run("id_twins", GPU, (0.35, 0.5, 0.7), M.match_tolerance))
show("2 fixed tolerance 0.005, twins", run("id_twins", GPU, (0.08, 0.125, 0.18, 0.35, 0.5, 0.7), lambda r: 0.005))
show("3 grid + 1/8 and 1/2, twins", run("id_twins", (0.0625, 0.125, 0.25, 0.5, 1.0), (0.08, 0.125, 0.18, 0.35, 0.5, 0.7), M.match_tolerance))
show("4 identifiable H1 (twin curves scaled to N=0.06), GPU grid", run("id_twins", GPU, (0.08, 0.125, 0.18, 0.35, 0.5, 0.7), M.match_tolerance, scale=0.06 / am["N"]["id_twins"]))
