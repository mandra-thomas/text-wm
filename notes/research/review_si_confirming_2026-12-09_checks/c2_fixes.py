"""Candidate fixes for the matched comparator's flat-region failure (see c2_type1.py), same simulation logic.
  local : the matched dose must be interpolated (not at a grid end), and the two bracketing grid doses must differ in
          pilot mean dependence by at least 2 standard errors of that difference and by at least the match tolerance
  power : the same rule's probability of passing the comparator component when the tested arm is genuinely selective
          (gain one margin above the non-selective curve at its own dependence), at the toy's SEL position."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "research"))
import numpy as np
from wf.research.si import metrics as M
import SI_toy_pilot as S
res = json.load(open(ROOT / "notes" / "research" / "si_toy_pilot_v2.json"))
cap = res["caps"]["interactive"]; am = cap["pilot_arm_means"]; pooled = cap["pooled"]; delta = res["margin_delta_nats"]
DOSES = S.DOSES; ld = np.log2(DOSES); GPU = S.GPU_DOSES
g_curve = np.array([am[f"NSEL@{d}"]["gain"] for d in DOSES])
idc = np.array([am[f"NSEL@{d}"]["id_twins"] for d in DOSES]); id_n = am["N"]["id_twins"]
sd_id_run = pooled["id_twins_6seeds"]["resid_sd"]; sd_g_run = pooled["gain_6seeds"]["resid_sd"]
def rate(d0, n, mult, local, adv=0.0, R=3000, seed=9):
    rng = np.random.default_rng(seed)
    x0 = np.log2(d0); id0, g0 = np.interp(x0, ld, idc), np.interp(x0, ld, g_curve) + adv
    k = 0
    se_diff = mult * sd_id_run * np.sqrt(2) / np.sqrt(3)
    for _ in range(R):
        e = lambda: rng.normal(0, mult * sd_id_run / np.sqrt(3))
        gids = [np.interp(np.log2(d), ld, idc) + e() for d in GPU]
        ident = (id_n + e()) - gids[-1] >= M.MUE_ID
        m = M.match_dose(GPU, gids, id0 + e())
        tol = M.match_tolerance(id0 - id_n)
        ok_local = True
        if local:
            if m["where"] != "interpolated":
                ok_local = False
            else:
                xs_ = np.log2(m["dose"]); j = int(np.searchsorted(np.log2(GPU), xs_)) 
                j = min(max(j, 1), len(GPU) - 1)
                gap = abs(gids[j - 1] - gids[j])
                ok_local = gap >= max(2 * se_diff, tol)
        xs = np.log2(m["dose"])
        idm, gm = np.interp(xs, ld, idc), np.interp(xs, ld, g_curve)
        dg = (g0 - gm) + rng.normal(0, mult * sd_g_run * np.sqrt(2), (1, n))
        di = (id0 - idm) + rng.normal(0, mult * sd_id_run * np.sqrt(2), (1, n))
        k += bool(S._rej(dg, 0.0, "greater", n)[0]) and bool(S._equiv(di, tol, n)[0]) and ident and ok_local
    return k / R
for local in (False, True):
    rows = [(m, d0, n, rate(d0, n, m, local)) for m in (1.0, 2.0) for d0 in (0.08, 0.125, 0.18, 0.35, 0.5, 0.7) for n in (8, 12)]
    w = max(rows, key=lambda r: r[3])
    print(f"type-I, local rule {local}: worst {w[3]:.3f} at x{w[0]} d{w[1]} n{w[2]}; " + ", ".join(f"[x{m} d{d} n{n}] {p:.3f}" for m, d, n, p in rows))
for local in (False, True):
    print(f"P(comparator passes | true advantage 1 margin, tested arm at dose-equivalent 0.134), local {local}: "
          + ", ".join(f"[x{m} n{n}] {rate(0.134, n, m, local, adv=delta):.3f}" for m in (1.0, 2.0) for n in (8, 12)))
