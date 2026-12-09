"""Addendum check: type-I rate of the v2.1 comparator (metrics.comparator_preconditions) under a non-selective null,
written independently of SI_toy_pilot.simulations (pilot noise drawn per seed and dose; the target and N's
dependence as three-seed means; tolerance from the pilot), toy curves from si_toy_pilot_v2.json (twins), nulls at
0.08 to 0.7, noise x1 and x2, 8 and 12 seeds. Also: what the sizing rule answers for the twins with the pilot-derived
tolerance against a tolerance computed from the sizing rule's own assumed reduction (0.03)."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "research"))
import numpy as np
from wf.research.si import metrics as M
import SI_toy_pilot as S
res = json.load(open(ROOT / "notes" / "research" / "si_toy_pilot_v2.json"))
cap = res["caps"]["interactive"]; am = cap["pilot_arm_means"]; pooled = cap["pooled"]; delta = res["margin_delta_nats"]
DOSES = S.DOSES; ld = np.log2(DOSES); GPU = np.array(S.GPU_DOSES)
gc = np.array([am[f"NSEL@{d}"]["gain"] for d in DOSES]); idc = np.array([am[f"NSEL@{d}"]["id_twins"] for d in DOSES])
idn = am["N"]["id_twins"]; sid = pooled["id_twins_6seeds"]["resid_sd"]; sg = pooled["gain_6seeds"]["resid_sd"]
rng = np.random.default_rng(2027)
def trial(d0, n, mult):
    x0 = np.log2(d0); id0, g0 = np.interp(x0, ld, idc), np.interp(x0, ld, gc)
    gi = np.interp(np.log2(GPU), ld, idc); gg = np.interp(np.log2(GPU), ld, gc)
    pid = gi + rng.normal(0, mult * sid, (3, GPU.size)); pg = gg + rng.normal(0, mult * sg, (3, GPU.size))
    tgt = id0 + rng.normal(0, mult * sid, 3).mean(); n_hat = idn + rng.normal(0, mult * sid, 3).mean()
    pre = M.comparator_preconditions(GPU, pid, pg, tgt, n_hat, delta, se_gap=mult * sid * np.sqrt(2 / 3))
    if not (pre["global_ident"] and pre["local_ident"]):
        return False
    xs = np.log2(pre["dose"]); idm, gm = np.interp(xs, ld, idc), np.interp(xs, ld, gc)
    dg = (g0 - gm) + rng.normal(0, mult * sg * np.sqrt(2), (1, n)); di = (id0 - idm) + rng.normal(0, mult * sid * np.sqrt(2), (1, n))
    return bool(S._rej(dg, 0.0, "greater", n)[0]) and bool(S._equiv(di, pre["tol"], n)[0])
rows = [(m, d0, n, np.mean([trial(d0, n, m) for _ in range(2000)])) for m in (1.0, 2.0)
        for d0 in (0.08, 0.125, 0.18, 0.35, 0.5, 0.7) for n in (8, 12)]
w = max(rows, key=lambda r: r[3])
print(f"v2.1 type-I worst {w[3]:.3f} (x{w[0]}, null {w[1]}, n {w[2]}); " + ", ".join(f"[x{m} d{d} n{n}] {p:.3f}" for m, d, n, p in rows))
p = pooled["id_twins"]; g = pooled["gain"]
for lab, tol in (("pilot-derived tol (0.25 x observed reduction 0.118, capped by gain units)", 0.0294),
                 ("tol from the assumed reduction 0.03 (0.25 x 0.03)", 0.0075)):
    r = M.sizing_rule(p, g, delta, tol=tol)
    print(f"twins sizing, {lab}: n = {r['n']}, {r['probabilities']}")
