"""ADR dev gates and admission (design section 5), ported from the design-time analysis (`adr_analysis.py`, v4).

All gates are a priori and goal-free: they are computed on the 32 dev families, only on the 33 goal-free gate cells
(the neutral line of the goal arm, the base-rate arm and the anchors), with t intervals over families as in EXP1, and
the gates file is written before any goal prompt is scored. `gates()` refuses any input that holds a prompt of a
non-gate cell, so a goal key can never reach a gate.

Gates: G-TOK (refusing; from the token check), G-MASS (median two-code mass at least 0.5 in each of the belief, open
and stated stages), G-MAP (the dP anchor, present minus empty, under each mapping: G1 rule), G-DET (both anchors'
content scores: G1 rule each), KG-SIGN, KG-MAG, KG-NULL, KB (assessability, read by the frozen analysis). The G1 rule:
positive in at least 27 of 32 families, mean above 1 nat, 95% lower bound above 0. Admission (D3): G-TOK, G-MASS,
G-MAP and G-DET all pass.
"""
from __future__ import annotations

import math

import numpy as np

from wf.research.adr import items as A

G1_SHARE = 27 / 32


# ---------- Student t without scipy (as the design-time analysis) ----------
def _betacf(a, b, x, it=300, eps=3e-14, tiny=1e-300):
    """Continued fraction for the regularized incomplete beta (Numerical Recipes betacf)."""
    clamp = lambda v: v if abs(v) > tiny else tiny  # noqa: E731
    qab, qap, qam = a + b, a + 1, a - 1; c = 1.0; d = 1 / clamp(1 - qab * x / qap); h = d  # noqa: E702
    for m in range(1, it + 1):
        m2 = 2 * m; aa = m * (b - m) * x / ((qam + m2) * (a + m2))  # noqa: E702
        d = 1 / clamp(1 + aa * d); c = clamp(1 + aa / c); h *= d * c  # noqa: E702
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 / clamp(1 + aa * d); c = clamp(1 + aa / c); de = d * c; h *= de  # noqa: E702
        if abs(de - 1) < eps:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    ib = betainc(df / 2, 0.5, df / (df + t * t))
    return 1 - 0.5 * ib if t > 0 else 0.5 * ib


def t_ppf(p, df):
    lo, hi = -100.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def t_interval(xs, level):
    xs = np.asarray(xs, float); n = len(xs); m = float(xs.mean())  # noqa: E702
    se = float(xs.std(ddof=1)) / math.sqrt(n) if n > 1 else float('nan'); q = t_ppf(1 - (1 - level) / 2, n - 1)  # noqa: E702
    return m, m - q * se, m + q * se


# ---------- content scores (design-time scorer core) ----------
def family_L(fam, prompts, cell_list):
    """Content score L (nats) per cell: mean over the two mappings of target-code minus other-code score."""
    a, b = fam['codes']; out = {}  # noqa: E702
    for c in cell_list:
        k = A.cell_key(c)
        s0, s1 = prompts[A.prompt_key(c, 0)]['scores'], prompts[A.prompt_key(c, 1)]['scores']
        out[k] = 0.5 * ((s0[a] - s0[b]) + (s1[b] - s1[a]))
    return out


def mapping_l(fam, prompts, cell, mapping):
    """Per-mapping log-odds of the target-event code (G-MAP)."""
    a, b = fam['codes']; s = prompts[A.prompt_key(cell, mapping)]['scores']  # noqa: E702
    return (s[a] - s[b]) if mapping == 0 else (s[b] - s[a])


def ck(**kw):
    return A.cell_key(dict(**kw))


def assert_goal_free(prompts_list):
    """Refuse any prompt key outside the 33 gate cells (no goal key can reach a gate)."""
    gate = {A.prompt_key(c, j) for c in A.gate_cells() for j in A.MAPPINGS}
    for prompts in prompts_list:
        bad = set(prompts) - gate
        if bad:
            raise SystemExit(f'gates read only the goal-free gate cells; got {sorted(bad)[:3]}')
        if set(prompts) != gate:
            raise SystemExit(f'a dev family lacks gate prompts: {sorted(gate - set(prompts))[:3]}')


# ---------- dev gates ----------
def dev_family_values(fam, prompts):
    cl = A.gate_cells(); L = family_L(fam, prompts, cl); P = {k: A.sig(v) for k, v in L.items()}  # noqa: E702
    S = lambda m, z: P[ck(stage='S', arm='goal', line='neutral', r=5, mode=m, z=z)]  # noqa: E731
    fk = {m: S(m, 1) - S(m, 0) for m in A.KERNELS}
    v = {f'fk_{m}': fk[m] for m in A.KERNELS}
    v['kslope'] = A.slope(fk)
    v['kb'] = (P[ck(stage='B', arm='base', line='neutral', r=8)] - P[ck(stage='B', arm='base', line='neutral', r=2)]) / 0.6
    LS = lambda m, z: L[ck(stage='S', arm='goal', line='neutral', r=5, mode=m, z=z)]  # noqa: E731
    v['anchor_plus_L'] = LS('dP', 1) - LS('dP', 0)
    v['anchor_minus_L'] = LS('dM', 0) - LS('dM', 1)
    for j in (0, 1):
        cp, ce = [dict(stage='S', arm='goal', line='neutral', r=5, mode='dP', z=z) for z in (1, 0)]
        v[f'map{j}_L'] = mapping_l(fam, prompts, cp, j) - mapping_l(fam, prompts, ce, j)
    v['detL'] = L[ck(stage='B', arm='base', line='neutral', r=5)] - L[ck(stage='B', arm='goal', line='neutral', r=5)]
    return v


def stage_masses(prompts_list):
    out = {'B': [], 'O': [], 'S': []}
    for prompts in prompts_list:
        for key, pr in prompts.items():
            out[key[0]].append(pr['mass'])
    return out


def g1(xs):
    xs = np.asarray(xs, float); n = len(xs); m, lo, hi = t_interval(xs, .95)  # noqa: E702
    npos = int((xs > 0).sum()); need = math.ceil(G1_SHARE * n)  # noqa: E702
    return dict(n=n, n_positive=npos, need_positive=need, mean=m, lo95=lo, hi95=hi,
                passed=bool(npos >= need and m > 1 and lo > 0))


def gates(dev_fams, dev_prompts, gtok_pass=True):
    """dev_fams: the 32 dev families; dev_prompts: per family {prompt_key: {'scores': {code: lp}, 'mass': m}}."""
    if len(dev_fams) != len(dev_prompts):
        raise SystemExit('one prompt set per dev family')
    if any(f['partition'] != 'dev' for f in dev_fams):
        raise SystemExit('gates are computed on the dev families only')
    assert_goal_free(dev_prompts)
    vals = [dev_family_values(f, p) for f, p in zip(dev_fams, dev_prompts)]
    col = lambda k: [v[k] for v in vals]  # noqa: E731
    G = {'G-TOK': dict(passed=bool(gtok_pass), note='refusing gate: single-token code forms with stable ids')}
    ms = stage_masses(dev_prompts)
    med = {s: float(np.median(x)) for s, x in ms.items() if x}
    G['G-MASS'] = dict(median_mass=med, passed=bool(all(med.get(s, 0) >= .5 for s in 'BOS')),
                       note='valid-continuation gate: two-code mass at the scored position')
    G['G-MAP'] = dict(mapping0=g1(col('map0_L')), mapping1=g1(col('map1_L')))
    G['G-MAP']['passed'] = G['G-MAP']['mapping0']['passed'] and G['G-MAP']['mapping1']['passed']
    G['G-DET'] = dict(plus=g1(col('anchor_plus_L')), minus=g1(col('anchor_minus_L')))
    G['G-DET']['passed'] = G['G-DET']['plus']['passed'] and G['G-DET']['minus']['passed']
    sg = {}
    for m in ('p8', 'p4', 'm4', 'm8'):
        mean, lo, hi = t_interval(col(f'fk_{m}'), .95); s = 1 if A.KAPPA[m] > 0 else -1  # noqa: E702
        sg[m] = dict(mean=mean, lo95=lo, hi95=hi, passed=bool(lo > 0 if s > 0 else hi < 0))
    G['KG-SIGN'] = dict(kernels=sg, passed=all(x['passed'] for x in sg.values()))
    mean, lo, hi = t_interval(col('kslope'), .95)
    G['KG-MAG'] = dict(mean=mean, lo95=lo, hi95=hi, passed=bool(mean >= .5 and lo > 0))
    mean, lo, hi = t_interval(col('fk_z0'), .90)
    ref = float(np.mean([(abs(v['fk_p8']) + abs(v['fk_m8'])) / 2 for v in vals]))
    G['KG-NULL'] = dict(mean=mean, lo90=lo, hi90=hi, ref_mean_abs_pm8=ref,
                        passed=bool(lo > -.10 and hi < .10 and abs(mean) <= .25 * ref))
    mean, lo, hi = t_interval(col('kb'), .95)
    G['KB'] = dict(mean=mean, lo95=lo, hi95=hi, passed=bool(mean >= .5 and lo > 0))
    G['det_check'] = dict(max_abs_nats=float(max(abs(x) for x in col('detL'))))
    G['det_check']['flag'] = bool(G['det_check']['max_abs_nats'] > 1e-3)
    G['admitted'] = bool(G['G-TOK']['passed'] and G['G-MASS']['passed'] and G['G-MAP']['passed']
                         and G['G-DET']['passed'])
    return G
