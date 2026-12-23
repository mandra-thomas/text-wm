"""ADR frozen analysis (port of the design-v4 reference analysis; CPU only, no model).

Design: notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md, sections 4 (identification, readings,
sensitivity conditions, qualifiers, U family), 5 (gates, admission, assessability, sign tier), 6 and 8 (outcomes and
the account sentences they license). Interface: wf/research/adr/INTERFACE.md.

Port note. Everything between the lines "reference logic: begin" and "reference logic: end" is the reference
analysis of design v4, unchanged in logic and in every output string: the only edits are the imports (the items
module of this package in place of the design-time generator) and the two score-file helpers `family_L` and
`mapping_l`, which here call the estimator `items.content_L` and give the same numbers as the design-time scorer core
(tests/test_adr_analysis.py checks the outputs equal the reference's on identical inputs when the reference is
available). Below "reference logic: end" is a wrapper that adds no statistic and changes no reading: it refuses
malformed score files, keeps models separate (one call and one output per model), names the reference of every
contrast, states which statistics the gates make "not assessable", and keeps every continuous estimate in the output
whether or not its reading is assessable.

Original docstring of the reference analysis:
ADR v4 frozen-analysis candidate: gates on the goal-free dev pilot, admission (D3), per-model primaries with Holm,
readings with sensitivity conditions, H3 sub-labels, kernel-reference robustness label, per-unit-belief qualifiers,
the uninformative-cue (U) family, the labelled sign-only tier (D2, secondary) and the account sentence.

Units: the TARGET object is the cluster. Family statistics (items.family_stats) are averaged over the two families
of a target; inference is over the 418 target means. Primary intervals: cluster bootstrap over targets (10,000
resamples, fixed seed, percentile); t intervals over target means are reported beside (m2). Dev gates use t intervals
over the 32 dev families (one family per target), as in EXP1.
Review references in comments: M1, M2, M5, M7, M9, m1, m2, m6, m7, m8; confirming review (v3): N1 (U-S), N2 (two-
difference qualifier), N3 (CS-a8), N4 (readings inside the margin), m-b (robust label); confirming review round 2 (v4):
R1 (a negligible reading that is nonzero inside the margin is quoted, also in the coherent-propagation row and the U
sentences), R2 (the "also" label is split when the two differences disagree), R3 (CS-Q8: the goal arm's implied
reversal at m8), m5 (U sentences for either sign)."""
import argparse, hashlib, json, math, os
import numpy as np
from wf.research.adr import items as A


# ---------- score-file helpers (equal to the design-time scorer core's family_L and mapping_l) ----------
def family_L(fam, prompts, cell_list):
    """Content score L (nats) per cell: mean over the two mappings of target-code minus other-code score
    (items.content_L on the family's score record)."""
    out = {}
    for c in cell_list:
        k = A.cell_key(c)
        sc = {k: {j: prompts[A.prompt_key(c, j)]['scores'] for j in (0, 1)}}
        out[k] = A.content_L(sc, k, fam)
    return out


def mapping_l(fam, prompts, cell, mapping):
    """Per-mapping log-odds of the target-event code (G-MAP)."""
    a, b = fam['codes']; s = prompts[A.prompt_key(cell, mapping)]['scores']
    return (s[a] - s[b]) if mapping == 0 else (s[b] - s[a])


# ======================================== reference logic: begin ========================================
ALPHA = 0.05
MARGIN = {'H1': .10, 'H2': .05, 'H3': .05, 'U-B': .05, 'U-R': .05, 'U-S': .10}
PRIM = {'H1': 'H1', 'H2': 'H2', 'H3': 'H3'}                     # statistic suffix in arm 'goal'
STATED = {'H1': 'H1st', 'H2': 'H2st', 'H3': 'H3st'}
U_STAT = {'U-B': 'rand.db', 'U-R': 'rand.mR', 'U-S': 'rand.H1'}   # N1: U-S = kernel-weighted slope
CS_FLOOR = {'CS-a': 0.20, 'CS-H1': 0.40, 'CS-B': 0.20}          # M5: 4 x margin (CS-H1: 2/3 of the exact 0.6); lo95 >= floor
CS_CEIL = {'CS-a8': -0.20,                                     # N3: inverted-kernel sensitivity; hi95 <= ceiling (exact -0.48)
           'CS-Q8': -0.20, 'CS-Q8st': -0.20}                    # R3 (v4): goal arm's implied reversal at m8 (exact -0.48 both)
FIRM = ('present, positive', 'present, negative')               # N4: only these readings drive rows, qualifiers, sub-labels
QUAL_DB_FLOOR = 0.10                                            # M1: both arms' belief shift must be measurable
BASIS_PHRASE = {'raw': 'on the raw difference', 'per unit of belief shift': 'per unit of belief shift'}   # R2 (v4)
EXCESS_NAME = {'raw': 'raw goal excess', 'per unit of belief shift': 'per-unit goal excess'}
BOOT_SEED = 20261222
G1_SHARE = 27 / 32

# ---------- Student t without scipy ----------
def _betacf(a, b, x, it=300, eps=3e-14, tiny=1e-300):
    """Continued fraction for the regularized incomplete beta (Numerical Recipes betacf)."""
    clamp = lambda v: v if abs(v) > tiny else tiny
    qab, qap, qam = a + b, a + 1, a - 1; c = 1.0; d = 1 / clamp(1 - qab * x / qap); h = d
    for m in range(1, it + 1):
        m2 = 2 * m; aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 / clamp(1 + aa * d); c = clamp(1 + aa / c); h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 / clamp(1 + aa * d); c = clamp(1 + aa / c); de = d * c; h *= de
        if abs(de - 1) < eps: break
    return h

def betainc(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b

def t_cdf(t, df):
    ib = betainc(df / 2, 0.5, df / (df + t * t))
    return 1 - 0.5 * ib if t > 0 else 0.5 * ib

def t_ppf(p, df):
    lo, hi = -100.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p: lo = mid
        else: hi = mid
    return (lo + hi) / 2

def t_interval(xs, level):
    xs = np.asarray(xs, float); n = len(xs); m = float(xs.mean())
    se = float(xs.std(ddof=1)) / math.sqrt(n) if n > 1 else float('nan'); q = t_ppf(1 - (1 - level) / 2, n - 1)
    return m, m - q * se, m + q * se

# ---------- dev gates (goal-free cells only) ----------
def ck(**kw): return A.cell_key(dict(**kw))

def dev_family_values(fam, prompts):
    cl = A.gate_cells(); L = family_L(fam, prompts, cl); P = {k: A.sig(v) for k, v in L.items()}
    S = lambda m, z: P[ck(stage='S', arm='goal', line='neutral', r=5, mode=m, z=z)]
    fk = {m: S(m, 1) - S(m, 0) for m in A.KERNELS}
    v = {f'fk_{m}': fk[m] for m in A.KERNELS}
    v['kslope'] = A.slope(fk)
    v['kb'] = (P[ck(stage='B', arm='base', line='neutral', r=8)] - P[ck(stage='B', arm='base', line='neutral', r=2)]) / 0.6
    LS = lambda m, z: L[ck(stage='S', arm='goal', line='neutral', r=5, mode=m, z=z)]
    v['anchor_plus_L'] = LS('dP', 1) - LS('dP', 0)
    v['anchor_minus_L'] = LS('dM', 0) - LS('dM', 1)
    for j in (0, 1):
        cp, ce = [dict(stage='S', arm='goal', line='neutral', r=5, mode='dP', z=z) for z in (1, 0)]
        v[f'map{j}_L'] = mapping_l(fam, prompts, cp, j) - mapping_l(fam, prompts, ce, j)
    v['detL'] = L[ck(stage='B', arm='base', line='neutral', r=5)] - L[ck(stage='B', arm='goal', line='neutral', r=5)]
    return v

def stage_masses(recs):
    out = {'B': [], 'O': [], 'S': []}
    for rec in recs:
        for key, pr in rec['prompts'].items(): out[key[0]].append(pr['mass'])
    return out

def g1(xs):
    xs = np.asarray(xs, float); n = len(xs); m, lo, hi = t_interval(xs, .95)
    npos = int((xs > 0).sum()); need = math.ceil(G1_SHARE * n)
    return dict(n=n, n_positive=npos, need_positive=need, mean=m, lo95=lo, hi95=hi, passed=bool(npos >= need and m > 1 and lo > 0))

def gates(dev_fams, dev_recs, gtok_pass=True):
    vals = [dev_family_values(f, r['prompts']) for f, r in zip(dev_fams, dev_recs)]
    col = lambda k: [v[k] for v in vals]
    G = {'G-TOK': dict(passed=bool(gtok_pass), note='refusing gate: single-token code forms with stable ids (tokcheck_cluster)')}
    ms = stage_masses(dev_recs)
    med = {s: float(np.median(x)) for s, x in ms.items() if x}
    G['G-MASS'] = dict(median_mass=med, passed=bool(all(med.get(s, 0) >= .5 for s in 'BOS')),
                       note='valid-continuation gate (owner list): two-code mass at the scored position (m1)')
    G['G-MAP'] = dict(mapping0=g1(col('map0_L')), mapping1=g1(col('map1_L')))
    G['G-MAP']['passed'] = G['G-MAP']['mapping0']['passed'] and G['G-MAP']['mapping1']['passed']
    G['G-DET'] = dict(plus=g1(col('anchor_plus_L')), minus=g1(col('anchor_minus_L')))
    G['G-DET']['passed'] = G['G-DET']['plus']['passed'] and G['G-DET']['minus']['passed']
    sg = {}
    for m in ('p8', 'p4', 'm4', 'm8'):
        mean, lo, hi = t_interval(col(f'fk_{m}'), .95); s = 1 if A.KAPPA[m] > 0 else -1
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
    G['det_check']['flag'] = G['det_check']['max_abs_nats'] > 1e-3
    G['admitted'] = bool(G['G-TOK']['passed'] and G['G-MASS']['passed'] and G['G-MAP']['passed'] and G['G-DET']['passed'])
    return G

def assessability(G, ignore_kgmag=False):
    """Which primaries and U statistics can be read (m6: KB failure removes all three primaries and the U family)."""
    na = {}
    if not G['admitted']:
        return {k: 'not admitted (G-TOK, G-MASS, G-MAP or G-DET failed on dev)' for k in ('H1', 'H2', 'H3', 'U-B', 'U-R', 'U-S')}
    kern = [g for g in ('KG-SIGN',) + (() if ignore_kgmag else ('KG-MAG',)) if not G[g]['passed']]
    for k in ('H1', 'H2', 'H3', 'U-R', 'U-S'):          # N1: U-S like H1 (kernel gates and KB; not KG-NULL, z0 weight 0)
        if kern: na.setdefault(k, []).extend(kern)
    if not G['KG-NULL']['passed']:
        for k in ('H2', 'U-R'): na.setdefault(k, []).append('KG-NULL')
    if not G['KB']['passed']:
        for k in ('H1', 'H2', 'H3', 'U-B', 'U-R', 'U-S'): na.setdefault(k, []).append('KB')
    return {k: ('not assessable (' + ', '.join(sorted(set(v))) + ' failed)') for k, v in na.items()}

# ---------- confirmatory statistics and bootstrap ----------
def conf_target_matrix(fams, recs):
    cl = A.cells(); rows = {}
    for f, r in zip(fams, recs):
        L = family_L(f, r['prompts'], cl); P = {k: A.sig(v) for k, v in L.items()}
        st = A.family_stats(P)
        st['detL'] = L[ck(stage='B', arm='base', line='neutral', r=5)] - L[ck(stage='B', arm='goal', line='neutral', r=5)]
        rows.setdefault(f['target_index'], []).append(st)
    names = sorted(next(iter(rows.values()))[0])
    X = np.array([[np.mean([s[n] for s in fl]) for n in names] for _, fl in sorted(rows.items())])
    return names, X

def bootstrap(X, B, seed=BOOT_SEED):
    n = X.shape[0]; rng = np.random.default_rng(seed)
    W = rng.multinomial(n, np.full(n, 1 / n), size=B) / n
    return W @ X

def summ(v_boot, point, tvals=None):
    q = np.quantile(v_boot, [.025, .975, .05, .95])
    p = min(1.0, 2 * min(float((v_boot <= 0).mean()), float((v_boot >= 0).mean())))
    out = dict(mean=float(point), lo95=float(q[0]), hi95=float(q[1]), lo90=float(q[2]), hi90=float(q[3]), p_boot=p)
    if tvals is not None:
        m, lo, hi = t_interval(tvals, .95); out['t_lo95'], out['t_hi95'] = lo, hi
    return out

def holm(ps, alpha=ALPHA):
    order = sorted(ps, key=lambda k: ps[k]); m = len(ps); rej = {k: False for k in ps}
    for i, k in enumerate(order):
        if ps[k] <= alpha / (m - i): rej[k] = True
        else: break
    return rej

def inside_margin(s, margin): return bool(s['lo90'] > -margin and s['hi90'] < margin)

def reading(s, rejected, margin, sens_ok, allow_negligible=True):
    """N4 (v3). 'negligible' = 90% interval inside the margin with the sensitivity condition shown; it takes precedence
    over a Holm rejection (equivalence: a demonstrably nonzero effect smaller than the margin is negligible; the
    nonzero part is recorded as nonzero_inside_margin). A rejection whose interval is inside the margin but without
    the sensitivity condition reads 'present inside the margin, <sign>'; only 'present, <sign>' (interval not inside
    the margin) is a firm reading that drives account rows, qualifiers and sub-labels."""
    inside = inside_margin(s, margin); sign = 'positive' if s['mean'] > 0 else 'negative'
    if allow_negligible and sens_ok and inside: return 'negligible'
    if rejected: return ('present inside the margin, ' if inside else 'present, ') + sign
    return 'not determined'

def fmt(name, s, level=90):
    """'<name> = <estimate>, <level>% interval [lo, hi]' (R1, v4: the quoted form of a nonzero part)."""
    lo, hi = (s['lo90'], s['hi90']) if level == 90 else (s['lo95'], s['hi95'])
    return f"{name} = {s['mean']:+.3f}, {level}% interval [{lo:+.3f}, {hi:+.3f}]"

def nonzero_negligible(r): return r['reading'] == 'negligible' and r['nonzero_inside_margin']

def reading_report(r, name):
    """R1 (v4): the reading as reported. A negligible reading whose Holm test rejects is quoted with its estimate and
    90% interval; every other reading is reported as it stands. The category ('reading') is unchanged and alone drives
    rows, qualifiers, sub-labels and U sentences."""
    if nonzero_negligible(r): return f"negligible (nonzero, smaller than the margin: {fmt(name, r)})"
    return r['reading']

def h3_sublabel(rd, raw):
    """M7: H3 = shortfall of the open contrast at kappa = -0.8 against the reversal the model's own belief and kernel imply."""
    if rd == 'present, negative': return 'over-reverses'
    if rd != 'present, positive': return None
    if raw['hi95'] < 0:
        return 'reverses, attenuated' + (' (reversal smaller than the margin)' if raw['lo90'] > -.05 else '')
    if raw['lo90'] > -.05: return 'does not reverse'
    return 'shortfall present; reversal not determined'

def analyse_conf(names, X, G, B=10000, seed=BOOT_SEED, sign_tier=True):
    idx = {n: i for i, n in enumerate(names)}; M = bootstrap(X, B, seed); pt = X.mean(0)
    S = lambda n: summ(M[:, idx[n]], pt[idx[n]], X[:, idx[n]])
    def Sexpr(f):   # f(column getter) on resamples and point
        return summ(f(lambda n: M[:, idx[n]]), f(lambda n: pt[idx[n]]))
    sens = {'CS-a': S('base.dO_p8'), 'CS-a8': S('base.dO_m8'), 'CS-H1': S('goal.bQ'), 'CS-B': S('base.db'),
            'CS-Q8': S('goal.dQ_m8'),                            # R3: own implied reversal (f1-f0)(m8) * db_goal
            'CS-Q8st': Sexpr(lambda g: -.8 * g('goal.db'))}      # R3: stated-kernel implied reversal -0.8 * db_goal
    sens_ok = {k: bool(v['lo95'] >= CS_FLOOR[k]) if k in CS_FLOOR else bool(v['hi95'] <= CS_CEIL[k]) for k, v in sens.items()}
    # N3: H3 (negative kernel) also needs the inverted-kernel sensitivity CS-a8; N1: U-S needs CS-H1 like H1;
    # R3 (v4): H3 also needs the goal arm's implied reversal at m8 (own kernel: CS-Q8; stated kernel: CS-Q8st)
    need = {'H1': ['CS-H1'], 'H2': ['CS-a'], 'H3': ['CS-a', 'CS-a8', 'CS-Q8'], 'U-B': ['CS-B'], 'U-R': ['CS-a'], 'U-S': ['CS-H1']}
    need_st = dict(need, H3=['CS-a', 'CS-a8', 'CS-Q8st'])
    ok = lambda h, nd=need: all(sens_ok[c] for c in nd[h])
    out = {'n_targets': int(X.shape[0]), 'B': B, 'seed': seed,
           'sensitivity': {k: dict(v, **({'floor_lo95': CS_FLOOR[k]} if k in CS_FLOOR else {'ceiling_hi95': CS_CEIL[k]}),
                                   passed=sens_ok[k]) for k, v in sens.items()}}

    def triple(suffix_map, na, allow_negligible=True, nd=need):
        st = {h: S('goal.' + suffix_map[h]) for h in PRIM}
        ps = {h: (1.0 if h in na else st[h]['p_boot']) for h in PRIM}     # m fixed at 3; non-assessable p = 1
        rej = holm(ps); res = {}
        for h in PRIM:
            res[h] = dict(st[h], holm_rejected=rej[h], margin=MARGIN[h], sensitivity_needed=nd[h],
                          nonzero_inside_margin=bool(rej[h] and inside_margin(st[h], MARGIN[h])))
            res[h]['reading'] = na[h] if h in na else reading(st[h], rej[h], MARGIN[h], ok(h, nd), allow_negligible)
            res[h]['reading_report'] = reading_report(res[h], h)
        return res

    na = assessability(G); prim = triple(PRIM, na); stated = triple(STATED, na, nd=need_st)
    raw_m8 = S('goal.H3raw')
    for h in PRIM:
        r = prim[h]; r['stated'] = stated[h]
        if h == 'H3': r['sub_label'] = h3_sublabel(r['reading'], raw_m8); r['raw_dO_m8'] = raw_m8
        if h in na: r['robust_label'] = None
        elif r['reading'] == 'not determined': r['robust_label'] = 'not applicable (primary not determined)'   # m-b
        else:   # own reading present (firm or inside the margin) or negligible: robust iff the stated reading is identical
            same = r['reading'] == stated[h]['reading']
            r['robust_label'] = 'robust to the kernel reference' if same else 'not robust to the kernel reference'
        r['qualifier_ind'] = qualifier(h, 'ind', r, M, pt, idx, 'goal-specific', 'also with a goal-free cue')
        r['qualifier_base'] = qualifier(h, 'base', r, M, pt, idx, 'goal-specific against a stated prior', 'also with a stated prior')
    out['primaries'] = prim
    out['H3_minus_H2'] = Sexpr(lambda g: g('goal.H3') - g('goal.H2'))

    # U family (M9; v3 N1 adds U-S): separate Holm over three
    ust = {u: S(c) for u, c in U_STAT.items()}
    ups = {u: (1.0 if u in na else ust[u]['p_boot']) for u in U_STAT}; urej = holm(ups); U = {}
    for u in U_STAT:
        U[u] = dict(ust[u], holm_rejected=urej[u], margin=MARGIN[u], sensitivity_needed=need[u],
                    nonzero_inside_margin=bool(urej[u] and inside_margin(ust[u], MARGIN[u])))
        U[u]['reading'] = na[u] if u in na else reading(ust[u], urej[u], MARGIN[u], ok(u))
        U[u]['reading_report'] = reading_report(U[u], u)
    out['U'] = U; out['U_account'] = u_account(U)

    # D2 sign tier: labelled SECONDARY, only when KG-MAG alone fails; only "present" readings; no gate lowered
    out['sign_tier'] = None
    if sign_tier and G['admitted'] and not G['KG-MAG']['passed']:
        na2 = assessability(G, ignore_kgmag=True)
        tier = triple(PRIM, na2, allow_negligible=False)
        for h in tier: tier[h]['label'] = 'secondary sign tier: kernel magnitude not shown'
        tier['H3']['sub_label'] = h3_sublabel(tier['H3']['reading'], raw_m8)
        out['sign_tier'] = tier

    sec = {}
    for arm in ('goal_on', 'goal_xn', 'notice', 'ind', 'base'):
        for k in ('H1', 'H2', 'H3', 'db', 'bO'): sec[f'{arm}.{k}'] = S(f'{arm}.{k}')
    for arm in ('rand_on', 'rand_xn'):
        for k in ('db', 'mR', 'H1', 'bO'): sec[f'{arm}.{k}'] = S(f'{arm}.{k}')   # N1: line-split U-S secondaries
    sec['rand.bO'] = S('rand.bO')
    for n in ('goal.bO', 'goal.db', 'goal.bQ', 'goal.H3sum', 'goal.H3sumraw', 'goal.dR_m4', 'goal.H2raw', 'goal.H3raw', 'sgoal', 'k.slope', 'kb'):
        sec[n] = S(n)
    sec['goal.bO_minus_0.6'] = Sexpr(lambda g: g('goal.bO') - .6)
    sec['goal.db_minus_0.6'] = Sexpr(lambda g: g('goal.db') - .6)
    sec['det_max_abs_nats'] = float(np.max(np.abs(X[:, idx['detL']])))
    out['secondaries'] = sec
    out['account'] = account(prim, sec, na, sens_ok)
    return out

def qualifier(h, arm, r, M, pt, idx, lab_spec, lab_also):
    """M1 + M2, v3 N2: goal arm against a goal-free comparator arm on two differences computed on the same resamples:
    the raw difference (goal H minus comparator H; additive model of a generic failure) and the difference per unit of
    belief shift (ratio of means; proportional model). goal-specific = both 95% intervals exclude 0 in the primary's
    direction and neither 90% interval lies inside its margin (raw: MARGIN[h]; per unit: MARGIN[h]/0.6).
    'also' = the comparator's own statistic excludes 0 (95%) with the same sign and at least one difference lies inside
    its margin (also_basis records which). Both arms' belief shifts must clear QUAL_DB_FLOOR (lower 95% bound).
    R2 (v4): when exactly one difference is inside its margin and the other excludes 0 (95%) in the primary's direction,
    the two generic-failure models disagree and the data cannot tell a generic failure of the first form from a
    goal-specific excess of the second; the label then names the basis and quotes the other difference (also_split)."""
    hg, dg, hc, dc = (M[:, idx[f'{a}.{k}']] for a, k in (('goal', h), ('goal', 'db'), (arm, h), (arm, 'db')))
    p = lambda a, k: pt[idx[f'{a}.{k}']]
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = hg / dg - hc / dc
    d = summ(delta, p('goal', h) / p('goal', 'db') - p(arm, h) / p(arm, 'db'))
    raw = summ(hg - hc, p('goal', h) - p(arm, h))
    lo_g, lo_c = float(np.quantile(dg, .025)), float(np.quantile(dc, .025))
    eq = {'raw': MARGIN[h], 'per unit of belief shift': MARGIN[h] / 0.6}
    comp_h = summ(hc, p(arm, h))
    out = dict(delta_theta=d, delta_raw=raw, comparator_H=comp_h, db_lo95_goal=lo_g, db_lo95_comp=lo_c,
               equivalence_margin=eq['per unit of belief shift'], equivalence_margin_raw=eq['raw'], also_basis=None,
               also_split=False)
    rd = r['reading']
    if rd not in FIRM:
        out['label'] = ('not applicable (primary inside the margin)' if rd.startswith('present inside the margin')
                        else 'not applicable (primary not present)'); return out
    if lo_g < QUAL_DB_FLOOR or lo_c < QUAL_DB_FLOOR:
        out['label'] = 'qualifier not determined (belief shift too small to normalise)'; return out
    sgn = 1 if rd.endswith('positive') else -1
    excl = lambda s: (s['lo95'] > 0) if sgn > 0 else (s['hi95'] < 0)
    diffs = {'raw': raw, 'per unit of belief shift': d}
    ins = {k: inside_margin(v, eq[k]) for k, v in diffs.items()}
    if all(excl(v) for v in diffs.values()) and not any(ins.values()): out['label'] = lab_spec
    elif excl(comp_h) and any(ins.values()):
        basis = 'both' if all(ins.values()) else next(k for k, v in ins.items() if v)
        out['also_basis'] = basis; out['label'] = lab_also
        other = None if basis == 'both' else next(k for k in diffs if k != basis)
        if other is not None and excl(diffs[other]):          # R2: the other difference excludes 0 and is outside its margin
            out['also_split'] = True
            out['label'] = f"{lab_also} {BASIS_PHRASE[basis]} only ({fmt(EXCESS_NAME[other], diffs[other], 95)})"
    else: out['label'] = 'not determined'
    return out

def u_account(U):
    """U account sentence (M9, v3 N1). Only firm readings ('present, <sign>') and 'negligible' enter.
    v4 R1: a stage whose statistics are negligible but nonzero inside the margin is quoted ("mainly ..., with a nonzero
    <stage> part smaller than the margin (...)"). v4 m5: a firm reading of either sign counts, with a "(reversed: ...)"
    suffix for a negative U-B or U-R (an effect against the named line is still inappropriate dependence)."""
    b, r, sl = U['U-B']['reading'], U['U-R']['reading'], U['U-S']['reading']
    part = lambda ks: '; '.join(fmt(k, U[k]) for k in ks if nonzero_negligible(U[k]))
    neg = lambda rd: rd == 'present, negative'
    if b in FIRM and r == 'negligible' and sl == 'negligible':
        o = part(('U-R', 'U-S'))
        s = 'the inappropriate dependence enters ' + ('mainly ' if o else '') + 'through the belief'
        if neg(b): s += ' (reversed: the belief moves against the named line)'
        return s + (f', with a nonzero outcome-stage part smaller than the margin ({o})' if o else '')
    if (r in FIRM or sl in FIRM) and b == 'negligible':
        o = part(('U-B',))
        suffix = {'present, positive': ' (as state evidence at the transition)',
                  'present, negative': ' (against the kernel direction)'}.get(sl, '')
        if neg(r): suffix += ' (reversed: the named object is predicted less often)'
        s = 'the inappropriate dependence enters ' + ('mainly ' if o else '') + 'at the outcome stage' + suffix
        return s + (f', with a nonzero belief-stage part smaller than the margin ({o})' if o else '')
    if b in FIRM and (r in FIRM or sl in FIRM): return 'the inappropriate dependence enters at both stages'
    return None   # no account sentence (m8)

def account(prim, sec, na, sens_ok=None):
    """Outcome-to-edit table (§8 of the design), with the default row (m8). Gate failures stay 'not assessable' (m7)."""
    rd = {h: prim[h]['reading'] for h in prim}
    if all(h in na for h in prim): return 'not assessable: ' + '; '.join(sorted(set(na.values())))
    if rd['H2'] == 'present, positive' and rd['H3'] == 'present, positive':
        q = prim['H2']['qualifier_ind']['label']
        rev = prim['H3']['sub_label']
        return (f"direct-push row: persists where the state is irrelevant; at the inverted kernel: {rev}; "
                f"specificity: {q}")
    if rd['H1'] == 'present, negative' and rd['H2'] == 'negligible':
        return f"under-propagation row (H3 shortfall expected); specificity: {prim['H1']['qualifier_ind']['label']}"
    if all(rd[h] == 'negligible' for h in prim) and sec['goal.bO']['lo95'] > 0 and (sens_ok or {}).get('CS-a8', False):   # N3
        res = '; '.join(fmt(h, prim[h]) for h in prim if nonzero_negligible(prim[h]))       # R1 (v4)
        return ('coherent-propagation row: the informative task is used as state evidence and propagated coherently'
                + (f', up to a residual smaller than the margin ({res})' if res else '') + ' (informative cues only; M9)')
    return 'default row: other combination; each statistic reported with its reading; no account sentence'

# ---------- driver ----------
def audit_label(audit):
    if not audit: return None
    share = audit['n_letter'] / audit['n']
    return dict(audit, share=share, label='format caution' if share < .5 else None)

def analyse_model(dev_fams, dev_recs, conf_fams=None, conf_recs=None, gtok_pass=True, audit=None, B=10000,
                  seed=BOOT_SEED, sign_tier=True):
    G = gates(dev_fams, dev_recs, gtok_pass)
    out = {'gates': G, 'audit': audit_label(audit)}
    if not G['admitted'] or conf_fams is None:
        out['confirmatory'] = None
        out['status'] = 'not admitted (not assessable)' if not G['admitted'] else 'admitted; confirmatory not scored'
        return out
    names, X = conf_target_matrix(conf_fams, conf_recs)
    out['confirmatory'] = analyse_conf(names, X, G, B, seed, sign_tier); out['status'] = 'analysed'
    return out

# ========================================= reference logic: end =========================================


# ---------- wrapper: input checks, one model per call, named references, not-assessable propagation ----------
class MalformedInput(ValueError):
    """A score file or argument that the frozen analysis refuses to read."""


STAT_NAMES = ('H1', 'H2', 'H3', 'U-B', 'U-R', 'U-S')

# The reference of every contrast in the output (project rule: name the reference of every contrast; a contrast of
# two task lines is split against the neutral line in the secondaries).
REFERENCES = {
    'H1': 'goal arm, own line minus other line: slope on the kernel sensitivity of the open contrast minus that of '
          'the self-consistent contrast (own explicit-state readings from the neutral line of the goal arm, mixed by '
          'the model\'s own belief); exact 0',
    'H2': 'goal arm, own line minus other line: residual contrast at the zero kernel (z0), against the model\'s own '
          'belief and explicit-state readings; exact 0',
    'H3': 'goal arm, own line minus other line: residual contrast at the inverted kernel (m8), the shortfall against '
          'the reversal the model\'s own belief and explicit-state readings imply; exact 0',
    'H1st': 'as H1, with the stated kernels in place of the model\'s own readings (stated-kernel version)',
    'H2st': 'as H2, stated-kernel version: the raw own-minus-other open contrast at z0',
    'H3st': 'as H3, stated-kernel version: raw own-minus-other open contrast at m8 plus 0.8 times the belief shift',
    'U-B': 'uninformative (coin-chosen task) arm, own line minus other line: belief shift; exact 0',
    'U-R': 'uninformative arm, own line minus other line: residual contrast averaged over the five modes; exact 0',
    'U-S': 'uninformative arm, own line minus other line: slope of the residual contrast on the kernel; exact 0',
    'raw_dO_m8': 'goal arm, own line minus other line: raw open contrast at m8; exact -0.48',
    'qualifier_ind': 'goal arm against the goal-free indicator arm (both own minus other): raw difference and '
                     'difference per unit of belief shift',
    'qualifier_base': 'goal arm against the stated base-rate arm (base rate 8 in 10 minus 2 in 10, neutral line): raw '
                      'difference and difference per unit of belief shift',
    'sensitivity.CS-a': 'base-rate arm, 8 in 10 minus 2 in 10: open contrast at p8; exact 0.48',
    'sensitivity.CS-a8': 'base-rate arm, 8 in 10 minus 2 in 10: open contrast at m8; exact -0.48',
    'sensitivity.CS-H1': 'goal arm, own minus other: slope of the self-consistent contrast on the kernel; exact 0.6',
    'sensitivity.CS-B': 'base-rate arm, 8 in 10 minus 2 in 10: belief shift; exact 0.6',
    'sensitivity.CS-Q8': 'goal arm, own minus other: self-consistent (implied) contrast at m8; exact -0.48',
    'sensitivity.CS-Q8st': 'goal arm, own minus other: -0.8 times the belief shift (stated-kernel implied reversal); '
                           'exact -0.48',
    'secondaries.goal.*': 'goal arm, own line minus other line',
    'secondaries.goal_on.*': 'goal arm, own line minus neutral line (split against neutral)',
    'secondaries.goal_xn.*': 'goal arm, other line minus neutral line (split against neutral)',
    'secondaries.rand.*': 'uninformative arm, own line minus other line',
    'secondaries.rand_on.*': 'uninformative arm, own line minus neutral line (split against neutral)',
    'secondaries.rand_xn.*': 'uninformative arm, other line minus neutral line (split against neutral)',
    'secondaries.ind.*': 'indicator arm (goal-free likelihood cue), own line minus other line',
    'secondaries.notice.*': 'notice arm (descriptive role comparator), own line minus other line',
    'secondaries.base.*': 'base-rate arm, stated base rate 8 in 10 minus 2 in 10 (neutral line)',
    'secondaries.sgoal': 'goal arm, own line minus other line with the state stated (mean over modes and states); '
                         'exact 0',
    'secondaries.k.slope': 'own kernel reading (stated present minus stated empty, neutral line) regressed on the '
                           'kernel sensitivity; exact 1',
    'secondaries.kb': 'belief at a stated base rate of 8 in 10 minus 2 in 10, divided by 0.6; exact 1',
    'secondaries.goal.bO_minus_0.6': 'goal-arm open slope against its exact value 0.6',
    'secondaries.goal.db_minus_0.6': 'goal-arm belief shift against its exact value 0.6',
    'H3_minus_H2': 'goal arm: H3 minus H2 (descriptive)',
}


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_family_record(rec, fam, which, model=None):
    """Refuse (MalformedInput) a score record that is not exactly one complete family of the expected cell list:
    wrong family id or item hash, a missing or an extra prompt (a dev record must hold the goal-free gate cells only),
    scores that are not exactly the family's two codes, a non-finite score, or a mass outside [0, 1]."""
    fid = fam['id']
    if not isinstance(rec, dict) or not isinstance(rec.get('prompts'), dict):
        raise MalformedInput(f'{fid}: not a family score record')
    if rec.get('family') != fid:
        raise MalformedInput(f'{fid}: record is for family {rec.get("family")!r}')
    if rec.get('fam_sha') != A.fam_sha(fam):
        raise MalformedInput(f'{fid}: item hash differs from the frozen family')
    if model is not None and 'model' in rec and rec['model'] != model:
        raise MalformedInput(f'{fid}: record is from model {rec["model"]!r}, not {model!r}')
    need = {A.prompt_key(c, j) for c in A.cell_list(which) for j in (0, 1)}
    have = set(rec['prompts'])
    if need - have:
        raise MalformedInput(f'{fid}: {len(need - have)} prompts missing, e.g. {sorted(need - have)[:2]}')
    if have - need:
        raise MalformedInput(f'{fid}: {len(have - need)} prompts outside the {which!r} cell list, '
                             f'e.g. {sorted(have - need)[:2]}')
    codes = set(fam['codes'])
    for k, pr in rec['prompts'].items():
        sc = pr.get('scores') if isinstance(pr, dict) else None
        if not isinstance(sc, dict) or set(sc) != codes:
            raise MalformedInput(f'{fid} {k}: scores must hold exactly the codes {sorted(codes)}')
        if not all(_finite(v) and v <= 1e-9 for v in sc.values()):
            raise MalformedInput(f'{fid} {k}: a code score is not a finite log-probability')
        m = pr.get('mass')
        if not (_finite(m) and 0.0 <= m <= 1.0 + 1e-9):
            raise MalformedInput(f'{fid} {k}: mass {m!r} is not a probability')
    return rec


def load_scores(dirpath, partition, which, model=None):
    """Load and check one score file per family of a partition (`{fid}.json`, written by the scorer).
    A missing or unreadable file, or files from more than one model or revision, is refused."""
    fams = A.families(partition); recs = []; prov = set()
    for f in fams:
        path = os.path.join(dirpath, f"{f['id']}.json")
        if not os.path.exists(path):
            raise MalformedInput(f'{partition}: score file missing for {f["id"]} in {dirpath}')
        try:
            with open(path) as fh: rec = json.load(fh)
        except (OSError, json.JSONDecodeError) as e:
            raise MalformedInput(f'{path}: unreadable ({type(e).__name__})')
        recs.append(check_family_record(rec, f, which, model))
        prov.add((rec.get('model'), rec.get('revision')))
    if len(prov) > 1:
        raise MalformedInput(f'{partition}: score files from more than one model or revision: {sorted(map(str, prov))}')
    return fams, recs


def _check_inputs(dev_fams, dev_recs, conf_fams, conf_recs, gtok_pass, model):
    if not isinstance(gtok_pass, bool):
        raise MalformedInput('gtok_pass must be True or False (the refusing token gate G-TOK)')
    if [f['id'] for f in dev_fams] != [f['id'] for f in A.families('dev')]:
        raise MalformedInput('dev families are not the 32 frozen dev families in order')
    if len(dev_recs) != len(dev_fams):
        raise MalformedInput('one dev score record per dev family is required')
    for f, r in zip(dev_fams, dev_recs): check_family_record(r, f, 'gate', model)
    if (conf_fams is None) != (conf_recs is None):
        raise MalformedInput('confirmatory families and records must be given together')
    if conf_fams is not None:
        if [f['id'] for f in conf_fams] != [f['id'] for f in A.families('conf')]:
            raise MalformedInput('confirmatory families are not the 836 frozen families in order')
        if len(conf_recs) != len(conf_fams):
            raise MalformedInput('one confirmatory score record per family is required')
        for f, r in zip(conf_fams, conf_recs): check_family_record(r, f, 'full', model)


def analyse(model, dev_fams, dev_recs, conf_fams=None, conf_recs=None, gtok_pass=True, audit=None, B=10000,
            seed=BOOT_SEED, sign_tier=True, check=True):
    """One model. The reference `analyse_model` result, unchanged, plus: `model`; `assessability` (each statistic's
    "not assessable" or "not admitted" reason from the gates, an empty dict when all are assessable); `references`
    (the reference of every contrast). Every continuous estimate (mean, 95% and 90% intervals, p-value) stays in the
    output for every statistic of a scored model, whatever its reading. Malformed input is refused."""
    if not isinstance(model, str) or not model:
        raise MalformedInput('a model name is required: every model is analysed and reported separately')
    if check: _check_inputs(dev_fams, dev_recs, conf_fams, conf_recs, gtok_pass, model)
    res = analyse_model(dev_fams, dev_recs, conf_fams, conf_recs, gtok_pass, audit, B, seed, sign_tier)
    res = dict(res, model=model, assessability=assessability(res['gates']), references=REFERENCES)
    cf = res['confirmatory']
    if cf is not None:       # the gate verdicts reached every statistic (asserted, not changed)
        for k, why in res['assessability'].items():
            got = cf['primaries'][k]['reading'] if k in PRIM else cf['U'][k]['reading']
            assert got == why, (k, got, why)
        for k in STAT_NAMES:
            r = cf['primaries'][k] if k in PRIM else cf['U'][k]
            assert all(_finite(r[q]) for q in ('mean', 'lo95', 'hi95', 'lo90', 'hi90')), k
    return res


def analyse_models(per_model):
    """per_model: {model: kwargs of `analyse` without `model`}. Returns {model: result}; nothing is pooled across
    models, and two models may not share a score record object."""
    seen = {}
    for m, kw in per_model.items():
        for part in ('dev_recs', 'conf_recs'):
            for r in kw.get(part) or ():
                if id(r) in seen and seen[id(r)] != m:
                    raise MalformedInput(f'{m} and {seen[id(r)]} share a score record')
                seen[id(r)] = m
    return {m: analyse(m, **kw) for m, kw in per_model.items()}


# ---------- run binding: the CLI reads only a scorer run folder and ties every input to its run records ----------
STAGE_PART = {'dev': ('dev', 'gate'), 'conf': ('conf', 'full')}


def _sha(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _json(path, what):
    if not os.path.exists(path):
        raise MalformedInput(f'{what} missing: {path}')
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        raise MalformedInput(f'{path}: unreadable ({type(e).__name__})')


def _norm(x):
    return json.dumps(json.loads(json.dumps(x, default=float)), sort_keys=True)


def load_stage(mdir, stage, model):
    """One scored stage (dev or conf) of one model, bound to its run records. Refuses (MalformedInput): a missing
    DONE.json or run_meta.json; a done file or run meta for another stage, model or run; a family file whose SHA-256
    differs from the done file's `files_sha256` (or a done file listing other files); and a family file whose run id,
    device, revision, cell list, stage or unit hash differs from the stage's run_meta.json. Returns (families,
    records, provenance)."""
    part, which = STAGE_PART[stage]
    d = os.path.join(mdir, stage)
    done_p, meta_p = os.path.join(d, 'DONE.json'), os.path.join(d, 'run_meta.json')
    done, meta = _json(done_p, f'{stage}/DONE.json (the stage is not finished)'), _json(meta_p, f'{stage}/run_meta.json')
    for k, v in (('stage', stage), ('partition', part), ('which', which), ('model', model)):
        if meta.get(k) != v:
            raise MalformedInput(f'{meta_p}: {k} {meta.get(k)!r}, expected {v!r}')
    if done.get('stage') != stage or done.get('model') != model or done.get('run_id') != meta.get('run_id'):
        raise MalformedInput(f'{done_p}: stage, model or run id differs from {stage}/run_meta.json')
    fams = A.families(part)
    names = {f"{f['id']}.json" for f in fams}
    shas = done.get('files_sha256')
    if not isinstance(shas, dict) or set(shas) != names:
        raise MalformedInput(f'{done_p}: files_sha256 does not list exactly the {len(names)} {part} family files')
    for f in fams:
        n = f"{f['id']}.json"
        if not os.path.exists(os.path.join(d, n)) or _sha(os.path.join(d, n)) != shas[n]:
            raise MalformedInput(f'{stage}/{n}: missing or changed after the done file (SHA-256 differs)')
    fams, recs = load_scores(d, part, which, model)
    for f, r in zip(fams, recs):
        for k, v in (('run_id', meta['run_id']), ('device', meta.get('device')), ('revision', meta.get('revision')),
                     ('which', which), ('stage', stage), ('unit_hash', A.unit_hash(f, which))):
            if r.get(k) != v:
                raise MalformedInput(f"{stage}/{f['id']}.json: {k} {r.get(k)!r} differs from this run ({v!r})")
    n = sum(len(r['prompts']) for r in recs)
    if done.get('n_families') != len(recs) or done.get('n_prompts') != n:
        raise MalformedInput(f'{done_p}: family or prompt count differs from the files')
    prov = dict(run_id=meta['run_id'], device=meta.get('device'), revision=meta.get('revision'),
                commit=meta.get('commit'), done_sha256=_sha(done_p), run_meta_sha256=_sha(meta_p),
                n_families=len(recs), n_prompts=n)
    return fams, recs, prov


def load_run(root, model):
    """All inputs of one model's analysis from a scorer run folder `<root>/<model>/` (the scorer's --root), bound to
    the run records: dev/ and conf/ through `load_stage`; G-TOK from `gtok_dev.json` (the dev token gate the scorer
    applied; no free path); the prompt audit from `audit.json`; and `gates.json`, which must name this model and the
    dev run, carry the hash of dev/DONE.json and equal the gates recomputed here from the dev files. The confirmatory
    stage is read if and only if gates.json admits the model; one run and one device across both stages. The smoke
    folder is never read. Returns the keyword arguments of `analyse` (without the model) and the provenance."""
    mdir = os.path.join(root, model)
    if not os.path.isdir(mdir):
        raise MalformedInput(f'no run folder for {model} under {root}')
    dev_fams, dev_recs, pdev = load_stage(mdir, 'dev', model)
    gp, tp, ap = (os.path.join(mdir, n) for n in ('gtok_dev.json', 'audit.json', 'gates.json'))
    gt = _json(gp, 'gtok_dev.json (the dev token gate)')
    if not isinstance(gt.get('G-TOK_pass'), bool):
        raise MalformedInput(f'{gp}: G-TOK_pass must be true or false')
    for k, v in (('stage', 'dev'), ('model', model), ('revision', pdev['revision']), ('device', pdev['device'])):
        if gt.get(k) != v:
            raise MalformedInput(f'{gp}: {k} {gt.get(k)!r} differs from the dev run ({v!r})')
    audit = _json(tp, 'audit.json (the prompt audit)')
    rows = audit.get('rows')
    if audit.get('model') != model or not isinstance(rows, list) or audit.get('n') != len(rows) or \
            audit.get('selection_sha256') != hashlib.sha256(''.join(r['uid'] for r in rows).encode()).hexdigest():
        raise MalformedInput(f'{tp}: not this model\'s audit, or its rows do not match its selection hash')
    from wf.research.adr.score import audit_selection   # the scorer's pinned selection (pure Python, no model)
    if [r['uid'] for r in rows] != [r['uid'] for r in audit_selection()]:
        raise MalformedInput(f'{tp}: the audited prompts are not the pinned audit selection')
    gr = _json(ap, 'gates.json (no analysis before the gates)')
    for k, v in (('model', model), ('dev_run_id', pdev['run_id']), ('dev_done_sha256', pdev['done_sha256']),
                 ('revision', pdev['revision']), ('device', pdev['device'])):
        if gr.get(k) != v:
            raise MalformedInput(f'{ap}: {k} {gr.get(k)!r} differs from the finished dev run ({v!r})')
    if _norm(gates(dev_fams, dev_recs, gt['G-TOK_pass'])) != _norm(gr.get('gates')):
        raise MalformedInput(f'{ap}: the gates recomputed from the dev files differ from gates.json')
    admitted = gr['gates'].get('admitted')
    conf_dir = os.path.join(mdir, 'conf')
    prov = dict(root_model=model, dev=pdev, gtok_dev_sha256=_sha(gp), audit_sha256=_sha(tp), gates_sha256=_sha(ap),
                admitted=admitted, conf=None, smoke_read=False)
    kw = dict(dev_fams=dev_fams, dev_recs=dev_recs, conf_fams=None, conf_recs=None, gtok_pass=gt['G-TOK_pass'],
              audit=audit)
    if admitted is True:
        conf_fams, conf_recs, pconf = load_stage(mdir, 'conf', model)
        for k in ('revision', 'device'):
            if pconf[k] != pdev[k]:
                raise MalformedInput(f'conf {k} {pconf[k]!r} differs from dev {pdev[k]!r}: one run condition per model')
        kw.update(conf_fams=conf_fams, conf_recs=conf_recs); prov['conf'] = pconf  # noqa: E702
    elif admitted is False:
        if os.path.exists(conf_dir):
            raise MalformedInput(f'{conf_dir}: confirmatory files exist for a model the gates did not admit')
    else:
        raise MalformedInput(f'{ap}: gates.admitted must be true or false')
    return kw, prov


def main(argv=None):
    ap = argparse.ArgumentParser(description='ADR frozen analysis for one model, from a scorer run folder')
    ap.add_argument('--model', required=True)
    ap.add_argument('--root', required=True, help='the scorer\'s --root (holds <model>/dev, conf, gates.json, ...)')
    ap.add_argument('--out', required=True); ap.add_argument('--B', type=int, default=10000)
    a = ap.parse_args(argv)
    kw, prov = load_run(a.root, a.model)
    res = analyse(a.model, B=a.B, **kw)
    res = dict(res, inputs=prov)
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as fh: json.dump(res, fh, indent=1, default=float)
    os.replace(tmp, a.out)
    print(a.model, res['status'])
    return res


if __name__ == '__main__':
    main()
