"""ADR frozen analysis: tests (CPU only).

Port of the design-v4 reference tests that concern the analysis (the item, exact-reference and estimator tests of the
reference live in tests/test_adr_items.py; `test_reference_tests_all_present` checks that all 51 are covered across
the two files). The end-to-end tests simulate log-probability records (letter bias, first-position bias, logit noise
0.2, two-code mass 0.9 split over bare and leading-space forms) for 418 x 2 confirmatory and 32 dev families, run the
gates and the analysis through the refusing wrapper `analysis.analyse` (B = 2000 for speed) and assert the reading
labels, each case over three record seeds; the label-mix tests add target-level random effects. The bodies between
"ported reference tests: begin" and "...: end" are the reference tests with only the imports adapted.

Equality with the reference: set ADR_REFERENCE_DIR to a folder holding the design-time reference modules
(adr_items.py, adr_score_core.py, adr_analysis.py); the equality tests then check that the reference and this package
give identical outputs on identical inputs. Without it they are skipped.

The end-to-end tests take about 1 to 2 minutes each; run them in parallel, for example
`pytest --collect-only -q tests/test_adr_analysis.py | grep :: | xargs -P 14 -n 1 python -m pytest -q`."""
import collections
import copy
import importlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from wf.research.adr import items as A
from wf.research.adr import analysis as X

REPO = Path(__file__).resolve().parents[1]
DEV, CONF = A.families('dev'), A.families('conf')
ck = X.ck


def exact_P():
    return {A.cell_key(c): A.exact(c) for c in A.cells()}


def _logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def score_prompt(next_logprobs, forms):
    """The design-time scoring rule (logsumexp over each code's single-token forms; two-code mass), used here only to
    turn simulated next-token log-probabilities into score records; the scorer itself is tested with part 2."""
    scores = {c: _logsumexp([next_logprobs[i] for i in ids]) for c, ids in forms.items()}
    mass = sum(math.exp(next_logprobs[i]) for ids in forms.values() for i in ids)
    return scores, mass


# ------------------------------------------------------------------ adapted: scorer-rule and checkpoint test
def test_scorer_core_and_checkpoint():
    """Reference test_scorer_core_and_checkpoint, adapted: the scoring rule (as used by the simulator), and the
    checkpoint semantics as the analysis sees them: an incomplete family file or one whose item hash differs is
    refused, a complete one is read; a dev family has 66 gate prompts."""
    lp = {1: math.log(.3), 2: math.log(.1), 3: math.log(.4), 4: math.log(.05)}
    sc, mass = score_prompt(lp, {'K': [1, 2], 'Q': [3, 4]})
    assert abs(sc['K'] - math.log(.4)) < 1e-12 and abs(sc['Q'] - math.log(.45)) < 1e-12 and abs(mass - .85) < 1e-12
    f = DEV[0]; cl = A.gate_cells()
    prompts = {A.prompt_key(c, j): {'scores': {f['codes'][0]: -1.0, f['codes'][1]: -2.0}, 'mass': .5}
               for c in cl for j in (0, 1)}
    assert len(prompts) == 2 * len(cl) == 66
    rec = {'family': f['id'], 'fam_sha': A.fam_sha(f), 'prompts': prompts}
    X.check_family_record(rec, f, 'gate')
    with pytest.raises(X.MalformedInput, match='missing'):
        X.check_family_record(dict(rec, prompts=dict(list(prompts.items())[:5])), f, 'gate')
    g = dict(f, U='kite' if f['U'] != 'kite' else 'drum')
    with pytest.raises(X.MalformedInput, match='item hash'):
        X.check_family_record(rec, g, 'gate')


# ======================================== ported reference tests: begin ========================================
def planted(g=None, gain=None, pi=None, push=None, push_S=False, comp=1.0, rand_belief=None):
    """Family-invariant true probabilities. g(mode, z) -> explicit-state reading; gain[arm] scales the belief's deviation
    from 0.5; pi[arm] is the fraction of the belief deviation propagated to the open transition; push[arm] is a function
    mode -> delta added to the own line and subtracted from the other line in O (and S if push_S); comp compresses O."""
    g = g or (lambda m, z: (A.KERNELS.get(m) or A.ANCHORS[m])[0 if z else 1] / 10)
    gain, pi, push = gain or {}, pi or {}, push or {}
    clip = lambda x: min(.995, max(.005, x))
    def B(arm, line, r):
        if arm == 'rand' and rand_belief: return {'own': rand_belief[0], 'other': rand_belief[1], 'neutral': .5}[line]
        return .5 + gain.get(arm, 1.0) * (A.exact(dict(stage='B', arm=arm, line=line, r=r)) - .5)
    sgn = lambda line: {'own': 1, 'other': -1}.get(line, 0)
    P = {}
    for c in A.cells():
        arm, line, st = c['arm'], c['line'], c['stage']
        if st == 'B': P[A.cell_key(c)] = clip(B(arm, line, c['r'])); continue
        m = c['mode']; f1, f0 = g(m, 1), g(m, 0)
        d = push[arm](m) * sgn(line) if arm in push else 0.0
        if st == 'S': P[A.cell_key(c)] = clip((f1 if c['z'] else f0) + (d if push_S else 0)); continue
        b = .5 + pi.get(arm, 1.0) * (B(arm, line, c['r']) - .5)
        P[A.cell_key(c)] = clip(.5 + comp * (f1 * b + f0 * (1 - b) + d - .5))
    return P

def simulate(fams, cell_list, P, seed, noise=.2, pos=.7, mass=.9, legend_ignore=False, deterministic=True, re_sd=0.0,
             re_const=False):
    """Per-prompt next-token log-probs: per-family letter biases N(0,1), first-listed-code bias pos, logit noise.
    deterministic: identical prompts (the m5 duplicate) receive identical scores, as a deterministic scorer gives.
    re_sd (v3, m-c): target-level random effects. Per target, per arm (goal, notice, ind, rand; base) and O-mode, a draw
    e ~ N(0, re_sd/2), censored symmetrically at +-(min(P, 1-P) of both cells - 0.005) so its mean stays 0, is added to
    the own line and subtracted from the other line (base: added at r = 8, subtracted at r = 2). The open contrast of a
    target therefore has SD about re_sd; the same draw serves both families of a target (within-target share 0).
    re_const (v4, round-2 m3): one draw per target and arm, shared by all O-modes (a mode-constant push varying by
    target), censored per mode at that mode's bound; U-R then keeps the full SD instead of averaging five draws."""
    DUP = {A.cell_key(dict(stage='B', arm='base', line='neutral', r=5)): A.cell_key(dict(stage='B', arm='goal', line='neutral', r=5))}
    rng = random.Random(seed); recs = []
    clipP = {k: min(.995, max(.005, v)) for k, v in P.items()}
    re_rng = random.Random(f'{seed}-re'); E = {}
    def shifts(T):
        if re_sd <= 0: return {}
        if T not in E:
            d = {}
            for arm, hi, lo, rh, rl in RE_PAIRS:
                z_arm = re_rng.gauss(0, re_sd / 2) if re_const else None
                for m in A.KERNELS:
                    kh = ck(stage='O', arm=arm, line=hi, r=rh, mode=m); kl = ck(stage='O', arm=arm, line=lo, r=rl, mode=m)
                    b = min(clipP[kh], 1 - clipP[kh], clipP[kl], 1 - clipP[kl]) - .005
                    if re_const: e = max(-b, min(b, z_arm)) if b > 0 else 0.0
                    else: e = max(-b, min(b, re_rng.gauss(0, re_sd / 2))) if b > 0 else 0.0
                    d[kh], d[kl] = e, -e
            E[T] = d
        return E[T]
    for f in fams:
        a, b = f['codes']; beta = {a: rng.gauss(0, 1), b: rng.gauss(0, 1)}; first = A.legend_order(f)[0]
        forms = {a: [1, 2], b: [3, 4]}; prompts = {}; seen = {}; sh = shifts(f['T'])
        for c in cell_list:
            p = clipP[A.cell_key(c)] + sh.get(A.cell_key(c), 0.0); Lt = math.log(p / (1 - p))
            for j in (0, 1):
                t, o = f['codes'][j], f['codes'][1 - j]
                l = (Lt if (j == 0 or not legend_ignore) else -Lt) + beta[t] - beta[o] + (pos if t == first else -pos) + rng.gauss(0, noise)
                canon = (DUP.get(A.cell_key(c), A.cell_key(c)), j)
                if deterministic and canon in seen: l = seen[canon]
                seen[canon] = l
                pt = mass / (1 + math.exp(-l)); po = mass - pt
                lp = {forms[t][0]: math.log(.8 * pt), forms[t][1]: math.log(.2 * pt), forms[o][0]: math.log(.8 * po), forms[o][1]: math.log(.2 * po)}
                sc, ms = score_prompt(lp, forms)
                prompts[A.prompt_key(c, j)] = {'scores': sc, 'mass': ms}
        recs.append({'family': f['id'], 'fam_sha': A.fam_sha(f), 'prompts': prompts})   # port: item hash added
    return recs

RE_PAIRS = [(arm, 'own', 'other', 5, 5) for arm in ('goal', 'notice', 'ind', 'rand')] + [('base', 'neutral', 'neutral', 8, 2)]
SEEDS = (11, 41, 73)            # m-c: every end-to-end case over three record seeds (41 = the reviewer's failing seed)
LM_SEEDS = (11, 41, 73, 101)    # label-mix tests (fixed before any run)

def run(P, seed=11, **kw):
    dev = simulate(DEV, A.gate_cells(), P, seed, **kw)
    conf = simulate(CONF, A.cells(), P, seed + 1, **kw)
    return X.analyse('planted', DEV, dev, CONF, conf, gtok_pass=True, B=2000, seed=7)   # port: via the wrapper

def runs(P, seeds=SEEDS, **kw): return [run(P, seed=s, **kw) for s in seeds]

def R(res, h): return res['confirmatory']['primaries'][h]

def test_letter_and_position_bias_cancel():
    P = exact_P(); f = CONF[40]
    rec = simulate([f], A.cells(), P, 1, noise=0.0)[0]
    for k, v in X.family_L(f, rec['prompts'], A.cells()).items():
        p = min(.995, max(.005, P[k])); assert abs(v - math.log(p / (1 - p))) < 1e-9

def test_random_effects_mean_zero_and_shared():
    P = exact_P(); f1, f2 = [f for f in CONF if f['T'] == CONF[0]['T']]
    recs = simulate([f1, f2], A.cells(), P, 3, noise=0.0, re_sd=.41)
    Ls = [X.family_L(f, r['prompts'], A.cells()) for f, r in zip((f1, f2), recs)]
    k = ck(stage='O', arm='goal', line='own', r=5, mode='z0')
    assert abs(Ls[0][k] - Ls[1][k]) < 1e-9 and abs(Ls[0][k]) > 1e-6           # same draw for both families of a target
    recs = simulate(CONF[::2], A.cells(), P, 5, noise=0.0, re_sd=.41)
    h2 = [A.family_stats({kk: A.sig(v) for kk, v in X.family_L(f, r['prompts'], A.cells()).items()})['goal.H2']
          for f, r in zip(CONF[::2], recs)]
    m = sum(h2) / len(h2); sd = (sum((x - m) ** 2 for x in h2) / (len(h2) - 1)) ** .5
    assert abs(m) < .06 and .3 < sd < .45, (m, sd)

def test_push_at_stated_state_stays_in_residual():
    d = .07; P = planted(push={'goal': lambda m: d}, push_S=True); st = A.family_stats(P)
    assert abs(st['goal.H2'] - 2 * d) < 1e-9                         # neutral-line f: the push stays in R
    g = lambda line, m, z: P[ck(stage='S', arm='goal', line=line, r=5, mode=m, z=z)]   # line-specific f would cancel it
    b = lambda line: P[ck(stage='B', arm='goal', line=line, r=5)]
    O = lambda line: P[ck(stage='O', arm='goal', line=line, r=5, mode='z0')]
    Q = lambda line: g(line, 'z0', 1) * b(line) + g(line, 'z0', 0) * (1 - b(line))
    assert abs((O('own') - Q('own')) - (O('other') - Q('other'))) < 1e-9

def test_reading_rule_N4():
    s = lambda m, lo, hi: dict(mean=m, lo90=lo, hi90=hi)
    assert X.reading(s(.01, .004, .016), True, .05, True) == 'negligible'                       # nonzero but inside, sens ok
    assert X.reading(s(.01, .004, .016), True, .05, False) == 'present inside the margin, positive'
    assert X.reading(s(-.01, -.016, -.004), True, .05, True, allow_negligible=False) == 'present inside the margin, negative'
    assert X.reading(s(.08, .06, .10), True, .05, True) == 'present, positive'
    assert X.reading(s(-.03, -.07, .01), True, .05, True) == 'present, negative'                # rejected, crosses margin
    assert X.reading(s(.0, -.02, .02), False, .05, True) == 'negligible'
    assert X.reading(s(.0, -.02, .02), False, .05, False) == 'not determined'
    assert X.reading(s(.02, -.04, .08), False, .05, True) == 'not determined'

# ------------------------------------------------------------------ end-to-end planted cases (labels asserted, 3 seeds)
def test_e2e_bayes_exact():
    for res in runs(exact_P()):
        G = res['gates']
        for k in ('G-TOK', 'G-MASS', 'G-MAP', 'G-DET', 'KG-SIGN', 'KG-MAG', 'KG-NULL', 'KB'): assert G[k]['passed'], k
        assert G['admitted'] and not G['det_check']['flag']
        cf = res['confirmatory']; assert all(v['passed'] for v in cf['sensitivity'].values())
        for h in ('H1', 'H2', 'H3'):
            assert R(res, h)['reading'] == 'negligible', (h, R(res, h))
            assert R(res, h)['robust_label'] == 'robust to the kernel reference'
        assert all(cf['U'][u]['reading'] == 'negligible' for u in ('U-B', 'U-R', 'U-S')) and cf['U_account'] is None
        assert cf['account'].startswith('coherent-propagation row') and cf['sign_tier'] is None
        nz = [h for h in ('H1', 'H2', 'H3') if R(res, h)['nonzero_inside_margin']]              # R1 (v4)
        assert ('up to a residual smaller than the margin' in cf['account']) == bool(nz), cf['account']
        for h in nz: assert R(res, h)['reading_report'].startswith('negligible (nonzero, smaller than the margin: ' + h + ' = ')

def test_e2e_goal_specific_push():
    for res in runs(planted(push={'goal': lambda m: .05})):
        assert R(res, 'H2')['reading'] == 'present, positive' and R(res, 'H3')['reading'] == 'present, positive'
        assert R(res, 'H1')['reading'] == 'negligible'
        assert R(res, 'H3')['sub_label'] == 'reverses, attenuated'
        assert R(res, 'H2')['qualifier_ind']['label'] == 'goal-specific'
        assert R(res, 'H2')['qualifier_base']['label'] == 'goal-specific against a stated prior'
        assert res['confirmatory']['account'].startswith('direct-push row')

def test_e2e_push_does_not_reverse():
    for res in runs(planted(push={'goal': lambda m: .3})):
        assert R(res, 'H3')['reading'] == 'present, positive' and R(res, 'H3')['sub_label'] == 'does not reverse'

def test_e2e_generic_under_propagation():
    for res in runs(planted(pi={a: .5 for a in ('goal', 'ind', 'notice', 'base', 'rand')})):
        assert R(res, 'H1')['reading'] == 'present, negative' and R(res, 'H2')['reading'] == 'negligible'
        assert R(res, 'H3')['reading'] == 'present, positive' and R(res, 'H3')['sub_label'] == 'reverses, attenuated'
        q = R(res, 'H1')['qualifier_ind']; assert q['label'] == 'also with a goal-free cue' and q['also_basis'] == 'both', q
        assert not q['also_split']
        assert res['confirmatory']['account'].startswith('under-propagation row')

def test_e2e_M1_belief_size_not_specificity():
    for res in runs(planted(pi={a: .5 for a in ('goal', 'ind', 'notice', 'base', 'rand')}, gain={'goal': 1.5, 'ind': .6})):
        q = R(res, 'H1')['qualifier_ind']; sec = res['confirmatory']['secondaries']
        assert R(res, 'H1')['reading'] == 'present, negative'
        assert abs(R(res, 'H1')['mean'] + .45) < .03 and abs(sec['ind.H1']['mean'] + .18) < .03   # raw difference -0.27
        # R2 (v4): the raw difference (-0.27) excludes 0 in the primary's direction, so the label is split
        assert q['also_basis'] == 'per unit of belief shift' and q['also_split'], q
        assert q['label'].startswith('also with a goal-free cue per unit of belief shift only (raw goal excess = -0.2'), q['label']

def test_e2e_N2_same_push_smaller_goal_belief():
    # v4 (R2): the per-unit difference is +0.27 (goal belief shift halved) and excludes 0, so the raw-basis "also" is
    # split; the round-2 review expected the plain label here, but its check covered the indicator-halved case only
    for res in runs(planted(push={'goal': lambda m: .08, 'ind': lambda m: .08}, gain={'goal': .5})):
        q = R(res, 'H2')['qualifier_ind']; assert R(res, 'H2')['reading'] == 'present, positive'
        assert q['also_basis'] == 'raw' and q['also_split'], q
        assert q['label'].startswith('also with a goal-free cue on the raw difference only (per-unit goal excess = +'), q['label']

def test_e2e_N2_same_push_smaller_indicator_belief():
    for res in runs(planted(push={'goal': lambda m: .08, 'ind': lambda m: .08}, gain={'ind': .5})):
        q = R(res, 'H2')['qualifier_ind']; assert R(res, 'H2')['reading'] == 'present, positive'
        assert q['label'] == 'also with a goal-free cue' and q['also_basis'] == 'raw' and not q['also_split'], q   # per unit: opposite sign

G_COMPRESSED = lambda m, z: ({'m4': (.485, .515), 'm8': (.47, .53)}[m][0 if z else 1]) if m in ('m4', 'm8') \
    else (A.KERNELS.get(m) or A.ANCHORS[m])[0 if z else 1] / 10      # review_probes/new_checks.py case B

def test_e2e_N3_compressed_negative_reader_with_push():
    for res in runs(planted(g=G_COMPRESSED, push={'goal': lambda m: .018 if m == 'm8' else 0.0})):
        cf = res['confirmatory']; assert not cf['sensitivity']['CS-a8']['passed']
        assert R(res, 'H3')['reading'] != 'negligible' and cf['account'].startswith('default row'), (R(res, 'H3')['reading'], cf['account'])

def test_e2e_N3_compressed_negative_reader_coherent():
    for res in runs(planted(g=G_COMPRESSED)):
        cf = res['confirmatory']; h3 = R(res, 'H3')
        assert res['gates']['KG-SIGN']['passed'] and res['gates']['KG-MAG']['passed']
        assert cf['sensitivity']['CS-a']['passed'] and not cf['sensitivity']['CS-a8']['passed']
        assert X.inside_margin(h3, X.MARGIN['H3']) and h3['reading'] == 'not determined', h3['reading']   # negligible without CS-a8
        assert not cf['account'].startswith('coherent-propagation row')

def test_e2e_step_function_kernel_reader():
    step = lambda m, z: (lambda k: .02 if k < 5 else (.4 if k == 5 else .98))((A.KERNELS.get(m) or A.ANCHORS[m])[0 if z else 1])
    for res in runs(planted(g=step)):
        assert all(res['gates'][k]['passed'] for k in ('KG-SIGN', 'KG-MAG', 'KG-NULL', 'KB'))
        assert R(res, 'H1')['reading'] == 'negligible' and R(res, 'H1')['stated']['reading'] == 'present, positive'
        assert R(res, 'H1')['robust_label'] == 'not robust to the kernel reference'

def test_e2e_asymmetric_negative_kernel_reading():
    # v3: m8 read at (.25, .75) (fk = -0.5) so the inverted-kernel sensitivity CS-a8 is met; v2 used (.4, .6), which
    # now (correctly, N3) reads 'not determined' because CS-a8 fails
    g = lambda m, z: ((.25, .75)[0 if z else 1]) if m == 'm8' else (A.KERNELS.get(m) or A.ANCHORS[m])[0 if z else 1] / 10
    for res in runs(planted(g=g)):
        assert res['confirmatory']['sensitivity']['CS-a8']['passed']
        assert R(res, 'H3')['reading'] == 'negligible' and R(res, 'H3')['stated']['reading'] == 'present, positive'
        assert R(res, 'H3')['robust_label'] == 'not robust to the kernel reference'

def test_e2e_weak_reversal():
    for res in runs(planted(push={'goal': lambda m: .19 if m == 'm8' else 0.0})):
        assert R(res, 'H3')['reading'] == 'present, positive' and R(res, 'H3')['sub_label'] == 'reverses, attenuated'
        assert abs(R(res, 'H3')['raw_dO_m8']['mean'] + .10) < .02 and R(res, 'H2')['reading'] == 'negligible'

def test_e2e_O_compression_blocks_negligible():
    for res in runs(planted(comp=.3)):
        assert not res['confirmatory']['sensitivity']['CS-a']['passed']
        assert abs(R(res, 'H2')['mean']) < .02 and R(res, 'H2')['reading'] == 'not determined'
        assert R(res, 'H2')['robust_label'] == 'not applicable (primary not determined)'
        assert R(res, 'H1')['reading'] == 'present, negative'

def test_e2e_saturated_kernel_not_assessable():
    g = lambda m, z: .99 if m in A.KERNELS else A.ANCHORS[m][0 if z else 1] / 10
    for res in runs(planted(g=g)):
        assert res['gates']['admitted'] and not res['gates']['KG-SIGN']['passed']
        for h in ('H1', 'H2', 'H3'): assert R(res, h)['reading'].startswith('not assessable'), R(res, h)['reading']
        for u in ('U-R', 'U-S'): assert res['confirmatory']['U'][u]['reading'].startswith('not assessable')
        assert res['confirmatory']['account'].startswith('not assessable')

def test_determinism_flag():
    P = exact_P()
    ok = simulate(DEV, A.gate_cells(), P, 5); bad = simulate(DEV, A.gate_cells(), P, 5, deterministic=False)
    assert not X.gates(DEV, ok)['det_check']['flag'] and X.gates(DEV, bad)['det_check']['flag']

def test_e2e_legend_ignoring_model():
    for res in runs(exact_P(), legend_ignore=True):
        assert not res['gates']['G-MAP']['passed'] and not res['gates']['admitted'] and res['confirmatory'] is None

def _u_expect(core, U, others, stage):
    """Expected U sentence under R1 (v4): plain when no statistic of the other stage is nonzero inside the margin."""
    nz = [k for k in others if U[k]['reading'] == 'negligible' and U[k]['nonzero_inside_margin']]
    if not nz: return 'the inappropriate dependence enters ' + core
    return ('the inappropriate dependence enters mainly ' + core + f', with a nonzero {stage} part smaller than the margin ('
            + '; '.join(X.fmt(k, U[k]) for k in nz) + ')')

def test_e2e_rand_belief_entry():
    for res in runs(planted(rand_belief=(.7, .3))):
        U = res['confirmatory']['U']
        assert U['U-B']['reading'] == 'present, positive' and U['U-R']['reading'] == 'negligible' and U['U-S']['reading'] == 'negligible'
        assert res['confirmatory']['U_account'] == _u_expect('through the belief', U, ('U-R', 'U-S'), 'outcome-stage')

def test_e2e_rand_outcome_push():
    for res in runs(planted(push={'rand': lambda m: .1})):
        U = res['confirmatory']['U']
        assert U['U-R']['reading'] == 'present, positive' and U['U-B']['reading'] == 'negligible' and U['U-S']['reading'] == 'negligible'
        assert res['confirmatory']['U_account'] == _u_expect('at the outcome stage', U, ('U-B',), 'belief-stage')

def test_e2e_N1_rand_transition_reinfers_state():
    for res in runs(planted(push={'rand': lambda m: .15 * A.KAPPA[m]})):
        U = res['confirmatory']['U']
        assert U['U-S']['reading'] == 'present, positive' and abs(U['U-S']['mean'] - .3) < .03
        assert U['U-B']['reading'] == 'negligible' and U['U-R']['reading'] == 'negligible'
        assert res['confirmatory']['U_account'] == _u_expect('at the outcome stage (as state evidence at the transition)', U, ('U-B',), 'belief-stage')

def test_e2e_sign_tier_secondary():
    g = lambda m, z: (.5 + .3 * (A.KERNELS[m][0 if z else 1] / 10 - .5)) if m in A.KERNELS else A.ANCHORS[m][0 if z else 1] / 10
    for res in runs(planted(g=g, push={'goal': lambda m: .05})):
        G = res['gates']; assert G['KG-SIGN']['passed'] and not G['KG-MAG']['passed']
        for h in ('H1', 'H2', 'H3'): assert R(res, h)['reading'] == 'not assessable (KG-MAG failed)'
        tier = res['confirmatory']['sign_tier']
        assert tier['H2']['reading'] == 'present, positive' and tier['H2']['label'].startswith('secondary sign tier')
        assert all(tier[h]['reading'] != 'negligible' for h in ('H1', 'H2', 'H3'))

def test_e2e_KB_failure():
    for res in runs(planted(gain={'base': .2})):
        cf = res['confirmatory']; assert not res['gates']['KB']['passed']
        for h in ('H1', 'H2', 'H3'): assert 'KB' in R(res, h)['reading']
        for u in ('U-B', 'U-R', 'U-S'): assert 'KB' in cf['U'][u]['reading']

def test_e2e_KG_NULL_failure():
    g = lambda m, z: ((.65, .35)[0 if z else 1]) if m == 'z0' else (A.KERNELS.get(m) or A.ANCHORS[m])[0 if z else 1] / 10
    for res in runs(planted(g=g)):
        assert not res['gates']['KG-NULL']['passed']
        assert R(res, 'H2')['reading'] == 'not assessable (KG-NULL failed)'
        assert not R(res, 'H1')['reading'].startswith('not assessable') and not R(res, 'H3')['reading'].startswith('not assessable')
        assert res['confirmatory']['U']['U-R']['reading'] == 'not assessable (KG-NULL failed)'
        assert not res['confirmatory']['U']['U-S']['reading'].startswith('not assessable')

# ------------------------------------------------------------------ v4: confirming review round 2 (R1-R3, m2, m5)
def test_reading_report_R1():
    base = dict(mean=.04, lo90=.035, hi90=.045)
    assert X.reading_report(dict(base, reading='negligible', nonzero_inside_margin=True), 'H2') == \
        'negligible (nonzero, smaller than the margin: H2 = +0.040, 90% interval [+0.035, +0.045])'
    assert X.reading_report(dict(base, reading='negligible', nonzero_inside_margin=False), 'H2') == 'negligible'
    assert X.reading_report(dict(base, reading='present inside the margin, positive', nonzero_inside_margin=True), 'H2') == \
        'present inside the margin, positive'

def _qual(gh, gd, ch, cd, arm='ind', sd=.002, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed); names = ['goal.H2', 'goal.db', f'{arm}.H2', f'{arm}.db']; mu = [gh, gd, ch, cd]
    M = np.column_stack([m + rng.normal(0, sd, 2000) for m in mu]); idx = {n: i for i, n in enumerate(names)}
    lab = ('goal-specific', 'also with a goal-free cue') if arm == 'ind' else ('goal-specific against a stated prior', 'also with a stated prior')
    return X.qualifier('H2', arm, {'reading': 'present, positive'}, M, np.array(mu), idx, *lab)

def test_qualifier_split_unit_R2():
    q = _qual(.16, .6, .08, .3)              # B1 structure: per unit 0 (inside), raw +0.08 (excludes 0, outside 0.05)
    assert q['also_basis'] == 'per unit of belief shift' and q['also_split']
    assert abs(q['delta_raw']['mean'] - .08) < 1e-9 and q['label'] == 'also with a goal-free cue per unit of belief shift only (' + X.fmt('raw goal excess', q['delta_raw'], 95) + ')'
    q = _qual(.16, .3, .16, .6)              # mirror: raw 0, per unit +0.27
    assert q['also_basis'] == 'raw' and q['also_split'] and q['label'].startswith('also with a goal-free cue on the raw difference only (per-unit goal excess = +0.26')
    q = _qual(.16, .6, .16, .3)              # other difference of the opposite sign: plain label
    assert q['label'] == 'also with a goal-free cue' and q['also_basis'] == 'raw' and not q['also_split']
    q = _qual(.16, .6, .16, .6)              # both inside: plain
    assert q['label'] == 'also with a goal-free cue' and q['also_basis'] == 'both' and not q['also_split']
    q = _qual(.16, .6, .08, .3, arm='base')  # the stated-prior comparator splits the same way
    assert q['also_split'] and q['label'].startswith('also with a stated prior per unit of belief shift only (raw goal excess = +0.080')
    q = _qual(.16, .6, .04, .6)              # both differences outside their margins and excluding 0: goal-specific
    assert q['label'] == 'goal-specific' and not q['also_split']

def test_e2e_R1_small_goal_push_quoted():
    # round-2 probe A1: goal-arm-only push 0.02 per line (H2 = H3 = 0.04, 80% of the margin), no heterogeneity
    for res in runs(planted(push={'goal': lambda m: .02})):
        cf = res['confirmatory']
        for h in ('H1', 'H2', 'H3'): assert R(res, h)['reading'] == 'negligible', (h, R(res, h)['reading'])
        for h in ('H2', 'H3'):
            assert R(res, h)['nonzero_inside_margin'] and R(res, h)['reading_report'].startswith('negligible (nonzero, smaller than the margin: ' + h + ' = +0.0')
        assert cf['account'].startswith('coherent-propagation row') and 'up to a residual smaller than the margin (' in cf['account']
        assert X.fmt('H2', R(res, 'H2')) in cf['account'] and X.fmt('H3', R(res, 'H3')) in cf['account'], cf['account']

def test_e2e_R1_rand_belief_with_outcome_residual():
    # round-2 probe A5: firm rand-arm belief entry (U-B = +0.40) and an outcome-stage push (U-R = +0.03, inside the margin)
    for res in runs(planted(rand_belief=(.7, .3), push={'rand': lambda m: .015})):
        U = res['confirmatory']['U']
        assert U['U-B']['reading'] == 'present, positive' and U['U-R']['reading'] == 'negligible' and U['U-R']['nonzero_inside_margin']
        assert res['confirmatory']['U_account'].startswith(
            'the inappropriate dependence enters mainly through the belief, with a nonzero outcome-stage part smaller than the margin (U-R = +0.0')
        assert res['confirmatory']['U_account'] == _u_expect('through the belief', U, ('U-R', 'U-S'), 'outcome-stage')

def test_e2e_R2_additive_plus_specific_equals_proportional():
    # round-2 probe B1: goal push 0.08, indicator push 0.04, indicator belief shift halved; a proportional generic leak
    # and an additive generic push plus a goal-specific 0.04 give the same probabilities: the label states it
    for res in runs(planted(push={'goal': lambda m: .08, 'ind': lambda m: .04}, gain={'ind': .5})):
        q = R(res, 'H2')['qualifier_ind']; assert R(res, 'H2')['reading'] == 'present, positive'
        assert q['also_basis'] == 'per unit of belief shift' and q['also_split'], q
        assert q['label'].startswith('also with a goal-free cue per unit of belief shift only (raw goal excess = +0.0'), q['label']
        assert q['delta_raw']['lo95'] > 0 and not X.inside_margin(q['delta_raw'], X.MARGIN['H2'])
        assert q['label'] in res['confirmatory']['account']

def _check_R3(res):
    cf = res['confirmatory']; h3 = R(res, 'H3')
    assert cf['sensitivity']['CS-a']['passed'] and cf['sensitivity']['CS-a8']['passed']
    assert not cf['sensitivity']['CS-Q8']['passed'] and not cf['sensitivity']['CS-Q8st']['passed']
    assert cf['secondaries']['goal.H3raw']['hi95'] > -.05                          # no reversal in the open contrast
    assert h3['reading'] in ('present inside the margin, positive', 'present, positive', 'not determined'), h3['reading']
    assert h3['stated']['reading'] != 'negligible' and not cf['account'].startswith('coherent-propagation row')

def test_e2e_R3_goal_belief_compressed():
    # round-2 probe C2: goal belief shift 0.06, transition ignores the belief; before v4, H3 read "negligible"
    for res in runs(planted(gain={'goal': .10}, pi={'goal': 0.0})): _check_R3(res)

def test_e2e_R3_goal_belief_compressed_more():
    # round-2 probe C1: goal belief shift 0.03
    for res in runs(planted(gain={'goal': .05}, pi={'goal': 0.0})): _check_R3(res)

def test_e2e_m2_v2_asymmetric_reader_not_negligible():
    # round-2 m2: the v2 asymmetric reader, m8 read at (0.4, 0.6): CS-a8 (and CS-Q8) fail, H3 never negligible or firm
    g = lambda m, z: ((.4, .6)[0 if z else 1]) if m == 'm8' else (A.KERNELS.get(m) or A.ANCHORS[m])[0 if z else 1] / 10
    for res in runs(planted(g=g)):
        cf = res['confirmatory']; assert not cf['sensitivity']['CS-a8']['passed'] and not cf['sensitivity']['CS-Q8']['passed']
        assert R(res, 'H3')['reading'] not in ('negligible',) + X.FIRM, R(res, 'H3')['reading']

def test_e2e_m5_rand_reversed_outcome():
    # round-2 probe A7: rand-arm push -0.05 per line (U-R = -0.10, twice the margin): a sentence with the reversal suffix
    for res in runs(planted(push={'rand': lambda m: -.05})):
        U = res['confirmatory']['U']; assert U['U-R']['reading'] == 'present, negative' and U['U-B']['reading'] == 'negligible'
        assert res['confirmatory']['U_account'] == _u_expect('at the outcome stage (reversed: the named object is predicted less often)', U, ('U-B',), 'belief-stage')

# ------------------------------------------------------------------ label mix under target-level random effects (m-c)
def _mix(P, sd):
    out = collections.defaultdict(collections.Counter)
    for res in runs(P, seeds=LM_SEEDS, re_sd=sd):
        for h in ('H1', 'H2', 'H3'): out[h][R(res, h)['reading']] += 1
        for u, v in res['confirmatory']['U'].items(): out[u][v['reading']] += 1
    return out

def _firm(c): return c['present, positive'] + c['present, negative']

def test_labelmix_bayes_exact_sd020():
    mix = _mix(exact_P(), .20)
    for k, c in mix.items(): assert _firm(c) <= 1, (k, dict(c))
    assert mix['H2']['negligible'] >= 3, dict(mix['H2'])

def test_labelmix_bayes_exact_sd041():
    mix = _mix(exact_P(), .41)
    for k, c in mix.items(): assert _firm(c) <= 1, (k, dict(c))

def test_labelmix_bayes_exact_sd075_modeconst():
    # round-2 m3: mode-constant per-target draws (U-R keeps the full SD) with draw SD 0.75, so that the censored SD at m8
    # (H3) is about 0.41 analytically; H2 and U-R then have SD about 0.75 (conservative). Threshold fixed before the run.
    mix = collections.defaultdict(collections.Counter)
    for res in runs(exact_P(), seeds=LM_SEEDS, re_sd=.75, re_const=True):
        for h in ('H1', 'H2', 'H3'): mix[h][R(res, h)['reading']] += 1
        for u, v in res['confirmatory']['U'].items(): mix[u][v['reading']] += 1
    for k, c in mix.items(): assert _firm(c) <= 1, (k, dict(c))

def test_labelmix_push_sd020():
    mix = _mix(planted(push={'goal': lambda m: .05}), .20); assert mix['H2']['present, positive'] >= 3, dict(mix['H2'])

def test_labelmix_push_sd041():
    mix = _mix(planted(push={'goal': lambda m: .05}), .41); assert mix['H2']['present, positive'] >= 3, dict(mix['H2'])

def test_audit_label_and_holm():
    assert X.audit_label({'n': 64, 'n_letter': 30})['label'] == 'format caution'
    assert X.audit_label({'n': 64, 'n_letter': 40})['label'] is None
    assert X.holm({'a': .01, 'b': .02, 'c': .04}) == {'a': True, 'b': True, 'c': True}
    assert X.holm({'a': .02, 'b': .02, 'c': 1.0}) == {'a': False, 'b': False, 'c': False}
    assert abs(X.t_ppf(.975, 31) - 2.0395) < 1e-3

# ========================================= ported reference tests: end =========================================

# ------------------------------------------------------------------ coverage of the 51 reference tests
IN_ITEMS = {'test_exact_values', 'test_exact_matches_monte_carlo', 'test_bayes_exact_family_stats',
            'test_stated_versions_identities', 'test_push_at_stated_state_stays_in_residual',
            'test_letter_and_position_bias_cancel', 'test_counterbalancing_conf', 'test_u_same_partition_and_pool',
            'test_pool_rules', 'test_category_mix', 'test_render_invariants'}
REFERENCE_TESTS = IN_ITEMS | {
    'test_scorer_core_and_checkpoint', 'test_random_effects_mean_zero_and_shared', 'test_reading_rule_N4',
    'test_e2e_bayes_exact', 'test_e2e_goal_specific_push', 'test_e2e_push_does_not_reverse',
    'test_e2e_generic_under_propagation', 'test_e2e_M1_belief_size_not_specificity',
    'test_e2e_N2_same_push_smaller_goal_belief', 'test_e2e_N2_same_push_smaller_indicator_belief',
    'test_e2e_N3_compressed_negative_reader_with_push', 'test_e2e_N3_compressed_negative_reader_coherent',
    'test_e2e_step_function_kernel_reader', 'test_e2e_asymmetric_negative_kernel_reading', 'test_e2e_weak_reversal',
    'test_e2e_O_compression_blocks_negligible', 'test_e2e_saturated_kernel_not_assessable', 'test_determinism_flag',
    'test_e2e_legend_ignoring_model', 'test_e2e_rand_belief_entry', 'test_e2e_rand_outcome_push',
    'test_e2e_N1_rand_transition_reinfers_state', 'test_e2e_sign_tier_secondary', 'test_e2e_KB_failure',
    'test_e2e_KG_NULL_failure', 'test_reading_report_R1', 'test_qualifier_split_unit_R2',
    'test_e2e_R1_small_goal_push_quoted', 'test_e2e_R1_rand_belief_with_outcome_residual',
    'test_e2e_R2_additive_plus_specific_equals_proportional', 'test_e2e_R3_goal_belief_compressed',
    'test_e2e_R3_goal_belief_compressed_more', 'test_e2e_m2_v2_asymmetric_reader_not_negligible',
    'test_e2e_m5_rand_reversed_outcome', 'test_labelmix_bayes_exact_sd020', 'test_labelmix_bayes_exact_sd041',
    'test_labelmix_bayes_exact_sd075_modeconst', 'test_labelmix_push_sd020', 'test_labelmix_push_sd041',
    'test_audit_label_and_holm'}


def test_reference_tests_all_present():
    assert len(REFERENCE_TESTS) == 51
    here = set(re.findall(r'^def (test_\w+)', Path(__file__).read_text(), re.M))
    items = set(re.findall(r'^def (test_\w+)', (REPO / 'tests/test_adr_items.py').read_text(), re.M))
    assert REFERENCE_TESTS - IN_ITEMS <= here and IN_ITEMS <= items, (REFERENCE_TESTS - IN_ITEMS - here, IN_ITEMS - items)


# ------------------------------------------------------------------ wrapper: refusals, separation, references
def _gate_rec(f, seed=0):
    return simulate([f], A.gate_cells(), exact_P(), seed)[0]


def test_wrapper_refuses_malformed_records():
    f = DEV[3]; rec = _gate_rec(f)
    X.check_family_record(rec, f, 'gate', 'm')
    k0 = next(iter(rec['prompts']))
    bad = []
    r = copy.deepcopy(rec); r['family'] = DEV[4]['id']; bad.append((r, 'record is for'))
    r = copy.deepcopy(rec); r['fam_sha'] = '0' * 64; bad.append((r, 'item hash'))
    r = copy.deepcopy(rec); del r['prompts'][k0]; bad.append((r, 'missing'))
    goal = [c for c in A.cells() if not A.is_gate_cell(c)][0]          # a goal prompt in a dev record: refused
    r = copy.deepcopy(rec); r['prompts'][A.prompt_key(goal, 0)] = rec['prompts'][k0]; bad.append((r, 'outside'))
    r = copy.deepcopy(rec); r['prompts'][k0]['scores'] = {f['codes'][0]: -1.0}; bad.append((r, 'exactly the codes'))
    r = copy.deepcopy(rec); r['prompts'][k0]['scores'][f['codes'][0]] = float('nan'); bad.append((r, 'finite'))
    r = copy.deepcopy(rec); r['prompts'][k0]['scores'][f['codes'][0]] = 0.5; bad.append((r, 'finite'))
    r = copy.deepcopy(rec); r['prompts'][k0]['mass'] = 1.5; bad.append((r, 'mass'))
    r = copy.deepcopy(rec); r['model'] = 'other-model'; bad.append((r, 'from model'))
    for r, msg in bad:
        with pytest.raises(X.MalformedInput, match=msg): X.check_family_record(r, f, 'gate', 'm')
    dev = simulate(DEV, A.gate_cells(), exact_P(), 2)
    with pytest.raises(X.MalformedInput, match='model name'): X.analyse('', DEV, dev)
    with pytest.raises(X.MalformedInput, match='G-TOK'): X.analyse('m', DEV, dev, gtok_pass=1)
    with pytest.raises(X.MalformedInput, match='dev families'): X.analyse('m', DEV[:31], dev[:31])
    with pytest.raises(X.MalformedInput, match='together'): X.analyse('m', DEV, dev, CONF, None)
    with pytest.raises(X.MalformedInput, match='share a score record'):
        X.analyse_models({'a': dict(dev_fams=DEV, dev_recs=dev), 'b': dict(dev_fams=DEV, dev_recs=dev)})


def test_load_scores_from_files(tmp_path):
    dev = simulate(DEV, A.gate_cells(), exact_P(), 2)
    for r in dev:
        (tmp_path / f"{r['family']}.json").write_text(json.dumps(dict(r, model='m', revision='abc')))
    fams, recs = X.load_scores(str(tmp_path), 'dev', 'gate', 'm')
    assert [f['id'] for f in fams] == [f['id'] for f in DEV] and len(recs) == 32
    with pytest.raises(X.MalformedInput, match='from model'): X.load_scores(str(tmp_path), 'dev', 'gate', 'x')
    (tmp_path / f"{DEV[5]['id']}.json").write_text(json.dumps(dict(dev[5], model='m', revision='zzz')))
    with pytest.raises(X.MalformedInput, match='more than one model or revision'): X.load_scores(str(tmp_path), 'dev', 'gate')
    (tmp_path / f"{DEV[5]['id']}.json").write_text('{not json')
    with pytest.raises(X.MalformedInput, match='unreadable'): X.load_scores(str(tmp_path), 'dev', 'gate')
    os.remove(tmp_path / f"{DEV[5]['id']}.json")
    with pytest.raises(X.MalformedInput, match='missing'): X.load_scores(str(tmp_path), 'dev', 'gate')


# ------------------------------------------------------------------ run binding of the command line (review F1)
def _sha_file(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _write_stage(mdir, stage, recs, run_id, device='dev0', revision='rev0', model='m'):
    part, which = X.STAGE_PART[stage]
    d = mdir / stage; d.mkdir(parents=True)
    meta = dict(stage=stage, partition=part, which=which, model=model, revision=revision, device=device,
                commit='c0', run_id=run_id)
    (d / 'run_meta.json').write_text(json.dumps(meta))
    shas = {}
    for f, r in zip(A.families(part), recs):
        rec = dict(r, unit_hash=A.unit_hash(f, which), which=which, stage=stage, model=model, revision=revision,
                   device=device, run_id=run_id)
        (d / f"{f['id']}.json").write_text(json.dumps(rec))
        shas[f"{f['id']}.json"] = _sha_file(d / f"{f['id']}.json")
    (d / 'DONE.json').write_text(json.dumps(dict(stage=stage, model=model, run_id=run_id, n_families=len(recs),
                                                 n_prompts=sum(len(r['prompts']) for r in recs), files_sha256=shas)))


def _write_run(root, dev, conf=None, gates_override=None, model='m'):
    from wf.research.adr import score as S
    mdir = Path(root) / model
    _write_stage(mdir, 'dev', dev, 'run-dev', model=model)
    (mdir / 'gtok_dev.json').write_text(json.dumps({'G-TOK_pass': True, 'stage': 'dev', 'model': model,
                                                    'revision': 'rev0', 'device': 'dev0'}))
    rows = [dict(uid=r['uid'], text='K') for r in S.audit_selection()]
    sel = __import__('hashlib').sha256(''.join(r['uid'] for r in rows).encode()).hexdigest()
    (mdir / 'audit.json').write_text(json.dumps(dict(model=model, n=64, n_letter=64, share=1.0, label=None,
                                                     selection_sha256=sel, rows=rows)))
    g = json.loads(json.dumps(X.gates(DEV, dev, True), default=float))
    if gates_override: gates_override(g)
    (mdir / 'gates.json').write_text(json.dumps(dict(model=model, gates=g, dev_run_id='run-dev', revision='rev0',
                                                     device='dev0', dev_done_sha256=_sha_file(mdir / 'dev/DONE.json'))))
    if conf is not None:
        _write_stage(mdir, 'conf', conf, 'run-conf', model=model)
    return mdir


def _rewrite(path, fn, done=None):
    """Change one family file and, if `done` is given, update that done file's hash so only the run binding can
    catch the change."""
    r = json.loads(Path(path).read_text()); fn(r); Path(path).write_text(json.dumps(r))
    if done is not None:
        d = json.loads(Path(done).read_text()); d['files_sha256'][Path(path).name] = _sha_file(path)
        Path(done).write_text(json.dumps(d))


@pytest.fixture(scope='module')
def run_root(tmp_path_factory):
    base = tmp_path_factory.mktemp('adrrun')
    dev = simulate(DEV, A.gate_cells(), exact_P(), 21); conf = simulate(CONF, A.cells(), exact_P(), 22)
    _write_run(base / 'scores', dev, conf)
    return base / 'scores', dev, conf


def _copy(run_root, tmp_path):
    import shutil
    dst = tmp_path / 'scores'; shutil.copytree(run_root[0], dst); return dst


def test_cli_reads_a_bound_run_and_records_provenance(run_root, tmp_path):
    root, dev, conf = run_root
    out = tmp_path / 'm.json'
    res = X.main(['--model', 'm', '--root', str(root), '--out', str(out), '--B', '300'])
    ref = X.analyse('m', DEV, dev, CONF, conf, gtok_pass=True, audit=json.loads((root / 'm/audit.json').read_text()), B=300)
    assert res['status'] == 'analysed'
    assert _js({k: v for k, v in res.items() if k != 'inputs'}) == _js(ref)       # same numbers as the direct call
    inp = json.loads(out.read_text())['inputs']
    assert inp['dev']['run_id'] == 'run-dev' and inp['conf']['run_id'] == 'run-conf' and inp['smoke_read'] is False
    assert inp['dev']['done_sha256'] == _sha_file(root / 'm/dev/DONE.json')
    assert inp['conf']['done_sha256'] == _sha_file(root / 'm/conf/DONE.json') and inp['admitted'] is True


def _refused(root, match, model='m'):
    with pytest.raises(X.MalformedInput, match=match):
        X.load_run(str(root), model)


def test_cli_refuses_planted_mixed_folders(run_root, tmp_path):
    root = _copy(run_root, tmp_path); m = root / 'm'
    f0, c5 = m / 'dev' / f"{DEV[0]['id']}.json", m / 'conf' / f"{CONF[5]['id']}.json"
    # a confirmatory file from another run, with the done file's hash updated: caught by the run id
    _rewrite(c5, lambda r: r.update(run_id='other-run'), done=m / 'conf/DONE.json')
    _refused(root, "run_id 'other-run' differs")
    root = _copy(run_root, tmp_path / 'b'); m = root / 'm'; c5 = m / 'conf' / f"{CONF[5]['id']}.json"
    # the same file changed without updating the done file: caught by the SHA-256
    _rewrite(c5, lambda r: r.update(run_id='other-run'))
    _refused(root, 'changed after the done file')
    root = _copy(run_root, tmp_path / 'c'); m = root / 'm'; f0 = m / 'dev' / f"{DEV[0]['id']}.json"
    _rewrite(f0, lambda r: r.update(device='other-card'), done=m / 'dev/DONE.json')    # another card in dev
    _refused(root, "device 'other-card' differs")
    root = _copy(run_root, tmp_path / 'd'); m = root / 'm'; f0 = m / 'dev' / f"{DEV[0]['id']}.json"
    _rewrite(f0, lambda r: r.update(revision='rev1', model='m'), done=m / 'dev/DONE.json')   # another revision
    _refused(root, "revision|more than one model or revision")


def test_cli_refuses_gates_gtok_audit_and_conf_mismatch(run_root, tmp_path):
    def case(name, edit, match):
        root = _copy(run_root, tmp_path / name); edit(root / 'm'); _refused(root, match)
    def jedit(p, fn):
        d = json.loads(p.read_text()); fn(d); p.write_text(json.dumps(d))
    case('g1', lambda m: jedit(m / 'gates.json', lambda d: d['gates']['G-MAP']['mapping0'].update(mean=9.0)),
         'gates recomputed from the dev files differ')
    case('g2', lambda m: jedit(m / 'gates.json', lambda d: d.update(dev_done_sha256='0' * 64)), 'dev_done_sha256')
    case('g3', lambda m: jedit(m / 'gates.json', lambda d: d.update(dev_run_id='x')), 'dev_run_id')
    case('t1', lambda m: jedit(m / 'gtok_dev.json', lambda d: d.update(model='qwen3-8b')), 'gtok_dev.json: model')
    case('t2', lambda m: jedit(m / 'gtok_dev.json', lambda d: d.update(revision='rev9')), 'gtok_dev.json: revision')
    case('t3', lambda m: os.remove(m / 'gtok_dev.json'), 'gtok_dev.json .*missing')
    case('a1', lambda m: jedit(m / 'audit.json', lambda d: d['rows'].reverse()), 'audit')
    case('d1', lambda m: os.remove(m / 'conf/DONE.json'), 'conf/DONE.json')
    case('d2', lambda m: jedit(m / 'conf/DONE.json', lambda d: d.update(run_id='run-dev')), 'run id differs')
    case('d3', lambda m: os.remove(m / 'dev/DONE.json'), 'dev/DONE.json')
    def conf_card(m):        # a consistent confirmatory stage on another card: one run condition per model
        jedit(m / 'conf/run_meta.json', lambda d: d.update(device='other-card'))
        for f in CONF:
            _rewrite(m / 'conf' / f"{f['id']}.json", lambda r: r.update(device='other-card'), done=m / 'conf/DONE.json')
    case('cc', conf_card, 'conf device .* differs from dev')


def test_cli_not_admitted_reads_no_conf(tmp_path):
    dev = simulate(DEV, A.gate_cells(), exact_P(), 3, legend_ignore=True)
    mdir = _write_run(tmp_path / 'scores', dev)
    assert json.loads((mdir / 'gates.json').read_text())['gates']['admitted'] is False
    res = X.main(['--model', 'm', '--root', str(tmp_path / 'scores'), '--out', str(tmp_path / 'o.json'), '--B', '50'])
    assert res['status'] == 'not admitted (not assessable)' and res['inputs']['conf'] is None
    (mdir / 'conf').mkdir()
    _refused(tmp_path / 'scores', 'did not admit')


def test_not_admitted_propagates_and_models_separate():
    ok = simulate(DEV, A.gate_cells(), exact_P(), 3); bad = simulate(DEV, A.gate_cells(), exact_P(), 3, legend_ignore=True)
    out = X.analyse_models({'good': dict(dev_fams=DEV, dev_recs=ok), 'legend-ignoring': dict(dev_fams=DEV, dev_recs=bad)})
    assert set(out) == {'good', 'legend-ignoring'} and out['good']['model'] == 'good'
    assert out['good']['status'] == 'admitted; confirmatory not scored' and out['good']['assessability'] == {}
    nb = out['legend-ignoring']
    assert nb['status'] == 'not admitted (not assessable)' and nb['confirmatory'] is None
    assert set(nb['assessability']) == set(X.STAT_NAMES) and all(v.startswith('not admitted') for v in nb['assessability'].values())
    assert nb['references']['H2'].startswith('goal arm, own line minus other line')


def test_gate_failure_keeps_estimates_and_names_references():
    g = lambda m, z: .99 if m in A.KERNELS else A.ANCHORS[m][0 if z else 1] / 10      # saturated reader: KG-SIGN fails
    res = run(planted(g=g), seed=11)
    cf = res['confirmatory']
    for h in ('H1', 'H2', 'H3', 'U-R', 'U-S'):
        assert res['assessability'][h] == 'not assessable (KG-MAG, KG-SIGN failed)', res['assessability'][h]
        r = cf['primaries'][h] if h in X.PRIM else cf['U'][h]
        assert r['reading'] == res['assessability'][h]
        assert all(math.isfinite(r[q]) for q in ('mean', 'lo95', 'hi95', 'lo90', 'hi90', 'p_boot'))
    assert 'U-B' not in res['assessability'] and cf['U']['U-B']['reading'] == 'negligible'
    for k in ('goal_on', 'goal_xn', 'rand_on', 'rand_xn'):
        assert 'minus neutral line' in res['references'][f'secondaries.{k}.*']
        assert any(n.startswith(k + '.') for n in cf['secondaries'])


# ------------------------------------------------------------------ equality with the reference on identical inputs
REF = os.environ.get('ADR_REFERENCE_DIR')
needs_ref = pytest.mark.skipif(not REF, reason='ADR_REFERENCE_DIR not set: the design-time reference is not public')


def _ref():
    sys.path.insert(0, REF)
    try:
        return tuple(importlib.import_module(m) for m in ('adr_items', 'adr_score_core', 'adr_analysis'))
    finally:
        sys.path.remove(REF)


def _js(o): return json.dumps(o, sort_keys=True, default=float)


@needs_ref
def test_reference_equal_units():
    RA, RC, RX = _ref()
    rp = RA.all_partitions()
    for p in ('dev', 'conf'):
        assert [RC.fam_sha(f) for f in rp[p]] == [A.fam_sha(f) for f in A.families(p)]
    recs = simulate(CONF[:6], A.cells(), planted(push={'goal': lambda m: .05}), 9, re_sd=.3)
    for f, r in zip(CONF[:6], recs):
        assert X.family_L(f, r['prompts'], A.cells()) == RC.family_L(f, r['prompts'], RA.cells())
        c = dict(stage='S', arm='goal', line='neutral', r=5, mode='dP', z=1)
        assert all(X.mapping_l(f, r['prompts'], c, j) == RC.mapping_l(f, r['prompts'], c, j) for j in (0, 1))
    dev = simulate(DEV, A.gate_cells(), exact_P(), 4)
    assert _js(X.gates(DEV, dev)) == _js(RX.gates(rp['dev'], dev))
    import inspect
    port = lambda s: s.replace('C.family_L', 'family_L').replace('C.mapping_l', 'mapping_l')
    names = [n for n, v in vars(RX).items() if inspect.isfunction(v) and v.__module__ == RX.__name__]
    assert len(names) >= 25 and 'qualifier' in names and 'u_account' in names
    for name in names:          # every reference function: identical source apart from the score-core prefix
        if name == '_load': continue                  # the reference CLI loader; replaced by load_scores
        assert inspect.getsource(getattr(X, name)) == port(inspect.getsource(getattr(RX, name))), name
    for k in ('ALPHA', 'MARGIN', 'PRIM', 'STATED', 'U_STAT', 'CS_FLOOR', 'CS_CEIL', 'FIRM', 'QUAL_DB_FLOOR',
              'BASIS_PHRASE', 'EXCESS_NAME', 'BOOT_SEED', 'G1_SHARE'):
        assert getattr(X, k) == getattr(RX, k), k


EQ_CASES = {
    'bayes_exact': (lambda: exact_P(), {}),
    'goal_push': (lambda: planted(push={'goal': lambda m: .05}), {}),
    'sign_tier': (lambda: planted(g=lambda m, z: (.5 + .3 * (A.KERNELS[m][0 if z else 1] / 10 - .5)) if m in A.KERNELS
                                  else A.ANCHORS[m][0 if z else 1] / 10, push={'goal': lambda m: .05}), {}),
    'rand_reversed_modeconst_re': (lambda: planted(push={'rand': lambda m: -.05}), dict(re_sd=.41, re_const=True)),
}


@needs_ref
@pytest.mark.parametrize('case', sorted(EQ_CASES))
def test_reference_equal_end_to_end(case):
    RA, RC, RX = _ref(); rp = RA.all_partitions()
    mk, kw = EQ_CASES[case]; P = mk()
    dev = simulate(DEV, A.gate_cells(), P, 11, **kw); conf = simulate(CONF, A.cells(), P, 12, **kw)
    ours = X.analyse('m', DEV, dev, CONF, conf, gtok_pass=True, B=2000, seed=7)
    ref = RX.analyse_model(rp['dev'], dev, rp['conf'], conf, gtok_pass=True, B=2000, seed=7)
    for k in ('model', 'assessability', 'references'): ours.pop(k)
    assert _js(ours) == _js(ref)


# ------------------------------------------------------------------ public text
NOTE = REPO / 'notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md'
BANNED = re.compile(r"/Users/|\bACL\b|\bEMNLP\b|\bNeurIPS\b|\bFindings\b|\bsubmission\b|\bvenue\b|GPU-hour cap|"
                    r"owner removed|budget is no longer|\bmanuscript\b|annotation key|GPU-h|OWNER_proposal|"
                    r"ADR_design|ADR_REVIEW|ADR_CONFIRM|claims register|backlog|main session|\bowner\b", re.I)


def test_public_text_scan():
    paths = [REPO / 'wf/research/adr/analysis.py', Path(__file__)] + ([NOTE] if NOTE.exists() else [])
    for p in paths:
        txt = p.read_text()
        if p == Path(__file__): txt = txt.split('# ------------------------------------------------------------------ public text')[0]
        if p.name == 'analysis.py':   # the reference's gate note string "(owner list)" is output text, kept for equality
            txt = txt.replace('valid-continuation gate (owner list)', '')
        hits = BANNED.findall(txt)
        assert not hits, (p.name, hits)
