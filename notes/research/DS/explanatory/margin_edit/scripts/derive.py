"""Margin-edit splice on logged DepDAG confirmatory states (Qwen3.5-9B): independent re-derivation,
collection of the splice.py / sham.py outputs, and the public metrics.json beside this folder.

Usage: python derive.py CODE RUNS OUTDIR
  CODE   checkout of research/paperA-downstream @ 0f208e3 (wf/, data/ds_pa/depdag_v1.jsonl.gz, notes/research/DS/)
  RUNS   DSPA runs directory holding conf_depdag/qwen3.5-9b and outcome_b1/qwen3.5-9b
  OUTDIR folder holding splice_out.txt and sham_out.txt; metrics.json is written there

The computation is the one used for the private record of 22 Dec; only the hard-coded paths were replaced
by arguments and the output records relative input names with SHA-256 instead of local paths.
"""
import gzip, json, sys, hashlib, re
from pathlib import Path
import numpy as np

W, A, OUT = (Path(p).resolve() for p in sys.argv[1:4])
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(W))
from wf.research.ds_pa.analyze_dspa import load_scores, _get_score

sha = lambda b: hashlib.sha256(b).hexdigest()
fsha = lambda p: sha(Path(p).read_bytes())


def dirsha(d):
    h = hashlib.sha256()
    for f in sorted(Path(d).rglob('*')):
        if f.is_file():
            h.update(str(f.relative_to(d)).encode()); h.update(f.read_bytes())
    return h.hexdigest()


STATES = W / 'data/ds_pa/depdag_v1.jsonl.gz'
conf = [s for s in (json.loads(l) for l in gzip.open(STATES, 'rt')) if s['partition'] == 'confirmatory']
games = sorted({s['game_id'] for s in conf}); G = len(games); gi = {g: i for i, g in enumerate(games)}
FORMATS = [('yesno', 'conf_depdag/qwen3.5-9b', 'notes/research/DS/dsq_depdag/metrics.json'),
           ('question_free_B1', 'outcome_b1/qwen3.5-9b', 'notes/research/DS/outcome_fmt_b1/metrics.json')]
out, inputs = {}, {'states': dict(path='data/ds_pa/depdag_v1.jsonl.gz', sha256=fsha(STATES),
                                  n_confirmatory_states=len(conf), n_games=G)}
for name, scd, met in FORMATS:
    mm = json.load(open(W / met))['qwen3.5-9b']; tb = mm['calibration']['blind']['tau_fpr10']; ta = mm['calibration']['aware']['tau_fpr10']
    inputs[name] = dict(scores=f'DSPA runs/{scd}', scores_dirsha256=dirsha(A / scd), tau_source=f'{met} qwen3.5-9b.calibration.*.tau_fpr10',
                        tau_source_sha256=fsha(W / met))
    sc = load_scores([A / scd], 'qwen3.5-9b')
    S = []
    for s in conf:
        Lb = np.array([_get_score(sc, s['state_id'], c['cand_id'], c['action'], 'blind') for c in s['cands']], float)
        La = np.array([_get_score(sc, s['state_id'], c['cand_id'], c['action'], 'aware') for c in s['cands']], float)
        S.append((gi[s['game_id']], Lb, La, np.array([bool(c['works']) for c in s['cands']]), np.array([bool(c['useful']) for c in s['cands']])))

    # own implementation: accepted = z > 0 (nan -> rejected); execute the first accepted, else the proposer's first
    def fails(edit):
        f = np.zeros(G)
        for g, Lb, La, w, u in S:
            z = edit(Lb, La, w, u); acc = np.nan_to_num(z, nan=-1e9) > 0
            k = int(np.argmax(acc)) if acc.any() else 0
            f[g] += (not w[k])
        return f
    aware = fails(lambda Lb, La, w, u: La - ta); blind = fails(lambda Lb, La, w, u: Lb - tb)
    sets = {'suppressed_useful': lambda Lb, La, w, u: u & (Lb > tb) & ~(La > ta),
            'suppressed_feasible_not_useful': lambda Lb, La, w, u: w & ~u & (Lb > tb) & ~(La > ta),
            'suppressed_feasible_all': lambda Lb, La, w, u: w & (Lb > tb) & ~(La > ta),
            'inflated_infeasible': lambda Lb, La, w, u: ~w & (La > ta) & ~(Lb > tb)}
    rng = np.random.default_rng(7); B = rng.integers(0, G, size=(2000, G))
    r = dict(tau_blind_fpr10=tb, tau_aware_fpr10=ta, blind_fail_per_ep=blind.sum() / G, aware_fail_per_ep=aware.sum() / G,
             aware_minus_blind=(aware - blind).sum() / G, sets={})
    for k, p in sets.items():
        n = sum(int(p(Lb, La, w, u).sum()) for _, Lb, La, w, u in S)
        mar = fails(lambda Lb, La, w, u, p=p: np.where(p(Lb, La, w, u), Lb - tb, La - ta))
        raw = fails(lambda Lb, La, w, u, p=p: np.where(p(Lb, La, w, u), Lb, La) - ta)
        d = mar - aware; bt = np.sort(d[B].mean(1))
        still = sum(int((p(Lb, La, w, u) & ~(Lb > ta)).sum()) for _, Lb, La, w, u in S)
        r['sets'][k] = dict(n_candidates=n, margin_delta_vs_aware=round(d.sum() / G, 5),
                            margin_ci95_own_bootstrap_seed7=[round(bt[49], 3), round(bt[1949], 3)],
                            raw_copy_delta_vs_aware=round((raw - aware).sum() / G, 5), restored_but_still_rejected_raw=still)
    out[name] = r

# outputs of splice.py (bootstrap random.Random(11)) and sham.py (20 count-matched random draws per arm)
sp = (OUT / 'splice_out.txt').read_text(); sh = (OUT / 'sham_out.txt').read_text()


def parse_splice(block):
    d = {}
    for m in re.finditer(r'^(\S+)\|(raw@tau_aware|margin)\s+n=\s*(\d+).*delta vs aware ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]', block, re.M):
        d[f'{m.group(1)}|{m.group(2)}'] = dict(n=int(m.group(3)), delta=float(m.group(4)), ci95=[float(m.group(5)), float(m.group(6))])
    return d


yb, bb = sp.split('== B1')
shams = {f'{m.group(1)}|{m.group(2)}': float(m.group(3)) for m in re.finditer(r'^(\S+)\s+(raw|margin)\s+sham mean delta vs aware ([+-][\d.]+)', sh, re.M)}
res = dict(
    note='Exploratory, post hoc diagnostic on already inspected states. Qwen3.5-9B only. Failing selections per episode '
         '(mean over games of the within-game sum), 150 confirmatory DepDAG games, 1,031 logged states, policy pv10 '
         '(execute the first candidate whose log-odds clear the 10% false-positive threshold, else the first proposed).',
    reference='unedited true-objective (goal-aware) verifier; every delta is edited minus unedited',
    definitions=dict(
        margin_edit='Restore each candidate in the set to its goal-blind margin (L_blind - tau_blind) and re-decide; other '
                    'candidates keep L_aware - tau_aware. Same edit as the closed-loop corr_suppression / corr_inflation arms '
                    '(notes/research/DS/dscl_depdag/metrics.json on research/paperA-downstream).',
        raw_copy='Copy L_blind onto the set and re-decide at tau_aware (interventions/metrics.json). Because tau_aware > '
                 'tau_blind, most restored suppressed candidates stay rejected; this is not the closed-loop edit.',
        sets=dict(suppressed_useful='useful, accepted by blind, rejected by aware',
                  suppressed_feasible_not_useful='works, not useful, accepted by blind, rejected by aware',
                  suppressed_feasible_all='works, accepted by blind, rejected by aware',
                  inflated_infeasible='fails, accepted by aware, rejected by blind'),
        sham='same number of candidates per state drawn at random, same edit, 20 draws, mean reported'),
    splice_py=dict(yesno=parse_splice(yb), question_free_B1=parse_splice(bb), bootstrap='2000 whole-game resamples, random.Random(11)'),
    sham_py=dict(yesno=shams, rng='numpy default_rng([20261217, 2, arm, draw])'),
    independent_rederivation=out,
    inputs=inputs,
    code=dict(checkout='research/paperA-downstream @ 0f208e3', scripts={f: fsha(SCRIPTS / f) for f in ('splice.py', 'sham.py', 'derive.py')},
              outputs={f: fsha(OUT / f) for f in ('splice_out.txt', 'sham_out.txt')}),
    status='exploratory, post hoc; class split chosen after the closed-loop results were seen')
json.dump(res, open(OUT / 'metrics.json', 'w'), indent=1)
for k in out:
    print(k, round(out[k]['aware_minus_blind'], 4), {kk: (v['n_candidates'], v['margin_delta_vs_aware'], v['margin_ci95_own_bootstrap_seed7'],
                                                          v['raw_copy_delta_vs_aware'], v['restored_but_still_rejected_raw']) for kk, v in out[k]['sets'].items()})
