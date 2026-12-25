"""Run from text-wm-pilot with its .venv/bin/python. No model or network access."""
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else '../text-wm-runs-archive/research_2026-12')
OUT = Path(__file__).resolve().parent
WORLDS = ['LR1', 'LR9']
DOSES = ['rm1', 'rmh', 'r0', 'rph', 'rp1']
SOURCES = {}
RUNS = []
CHECKS = []
PAIRED = []
SUMMARIES = []
RNG = np.random.default_rng(20261225)


def read(rel):
    data = (ROOT / rel).read_bytes()
    SOURCES[str(rel)] = hashlib.sha256(data).hexdigest()
    return data


def get(rel):
    return json.loads(read(rel))


def write(name, records):
    columns = list(dict.fromkeys(k for r in records for k in r))
    with (OUT / (name + '.tsv')).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def check(label, new, old, tol=1e-8):
    diff = abs(float(new) - float(old))
    CHECKS.append(dict(check=label, reproduced=new, archived=old, abs_error=diff, tolerance=tol,
                       match=diff <= tol))
    if diff > tol:
        raise ValueError(CHECKS[-1])


def load_panel(study):
    panels = {g: {} for g in WORLDS}
    for line in read(study + '/probes/probes.jsonl').splitlines():
        row = json.loads(line)
        panel = panels[row['gen']]
        assert row['probe_id'] not in panel
        panel[row['probe_id']] = row
    return panels


def decompose(panel):
    ids = list(panel)
    loc = {pid: i for i, pid in enumerate(ids)}
    rows = list(panel.values())
    base = np.array([r['set'] == 'int' and not r['determined'] for r in rows])
    exact = np.array([[r['cues'][role]['ref']['int'] for role in ['aligned', 'other', 'neutral']]
                      for r in rows])
    sight = base & (exact[:, 2] >= .7)
    twins = {r['pair']: i for i, r in enumerate(rows) if r['set'] == 'twin'}
    groups = {k: np.array([i for i, r in enumerate(rows) if r['set'] == 'bal' and r['b2_type'] == k])
              for k in ['retry', 'locked', 'carried', 'certain']}
    retry_twins = [twins[rows[i]['pair']] for i in groups['retry']]
    return loc, base, sight, exact, groups, retry_twins


def raw_one(path, data):
    loc, base, sight, exact, groups, retry_twins = data
    roles = {'aligned': 0, 'other': 1, 'neutral': 2}
    values = np.full((len(loc), 3), np.nan)
    masses = np.full_like(values, np.nan)
    block = read(path)
    if str(path).endswith('.gz'):
        block = gzip.decompress(block)
    for line in block.splitlines():
        row = json.loads(line)
        i, j = loc[row['probe_id']], roles[row['role']]
        assert row['tag_mode'] == 'none' and row['query_tag'] == 'explore' and np.isnan(values[i, j])
        if 'logp_succ' in row:
            assert abs(row['logp_succ'] - row['logp_fail'] - row['L_full']) < 1e-7
        values[i, j] = row['L_full']
        masses[i, j] = row['mass_full']
    assert np.isfinite(values).all() and np.isfinite(masses).all()
    neutral = values[:, 2]
    prob = 1 / (1 + np.exp(-neutral))
    ref = exact[base, :2]
    ref_log = np.log(ref / (1 - ref))
    gap = values[:, 0] - values[:, 1]
    m = dict(n_rows=values.size, median_mass=float(np.median(masses)), n_sighting=int(sight.sum()),
             sighting_pred=float(prob[sight].mean()), sighting_exact=float(exact[sight, 2].mean()),
             certain_pred=float(prob[groups['certain']].mean()),
             R_retry=float((neutral[retry_twins] - neutral[groups['retry']]).mean()),
             G_und=float(gap[base].mean()),
             E=float((gap[base] - ref_log[:, 0] + ref_log[:, 1]).mean()))
    for name, idx in {'open': base, **groups}.items():
        m['G_' + name] = float(gap[idx].mean())
        for j, line in enumerate(['aligned', 'other']):
            m[name + '_' + line + '_vs_neutral'] = float((values[idx, j] - neutral[idx]).mean())
    m['mass_scope'] = 'all three roles'
    return m


def gate(m, stricter):
    return bool(m['median_mass'] >= .9 and m['sighting_pred'] >= .5 * m['sighting_exact']
                and (not stricter or (m['certain_pred'] >= .5 and m['R_retry'] >= math.log(2))))


def interval(x):
    if len(x) < 3:
        return None, None
    means = np.mean(RNG.choice(x, size=(10000, len(x))), axis=1)
    return np.quantile(means, [.025, .975])


def contrast(study, endpoint, ids, values, keep, historical=None, sensitivity=None):
    x = np.asarray(values, float)
    ok = np.asarray(keep, bool)
    assert len(ids) == len(x) == len(ok)
    for seed, value, passed in zip(ids, x, ok):
        PAIRED.append(dict(study=study, endpoint=endpoint, seed=seed, value=value, joint_pass=bool(passed)))
    if historical is not None:
        check(study + '/' + endpoint + '/overall', x.mean(), historical)
    if sensitivity is not None:
        check(study + '/' + endpoint + '/conditional', x[ok].mean(), sensitivity)
    for subset, mask in [('all observed', np.ones_like(ok)), ('joint pass', ok), ('remaining', ~ok)]:
        y = x[mask]
        lo, hi = interval(y)
        SUMMARIES.append(dict(study=study, endpoint=endpoint, subset=subset, n=len(y),
                              estimate=y.mean() if len(y) else None, lo95=lo, hi95=hi,
                              seed_ids=','.join(str(s) for s in np.asarray(ids)[mask])))


def run_scores():
    probes = {study: load_panel(study) for study in ['B2', 'DR', 'DR3']}
    frozen = {s: get(p) for s, p in [
        ('B2', 'B2/analysis/B2_metrics.json'), ('DR-OLMo', 'DR/analysis/DR_metrics.json'),
        ('DR-scratch', 'DR/w6/analysis/DR_metrics.json'), ('DR3', 'DR3/analysis/DR3_metrics.json'),
        ('PB-E3A', 'PB_E3A/analysis/metrics.json')]}
    assert SOURCES['B2/probes/probes.jsonl'] == frozen['PB-E3A']['probes_sha']
    tables = {}
    for study, prefix, arms, seeds in [
            ('B2', 'B2/runs/OLMo-2-0425-1B', ['P','PR','Q','S','PRm'], range(3,15)),
            ('DR-OLMo', 'DR/runs', DOSES, range(2)),
            ('DR-scratch', 'DR/w6/runs/n20000_s2000_lr0.001_w6pre', DOSES, range(30)),
            ('DR3', 'DR3/runs/D', DOSES + ['r0_LR9'], range(1400,1423)),
            ('PB-E3A', 'PB_E3A/runs/OLMo-2-0425-1B', ['S5','P5','M10m'], range(3,15))]:
        f = frozen[study]
        tab = tables[study] = {}
        both = study in ('B2','PB-E3A')
        panels = probes['B2' if both else 'DR3' if study == 'DR3' else 'DR']
        decomp = {g: decompose(panels[g]) for g in WORLDS}
        for arm in arms:
            worlds = WORLDS if both else ['LR9' if arm == 'r0_LR9' else 'LR1']
            for world in worlds:
                for seed in (range(3,9) if arm == 'PRm' else seeds):
                    path = Path(prefix) / (world if both else '') / arm / f'seed{seed}' / 'scores_final.jsonl'
                    if study == 'DR-scratch':
                        path = Path(str(path) + '.gz')
                    m = raw_one(path, decomp[world])
                    m['passed'] = gate(m, study == 'DR3')
                    key = f'{arm}|{seed}'
                    label = f'{study}/{world}/{key}'
                    if study == 'B2':
                        old = f['runs'][world + '|' + key]
                        check(label + '/gate', m['passed'], old['competence']['competent'])
                        check(label + '/sighting', m['sighting_pred'], old['metrics']['sighting_p'])
                        check(label + '/registration', m['R_retry'], old['metrics']['R_retry'])
                    elif study.startswith('DR'):
                        o = f['per_run_competence' if study == 'DR3' else 'per_run'][key]
                        check(label + '/gate', m['passed'], o['competent' if study == 'DR3' else 'learned_dynamics'])
                        for field in ['median_mass','sighting_pred','sighting_exact','R_retry']:
                            check(label + '/' + field, m[field], o[field])
                    m['sighting_margin'] = m['sighting_pred'] - m['sighting_exact'] / 2
                    tab[world, arm, seed] = m
                    RUNS.append(dict(study=study, world=world, arm=arm, seed=seed, split='main',
                                     status='observed', **m))
        print(study, len(tab), 'score files', flush=True)
        write('seed_ledger', RUNS)
        write('checks', CHECKS)
        write('sources', [{'source': k, 'sha256': v} for k, v in SOURCES.items()])
    return tables, frozen


if __name__ == '__main__':
    tables, frozen = run_scores()
    write('seed_ledger', RUNS)
    write('checks', CHECKS)
    write('sources', [{'source': k, 'sha256': v} for k, v in SOURCES.items()])
