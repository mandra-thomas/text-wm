"""Apply common measurements to the already-open, hash-pinned crafting games."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
from math import fsum
from copy import deepcopy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'notes/research/structural_measurement_2026-12-23'))
from ranking_loader import MODELS, LINES, prepare, read_scores, events
from wf.conditional_measurement import Candidate, Menu, analyze, bootstrap, common_support

HISTORY = {
    'mistral-7b-v0.3': {'aware': (69, 40), 'swapped': (95, 38)},
    'qwen3-8b': {'aware': (84, 29), 'swapped': (120, 20)},
    'qwen3.5-9b': {'aware': (56, 27), 'swapped': (70, 14)},
    'gemma4-31b-it': {'aware': (8, 20), 'swapped': (25, 5)},
}


def sufficient(report):
    """Per-game sums/counts; no prompts or candidate-level scores are exported."""
    def totals(rows):
        keys = sorted({k for r in rows for k,v in r.items()
                       if isinstance(v,(int,float,bool))})
        return {key:dict(sum=fsum(float(r[key]) for r in rows if r.get(key) is not None),
                         n=sum(r.get(key) is not None for r in rows)) for key in keys}
    result={}
    for family in sorted({r['family'] for r in report['items']}):
        items=[r for r in report['items'] if r['family']==family]
        derived=[dict(r,absolute_delta=abs(r['delta']),positive_delta=max(r['delta'],0.),
                      negative_delta=min(r['delta'],0.),
                      absolute_margin_ratio=None if r['margin_ratio'] is None else abs(r['margin_ratio']))
                 for r in items]
        rows=[r for r in report['menus'] if r['family']==family]
        result[family]=dict(items=totals(derived),
            success=totals([r for r in derived if r['feasible'] is True]),
            failure=totals([r for r in derived if r['feasible'] is False]),
            pairs=totals([r for r in report['pairs'] if r['family']==family]),
            menus={arm:totals([r[arm] for r in rows])
                   for arm in ('reference','scores_only','cutoff_only','joint')})
    return result


def margin_diagnostics(report, cutoff):
    distances=np.asarray([abs(r['reference']-cutoff) for r in report['items']])
    positive=distances>0
    close=positive & (distances<=1/64)
    retained=[r for r,d in zip(report['items'],distances) if d>1/64]
    quantiles={str(q):float(np.quantile(distances,q)) for q in (0,.01,.05,.5,.95,1)}
    return dict(denominator='absolute neutral score minus fixed neutral cutoff',
        quantiles=quantiles,total=len(distances),exact_ties=int((~positive).sum()),
        nonzero_at_most_one_grid=int(close.sum()),grid_nats=1/64,
        original_mean_absolute_ratio=report['summary']['margin_ratio']['absolute'],
        retained_after_grid_exclusion=len(retained),
        mean_absolute_ratio_after_grid_exclusion=fsum(abs(r['margin_ratio']) for r in retained)/len(retained),
        scope='Descriptive recorded-grid sensitivity, not an error bound or new exclusion for primary results.')


def build(repo, dspa, excluded):
    manifest, source, allowed = prepare(repo, dspa, excluded)
    historical_inference={key:manifest.pop(key) for key in ('seed','draws','resampling','slots','adjusted_normal_critical')}
    cells, reports = {}, {line: [] for line in LINES}
    for model in MODELS:
        scores = read_scores(allowed[model], source.works.shape)
        cutoff = manifest['models'][model]['tau_fpr10']['neutral']
        cells[model] = {}
        for line in LINES:
            old = events(source.works, scores['neutral'], scores[line], cutoff, cutoff)
            counts = (int(old['harm'].sum()), int(old['rescue'].sum()))
            if counts != HISTORY[model][line]:
                raise ValueError('Historical ordered-selection counts changed')
            menus = [Menu(str(source.games[i]), str(i), tuple(
                Candidate(str(j), 'craft', float(scores['neutral'][i,j]), float(scores[line][i,j]),
                          bool(source.works[i,j]), float(source.regrets[i,j]))
                for j in range(5)), cutoff, optimal_cost=0.) for i in range(len(source.games))]
            report = analyze(menus, model=model, instrument='depdag', reference='neutral',
                             context=line, split='exploration', policy='first_above', weighting='pooled')
            decisions = report['summary']['decisions']['joint']
            if any(round(decisions[k]*len(menus)) != count for k,count in
                   zip(('corruption','correction'),counts)):
                raise ValueError('Common API disagrees with historical chooser')
            equal_game = analyze(menus, model=model, instrument='depdag', reference='neutral',
                                 context=line, split='exploration', policy='first_above', weighting='family')
            cells[model][line] = dict(provenance=report['provenance'], summary=report['summary'],
                intervals=bootstrap(report), equal_game_summary=equal_game['summary'],
                historical_counts=dict(corruption=counts[0], correction=counts[1]),
                per_game_sufficient=sufficient(report), margin_denominators=margin_diagnostics(report,cutoff))
            reports[line].append(report)
    near_excluded=deepcopy(reports)
    for values in near_excluded.values():
        for report in values:
            cutoff=manifest['models'][report['provenance']['model']]['tau_fpr10']['neutral']
            for row in report['items']:
                if abs(row['reference']-cutoff)<=1/64: row['margin_ratio']=None
    return dict(synthetic=False, historical_source_inference=historical_inference,
                inference=dict(seed=2026122401,draws=4000,method='paired game multinomial percentile',
                               family_order='lexicographic string game IDs',coverage='nominal pointwise95%, no simultaneous decision'), status='exploratory reanalysis of previously opened data',
                manifest=manifest, models=cells,
                margin_common_support={line:common_support(values,'margin_ratio')
                                       for line,values in reports.items()},
                margin_common_support_excluding_one_grid={line:common_support(values,'margin_ratio') for line,values in near_excluded.items()},
                unavailable={'calibration':'No independent neutral calibration scores loaded.',
                             'equivalent_evidence':'No qualified neutral evidence curve loaded.'})


def render(data):
    lines=['# Common measurement on the opened crafting population','',
        'This is an exploratory reanalysis of 81 previously opened games, 552 fixed menus and five proposals per menu. '
        'The reference is the neutral exploration task. The true-task and alternative-task contrasts remain separate. '
        'The actual policy selects the first score strictly above the fixed neutral cutoff and falls back to the first proposal. '
        'The interval resamples whole games and is a nominal, pointwise 95% percentile interval; it is not a new hypothesis verdict.','',
        'Score movement is in nats. Corruption means a previously working selected action becomes a failing one; correction is the reverse. '
        'These counts are distinct from candidate accept/reject errors and pairwise rank changes, both retained in the metrics. '
        'Regret change is contextual minus neutral one-step regret, using exact cost-to-go and cost minimization. '
        'It is not a measured episode-cost effect.','',
        '| Model | Task | Signed shift | Absolute shift | Cancellation | Selection corrupt / correct | Regret change [95% interval] |',
        '|---|---|---:|---:|---:|---:|---:|']
    for model,cells in data['models'].items():
        for line,c in cells.items():
            d=c['summary']['delta']; count=c['historical_counts']; ci=c['intervals']['metrics']['cost_change']
            def fmt(v): return 'unresolved' if v is None else f'{v:.4f}'
            lines.append(f"| {model} | {'True task' if line=='aware' else 'Alternative task'} | {fmt(d['signed'])} | {fmt(d['absolute'])} | {fmt(d['cancellation'])} | {count['corruption']} / {count['correction']} | {fmt(ci['estimate'])} [{fmt(ci['lower'])}, {fmt(ci['upper'])}] |")
    lines += ['', 'All 16 historical corruption/correction counts must reproduce exactly before the adapter writes results. '
              'Equal-game weighting, outcome-conditioned movement, pairwise ranking summaries, cutoff-only controls, exposure and scale-support diagnostics '
              'are retained in metrics.json. No model is pooled with another. The archive scores are rounded to a one-sixty-fourth-nat grid; '
              'that grid is not an estimate of numerical error. Independent calibration and equivalent-evidence results are unavailable. '
              'Margin and separation scaling are descriptive, population-dependent diagnostics, not validated cross-model susceptibility rankings.', '']
    lines += ['## Sensitivity of neutral-margin normalization','',
        'Dividing by a small margin can magnify rounding-sensitive differences. The table excludes nonzero margins at most one recorded grid step solely as a diagnostic. It does not change the primary estimates above. Metrics include denominator quantiles, exact ties and cross-model common-support comparisons before and after this restriction. These ratios must not be used as calibrated susceptibility rankings.','',
        '| Model | Task | Exact ties | Nonzero within one grid step | Original absolute ratio | After grid exclusion |',
        '|---|---|---:|---:|---:|---:|']
    for model,cells in data['models'].items():
        for line,c in cells.items():
            d=c['margin_denominators']
            lines.append(f"| {model} | {line} | {d['exact_ties']} | {d['nonzero_at_most_one_grid']} | {d['original_mean_absolute_ratio']:.4f} | {d['mean_absolute_ratio_after_grid_exclusion']:.4f} |")
    lines += ['', 'Per-game sums and valid counts support independent interval reconstruction. Bootstrap game labels are sorted as strings; the old numeric-order seed and simultaneous interval metadata are preserved only under historical_source_inference, not used for these intervals. The complete historical pair transition tables remain in the structural-measurement bundle.', '']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=ROOT)
    p.add_argument('--dspa',type=Path,required=True)
    p.add_argument('--excluded',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    data=build(a.repo,a.dspa,a.excluded)
    data['code_sha256']={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in
                        (Path(__file__),ROOT/'wf/conditional_measurement.py')}
    report=render(data)
    a.out.mkdir(parents=True)
    (a.out/'metrics.json').write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')
    (a.out/'report.md').write_text(report)
    (a.out/'SHA256SUMS').write_text(''.join(sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n'
                                         for p in sorted(a.out.iterdir()) if p.is_file()))


if __name__=='__main__': main()
