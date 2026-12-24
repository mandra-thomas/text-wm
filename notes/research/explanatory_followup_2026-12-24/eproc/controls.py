"""Deterministic software checks. All score outputs are programmed, never native results."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import scipy
import diagnostics as d
from wf.evidence_processing import stimuli
from wf.evidence_processing.analysis import A


def plant(fs, kind):
    arr = {p: np.zeros((len(fs), 5, 3, 6, 3)) for p in d.PRIORS}
    for pi, p in enumerate(d.PRIORS):
        b = pi-2
        for k in d.LEVELS:
            for g in (0, 1, 2):
                shift = (1., -1., 0.)[g]
                score = (b+k)*A
                if kind == 'bias':
                    score += shift*1.2
                elif kind == 'response':
                    score = A*(b+(2., -.5, 1.)[g]*k)+shift*.23
                elif kind == 'bent':
                    score += shift*(.23+3.*(abs(k) == 1))
                elif kind in ('common', 'misencoded'):
                    z = (b if kind == 'common' else 2*b)+k+shift
                    score = z+.0625*z**3
                elif kind == 'mixed':
                    shared = np.where(np.arange(len(fs)) % 2, 1., -1.)
                    z = b+k*shared+shift*shared*3
                    score = np.exp(z*.45)[:, None, None]
                elif kind != 'oracle':
                    raise ValueError(kind)
                arr[p][:, :, g, k+3, :] = score
        arr[p][:, :, :, 0] = arr[p][:, :, :, 3]
    return arr


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def run():
    dev = d.families('dev')
    test = d.families('confirm', 240)
    repo = Path(stimuli.__file__).resolve().parents[2]
    paths = ['wf/evidence_processing/'+k+'.py' for k in ('analysis', 'extensions', 'stimuli', 'report')]
    paths.append('notes/research/evidence_processing_2026-12-23/DESIGN.md')
    out = {'label': 'programmed validation only, NO native predictions or findings',
           'versions': dict(numpy=np.__version__, scipy=scipy.__version__),
           'source_sha256': {path: digest(repo/path) for path in paths},
           'protocol_sha256': digest(Path(__file__).with_name('PROTOCOL.md')),
           'exact_path_pairs': len(d.PATHS), 'development_dyads': d.matching(dev),
           'generated_confirmation_dyads_only': {n: len(d.matching(d.families('confirm', n)))
                                                   for n in (120, 240, 480)}, 'plants': {}}
    for kind in ('oracle', 'bias', 'common', 'misencoded', 'response', 'bent', 'mixed'):
        train, evaluation = plant(dev, kind), plant(test, kind)
        fit = d.Forecast(train, 2)
        check = d.constraints(train)
        paths = d.equivalent(evaluation, 2, fit, train)
        rank = d.ranking(evaluation, test, 2, fit, train)
        key = 'A/(25, 1)/(50, 0)'
        cell = rank['cells']['1/-1/right']
        out['plants'][kind] = {
            'mean_abs_delta_across_paths_and_tasks': np.mean([z['absolute']['mean'] for z in paths.values()]),
            'example_same_posterior': {k: v for k, v in paths[key].items() if k != 'item_delta'},
            'strict_infeasible': check['0.0']['combined']['infeasible'],
            'separated_infeasible': check[str(d.MARGIN)]['combined']['infeasible'],
            'positive_report_opposition': check['0.0']['AB/1']['combined'],
            'ranking': rank['overall'], 'full_forecast': rank['full_forecast'],
            'supported_rank_cells': sum(z['forecast']['matched'] is not None for z in rank['cells'].values()),
            'supported_equivalent_cells': sum(z['forecast']['matched'] is not None for z in paths.values()),
            'example_rank': {k: v for k, v in cell.items() if k != 'forecast'},
            'example_rank_support': cell['forecast']['nonlinear_support'],
            'example_matched_forecast': cell['forecast']['matched']}
    return out


if __name__ == '__main__':
    Path('metrics.json').write_text(json.dumps(run(), indent=2, allow_nan=False, default=d.encode)+'\n')
