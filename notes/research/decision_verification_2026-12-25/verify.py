"""Recompute the numerical release without writing to the reference tables."""
import argparse
import contextlib
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def replay():
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'verify.py'
        shutil.copyfile(ROOT / 'bound/verify.py', script)
        subprocess.run([sys.executable, '-B', str(script), str(ROOT)], check=True)
        for name in ('bounds.csv', 'omissions.csv'):
            if (Path(tmp) / name).read_bytes() != (ROOT / 'bound' / name).read_bytes():
                raise ValueError(f'Changed numerical results in {name}')
        with (Path(tmp) / 'bounds.csv').open() as f:
            bounds = list(csv.DictReader(f))
    movement = runpy.run_path(str(ROOT / 'direction.py'))['movement']
    chain = runpy.run_path(str(ROOT / 'check_paths.py'))['main'](ROOT)
    paths = runpy.run_path(str(ROOT / 'paths.py'))
    with contextlib.redirect_stdout(io.StringIO()):
        results = runpy.run_path(str(ROOT / 'crafting/reproduce.py'))['estimates_by_model']
    for model, costs in chain['mean_cost'].items():
        for ref, stat in [('omit', 'diagonal'), ('neutral', 'shown_neutral')]:
            total = paths['accounting'][model][ref]['spent']
            assert abs(costs['shown'] - costs[ref] - total / 180) < 1e-12
            assert abs(results[model]['statistics'][stat][0] - total / 180) < 1e-12
    changes = runpy.run_path(str(ROOT / 'orders/recover.py'))['counts']
    return dict(house=dict(movement=movement, decision_rows=bounds),
                crafting=dict(chains=chain, paired_results=results,
                              failed_actions=paths['accounting'],
                              qwen35_minus_qwen3_display_vs_omission=paths['contrast'],
                              qwen35_first_fallback_changes=dict(changes)))


def main():
    if not __debug__:
        raise RuntimeError('Assertions are required. Run without -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write generated metrics to a new file')
    args = parser.parse_args()
    if args.output is None:
        for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Checksum mismatch for {name}')
    metrics = replay()
    if args.output is not None:
        with args.output.open('x') as out:
            json.dump(metrics, out, indent=2, sort_keys=True, allow_nan=False)
            out.write('\n')
    elif metrics != json.loads((ROOT / 'metrics.json').read_text()):
        raise ValueError('Recomputed metrics differ from metrics.json')
    else:
        print('Checksums, both decision tables and all metrics match.')


if __name__ == '__main__':
    main()
