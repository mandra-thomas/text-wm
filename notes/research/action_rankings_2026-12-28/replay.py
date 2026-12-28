"""Reproduce fixed-request action rankings from counts within anonymous families."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ('gemma', 'qwen')
SCORES = ('success', 'inverted_failure', 'paired')
SOURCES = ('logprobs', 'logits')


def summarize(rows):
    groups = {}
    for row in rows:
        key = row['model'], row['source'], row['score'], int(row['present_percent'])
        i = int(row['family'])
        correct, tied = int(row['correct']), int(row['ties'])
        if not (0 <= correct <= 2 and 0 <= tied <= 2-correct):
            raise ValueError('Each family has two requests')
        group = groups.setdefault(key, {})
        if i in group:
            raise ValueError('Duplicate family')
        group[i] = (correct, tied)
    draws = np.random.default_rng(2612261).integers(0, 32, (10000, 32))
    metrics = {}
    for model in MODELS:
        metrics[model] = {}
        for source in SOURCES:
            metrics[model][source] = {}
            for score in SCORES:
                result = {}
                for rate, rule in [(90, 'favorable'), (10, 'reversed')]:
                    g = groups.pop((model, source, score, rate))
                    if set(g) != set(range(32)):
                        raise ValueError('Incomplete family set')
                    wins, ties = np.array([g[i] for i in range(32)]).T
                    sample = wins[draws].sum(axis=1) / 64
                    result[rule] = dict(correct=int(wins.sum()), ties=int(ties.sum()),
                                        total=64, accuracy=float(wins.mean()/2),
                                        ci95=np.percentile(sample,[2.5,97.5]).tolist())
                metrics[model][source][score] = result
    if groups:
        raise ValueError('Unexpected condition')
    return metrics


if __name__ == '__main__':
    with (ROOT / 'family_counts.csv').open() as f:
        print(json.dumps(summarize(csv.DictReader(f)), indent=2, sort_keys=True, allow_nan=False))
