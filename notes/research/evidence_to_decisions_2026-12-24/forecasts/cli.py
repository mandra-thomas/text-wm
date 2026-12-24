"""Separate invocations. Only the evaluator accepts an objective-conditioned target."""
import argparse
import json
from pathlib import Path
from .transfer import check, digest, encode, fit, forecast


def load(path, expected):
    raw = Path(path).read_bytes()
    def distinct(items):
        check(len(items) == len(dict(items)), 'duplicate JSON field')
        return dict(items)
    value = json.loads(raw, object_pairs_hook=distinct)
    check(digest(value) == expected, 'external digest failed')
    return value


def main():
    parser = argparse.ArgumentParser()
    stages = parser.add_subparsers(dest='stage', required=True)
    for stage, paths in (('fit', ['development']), ('forecast', ['fitted', 'neutral', 'inventory']),
                         ('evaluate', ['locked', 'neutral', 'named'])):
        sub = stages.add_parser(stage)
        for name in paths:
            sub.add_argument('--'+name, required=True)
            sub.add_argument('--'+name+'-sha256', required=True)
        sub.add_argument('--output', required=True)
    a = parser.parse_args()
    if a.stage == 'fit':
        result = fit(load(a.development, a.development_sha256), a.development_sha256)
    elif a.stage == 'forecast':
        result = forecast(load(a.fitted, a.fitted_sha256), load(a.neutral, a.neutral_sha256),
                          a.fitted_sha256, a.neutral_sha256,
                          load(a.inventory, a.inventory_sha256), a.inventory_sha256)
    else:
        from .evaluate import join
        result = join(load(a.locked, a.locked_sha256), load(a.neutral, a.neutral_sha256),
                      load(a.named, a.named_sha256), a.locked_sha256, a.named_sha256)
    with Path(a.output).open('xb') as stream:
        stream.write(encode(result))
    print(digest(result))


if __name__ == '__main__':
    main()
