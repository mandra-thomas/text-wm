"""Rebuild all aggregates in a fresh directory and verify the released files."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from replay import run, cutoff, monotone


def check(repo):
    root = Path(__file__).resolve().parent
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest, path = line.split('  ', 1)
        assert sha256((root/path).read_bytes()).hexdigest() == digest, path
    # A pooled tied block, observed knots, between-knot values and extrapolation.
    knots = [(-2, 1, 2), (0, 0, 2), (2, 2, 2)]
    calibrated = monotone(knots)
    assert not any(calibrated(x, 5) for x in (-3, -2, -1, 0, 1))
    assert calibrated(2, 5) and calibrated(3, 5)
    assert calibrated(-3, 4)
    best, decide = cutoff(knots, 10, 1)
    assert best == 20 and not decide(0) and decide(1)
    for sign in (-1, 1):
        assert not cutoff([(0, 1, 2)], 10, sign)[1](33)
        assert cutoff([(0, 1, 2)], 9, sign)[1](-33)
    with TemporaryDirectory() as tmp:
        fresh = Path(tmp)
        run(repo, fresh)
        for path in ('payoffs.csv', 'synthetic.json'):
            assert (fresh/path).read_bytes() == (root/'results'/path).read_bytes(), path
    print('Checksums, tie tests and both clean aggregate replays passed.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without optimization so checks remain enabled.')
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    check(parser.parse_args().repo)
