"""Small exhaustive checks for the retrospective measurement stress tests."""

import unittest
from itertools import product

import numpy as np
from craft_recovery import (
    effect_bounds,
    independent_bounds,
    learner_donor_bounds,
    pair_cov,
    possible,
)
from house_recovery import decision, projections, squared


def complete(row):
    return list(product(*[(0, 1) if z is None else (z,) for z in row]))


def rank(bits):
    return next((j for j, value in enumerate(bits) if value), 0)


def mask(rows):
    return np.array([[x == 1 for x in row] for row in rows]), np.array(
        [[x != 0 for x in row] for row in rows]
    )


class ReplayTests(unittest.TestCase):
    def test_exact_rank_bounds(self):
        rows = list(product((0, 1, None), repeat=5))
        ranks = possible(*mask(rows))
        for r, m in zip(rows, ranks, strict=True):
            self.assertEqual(set(np.flatnonzero(m)), {rank(v) for v in complete(r)})

    def test_menu_contrast(self):
        rows = [(0, None, 0, 1, None), (None, None, None, None, None), (0, 0, 0, 0, 0)]
        costs = np.array([[1, 0, 2, 0, 1]] * len(rows))
        masks = possible(*mask(rows))
        left, right = effect_bounds(costs, masks, masks[::-1])
        for i, (a, b) in enumerate(zip(rows, rows[::-1])):
            shifts = [
                costs[i, rank(x)] - costs[i, rank(y)]
                for x, y in product(complete(a), complete(b))
            ]
            self.assertEqual((left[i], right[i]), (min(shifts), max(shifts)))

    def test_training_bounds(self):
        rows = [(None, 1, None, 0, 0), (0, None, 0, 0, None), (1, 0, 0, None, 0)]
        weights = np.array([0.2, 0.3, 0.5])
        bad = np.array(list(product((False, True), repeat=5)))
        lo, hi = mask(rows)
        donor = learner_donor_bounds(lo, hi, weights, bad)
        independent = independent_bounds(lo, hi, weights, bad)
        cov = pair_cov(lo, hi, weights)
        for samples in product(*map(complete, rows)):
            x = np.asarray(samples, bool)
            p = weights @ x
            j = weights @ (x[:, 0] & x[:, 1]) - p[0] * p[1]
            self.assertTrue(cov[0] - 1e-12 <= j <= cov[1] + 1e-12)
            d = bad[:, [rank(s) for s in samples]] @ weights
            marginal = np.zeros(len(bad))
            for draw in product((0, 1), repeat=5):
                marginal += bad[:, rank(draw)] * np.prod(np.where(draw, p, 1 - p))
            for actual, limits in [(d, donor), (marginal, independent)]:
                self.assertTrue(
                    np.all(
                        (limits[0] <= actual + 1e-12) & (limits[1] >= actual - 1e-12)
                    )
                )

    def test_gate_and_alignment(self):
        ids = np.arange(12)[None, :]
        matched = np.ones((12, 3), bool)
        matched[:2, 0] = False
        mass = np.ones((12, 8)) * 0.5
        aligned = np.ones(12, bool)
        self.assertTrue(decision((matched, mass, aligned), ids, 10)[0])
        self.assertFalse(decision((matched, mass, aligned), ids, 11)[0])
        aligned[4] = False
        self.assertFalse(decision((matched, mass, aligned), ids, 10)[0])

    def test_projection_and_enclosure(self):
        data = np.zeros((1, 11, 4, 2))
        data[:, 1:, :] = np.arange(10).reshape(1, 10, 1, 1)
        data[:, 1, :] += 4
        _, _, update = projections(data)
        np.testing.assert_array_equal(update[0, 0, :, 0, 0], [1, 0, 0, 0, -1])
        np.testing.assert_array_equal(update[0, 0, :, 1, 0], [-1, 0, 0, 0, 1])
        np.testing.assert_allclose(
            squared(np.array([[0.3, 0.8], [0.2, 0.3]]), 0.5), [[0, 0.09], [0.04, 0.09]]
        )


if __name__ == "__main__":
    unittest.main()
