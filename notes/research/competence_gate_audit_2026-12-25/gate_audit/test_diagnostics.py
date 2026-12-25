import unittest

import numpy as np

from diagnostics import auc_uncertainty, crossfit, curves, cutoff, operating, within


class PlantedCases(unittest.TestCase):
    def setUp(self):
        self.y = np.tile([False, False, True, True], 8)
        self.game = np.repeat(np.arange(8), 4)

    def test_ties_constant_and_saturation(self):
        for value in [0, 1000]:
            c = curves(self.y, np.repeat(value, len(self.y)))
            self.assertEqual(c["auc"], .5)
            self.assertEqual(c["ap"], .5)
        self.assertEqual(cutoff(np.ones(5), .05), 1)
        self.assertEqual(cutoff(np.array([3., 2., 2., 1.]), .5), 2)

    def test_affine_rank_and_inverted(self):
        base = self.y.astype(float) * 2 - 1
        shifted = 5 * base + 20
        self.assertEqual(curves(self.y, shifted)["auc"], 1)
        self.assertEqual(operating(self.y, shifted > 0)["fpr"], 1)
        self.assertEqual(operating(self.y, base > 0)["fpr"], 0)
        self.assertEqual(curves(self.y, -shifted)["auc"], 0)
        self.assertEqual(within(self.y, shifted, self.game)["auc"], 1)
        self.assertEqual(auc_uncertainty(self.y, shifted, self.game, 100)["ci95"], [1, 1])

    def test_marginal_chance_and_evidence_blindness(self):
        scores = np.zeros(len(self.y))
        mapped, _ = crossfit(self.y, scores, self.game, np.repeat("verb", len(self.y)))
        self.assertAlmostEqual(mapped["losses"]["logistic"]["brier"], .25)
        self.assertEqual(mapped["operating"]["0.2"]["tpr"], 0)
        self.assertTrue(np.all((scores + 0) - scores == 0))

    def test_class_dependent_missingness_changes_apparent_rank(self):
        y = np.array([False, True, False, True])
        score = np.array([0, 2, 1, -1])
        # The only omitted case is a badly scored success.
        keep = np.array([True, True, True, False])
        self.assertEqual(curves(y, score)["auc"], .5)
        self.assertEqual(curves(y[keep], score[keep])["auc"], 1)

    def test_pooled_can_hide_reversed_within_menu(self):
        y = np.array([0, 1, 1, 1, 0, 0, 0, 1], bool)
        menu = np.repeat([0,1], 4)
        s = np.array([10,9,9,9,2,2,2,1], float)
        self.assertGreater(curves(y, s)["auc"], .5)
        self.assertEqual(within(y, s, menu)["auc"], 0)


if __name__ == "__main__":
    unittest.main()
