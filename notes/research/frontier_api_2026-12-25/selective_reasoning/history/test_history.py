"""Small falsification and transfer invariants for the historical replay."""

import json, unittest
from pathlib import Path
import numpy as np
import history as h


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _, cls.meta = h.read_scores()
        cls.saved = json.loads((h.ROOT / "metrics.json").read_text())["models"]

    def test_no_overlap(self):
        for feature in h.ARMS.values():
            visits = np.zeros(96)
            for train, test in h.split(self.meta, feature):
                vocab = lambda fold: {
                    self.meta[i][field] for i in fold for field in ("target", "other")
                }
                self.assertFalse(vocab(train) & vocab(test))
                self.assertTrue(
                    all(
                        self.meta[i][feature] != self.meta[test[0]][feature]
                        for i in train
                    )
                )
                visits[test] += 1
            np.testing.assert_array_equal(visits, 1)

    def test_known_oracle_and_collapse(self):
        oracle = {
            ("goal", level, "H0"): np.tile([level, -level], (96, 1))
            for level in [-2, 2]
        }

        def best(d):
            x, g, den = h.game(d, "goal", [2, -2], "H0")
            w = np.ones((1, 96), dtype=np.int32)
            cut, _ = h.learn(x, g, np.arange(96), w)
            return h.value(x, g, den, cut, w)[0]

        self.assertAlmostEqual(best(oracle), 0.7)
        oracle["goal", -2, "H0"] = oracle["goal", 2, "H0"]
        self.assertAlmostEqual(best(oracle), 0.5)

    def test_exact_zero(self):
        a = self.data["qwen3.8-27b"]["goal", -2, "H0"][:, 0]
        self.assertEqual((int(sum(a == 0)), int(sum(a > 0))), (9, 87))

    def test_shared_payoff(self):
        for d in self.saved.values():
            for arm in h.ARMS:
                row = d["thresholds"][arm + "/2/common"]
                for orient in ["up", "down"]:
                    p = row[orient]
                    self.assertAlmostEqual(
                        p["verb_H0"][0],
                        (p["verb_common_test_2"][0] + p["verb_common_test_-2"][0]) / 2,
                    )

    def test_graded_channels(self):
        g = self.saved["gemma4-31b-it"]["graded_state"]
        self.assertEqual(
            [
                (g[c]["both_correct_count"], g[c]["outcome_both_correct_count"])
                for c in ["goal", "poster"]
            ],
            [(64, 25), (64, 59)],
        )
        for z in g.values():
            self.assertAlmostEqual(z["curves"]["5/N"]["bend_minus_neutral"][0], 0)


if __name__ == "__main__":
    unittest.main()
