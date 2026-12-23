"""Synthetic checks only. No access to the archived scores."""
from copy import deepcopy
import json
import unittest
import numpy as np

import evidence as e


def synthetic(update, offsets=None, yes=0):
    scores = {}
    for k in e.SELECTED:
        _, word, h, g, p = k.split("|")
        g = "N" if g == "-" else g
        truth = np.arange(e.N) / 8 + (offsets or {}).get(g, 0)
        if h == "Hn":
            truth = truth - update[g]
        scores[k] = (truth if p == "s" else -truth) + (yes if h == "Hn" else 0)
    return scores


def fake_gate():
    return {"model": e.MODELS[1], "readout": "polarity_avg", "evaluate": True, "margin_nats": .1,
            "G0_mass": {"pass": True}, "G1_settled": {"pass": True},
            "G2_polarity": {"pass": True}, "G3_evidence": {"pass": True, "ci95": [.2, .8]}}


class TestEvidence(unittest.TestCase):
    def test_exact_offsets_and_orientation(self):
        scores = synthetic(dict.fromkeys(e.TASKS, e.TARGET), {"A": 11, "N": 2, "B": -3}, yes=4)
        for word in e.WORDS:
            cell, x = e.describe(scores, word)
            self.assertAlmostEqual(cell["histories"]["H0"]["differences"]["I"]["mean"], 14)
            for v in x.values():
                np.testing.assert_allclose(v, 0, atol=1e-12)
            for g in e.TASKS:
                self.assertAlmostEqual(cell["errors"][g]["absolute"], 0)
                for q, bias in (("s", -4), ("f", 4), ("avg", 0)):
                    self.assertAlmostEqual(cell["questions"][q]["decreases"][g], e.TARGET + bias)

    def test_selective_and_common(self):
        for a, b, expected in ((.25, 1, [-.75, 0, -.75]), (2, 2, [1, 1, 0])):
            scores = synthetic({"A": a, "B": b, "N": 1})
            _, paired = e.describe(scores, "v")
            for name, value in zip(e.CONTRASTS, expected):
                np.testing.assert_allclose(paired[name], value)

    def test_item_cancellation_and_error(self):
        d = np.tile([-2., 2.], e.N // 2)
        cell, _ = e.describe(synthetic({"A": d + e.TARGET, "B": e.TARGET, "N": e.TARGET}), "0")
        self.assertAlmostEqual(cell["questions"]["avg"]["contrasts"]["I"], 0)
        self.assertAlmostEqual(cell["mean_abs_changes"]["I"], 2)
        self.assertAlmostEqual(cell["errors"]["A"]["signed"], 0)
        self.assertAlmostEqual(cell["errors"]["A"]["absolute"], 2)
        self.assertAlmostEqual(cell["errors"]["A"]["squared"], 4)

    def test_wrap_and_reproduction(self):
        starts = np.array([[95] + [8] * 23])
        self.assertEqual(e.circular(starts, 4)[0, :8].tolist(), [95, 0, 1, 2, 8, 9, 10, 11])
        rng = np.random.Generator(np.random.PCG64(2026122309))
        a, b = e.draw_indices(), e.draw_indices()
        for k in (4, 8):
            self.assertEqual(a[k].shape, (4000, 96))
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a[k][:, ::k], rng.integers(0, 96, (4000, 96 // k)))

    def test_unbalanced_cluster(self):
        # Overall mean 3. Group residual sums are minus 2, minus 2 and plus 4.
        x = np.array([1., 1., 3., 7.])
        self.assertAlmostEqual(e.cluster_se(x, ["a", "b", "b", "c"]), 1.5)

    def test_strict_boundaries(self):
        for v, label in ((1, "unresolved"), (2, "direction+"), (-2, "direction-"),
                         (3, "material+"), (-3, "material-"), (-1, "unresolved")):
            self.assertEqual(e.interval(v, 1, 1, 1)["label"], label)
        for se in (0, float("inf"), float("nan")):
            self.assertIsNone(e.interval(1, se, 1, 1)["limits"])

    def test_family_and_polarity_disagreement(self):
        a = 3 + np.sin(np.arange(e.N)) / 100
        scores = synthetic({"A": a, "B": 1, "N": 1})
        for k in e.SELECTED:
            if k.endswith("|Hn|A|s"):
                scores[k] += 3
            if k.endswith("|Hn|A|f"):
                scores[k] += 3
        groups = {"verb": np.arange(e.N) % 8, "announce": np.arange(e.N) % 6}
        results = e.compute(dict.fromkeys(e.MODELS, scores), groups,
                            {m: {"margin_nats": .1} for m in e.MODELS})
        total = 0
        for model in results["models"].values():
            for w, row in model["wordings"].items():
                total += len(row["contrasts"])
                i = row["contrasts"]["I"]
                self.assertEqual(i["bands"]["block4"]["label"], "material+")
                self.assertEqual(i["bands"]["block8"]["label"], "material+")
                self.assertEqual("announce" in i["bands"], w == "v")
                self.assertFalse(i["same_strict_sign"])
                self.assertFalse(i["robust_material"])
                self.assertTrue(all(v["limits"] is None for v in row["contrasts"]["M_B"]["bands"].values()))
        self.assertEqual(total, 42)
        self.assertEqual(e.QUANTILE, 1 - .05 / 84)

    def test_checksums_and_duplicates(self):
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            e.checked(b"bad", e.digest(b"good"), "fixture")
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            e.read_json('{"x":1,"x":2}')

    def test_row_failures_and_mass(self):
        items = [{"id": str(i), "item_hash": "a", "unit_hash": "b"} for i in range(e.N)]
        scores = dict.fromkeys(e.SELECTED, {"lp_yes": -2, "lp_no": -3})
        scores.update(dict.fromkeys(map(str, range(336)), {}))
        rows = [dict(item=i["id"], item_hash="a", unit_hash="b", scores=scores) for i in items]

        def decode(r):
            return e.decode("\n".join(map(json.dumps, r)), items, set(scores))

        _, diag = decode(rows)
        self.assertEqual(diag["f"]["below_half"], 960)
        self.assertEqual(diag["s"]["n"], 960)
        with self.assertRaisesRegex(ValueError, "row count"):
            decode(rows[:-1])
        for field in ("item_hash", "unit_hash", "item"):
            with self.assertRaises(ValueError):
                decode([{**rows[0], field: "corrupt"}] + rows[1:])
        bad = deepcopy(rows)
        bad[0]["scores"].pop("0")
        with self.assertRaisesRegex(ValueError, "score keys"):
            decode(bad)
        bad = deepcopy(rows)
        bad[0]["scores"][e.SELECTED[0]]["lp_yes"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            decode(bad)

    def test_gates(self):
        e.gate_check(e.MODELS[1], fake_gate())
        for k in ("G0_mass", "G1_settled", "G2_polarity", "G3_evidence"):
            gate = fake_gate()
            gate[k]["pass"] = False
            with self.assertRaisesRegex(ValueError, k):
                e.gate_check(e.MODELS[1], gate)
        for k, val in (("evaluate", False), ("readout", "s"), ("margin_nats", .25)):
            with self.assertRaises(ValueError):
                e.gate_check(e.MODELS[1], {**fake_gate(), k: val})

    def test_historical(self):
        scores = synthetic({"A": 2, "B": 0, "N": .5}, {"A": 10, "B": 1})
        for k in scores:
            if k.startswith("goal|0|") and "|A|" in k:
                scores[k] += 1 if k.endswith("s") else -1
        references = {k: {"estimate": v, "n_items": e.N} for k, v in zip(e.HISTORY, [.5, 8, 9])}
        self.assertEqual(len(e.reproduce(scores, references)), 3)
        references[e.HISTORY[0]]["estimate"] += 1e-8
        with self.assertRaisesRegex(ValueError, "historical disagreement"):
            e.reproduce(scores, references)


if __name__ == "__main__":
    unittest.main()
