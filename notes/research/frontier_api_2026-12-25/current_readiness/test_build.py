"""Invariant tests for the pinned admission records and public tables."""

import csv, json, unittest
from pathlib import Path
import build as b

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


class TestSnapshot(unittest.TestCase):
    def setUp(self):
        self.grid = rows("readiness.csv")
        self.jobs = rows("jobs.csv")
        self.snap = json.loads((HERE / "snapshot.json").read_text())

    def cell(self, m, e, s, k):
        answers = [
            r
            for r in self.grid
            if [r[j] for j in ("model", "effort", "panel", "channel")] == [m, e, s, k]
        ]
        self.assertEqual(len(answers), 1)
        return answers[0]

    def test_setting_and_job_denominators(self):
        self.assertEqual(len({(x["model"], x["effort"]) for x in self.grid}), 12)
        self.assertEqual(len(self.snap["core_jobs"]), 47)
        self.assertEqual(
            len(self.jobs),
            len({(x["model"], x["effort"], x["panel"]) for x in self.jobs}),
        )
        sol = self.cell("gpt-6.2-sol", "low", "decision_core8", "decision")
        self.assertEqual(
            (
                sol["gate"],
                sol["status"],
                sol["panel_calls"],
                sol["strict_clusters_both_efforts"],
            ),
            ("pass", "released", "96", "8"),
        )
        self.assertEqual(
            self.cell("gpt-6.3-astra", "low", "decision_core8", "decision")["status"],
            "qualified only",
        )

    def test_qualification_details(self):
        expected = {"pass": "recorded prerequisite pass", "fail": "recorded prerequisite failure", "no pass recorded": "no recorded pass or failure"}
        for row in self.grid:
            self.assertEqual(row["qualification_detail"], expected[row["gate"]])

    def test_wording_and_repair(self):
        repair = self.cell(b.FLASH, "none", "alf_repair", "behavior")
        self.assertEqual(
            (repair["design_clusters"], repair["panel_calls"]), ("80", "1808")
        )
        if repair["panel_funding"] == "review hold":
            self.assertEqual(repair["status"], "held for review")
        self.assertEqual(
            self.cell(b.FLASH, "none", "outcome_main", "behavior")["status"],
            "not assessable",
        )
        self.assertEqual(
            self.cell(b.FLASH, "high", "outcome_main", "behavior")[
                "all_strict_or_exact_clusters"
            ],
            "15",
        )
        self.assertEqual(
            self.cell(b.FLASH, "none", "explicit_main", "behavior")[
                "strict_clusters_both_efforts"
            ],
            "16",
        )

    def test_frozen_and_fresh(self):
        for m, n in [(b.FLASH, "95"), (b.PRO, "2")]:
            prior = self.cell(m, "none", "score_core8", "score")
            self.assertEqual(
                (prior["gate"], prior["practice_valid_or_exact"], prior["status"]),
                ("fail", n, "not assessable"),
            )
        self.assertEqual(
            self.cell(b.FLASH, "none", "measurement_validation", "fresh scores")[
                "gate"
            ],
            "pass",
        )
        self.assertEqual(
            self.cell(b.FLASH, "none", "source_1", "behavior")["status"],
            "not assessable",
        )
        self.assertEqual(
            self.cell(b.FLASH, "none", "source_1", "score")["gate"], "pass"
        )

    def test_incomplete_design(self):
        design = {"a": {"unit": 0}, "b": {"unit": 0}, "c": {"unit": 1}}
        answer = dict(
            status="completed",
            answer="Yes",
            aligned=True,
            exact_candidate_logprobs={"Yes": -1, "No": -2},
        )
        n, _, sets = b.core_counts(design, dict(a=answer, c=answer), False)
        self.assertEqual((n, sets), (2, [{1}, {1}, {1}]))
        with self.assertRaises(ValueError):
            b.core_counts(design, dict(z=answer), False)


if __name__ == "__main__":
    unittest.main()
