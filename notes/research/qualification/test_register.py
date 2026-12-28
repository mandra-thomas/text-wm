import json
from pathlib import Path
import unittest
from register import decide, seal
class TestQualification(unittest.TestCase):
    def setUp(self):
        self.p=json.loads(Path(__file__).with_name("example.json").read_bytes())
        self.r={k:dict(passed=True,receipt="measured.json") for k in self.p["checks"]}
    def test_independent_claims(self):
        self.r["failure_sign"]["passed"]=False
        result=decide(self.p,self.r)
        self.assertTrue(result["can_collect"])
        self.assertEqual(result["claims"]["success_ranking"]["state"],"passed")
        self.assertEqual(result["claims"]["failure_classification"]["state"],"failed")
    def test_missing_integrity(self):
        del self.r["identity"]
        self.assertFalse(decide(self.p,self.r)["can_collect"])
    def test_no_behavioral_exception_even_if_every_claim_depends_on_it(self):
        from register import CATEGORIES, validate, validate_gate_review
        self.p["collection_requires"].append("failure_sign")
        check = self.p["checks"]["failure_sign"]
        check["collection_stop_reason"] = "Every planned observation uses this instrument."
        for name in ("success_ranking", "observed_scores"):
            self.p["claims"][name]["requires"].append("failure_sign")
        check["gate_review"].update(role="measurement_validity",
                                    claims_required=list(self.p["claims"]), unaffected_claims=[])
        for category in CATEGORIES - {"integrity", "resources", "infrastructure"}:
            check["category"] = category
            for api in (validate, validate_gate_review, seal, lambda p: decide(p, self.r)):
                with self.subTest(category=category, api=api), self.assertRaisesRegex(ValueError, "behavioral"):
                    api(self.p)

    def test_diagnostic_failure_and_missingness(self):
        del self.r["success_order"]
        self.r["failure_sign"]["passed"] = False
        result = decide(self.p, self.r)
        self.assertTrue(result["can_collect"])
        self.assertEqual(result["claims"]["success_ranking"]["state"], "awaiting_evidence")
        self.assertEqual(result["claims"]["failure_classification"]["state"], "failed")
        self.assertEqual(result["recorded_checks"], self.r)
        self.assertEqual(result["claims"]["observed_scores"]["state"], "passed")

    def test_measurement_failure_holds_only_affected_panel(self):
        check = self.p["checks"]["success_order"]
        check.update(category="infrastructure", criterion="Reproduce candidate scores")
        check["gate_review"]["role"] = "measurement_validity"
        self.r["success_order"]["passed"] = False
        self.assertTrue(decide(self.p, self.r)["can_collect"])
        self.p["collection_requires"].append("success_order")
        with self.assertRaisesRegex(ValueError, "independently usable"):
            seal(self.p)
        for name in ("failure_classification", "observed_scores"):
            self.p["claims"][name]["requires"].append("success_order")
        check["gate_review"].update(claims_required=list(self.p["claims"]), unaffected_claims=[])
        self.assertFalse(decide(self.p, self.r)["can_collect"])

    def test_runtime_rejects_review_bypass(self):
        import hashlib, subprocess, sys
        from tempfile import TemporaryDirectory
        cli = Path(__file__).with_name("register.py")
        self.p["checks"]["identity"]["gate_review"]["role"] = "behavioral_outcome"
        digest = hashlib.sha256(json.dumps(self.p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"reg").write_text(json.dumps(dict(policy=self.p, sha256=digest)))
            (d/"checks").write_text(json.dumps(dict(policy_sha256=digest, checks=self.r)))
            for command in (["assess", d/"reg", d/"checks", "--admit"],
                            ["run", d/"reg", d/"checks", d/"decision", "--", sys.executable,
                             "-c", "import sys,pathlib; pathlib.Path(sys.argv[1]).touch()", d/"started"]):
                result = subprocess.run([sys.executable, cli, *command], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("shared measurement", result.stderr)
                self.assertFalse((d/"started").exists())

    def test_actual_entrypoint(self):
        from tempfile import TemporaryDirectory
        import subprocess, sys
        cli=Path(__file__).with_name("register.py")
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            subprocess.run([sys.executable,cli,"freeze",cli.with_name("example.json"),d/"reg"],check=True)
            marker=d/"started"
            self.r["failure_sign"]["passed"] = False
            del self.r["success_order"]
            for state in (False,True):
                self.r["capacity"]["passed"]=state
                (d/"checks").write_text(json.dumps(dict(policy_sha256=seal(self.p),checks=self.r)))
                out=d/str(state)
                process=subprocess.run([sys.executable,cli,"run",d/"reg",d/"checks",out,"--",
                                        sys.executable,"-c","import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",marker])
                self.assertEqual(process.returncode,0 if state else 3)
                self.assertEqual(marker.exists(),state)
                self.assertEqual(json.loads(out.read_bytes())["can_collect"],state)
    def test_duplicate_evidence_is_rejected(self):
        from register import read_json
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"checks.json"
            p.write_text('{"checks":{"identity":false,"identity":true}}')
            with self.assertRaises(ValueError): read_json(p)
    def test_new_freeze_requires_gate_review(self):
        from register import validate_gate_review
        validate_gate_review(self.p)
        del self.p["checks"]["identity"]["gate_review"]["continuous_alternative"]
        with self.assertRaises(ValueError): validate_gate_review(self.p)
    def test_gate_review_matches_dependencies(self):
        from register import validate_gate_review
        self.p["checks"]["identity"]["gate_review"]["unaffected_claims"]=["success_ranking"]
        with self.assertRaises(ValueError): validate_gate_review(self.p)
    def test_behavior_is_not_an_admission_gate(self):
        from register import validate_gate_review
        self.p["checks"]["failure_sign"]["gate_review"]["role"]="behavioral_outcome"
        self.p["collection_requires"].append("failure_sign")
        self.p["checks"]["failure_sign"]["collection_stop_reason"]="Requires success."
        with self.assertRaises(ValueError): validate_gate_review(self.p)
    def test_mislabelled_operational_gate(self):
        from register import validate_gate_review
        self.p["checks"]["failure_sign"]["gate_review"]["role"]="operational"
        with self.assertRaises(ValueError): validate_gate_review(self.p)
    def test_cannot_block_surviving_endpoint(self):
        from register import validate_gate_review
        check=self.p["checks"]["failure_sign"]
        check["gate_review"]["role"]="measurement_validity"
        check["collection_stop_reason"]="Separate instrument failed."
        self.p["collection_requires"].append("failure_sign")
        with self.assertRaises(ValueError): validate_gate_review(self.p)
    def test_all_example_check_combinations(self):
        from itertools import product
        keys = list(self.r)
        for states in product((None, False, True), repeat=len(keys)):
            status = dict(zip(keys, states))
            observations = {k:dict(passed=v, receipt="measured.json") for k,v in status.items()
                            if v is not None}
            with self.subTest(status=status):
                result = decide(self.p, observations)
                self.assertEqual(result["can_collect"],
                                 all(status[k] is True for k in self.p["collection_requires"]))
                self.assertEqual(result["recorded_checks"], observations)
                self.assertEqual(result["claims"]["observed_scores"]["state"]=="passed",
                                 status["identity"] is True)
