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
    def test_whole_panel_exception(self):
        self.p["collection_requires"].append("failure_sign")
        with self.assertRaises(ValueError): seal(self.p)
        self.p["checks"]["failure_sign"]["collection_stop_reason"]="Every planned observation uses this instrument."
        self.r["failure_sign"]["passed"]=False
        self.assertFalse(decide(self.p,self.r)["can_collect"])
    def test_actual_entrypoint(self):
        from tempfile import TemporaryDirectory
        import subprocess, sys
        cli=Path(__file__).with_name("register.py")
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            subprocess.run([sys.executable,cli,"freeze",cli.with_name("example.json"),d/"reg"],check=True)
            marker=d/"started"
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
