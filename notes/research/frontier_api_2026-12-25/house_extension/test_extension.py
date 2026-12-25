"""Offline regression tests. Uses the archived public checkpoint with no provider connection."""
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/"transport"))
from house_extension import roster, scientific, publish, verify_public

SOURCE="53ed938770a03bed451658777fa12f51c3a43f18"
MODEL="gemma4-31b-it"


def archive(part):
    path=f"notes/research/LS_analysis/{part}/{MODEL}/scores.jsonl"
    return [json.loads(row) for row in subprocess.check_output(["git","show",SOURCE+":"+path]).splitlines()]


def projected():
    rows=[]
    for part in ("practice","evaluation"):
        for r in archive(part):
            for key,z in r["scores"].items():
                y,n=z["lp_yes"],z["lp_no"]
                mass=min(1.,math.exp(y)+math.exp(n))
                rows.append([r["item"],key,"completed",y,n,y-n,y-n,mass,mass])
    return rows


class Scientific(unittest.TestCase):
    def test_manifest(self):
        seen=set()
        stored=archive("evaluation")
        for i in range(96):
            rows,digest=roster.manifest(HERE.parent,i)
            self.assertEqual(set(stored[i]["scores"]),{scientific.key(x) for x in rows})
            seen.update(r["id"] for r in rows)
        self.assertEqual(len(seen),34176)
        with self.assertRaises(ValueError):
            roster.manifest(HERE.parent,96)

    def test_reconstruction(self):
        rows=projected()
        result=scientific.analyze(rows)
        self.assertEqual(result["status"],"full_exact")
        self.assertEqual(result["coverage"]["exact"],34176)
        self.assertEqual(result["decision_bounds"]["label/-2"]["correct_order"]["identified"],96)
        self.assertEqual(len(result["cue_minus_neutral"]),172)
        self.assertEqual(result["cue_minus_neutral"]["goal|2|H0|B"]["identified"],96)
        rate=result["decision_bounds"]["label/-2"]["correct_order"]["bounds"][0]
        self.assertAlmostEqual(rate,71/96)
        censored=copy.deepcopy(rows)
        selected=next(z for z in censored if z[:2]==["evaluation-000","goal|2|H0|A|s"])
        selected[2:]=["truncated",None,None,None,None,0.,1.]
        bounded=scientific.analyze(censored)
        self.assertEqual(bounded["status"],"partially_identified")
        self.assertEqual(bounded["coverage"]["exact"],34175)
        self.assertEqual(bounded["linear_bounds"]["P1_informativeness_slope"]["identified"],95)
        self.assertEqual(bounded["registered"],"not assessable")
        with self.assertRaises(ValueError):
            scientific.analyze(rows[:-1])
        with self.assertRaises(ValueError):
            scientific.analyze(rows+[rows[-1]])

    def test_release(self):
        rows=projected()
        result=json.loads(scientific.measure.dump(scientific.analyze(rows)))
        progress=dict(model="deepseek-flash",effort="none",state="complete",neutral_scheduled=96,
                      neutral_aligned=96,neutral_exact=96,neutral_truncated=0,practice_exact=1104,
                      original_evaluate=True,families=96,roster_sha256=roster.PIN)
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/progress["model"]
            publish(target,progress,rows,result)
            self.assertTrue(verify_public(target))
            result["injected"]="untrusted"
            publish(target,progress,rows,result)
            with self.assertRaises(ValueError):
                verify_public(target)

    def test_failures(self):
        rows=projected()[:1104]
        rows[0][2:]=["truncated",None,None,None,None,0.,1.]
        self.assertEqual(scientific.analyze(rows)["status"],"original_gate_not_met")
        self.assertFalse(scientific.original_gate(rows)["assessable"])


if __name__=="__main__":
    unittest.main()
