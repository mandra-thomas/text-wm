"""Offline first-position regression tests. No API requests."""
import copy
import json
from pathlib import Path
import sys
import unittest
import audit_flash
import first_extension as f

ROOT=Path(sys.argv.pop()).resolve() if len(sys.argv)>1 and Path(sys.argv[-1]).is_dir() else None
AUDIT=json.loads((f.HERE/'pilot_audit.json').read_bytes())


class Public(unittest.TestCase):
    def test_projection(self):
        self.assertEqual(audit_flash.verify(AUDIT)['unchanged'],95)
        self.assertFalse(AUDIT['original_gate_passed'])

    def test_manifest(self):
        rows,pin=f.manifest(True)
        self.assertEqual(len(rows),96)
        self.assertEqual(len({f.digest(r['messages']) for r in rows}),96)
        self.assertTrue(all(r['logprobs'] and r['arm']=='neutral' for r in rows))
        self.assertEqual(len({r['family'] for r in rows}),12)
        with self.assertRaises(ValueError):
            f.manifest(False)


@unittest.skipIf(ROOT is None,'supply private campaign directory to test local pilot records')
class Local(unittest.TestCase):
    def setUp(self):
        self.p=f.pilot(ROOT/'receipts/deepseek-flash/none/pilot_score.jsonl',ROOT)
        self.cut=next(r['result'] for r in self.p if r['result']['status']=='truncated')

    def test_all_exact(self):
        self.assertEqual(audit_flash.project(ROOT),AUDIT)
        self.assertEqual(f.summary(self.p)['exact'],96)
        self.assertAlmostEqual(f.position(self.cut)['odds'],-2.9028759)

    def test_invalid(self):
        for change in ('status','prompt','candidate','emission','duplicate','list','cap','missing'):
            a=copy.deepcopy(self.cut)
            rec=a['logprobs'][0]
            if change=='status': a['status']='uncertain_charge'
            if change=='prompt': a['text']='No'
            if change=='candidate': rec['top_logprobs'][0]['bytes']=[0]
            if change=='emission': rec['logprob']=-9999
            if change=='duplicate': rec['top_logprobs'][-1]=rec['top_logprobs'][0]
            if change=='list': rec['top_logprobs'].pop()
            if change=='cap': a['usage']['completion_tokens']=31
            if change=='missing': del a['logprobs']
            self.assertIsNone(f.safe_position(a),change)

    def test_simulated_gate(self):
        # Synthetic remapping tests software behavior only. No validation outcome is saved.
        val=f.manifest()[0]
        z={(r['family'][-3:],r['hist'],r['readout']):r['result'] for r in self.p}
        for r in val:
            r['request_key']=f.digest([f.MODEL,'none',0,r['messages'],32,None])
            r['result']=dict(z[r['family'][-3:],r['hist'],r['readout']],
                             request_sha256=f.digest(dict(f.SETTINGS,messages=r['messages'])))
        a=f.report(self.p,val,ROOT)
        self.assertEqual(a['gate'],dict(score=True,behavior=False))
        self.assertFalse(a['original_gate_passed'])
        val[0]['result']={'status':'unsent'}
        self.assertFalse(f.report(self.p,val,ROOT)['gate']['score'])
        val[0]['messages'][1]['content']+='x'
        with self.assertRaises(ValueError):
            f.report(self.p,val,ROOT)

    def test_real_settings(self):
        for k in ('model','effort','request_sha256','settings'):
            data=copy.deepcopy(self.p)
            data[0]['result'][k]=None
            with self.assertRaises(ValueError):
                f.pilot(data,ROOT)


if __name__=='__main__':
    unittest.main()
