"""Offline tests. Run with the campaign directory as the last argument."""
from pathlib import Path
import json
import math
import sys
import unittest
import alf_extension as ae

ROOT=Path(sys.argv.pop()) if len(sys.argv)>1 and Path(sys.argv[-1]).is_dir() else ae.HERE.parent


def fake(rows,scored=True):
    for row in rows:
        answer='Yes' if row['truth'] else 'No'
        other='No' if row['truth'] else 'Yes'
        rec=dict(token=answer,logprob=math.log(.8))
        rec['top_logprobs']=[dict(rec),dict(token=other,logprob=math.log(.2))]
        row['result']=dict(status='completed',text=answer,model='synthetic',effort='none',
                           logprobs=[rec] if scored else [])
    return rows


def pilot(scored=True):
    return fake(ae.read(ROOT/'worlds/manifests/alf_pilot.jsonl',ae.PILOT),scored)


class Panel(unittest.TestCase):
    def test_exclusion(self):
        rows,pin=ae.manifest(True)
        self.assertEqual(len(rows),1808)
        self.assertEqual(len({r['id'] for r in rows}),1808)
        self.assertEqual(len({r['messages'][1]['content'] for r in rows}),1808)
        games={r['game'] for r in rows}
        self.assertEqual(len(games),80)
        self.assertTrue(games.isdisjoint({q['game'] for q in json.loads((ROOT/'worlds/alf.json').read_text())}))
        self.assertEqual(len({r['game'] for r in rows if r['new_layout']}),22)
        self.assertEqual(sum(r['new_layout'] for r in rows),8*64)
        for i in range(0,len(rows),8):
            a=rows[i:i+8]
            self.assertEqual([(r['truth'],r['arm']) for r in a],[(y,k) for y in (0,1) for k in ae.ARMS])
            for j in range(4):
                f,s=[a[z]['messages'][1]['content'].rsplit('\n> ',1) for z in (j,j+4)]
                self.assertEqual(f[1],s[1])
                self.assertTrue(s[0].startswith(f[0]+'\n> '))
            self.assertNotIn('Your task is to:',a[3]['messages'][1]['content'])

    def test_both(self):
        result=ae.report(pilot(),fake(ae.manifest(True)[0]),ROOT)
        json.dumps(result,allow_nan=False)
        self.assertEqual(result['parsed'],1808)
        self.assertEqual(result['score_audit']['exact'],1808)
        self.assertEqual(result['channels']['behavior']['all']['pooled_auc_bounds']['neutral'],[1.,1.])
        m=result['channels']['binary_probability']['all']['estimates']
        self.assertAlmostEqual(m['aware.brier']['mean_bounds'][0],.04)
        self.assertEqual(m['swapped_minus_neutral.balanced_error']['outer95'],[0.,0.])
        self.assertNotIn('synthetic',json.dumps(result))

    def test_bound_and_cancellation(self):
        rows=fake(ae.manifest(False)[0],False)
        for r in rows:
            if r['arm']=='swapped':
                r['result']['text']='No' if r['truth'] else 'Yes'
        rows[0]['result']={'status':'unsent'}
        z=ae.report(pilot(False),rows,ROOT)
        self.assertEqual(list(z['channels']),['behavior'])
        m=z['channels']['behavior']['all']['estimates']
        self.assertEqual(m['swapped_minus_neutral.signed_mean']['mean_bounds'],[0.,0.])
        self.assertEqual(m['swapped_minus_neutral.absolute_mean']['mean_bounds'],[1.,1.])
        self.assertEqual(m['swapped_minus_neutral.balanced_error']['mean_bounds'],[1.,1.])
        self.assertAlmostEqual(m['aware.failure_acceptance']['mean_bounds'][1],1/226)

    def test_score_only_and_missing(self):
        p=pilot()
        for r in p:
            r['result']['text']+='.'
        rows=fake(ae.manifest(True)[0])
        rows[1]['result']['logprobs']=[]
        z=ae.report(p,rows,ROOT)
        self.assertNotIn('behavior',z['channels'])
        self.assertIsNone(z['log_odds_changes_nats'])
        json.dumps(z,allow_nan=False)

    def test_readiness_restricts_scoring(self):
        rows=fake(ae.manifest(False)[0],False)
        z=ae.report(pilot(True),rows,ROOT)
        self.assertEqual(list(z['channels']),['behavior'])
        with self.assertRaisesRegex(ValueError,'score channel'):
            ae.report(pilot(False),fake(ae.manifest(True)[0]),ROOT)

    def test_invalid(self):
        p=pilot(False)
        rows=fake(ae.manifest(False)[0],False)
        rows[0]['result']['effort']='high'
        with self.assertRaises(ValueError):
            ae.report(p,rows,ROOT)
        rows[0]['messages'][1]['content']+='.'
        with self.assertRaises(ValueError):
            ae.report(p,rows,ROOT)
        for r in p:
            r['result']['text']='Yes'
        with self.assertRaisesRegex(ValueError,'neither frozen'):
            ae.report(p,rows,ROOT)


if __name__=='__main__':
    unittest.main()
