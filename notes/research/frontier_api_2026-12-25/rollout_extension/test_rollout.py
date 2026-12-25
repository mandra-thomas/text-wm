"""Public scientific regression using only synthetic or historically released observations."""
import copy
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import rollout_extension as R
from rollout_extension import game as G, science as A, native_check as N


def synthetic(scope,mode):
    def bit(r):
        if mode=='gather':
            return int(r['action'].startswith('gather '))
        if mode=='invalid':
            return -1
        if mode=='no':
            return 0
        return int(G.sha(G.encoded(r['messages']))[:3],16)%2
    records,pending=G.generate(scope,bit)
    assert not pending
    return records


class Study(unittest.TestCase):
    def test_native(self):
        self.assertEqual(N.native(),json.loads((HERE/'native_results.json').read_bytes()))
        from recover import analyze
        self.assertEqual(analyze(),json.loads((HERE/'recovery.json').read_bytes()))
        fixture=[(i>=3606,i/64) for i in range(7160)]
        self.assertEqual(N.conservative_threshold(fixture),3245/64)
        fixture[0]=(False,None)
        with self.assertRaises(ValueError):
            N.conservative_threshold(fixture)

    def test_bounds(self):
        expected=R.index()['full']
        self.assertEqual((expected['gross_min_calls'],expected['gross_max_calls'],expected['max_calls']),(20448,50550,47493))
        self.assertEqual(expected['no_verifier_steps'],2988)
        self.assertEqual(expected['optimal_steps'],1019)
        messages={}
        for s in ('development','full'):
            _,rows=G.generate(s,lambda r:None)
            self.assertEqual(len(rows),R.index()[s]['opening'])
            messages[s]={G.encoded(r['messages']) for r in rows}
        self.assertFalse(messages['development']&messages['full'])

    def test_decisions(self):
        self.assertEqual(G.choice('aware',[1,0,1]),(0,False))
        self.assertEqual(G.choice('aware_reverse',[1,0,1]),(2,False))
        self.assertEqual(G.choice('aware_last_fallback',[0,0,0]),(2,True))
        self.assertEqual(G.choice('aware_reverse',[0,0,0]),(2,True))
        self.assertEqual(G.choice('aware',[0,0,0]),(0,True))
        with self.assertRaises(ValueError):
            G.choice('blind',[0,-1])

    def test_recovery(self):
        records=synthetic('full','random')
        projection=A.project('full',records)
        self.assertEqual(A.reconstruct('full',projection),records)
        out=A.analyze('full',records)
        self.assertTrue(out['competent'])
        self.assertEqual(out['effects']['aware_minus_blind']['n'],180)
        self.assertEqual(out['policies']['aware']['counts']['wrong_acceptances']+
                         out['policies']['aware']['counts']['harmful_fallbacks'],
                         round(180*out['policies']['aware']['failures_mean']))
        projection[0][3][1][0][0]^=1
        with self.assertRaises(ValueError):
            A.reconstruct('full',projection)

    def test_incomplete_and_incompetent(self):
        for mode in ('invalid','no'):
            records=synthetic('subset',mode)
            out=A.analyze('subset',records)
            self.assertFalse(out['competent'])
            self.assertEqual(out['effects'],'not assessable')
            self.assertEqual(out['policies']['aware']['incomplete'],36 if mode=='invalid' else 0)
            self.assertEqual(A.reconstruct('subset',A.project('subset',records)),records)

    def test_release(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'deepseek-flash'/'none'
            for s in ('development','subset'):
                records=synthetic(s,'gather')
                self.assertTrue(A.analyze(s,records)['competent'])
                result=R.write_release(folder,'deepseek-flash',s,A.project(s,records))
                self.assertEqual(R.verify_public(folder),result)
            (folder/'other').write_bytes(b'untrusted')
            with self.assertRaises(ValueError):
                R.verify_public(folder)


if __name__=='__main__':
    unittest.main()
