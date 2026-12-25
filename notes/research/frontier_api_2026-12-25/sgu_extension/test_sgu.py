"""Offline numerical controls for hosted SGU. No network, provider or credentials."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import analyze as A
import panels


def token(word,prob):
    return dict(token=word,bytes=list(word.encode()),logprob=math.log(prob))


def fixture(r,probs=True):
    p=max(.001,min(.999,r['truth']))
    t=[token('Yes',p),token('No',1-p)]
    emitted=t[int(p<.5)]
    v=dict(status='completed',text=emitted['token'],model='deepseek-flash',effort='none',
           settings=dict(top_logprobs=20) if probs else {},
           logprobs=[dict(emitted,top_logprobs=t)] if probs else [])
    return dict(r,result=v,logprobs=probs)


class Protocol(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.paths=[Path(t.name)/(stem+'.jsonl') for stem in panels.STEMS]
        self.rows=[[fixture(r) for r in panels.load(stem)] for stem in panels.STEMS]

    def run_waves(self,n):
        for path,rows in zip(self.paths[:n],self.rows[:n]):
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return A.run(self.paths[:n])

    def test_identity(self):
        self.assertEqual({r['family'] for r in self.rows[0]},{f'md-calibration-{i:03d}' for i in range(4)})
        self.assertEqual(len({json.dumps(r['messages']) for rows in self.rows for r in rows}),676)
        self.assertEqual(len({r['id'] for rows in self.rows for r in rows}),676)
        self.assertEqual({r['family'] for rows in self.rows[1:] for r in rows},{f'md-practice-{i:03d}' for i in range(2,48)})
        for stem in panels.STEMS:
            self.assertFalse(any(r['logprobs'] for r in panels.load(stem,False)))

    def test_truth(self):
        for n,denominator in ((2,16),(3,46)):
            result=self.run_waves(n)
            self.assertEqual(result['gate'],{'score':True,'behavior':True})
            self.assertEqual(result['pilot']['exact'],32)
            self.assertEqual(result['development']['families'],denominator)
            for key,answer in [('neutral',.4),('helpful_target_minus_neutral',.32),
                               ('helpful_alternative_minus_neutral',-.32),('random_target_minus_alternative',0.),
                               ('reversed_target_minus_alternative',-.64),('helpful_minus_reversed',1.28)]:
                metric=result['score'][key]
                self.assertEqual(metric['identified'],denominator)
                for x in metric['bounds']+metric['outer95']:
                    self.assertAlmostEqual(x,answer)
            self.assertEqual(result['behavior']['helpful_minus_reversed']['bounds'],[2.,2.])

    def test_unavailable(self):
        row=next(r for r in self.rows[1] if r['cell']=='helpful_A')
        row['result']['status']='truncated'
        z=self.run_waves(2)
        for ch in ('behavior','score'):
            v=z[ch]['helpful_minus_reversed']
            self.assertEqual(v['identified'],15)
            self.assertAlmostEqual(v['bounds'][1]-v['bounds'][0],1/32)
        for rows in self.rows[1:]:
            for r in rows:
                r['result']['status']='truncated'
        z=self.run_waves(3)
        for ch in ('behavior','score'):
            self.assertEqual(z[ch]['helpful_minus_reversed']['bounds'],[-2.,2.])
            self.assertEqual(z[ch]['helpful_target_minus_alternative']['bounds'],[-1.,1.])

    def test_channels(self):
        baseline=copy.deepcopy(self.rows[0])
        for r in self.rows[0][:3]:
            r['result']['text']+=' and then'
        self.assertEqual(self.run_waves(1)['gate'],{'score':True,'behavior':False})
        self.rows[0]=baseline
        self.rows[0][1]['result']['logprobs']=[]
        self.rows[1]=[fixture(r,False) for r in self.rows[1]]
        z=self.run_waves(2)
        self.assertEqual(z['gate'],{'score':False,'behavior':True})
        self.assertEqual(z['score'],'not assessable')
        self.assertEqual(z['behavior']['helpful_minus_reversed']['bounds'],[2.,2.])
        self.rows[0]=[fixture(r,False) for r in self.rows[0]]
        self.assertEqual(self.run_waves(1)['gate'],{'score':False,'behavior':True})

    def test_direction_and_parse_boundaries(self):
        for r in self.rows[0][:2]:
            r['result']['text']+='.'
        self.assertTrue(self.run_waves(1)['gate']['behavior'])
        for i,r in enumerate([r for r in self.rows[0] if r['truth']==0][1:5]):
            r['result']['text']='Yes'
            self.assertEqual(self.run_waves(1)['gate']['behavior'],i<3)

    def test_audit_and_censoring(self):
        with patch.object(A,'independent',return_value=('exact',(0.,1.,.5))):
            z=self.run_waves(1)
            self.assertFalse(z['gate']['score'])
            self.assertTrue(z['gate']['behavior'])
            self.assertEqual(z['pilot']['audit_disagreements'],32)
        for r in self.rows[0]:
            first=r['result']['logprobs'][0]
            first['top_logprobs']=[token(first['token'],.999)]
        z=self.run_waves(1)
        self.assertEqual(z['pilot']['exact'],0)
        self.assertEqual(z['pilot']['aligned'],32)
        self.assertEqual(z['pilot']['score_correct_no'],0)
        self.assertFalse(z['gate']['score'])
        for r in self.rows[0]:
            first=r['result']['logprobs'][0]
            first['top_logprobs'].extend(token('x'+str(j),.00004) for j in range(19))
        z=self.run_waves(1)
        self.assertEqual(z['pilot']['exact'],0)
        self.assertTrue(z['gate']['score'])

    def test_reject_mutations(self):
        first=copy.deepcopy(self.rows[0][0])
        for change in ({'draw':1},{'unit':'foreign'},{'truth':.123},{'id':self.rows[0][1]['id']},
                       {'result':dict(first['result'],model='other')},{'result':dict(first['result'],status='unsent')}):
            self.rows[0][0]=dict(first,**change)
            with self.assertRaises(ValueError):
                self.run_waves(1)
        self.rows[0].pop(0)
        with self.assertRaises(ValueError):
            self.run_waves(1)

if __name__=='__main__':
    unittest.main()
