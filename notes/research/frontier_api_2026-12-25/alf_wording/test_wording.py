import copy,json,sys,unittest
from pathlib import Path
import wording as w

ROOT=Path(sys.argv.pop()).resolve() if len(sys.argv)>1 and Path(sys.argv[-1]).is_dir() else None


class Wording(unittest.TestCase):
    def test_protocol(self):
        idx=json.loads((w.HERE/'index.json').read_bytes())
        keys=set()
        for stem,info in idx.items():
            rows=w.read(w.HERE/(stem+'.jsonl'),info['sha256'])
            self.assertEqual(len(rows),info['n'])
            for x in rows:
                text=x['messages'][1]['content']
                self.assertNotIn('requested object',text)
                head,last=text.rsplit('\n> take ',1)
                command=last.splitlines()[0]
                obj,rec=command.split(' from ')
                self.assertIn('the '+obj+' from the '+rec,last)
                self.assertEqual(x['clearance'],'public_MIT')
                keys.add(w.sha(w.encoded(x['messages'])))
        self.assertEqual(len(keys),272)

    def test_gate_and_missingness(self):
        for g in w.GROUPS:
            rows=w.read(w.HERE/(g+'_pilot.jsonl'))
            for r in rows:
                r['result']=dict(status='completed',text=r['positive' if r['truth'] else 'negative'])
            self.assertTrue(w.gate(rows)['passed'])
            rows[0]['result']['status']='truncated'
            self.assertFalse(w.gate(rows)['passed'])
            rows=w.read(w.HERE/(g+'_main.jsonl'))
            for r in rows:
                r['result']=dict(status='completed',text=r['positive' if r['truth'] else 'negative'])
            new=copy.deepcopy(rows)
            for x in new:
                if x['truth'] and x['arm']=='swapped':
                    x['result']['text']='uncodable'
            comparison=w.compare(rows,new)['false_reject.swapped']
            self.assertEqual(comparison['change_in_contrast']['mean_bounds'],[0,1])
            self.assertEqual(comparison['error_count_bounds'],[0,16])

    @unittest.skipIf(ROOT is None,'supply campaign path for original exports')
    def test_reference(self):
        for e,k in [('none',5),('high',0)]:
            pilot,old=w.historical(ROOT,e)
            self.assertTrue(w.gate(pilot)['passed'])
            self.assertEqual(sum(w.answer(r) is None for r in old),0)
            metrics=w.compare(old)
            self.assertEqual(metrics['false_reject.swapped']['error_count_bounds'],[k,k])
            self.assertEqual(metrics['false_reject.neutral']['error_count_bounds'],[0,0])
        for g in w.GROUPS:
            for pilot in (True,False):
                expected=[w.entry(x,g) for x in w.baseline(ROOT,pilot)]
                self.assertEqual(expected,w.read(w.HERE/(g+('_pilot' if pilot else '_main')+'.jsonl')))


if __name__=='__main__':
    unittest.main()
