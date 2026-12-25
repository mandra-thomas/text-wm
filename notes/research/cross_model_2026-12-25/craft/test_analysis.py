import unittest, itertools
import analysis as a
import numpy as np

class TestPathways(unittest.TestCase):
    def test_controls(self):
        # Exhaust all binary triplets against independently enumerated dose-matched pass vectors.
        vectors=list(itertools.product((0,1),repeat=3))
        for p,q,f in itertools.product(vectors,repeat=3):
            cost=[1-x for x in f]
            def regret(t):return cost[t.index(1) if 1 in t else 0]
            out=a.interventions(p,q,f,cost,[1.,-1.,2.])
            for name in ['restore','remove','both']:
                fixed=[v if v==ok and (name=='both' or ok==(name=='restore')) else u for u,v,ok in zip(p,q,f)]
                def dose(bits):
                    return (sum(u<v for u,v in zip(p,bits)),sum(u>v for u,v in zip(p,bits)))
                self.assertEqual(out[name],regret(fixed)-regret(p))
                self.assertEqual(out[name+'_n'],sum(dose(fixed)))
                for ctrl in ('random','cross'):
                    allowed=[v for v in vectors if dose(v)==dose(fixed) and
                             (ctrl=='random' or all(p[i]!=q[i] or v[i]==p[i] for i in range(3)))]
                    self.assertAlmostEqual(out[name+'_'+ctrl],np.mean([regret(v) for v in allowed])-regret(p))
            self.assertEqual(out['fallback_high'],0 if any(p) else cost[2]-cost[0])
    def test_ties(self):
        self.assertEqual(a.ep.select([0.,.1,.2],0.),1)
        self.assertEqual(a.ep.select([0.,0.,0.],0.),0)
    def test_bootstrap(self):
        w=a.boot_weights()
        self.assertEqual(w.shape,(10000,180))
        for s in a.SPEC[::30]:
            ii=[i for i,q in enumerate(a.SPEC) if (q.obs_mode,q.depth)==(s.obs_mode,s.depth)]
            self.assertTrue(np.all(w[:,ii].sum(1)==30))
    def test_outputs(self):
        import json,csv,collections
        res=json.loads((a.OUT/'results.json').read_text())
        self.assertEqual(len(res),4)
        for model,p in res.items():
            for k in ('spent','first','after','argmax_gap'):
                self.assertEqual(p['AB_episode']['totals'][k],p['AN_episode']['totals'][k]+p['NB_episode']['totals'][k]) if k in ('spent','argmax_gap') else None
            self.assertEqual(p['AB_open']['totals']['n'],180)

    def test_game_accounting(self):
        import csv
        if not (a.OUT / 'games.csv').exists():
            self.skipTest('requires regenerated game records')
        with open(a.OUT/'games.csv') as f:games=list(csv.DictReader(f))
        self.assertEqual(len(games),3600)
        for r in games:
            d=float(r['spent'])
            self.assertEqual(d,float(r['first'])+float(r['after']))
            self.assertEqual(d,float(r['fallback_failure_delta'])+float(r['passing_failure_delta']))
            self.assertEqual(float(r['first']),float(r['prefix_delta']))
            self.assertEqual(float(r['open_delta']),sum(float(r['open_'+k+'_delta']) for k in ['PF','FP','FF','PP']))
            if r['pair']=='AB':
                self.assertEqual(d,float(r['arm_aware'])-float(r['arm_blind']))
if __name__=='__main__':unittest.main()
