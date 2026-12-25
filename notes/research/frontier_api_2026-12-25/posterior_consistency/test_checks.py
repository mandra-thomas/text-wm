import itertools,unittest
import audit,ordering
from fractions import Fraction

class AuditTests(unittest.TestCase):
    def test_route_bounds(self):
        self.assertEqual(audit.discrepancy([0,0,1,1],True),(2/3,2/3))
        self.assertAlmostEqual(audit.discrepancy([0,1,None,None],False)[0],1/3)
        self.assertEqual(audit.discrepancy([0,1,None,None],True),(1/2,2/3))
        self.assertEqual(audit.discrepancy([None]*4,True),(0,2/3))
    def test_cutoff(self):
        for rev in [True,False]:
            for flat in itertools.product([0,1,None],repeat=4):
                pairs=[flat[:2],flat[2:]];lo,hi=ordering.ceiling(pairs,rev)
                for choices in itertools.product([-2,0,1,3],repeat=flat.count(None)):
                    it=iter(choices);full=[x if x is not None else next(it) for x in flat]
                    candidates=[.5+.1*sum((1 if (i%2==int(rev)) else -1) for i,x in enumerate(full) if x>c) for c in [-3,-2,0,1,3]]
                    value=max(candidates)
                    self.assertLessEqual(lo,value+1e-12);self.assertGreaterEqual(hi,value-1e-12)
                    if None not in flat:self.assertAlmostEqual(lo,value);self.assertAlmostEqual(hi,value)
    def test_threshold_identity_independently(self):
        for p,c in itertools.product(map(Fraction,['0','1/4','1/2','3/4','1']),repeat=2):
            # Regret is nonzero only between the two cutoffs. Integrate the
            # affine expected utility difference exactly on that interval.
            a,b=sorted([p,c]);v=(b-a)*(abs(a-p)+abs(b-p))/2
            self.assertEqual(v,(p-c)**2/2)

    def test_fit_and_purge(self):
        import readout_link
        labels=['a','b','c','d','e','f','g','h']
        names={f:{f,'X'+f} for f in labels};names['b']={'a','b'}
        observed={f:(i/10,i/10) for i,f in enumerate(labels)}
        rows={'c':{'decision':observed,'prediction':observed}}
        obj=readout_link.study(rows,names)['c']
        self.assertEqual(obj['folds'][0]['training'],6)
        self.assertLess(obj['mse'],obj['training_mean_mse'])
        other=observed.copy();other['a']=(0,1)
        self.assertIn('unidentified',readout_link.study({'c':{'decision':other,'prediction':observed}},names)['c']['status'])
