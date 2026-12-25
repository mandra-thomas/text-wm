import itertools,unittest
from math import comb
from fractions import Fraction
from analysis_p2 import paired_test,randomization,held,gate,eq_rule,analyze,READOUTS
def mock():
    return [dict(partition='confirmation',family=i,readout=r,signal='empty' if i<15 else 'present',
                 objective=g,law='random',display='supplied',variant='main',draw=0,
                 p=25 if i<15 else 75,positive_first=i%2==0,
                 answer=int(g=='favor') if r=='ordinary' else int(i>=15))
            for i in range(30) for r in READOUTS for g in ('favor','oppose')]
class Checks(unittest.TestCase):
    def test_primary(self):
        x=mock();res=held(x)
        self.assertEqual(res['interaction']['bounds'],[1.,1.])
        self.assertEqual(res['interaction']['p_range'],[2/2**30]*2)
        self.assertTrue(res['interaction']['positive_test'])
        self.assertTrue(res['by_readout']['comparison']['equivalence']['equivalent'])
        self.assertFalse(res['by_readout']['ordinary']['equivalence']['equivalent'])
        for rec in x:rec['answer']=-2
        res=held(x)['interaction']
        self.assertEqual(res['bounds'],[-2.,2.])
        self.assertEqual(res['p_range'][1],1.)
        self.assertFalse(res['equivalence']['equivalent'])
        self.assertFalse(res['positive_test'])
    def test_no_partial(self):
        with self.assertRaises(ValueError):held(mock()[:-1])
        with self.assertRaises(ValueError):analyze({'obj2_confirmation':mock()})
        z=mock();z[1]=z[0]
        with self.assertRaises(ValueError):held(z)
    def test_exact(self):
        for n in range(7):
            for j in range(n+1):
                support=[1]*(n-j)+[2]*j
                sums=[sum(y*z for y,z in zip(q,support))for q in itertools.product([-1,1],repeat=n)]
                for x in set(sums):
                    p=Fraction(sum(abs(y)>=abs(x) for y in sums),2**n)
                    self.assertEqual(randomization(x,n-j,j),p)
        self.assertEqual(randomization(6,6,0),Fraction(1,32))
        self.assertEqual(randomization(5,5,0),Fraction(1,16))
    def test_bounds(self):
        self.assertFalse(eq_rule([{0}]*28)['equivalent'])
        self.assertTrue(eq_rule([{0}]*30,2)['equivalent'])
        self.assertFalse(eq_rule([{0}]*29+[{0,1}],2)['equivalent'])
        self.assertFalse(paired_test([{1}]*5+[{0,1}]+[{0}]*24)['positive_test'])
        self.assertTrue(paired_test([{1}]*6+[{0,1}]+[{0}]*23)['positive_test'])
    def test_power(self):
        self.assertAlmostEqual(sum(comb(30,k)*.25**k*.75**(30-k)for k in range(6,31)),.7974019257778622)
if __name__=='__main__':unittest.main()
