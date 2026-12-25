import itertools
import unittest
from fractions import Fraction
from analysis import PRO,ASTRA,ORDER,analyze,strict,exact,N


class Tests(unittest.TestCase):
    def test_codes(self):
        for x in itertools.product([-3,-2,-1,0,1],repeat=4):
            outcomes=set()
            for v in itertools.product(*[(0,1) if t<0 else (t,) for t in x]):
                outcomes.add(int(v[0]<v[1] and v[2]>v[3]))
            self.assertEqual(set(strict(x)),outcomes)

    def test_exact(self):
        self.assertEqual(exact(0,0),1)
        self.assertEqual(exact(6,0),Fraction(1,32))
        self.assertEqual(exact(0,6),Fraction(1,32))
        self.assertEqual(exact(4,4),1)
        self.assertEqual(exact(8,1),Fraction(5,128))

    def test_adversarial(self):
        x={ASTRA:list(ORDER)*N,PRO:[0]*64}
        self.assertTrue(analyze(x)['astra_minus_pro']['confirmed'])
        x[PRO]=[-1]*64
        a=analyze(x)['astra_minus_pro']
        self.assertEqual(a['bounds'],[0,1])
        self.assertFalse(a['confirmed'])
        x[ASTRA]=[-2]*64
        self.assertEqual(len(analyze(x)['astra_minus_pro']['possible_discordances']),153)
        with self.assertRaises(ValueError):
            analyze({ASTRA:[0],PRO:[0]*64})

    def test_joint_completions(self):
        a=list(ORDER)
        x={ASTRA:a*14+[-1]*8,PRO:a*13+[0]*4+[-2]*8}
        d=analyze(x)['astra_minus_pro']
        counts=set()
        for p,q,r,s in itertools.product([0,1],repeat=4):
            counts.add((1+(p>q)+(r>s),(p<q)+(r<s)))
        self.assertEqual(d['possible_discordances'],sorted(map(list,counts)))
        self.assertEqual(d['bounds'],[-1/16,3/16])


if __name__=='__main__':
    unittest.main()
