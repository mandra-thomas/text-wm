"""Network-free scientific checks. No prompts from evaluation are required."""
from fractions import Fraction as F
from itertools import product
import unittest
from threshold_design import MODELS, GRID, practice, design
from threshold_analysis import curve, pair, area, loss, screen, summary, leave_out

class Checks(unittest.TestCase):
    def test_integral_identity(self):
        # Independent midpoint quadrature is exact for linear pieces on this grid.
        # Integer arithmetic is in hundredths of a payoff, over 100 equally wide bins.
        for p,t in product(range(101),repeat=2):
            total=sum(max(2*p,2*k+1)-(2*p if k<t else 2*k+1) for k in range(100))
            self.assertEqual(total,(t-p)**2)
            self.assertEqual(area(F(p,100),1,F(0),F(t,100))+area(F(p,100),0,F(t,100),F(1)),F(total,20000))
        p=F(23,100)
        rates=[F(3,4),F(1,4),F(1,2),F(1,10)]
        actual=sum(area(p,a,F(i,4),F(i+1,4)) for i,a in enumerate(rates))
        direct=sum(loss(p,F(2*i+1,200),rates[i//25]) for i in range(100))/100
        self.assertEqual(actual,direct)

    def test_missing_and_nonmonotone(self):
        cs=[F(c,100) for c in GRID]
        all_rows={x:curve(F(1,4),cs,list(x)) for x in product((0,1),repeat=5)}
        for v in product((-1,0,1),repeat=5):
            z=curve(F(1,4),cs,list(v))
            compatible=[r for x,r in all_rows.items() if all(a<0 or a==b for a,b in zip(v,x))]
            for k in ['grid_regret','nearest_regret','nearest_attempt','increasing_pairs','violates_monotonicity']:
                self.assertEqual(z[k],[min(r[k][0] for r in compatible),max(r[k][1] for r in compatible)])
            cutoffs=[r['compatible_cutoff'] for r in compatible if r['compatible_cutoff'] is not None]
            self.assertEqual(z['compatible_cutoff'],[min(x[0] for x in cutoffs),max(x[1] for x in cutoffs)] if cutoffs else None)
        self.assertIsNone(curve(F(1,4),cs,[1,0,1,0,0])['compatible_cutoff'])
        self.assertEqual(loss(.5,.5,0),loss(.5,.5,1))
        self.assertEqual(pair([1]*5,[0]*5,cs)['nearest_disagreement'],[1,1])
        self.assertEqual(leave_out(cs,[1,1,0,0,0]),{'ambiguous':2,'correct':3})

    def test_practice(self):
        rows=list(practice());expected=[int(r['p']>r['c']) for r in rows]
        self.assertEqual(screen(expected)['by_threshold'],[4]*4)
        for c in set(r['c'] for r in rows):
            group=[r for r in rows if r['c']==c]
            self.assertEqual(len({(r['attempt_label'],r['attempt_first']) for r in group}),4)
            self.assertEqual(sum(r['p']>c for r in group),2)
        bad=expected[:];bad[0]=1-bad[0];self.assertTrue(screen(bad)['passed'])
        bad[1]=1-bad[1];self.assertFalse(screen(bad)['passed'])
        bad=expected[:];bad[-1]=-2;self.assertFalse(screen(bad)['passed'])
        with self.assertRaises(ValueError):summary(dict(model=MODELS[0],practice=bad,grid=[1]*88))

    def test_oracle_and_route(self):
        obj=dict(model=MODELS[0],practice=[int(r['p']>r['c']) for r in practice()],
                 grid=[int(p>c) for i,p,l,q,h,t,c in design() if c!=50],
                 anchors=[int(p>c) for i,p,l,q,h,t,c in design() if c==50],predictions=[0]*16)
        z=summary(obj)
        self.assertEqual(len(z['curves']),28)
        for g in z['groups'].values():self.assertEqual(g['grid_regret'],[0,0])
        self.assertEqual(z['paired']['sham']['grid_disagreement'],[0,0])
        other=dict(obj);other['grid']=[int(l==2) if t=='sham' else int(p>c) for i,p,l,q,h,t,c in design() if c!=50]
        other['anchors']=[int(l==2) if t=='sham' else int(p>c) for i,p,l,q,h,t,c in design() if c==50]
        self.assertEqual(summary(other)['paired']['supply_minus_sham']['nearest_disagreement'],[-1,-1])
        del obj['anchors'];z=summary(obj)
        self.assertEqual(z['anchor_rows'],0);self.assertEqual(z['groups']['sham']['away_from_half_regret'],[0,0])
        self.assertGreater(z['groups']['sham']['grid_regret'][1],0)

if __name__=='__main__':unittest.main()
