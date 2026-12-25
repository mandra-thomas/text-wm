"""Offline tests for the fixed secondary diagnostic."""
from itertools import product
import unittest
from fractions import Fraction as F
from same_prompt import *

class Tests(unittest.TestCase):
    def test_layout(self):
        rows=list(design())
        self.assertEqual(len(set(rows)),12)
        for p in LEVELS:
            sub=[x for x in rows if x[1]==p]
            self.assertEqual(len(sub),4)
            self.assertEqual({(x[2],x[3]) for x in sub},set(product(ARMS,(-2,2))))
            self.assertEqual(Counter(x[4] for x in sub),{'A':2,'B':2})
    def test_contrast(self):
        for x,y,X,Y in product((0,1),repeat=4):
            z=scores(x,y,X,Y)
            self.assertEqual(z['excess'],(x-y)*(X-Y))
        for p,q in product([F(i,4) for i in range(5)],repeat=2):
            total=F(0)
            for v in product((0,1),repeat=4):
                weight=F(1)
                for a,t in zip(v,(p,q,p,q)):weight*=t if a else 1-t
                total+=weight*int(scores(*v)['excess'])
            self.assertEqual(total,(p-q)**2)
    def test_partial(self):
        for v in product((0,1,-2),repeat=4):
            z=cell(v)
            feasible=[x for x in product((0,1),repeat=4) if all(y<0 or y==a for a,y in zip(x,v))]
            contrasts=[(x-y)*(X-Y) for x,y,X,Y in feasible]
            self.assertEqual(z['excess'],[min(contrasts),max(contrasts)])
        self.assertEqual(cell((1,0,0,1))['excess'],[-1,-1])
    def test_integrity(self):
        z=dict(model='gpt-6.3-astra',effort='low',draw0=[0,1,0,0]*3,draw1=[0,1,0,0]*3)
        r=analyze(z)['average']
        self.assertEqual(r['sham']['excess'],[1,1])
        self.assertEqual(r['supply_minus_sham']['excess'],[-1,-1])
        for bad in (dict(z,draw1=[1]*11),dict(z,draw1=[False]*12),dict(z,effort='none'),dict(z,raw='extra')):
            with self.assertRaises(ValueError):analyze(bad)
if __name__=='__main__':unittest.main()
