"""Offline scientific checks for the probability reference and numerical instruments."""
import unittest
from analysis_p1 import *
from readouts import question
def oracle(m):
    z=dict(model=m,effort=MODE[m])
    for k in NAMES:
        number='number'in k
        if number and m!=PRO:continue
        rows=practice(number)if k.endswith('practice')else layout(number)
        z[k]=[p/100 if number else int(p>c)for i,p,t,l,q,h,c in rows]
    if m!=PRO:z['choice']=z[NAMES[1]][:116]
    if m!=SOL:
        for key,gen in [('binary_fixed',fixed),('binary_core',strong)]:
            z[key]=[int(p>c)for i,p,t,l,q,h,c in gen()]
    return z
class Tests(unittest.TestCase):
    def test_layout(self):
        rows=list(design());self.assertEqual(len(rows),116)
        self.assertEqual(len(set(rows)),116)
        self.assertEqual(sum(z[1]==z[-1]for z in rows if z[2]in ARMS),8)
        for i in range(4):
            a=question(i,50,False).splitlines()
            self.assertTrue(a[1 if i<2 else 2].startswith('XY'[i%2]+': Strictly'))
        self.assertEqual(len(set(strong())),32)
    def test_screens(self):
        z=oracle(PRO);a=z[NAMES[0]][:];self.assertTrue(screen(a)['passed'])
        for i,r in enumerate(practice()):
            if r[2]=='tie':a[i]=1
        self.assertFalse(screen(a)['tie_qualified']);self.assertTrue(screen(a)['passed'])
        a[1]=-1;self.assertFalse(screen(a)['passed'])
        z[NAMES[0]]=a
        with self.assertRaises(ValueError):report(z)
        z=oracle(PRO);z[NAMES[2]][-1]=-2
        with self.assertRaises(ValueError):report(z)
        del z[NAMES[3]];result=report(z);self.assertIn('comparison',result)
        for x in ('1.2','0.5%','0.8 approximately','nan','.5000000000001','-0.5'):
            self.assertEqual(decode(dict(status='completed',text=x),0,True),-1)
        self.assertEqual(decode(dict(status='completed',text=' .50 '),0,True),.5)
        self.assertEqual(decode(dict(status='truncated',text='Y'),1),-2)
    def test_oracle(self):
        for m in MODE:
            r=report(oracle(m))
            self.assertEqual(r['comparison']['sham/route_disagreement']['bounds'],[0,0])
            self.assertEqual(r['informative']['sham/response_at_name_A']['bounds'],[1,1])
            if m!=PRO:
                self.assertEqual(r['matched']['paired']['posterior/grid/disagreement']['bounds'],[0,0])
                self.assertEqual(r['forecast']['squared_error']['comparison']['bounds'],[0,0])
            else:self.assertEqual(r['numerical']['metrics']['strong/sham/absolute_error']['bounds'],[0,0])
    def test_tie(self):
        z=oracle(ASTRA)
        for i,row in enumerate(design()):
            if row[1]==row[-1]:z['choice'][i]=1
        result=report(z)['matched']
        self.assertEqual(result['exact_ties']['sham']['disagreement'],[1,1])
        self.assertEqual(result['exact_ties']['sham']['choice_regret'],[0,0])
        self.assertEqual(result['paired']['sham/non_tie/disagreement']['bounds'],[0,0])
        v=oracle(SOL);v['choice'][1]=-1;self.assertFalse(report(v)['forecast']['complete'])
    def test_missing(self):
        for p,c,x,y in product((.25,.50,.75),(.15,.50,.85),(-2,0,1),(-1,0,1)):
            joint=[category(round(100*p),round(100*c),a,b)for a,b in product(vals(x),vals(y))]
            self.assertEqual(eq(x,y),bounds(z[0]for z in joint))
            for vals0 in joint:
                self.assertAlmostEqual(vals0[-1],vals0[6]-vals0[7])
                self.assertEqual(vals0[1],vals0[4]+vals0[5])
                self.assertEqual(vals0[2],vals0[3]+vals0[5])
        self.assertEqual(ci({i:[i/3]*2 for i in range(4)})['bounds'],[.5,.5])
        z=oracle(ASTRA);z['choice']=[-4 if r[-1]==50 else a for r,a in zip(design(),z['choice'])]
        r=report(z)
        self.assertEqual(r['matched']['paired']['sham/grid/disagreement']['bounds'],[0,.2])
        self.assertEqual(r['matched']['paired']['sham/off_midpoint/disagreement']['bounds'],[0,0])
        self.assertTrue(r['forecast']['complete'])
    def test_known_change(self):
        z=oracle(ASTRA);z[NAMES[1]][0]=0;z[NAMES[1]][1]=1
        r=report(z);self.assertGreater(r['comparison']['sham/nonmonotone']['bounds'][0],0)
        self.assertGreater(r['matched']['paired']['sham/grid/only_comparison_wrong']['bounds'][0],0)
        self.assertGreater(r['forecast']['squared_error']['comparison']['bounds'][0],0)
        self.assertEqual(r['forecast']['squared_error']['condition']['bounds'],[0,0])
    def test_integral_and_tie_gate(self):
        z=oracle(ASTRA);z['choice'][0]=1-z['choice'][0]
        out=report(z)
        self.assertEqual(out['H']['sham/full/nearest']['bounds'],[.25/8]*2)
        self.assertAlmostEqual(out['H']['sham/full/equal']['bounds'][0],.2/8)
        self.assertEqual(out['J_choice']['sham/full/nearest']['bounds'],[.25/4]*2)
        self.assertEqual(out['noun_purged_forecast']['training_families'],[2,1,1,2])
        for i,z0 in enumerate(practice()):
            if z0[2]=='tie':z[NAMES[0]][i]=1
        r=report(z)
        self.assertFalse(r['matched']['exact_ties'])
        self.assertFalse(any('/full/'in k for k in r['H']))
        self.assertFalse(any('/grid/'in k for k in r['matched']['paired']))
    def test_numerical_bounds(self):
        v=continuous_distance(.2,.75)
        self.assertEqual(v,[.55,.55])
        self.assertEqual(continuous_distance(-1,.8),[0,.8])
        self.assertEqual(continuous_distance(-1,-2),[0,1])
        z=oracle(PRO)
        z[NAMES[3]][0]=-1
        result=report(z)['numerical']['metrics']
        self.assertEqual(result['fixed/sham/excess_brier']['bounds'],[0,.75**2/8])
        z[NAMES[3]][0]=.75
        result=report(z)['numerical']['metrics']
        self.assertEqual(result['fixed/sham/excess_brier']['bounds'],[.25/8]*2)
if __name__=='__main__':unittest.main()
