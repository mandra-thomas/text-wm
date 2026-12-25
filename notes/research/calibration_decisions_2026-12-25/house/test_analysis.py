import unittest
from analyze import *
from itertools import product
class Check(unittest.TestCase):
    def test_all_small_panels(self):
        # Exhaust every two-family pairing on three distinct scores. Direct joint occupancy/cue payoff.
        for entry in product((-1,0,1),repeat=4):
            raw=np.array(entry).reshape((2,2))
            for l,prob in [(-2,.10),(-1,.25),(1,.75),(2,.90)]:
                x=oriented(raw,l)
                g,c=sweep(x)
                exhaustive=[]
                for t in g:
                    val=0
                    for a,b in raw:
                        for state in (0,1):
                            pa=prob if state else 1-prob
                            val+=(pa*(state if a>t else .5)+(1-pa)*(state if b>t else .5))/4
                    exhaustive.append(val)
                np.testing.assert_allclose(exhaustive,.5+payoff(l)*c.mean(axis=0),rtol=0,atol=1e-12)
                t,r=optimum(x,True)
                self.assertAlmostEqual(max(exhaustive),utility(x,t,payoff(l)))
                self.assertGreaterEqual(r,0)
                self.assertLessEqual(r,(x[:,0]>x[:,1]).mean())
    def test_gaps_without_shared_intersection(self):
        x=np.array([[1,0],[4,3]])
        self.assertEqual(optimum(x,True)[1],.5)
    def test_constants_ties_and_empty_gain(self):
        self.assertEqual(optimum(np.array([[1,1],[1,1]]),True),(np.inf,0))
        self.assertEqual(optimum(np.array([[4,0],[0,4]]),True),(np.inf,0))
        self.assertEqual(contrasts(np.array([[0,-1],[1,0]]),0).tolist(),[0,1])
    def test_sign_changes_and_shared_policy(self):
        x=np.array([[1,0],[1,0]])
        self.assertEqual(optimum(np.vstack([x,x[:,::-1]]),True)[1],0)
        self.assertEqual(optimum(x,True)[1],1)
    def test_object_purge(self):
        fs=M['families']
        for name,g,test,train in fit_masks(fs):
            self.assertFalse(any(f[name]==g and include for f,include in zip(fs,train)))
            for k in ('A','B'):
                a={f[k] for f,t in zip(fs,train) if t}
                b={f[c] for f,t in zip(fs,test) if t for c in ('A','B')}
                self.assertFalse(a&b)
    def test_numeric_ties(self):
        x,legacy=load()
        y=x[MODELS[1],'goal',-2]
        self.assertEqual((y>0).sum(axis=0).tolist(),[87,1])
        self.assertEqual((legacy[MODELS[1],-2]>0).sum(axis=0).tolist(),[90,1])
    def test_maxima(self):
        x,_=load()
        for l,net in [(-2,1),(-1,4)]:
            self.assertEqual([round(optimum(oriented(x[m,'goal',l],l),True)[1]*N) for m in MODELS],[0,0,0,0,0,net,0])
        q=oriented(x[MODELS[0],'reply',-2],-2)
        self.assertEqual(sum(q[:,0]>q[:,1]),1)
        self.assertEqual(optimum(q,True)[1],0)
    def test_qualifications(self):
        self.assertTrue(all(all(g[k] for k in ('G0','G1','G2')) for g in GATES.values()))
        self.assertEqual([g['G6a'] for g in GATES.values()],[True,True,False,True,False,False,False])
        self.assertFalse(GATES[MODELS[3]]['reply'])
if __name__=='__main__':unittest.main()
