"""Independent scalar replay, synthetic degeneracy, matching, and output integrity."""
import csv,json,unittest
from pathlib import Path
from collections import defaultdict
import numpy as np
import curves as c

def scalar(panel,score,cut,weights):
    v=np.zeros(9)
    for row,s,w in zip(panel,score,weights):
        f=row['feasible']
        accepted=[j for j,x in enumerate(s) if x>cut]
        a=accepted[0] if accepted else 0
        fail=int(not f[a])
        nf=sum(f[j] for j in accepted)
        v+=w*np.asarray([len(accepted),nf,len(accepted)-nf,int(bool(accepted)),int(not accepted),
                            fail*int(bool(accepted)),fail*int(not accepted),fail,row['regret'][a]])
    return v

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads(Path('openings.json').read_text())
        cls.panel=cls.data['panel']
        cls.weight=c.draws(cls.panel,2)
    def test_scalar_all_arms(self):
        for rec in self.data['models'].values():
            for p,s in rec['scores'].items():
                cuts,stats,ties,*_=c.design(self.panel,s)
                self.assertEqual(ties.sum(),1019)
                for cut in list(rec['cutoffs'].values())+[np.inf,-np.inf,*cuts[::59]]:
                    j=next(i for i,t in enumerate(cuts) if t<=cut)
                    np.testing.assert_array_equal(self.weight[1]@stats[:,j],scalar(self.panel,s,cut,self.weight[1]))
                    np.testing.assert_array_equal(stats[:,j].sum(0),scalar(self.panel,s,cut,self.weight[0]))
    def test_exact_ties_and_plateaus(self):
        panel=[dict(feasible=[False,True,True],regret=[1,0,0])]*2
        score=[[2,2,1],[1,3,2]]
        cuts,stats,ties,v,f,bad=c.design(panel,score)
        np.testing.assert_array_equal(cuts,[3,2,1,-np.inf])
        np.testing.assert_array_equal(ties,[1,3,2,0])
        np.testing.assert_array_equal(stats[:,1,7],[1,0])
        np.testing.assert_array_equal(stats[:,2,7],[1,0])
        np.testing.assert_array_equal(stats[:,-1,7],[1,1])
        r,n=c.ranking(v,f,bad,np.ones((1,2)))
        self.assertEqual(n['top_tied'],1)
        self.assertEqual(n['final_ties'],1)
        self.assertEqual(r[0,0],.625)
        self.assertEqual(r[0,3],.5)
        self.assertEqual(r[0,5],.6875)
        self.assertEqual(c.knots(np.array([0,0,1]),'strictest').tolist(),[0,2])
        self.assertEqual(c.knots(np.array([0,0,1]),'permissive').tolist(),[1,2])
    def test_independent_bootstrap(self):
        score=self.data['models']['qwen3.5-9b']['scores']['aware']
        stat=c.design(self.panel,score)[1]
        actual=c.boot(stat,self.weight)
        w=self.weight[2]
        # Enumerate only score cutoffs that survive resampling.
        thresholds=sorted(set(x for s,k in zip(score,w) if k for x in s),reverse=True)+[-np.inf]
        rec=np.stack([scalar(self.panel,score,t,w) for t in thresholds])
        for j,col in enumerate([0,2,3]):
            groups=defaultdict(list)
            for row in rec:groups[row[col]/rec[-1,col]].append(row[7]/sum(w))
            for r,idx in enumerate([0,-1]):
                for i,q in enumerate(c.GRID):
                    lo=max(t for t in groups if t<=q)
                    hi=min(t for t in groups if t>=q)
                    a=(q-lo)/(hi-lo) if hi!=lo else 0.
                    want=(1-a)*groups[lo][idx]+a*groups[hi][idx]
                    self.assertAlmostEqual(actual[2,r,j,i],want,places=11)
    def test_balanced_draws(self):
        for row in self.weight:
            bins=defaultdict(int)
            for g,w in zip(self.panel,row):bins[g['depth'],g['obs']]+=w
            self.assertEqual(sorted(bins.values()),[30]*6)
    def test_outputs(self):
        result=Path('results')
        with (result/'mixtures.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),4*4*3*2*101)
        for row in rows:
            self.assertAlmostEqual(float(row['q']),float(row[row['axis']]))
            self.assertAlmostEqual(float(row['failure_pass'])+float(row['failure_default']),float(row['failure']))
            self.assertAlmostEqual(float(row['failure_default']),1.-float(row['coverage']))
        with (result/'differences.csv').open() as f:rows=list(csv.DictReader(f))
        by_id={(row['model'],row['representative'],row['axis'],row['q'],row['contrast']):float(row['difference']) for row in rows}
        for row in rows:
            if row['contrast']!='aware-blind':continue
            k=(row['model'],row['representative'],row['axis'],row['q'])
            self.assertAlmostEqual(by_id[k+('aware-neutral',)]-by_id[k+('blind-neutral',)],float(row['difference']))
            self.assertTrue(float(row['global_lo'])<=float(row['difference'])<=float(row['global_hi']))
            if .05<=float(row['q'])<=.95:
                self.assertTrue(float(row['central_lo'])<=float(row['difference'])<=float(row['central_hi']))
    def test_original_cells(self):
        with Path('results/anchors.csv').open() as f:
            data={(row['prompt'],row['cutoff_source']):(int(row['failures']),int(row['defaults'])) for row in csv.DictReader(f) if row['model']=='qwen3.5-9b'}
        self.assertEqual([data[p,t] for t in ('blind','aware') for p in ('blind','aware')],[(18,9),(125,0),(166,166),(140,88)])
if __name__=='__main__':unittest.main()
