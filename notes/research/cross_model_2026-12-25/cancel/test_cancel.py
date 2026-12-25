import csv, json,unittest,subprocess
from pathlib import Path
import numpy as np
from stats import summary,thresholds,win,counts,cancel,N
from inputs import D,COMMIT
def read(name):
    with (D/name).open() as f:return list(csv.DictReader(f))
class Test(unittest.TestCase):
    def test_cancel(self):
        self.assertEqual(cancel(0,5),1)
        self.assertEqual(cancel(-5,5),0)
        self.assertTrue(np.isnan(cancel(0,0)))
    def test_switch(self):
        s=np.array([-1.,1.,-1.,1.]); y=np.array([0,0,1,1],bool)
        r,v=summary(s,-s,y,np.arange(4))
        self.assertEqual((r['harm'],r['repair'],r['Cdecision']),(2,2,1))
        self.assertEqual((r['net'],r['turnover']),(0,1))
        r,v=summary(s,s,y,np.arange(4))
        self.assertEqual((r['Cdecision_valid'],r['Cscore_valid']),(0,0))
    def test_threshold(self):
        x=thresholds(np.array([0.,1.,-1.]),np.array([1.,0.,-2.]),np.zeros(3,bool),[0])[0]
        self.assertEqual((x['harm'],x['repair'],x['tie_switches']),(1,1,2))
    def test_pairing(self):
        g=np.array([0,0,1,1,2,2]); y=np.array([False,True]*3)
        a=np.array([0.,0.,1.,3.,5.,1.]);b=np.array([3.,7.,2.,0.,1.,3.])
        r,v=summary(a,b,y,g,0.,(np.array([1,3,5]),np.array([0,2,4])))
        self.assertEqual(r['rank0'],.5)
        for j in range(20):
            ix=np.repeat(np.arange(6),counts(3)[j,g].astype(int))
            z=y[ix]
            for k,s in enumerate([a,b]):
                t=s[ix]
                self.assertAlmostEqual(v['auc'+str(k)][j],win(t[z,None],t[~z]).mean())
            self.assertAlmostEqual(v['separation'][j],(b-a)[ix][z].mean()-(b-a)[ix][~z].mean())
    def test_failures(self):
        r=read('failure_results.csv')
        primary=[x for x in r if x['readout']=='full' and x['arm']=='aligned' and x['ref']=='swapped' and x['status']=='qualified']
        self.assertEqual((len(primary),sum(float(x['signed'])>0 for x in primary)),(14,13))
        self.assertTrue(all(x['n']=='4666' and x['games']=='125' for x in r))
    def test_bridge(self):
        src=json.loads(subprocess.check_output(['git','show',COMMIT+':notes/research/measurement_2026-12-23/core/metrics.json']))['cells']
        seen=set()
        for x in read('results.csv'):
            if x['study']!='X1':continue
            key='/'.join([x['history'].replace('mention','mention_matched'),x['model'],x['readout'],x['arm']+'-'+x['ref']])
            r=src[key];seen.add(key)
            for values,pairs in [(r['shifts']['pooled'],[('signed','B'),('absolute','I')]),(r['outcome_decomposition'],[('success','delta_success'),('failure','delta_failure'),('auc0','auc0'),('auc1','auc1'),('dauc','auc_change'),('rank0','pair_concordance0'),('rank1','pair_concordance1'),('drank','pair_concordance_change')]),(r['thresholds']['0.0'],[('harm_rate','H'),('repair_rate','Q'),('net','error_change'),('turnover','flip')])]:
                for k,q in pairs:
                    self.assertAlmostEqual(float(x[k]),values[q]['estimate'],places=11)
        self.assertEqual(seen,set(src))
    def test_examples(self):
        r=read('results.csv')
        def get(model,arm,history='original'):
            return next(x for x in r if x['study']=='X1' and x['model']==model and x['history']==history and x['readout']=='full' and x['ref']=='absent' and x['arm']==arm)
        x=get('llama3.1-8b','swapped')
        self.assertEqual([round(float(x[k]),3) for k in ('failure','success','signed','auc0','auc1')],[1.54,-1.531,.005,.995,.952])
        self.assertEqual((x['harm'],x['repair']),('45','4'))
        x=get('llama3.1-8b','swapped','mention')
        self.assertEqual((x['harm'],x['repair']),('3','3'))
        x=get('mistral-7b-v0.3','aligned')
        self.assertEqual((x['harm'],x['repair']),('34','32'))
    def test_all_rows(self):
        for prefix,total in [('',363),('failure_',90),('omission_',12)]:
            r=read(prefix+'results.csv')
            self.assertEqual(len(r),total)
            for x in r:
                self.assertEqual(int(x['signed_valid']),N)
                n,h,q=(int(x[k]) for k in ('n','harm','repair'))
                self.assertAlmostEqual(float(x['net']),(h-q)/n)
                self.assertAlmostEqual(float(x['turnover']),(h+q)/n)
                if h+q:self.assertAlmostEqual(float(x['Cdecision']),1-abs(h-q)/(h+q))
                else:self.assertEqual(x['Cdecision'],'')
                if x.get('auc0'):
                    self.assertAlmostEqual(float(x['dauc']),float(x['auc1'])-float(x['auc0']))
                    self.assertAlmostEqual(float(x['separation']),float(x['success'])-float(x['failure']))
if __name__=='__main__': unittest.main()
