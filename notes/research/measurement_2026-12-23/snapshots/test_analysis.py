import unittest
import numpy as np
from analyze import shifts,decisions,auc,variance,holm,signflip_p,margin_target,apply_target,weight_summary,paired_summary,estimate

class Measures(unittest.TestCase):
 def test_cancellation_and_attenuation(self):
  w=np.ones((2,4));d=np.array([-2,-1,1,2.]);s=shifts(d,w)
  self.assertEqual(s['B'][0],0);self.assertEqual(s['I'][0],1.5);self.assertEqual(s['K'][0],1.5)
  for name in ['I','R_rms','P','N','K']:np.testing.assert_allclose(shifts(d/2,w)[name],s[name]/2)
  self.assertTrue(np.isnan(shifts(np.zeros(4),w)['C'][0]))
 def test_offsetting_error_and_ties(self):
  y=np.array([0,0,1,1,0,1,0,1])
  a=np.array([-1,1,1,-1,0,0,-1,1.]);b=np.array([1,-1,-1,1,1,1,0,0.]);w=np.ones((3,8))
  v,t=decisions(a,b,y,0,w)
  self.assertEqual(v['H'][0],.5);self.assertEqual(v['Q'][0],.375)
  self.assertEqual(v['H_ties'][0],.25);self.assertEqual(v['Q_ties'][0],.125)
  self.assertEqual(t['either_tie'],4);self.assertEqual(t['strict_crossings'],4)
  self.assertEqual(v['error_change'][0],.125)
  self.assertEqual(v['H_endpoints_gt_0.5'][0],.25)
 def test_weighted_auc(self):
  y=np.array([0,1,0,1]);s=np.array([0.,0,2,3]);w=np.array([[1,1,1,1],[3,2,1,4]])
  for j in range(len(w)):
   ids=np.repeat(np.arange(4),w[j]);ss=s[ids];yy=y[ids]
   comparisons=ss[yy==1,None]-ss[yy==0]
   expected=np.mean((comparisons>0)+.5*(comparisons==0))
   self.assertAlmostEqual(auc(y,s,w)[j],expected)
 def test_variance_and_cancellation_partition(self):
  d=np.array([-4,-2,2,4.]);v=variance(d,['a','a','b','b'])
  self.assertEqual(v['between'],9);self.assertEqual(v['within'],1)
  self.assertEqual(v['cancellation_between'],3);self.assertEqual(v['cancellation_within'],0)
  v=variance(d,['a','b','a','b'])
  self.assertEqual(v['cancellation_total'],v['cancellation_between']+v['cancellation_within'])
 def test_cluster_weights(self):
  g=np.array([0,0,1]);counts=np.array([[1,1],[2,0],[0,2]])
  s=shifts(np.array([1,3,8]),counts[:,g])
  np.testing.assert_allclose(s['B'],[4,2,8])
 def test_multiplicity_and_null(self):
  self.assertEqual(holm({'a':.01,'b':.03,'c':.04}),{'a':.03,'b':.06,'c':.06})
  self.assertEqual(signflip_p(np.zeros(3),np.array([0,0,1]),np.ones((9,2))),1)

class MarginTests(unittest.TestCase):
 def test_target_support_and_bootstrap(self):
  # Six games per class, models have unequal frequencies and one unsupported bin.
  y=np.zeros(12,int);g=np.repeat(np.arange(6),2)
  a=np.array([3,3,3,3,3,3,3,3,3,4,4,5]);b=np.array([3,4,3,4,3,4,3,4,3,4,4,5])
  sup,t,h,n=margin_target({'a':a,'b':b},y,g,0)
  np.testing.assert_array_equal(sup,[False,False,False,True,False,False]);self.assertEqual(t[3],1)
  self.assertEqual(n['a'][3],5)
  # Two supported bins under explicit lower test minimum: mixture before restriction.
  sup,t,h,n=margin_target({'a':a,'b':b},y,g,0,min_games=2)
  np.testing.assert_allclose(t,[0,0,0,7/11,4/11,0])
  harm=np.array([0,1]*6);w=np.vstack([np.ones(12),np.repeat([0,0,0,0,0,6],2)])
  v,iw=apply_target(harm,a,y==0,t,w)
  self.assertAlmostEqual(v[0],t[3]*4/9+t[4]*.5)
  self.assertTrue(np.isnan(v[1]));self.assertAlmostEqual(iw.sum(),1)
  ws=weight_summary(iw,g)
  self.assertAlmostEqual(ws['game_effective_n'],1/sum(np.bincount(g,weights=iw)**2))
  joined=paired_summary({'a':v,'b':np.array([.2,.1])})
  self.assertEqual(joined['joint_valid_bootstrap'],0)
 def test_invalid_threshold_and_tie_support(self):
  v=np.ones(21);v[1]=np.nan
  self.assertIsNotNone(estimate(v)['ci95'])
  v[2]=np.nan;self.assertIsNone(estimate(v)['ci95'])
  g=np.arange(6);y=np.zeros(6,int);bins={x:np.full(6,2) for x in ['a','b']}
  sup,t,_,_=margin_target(bins,y,g,0)
  self.assertFalse(np.any(sup[3:]))
  # A zero-margin failure may nevertheless incur convention-based corruption.
  vv,_=apply_target(np.ones(6),bins['a'],y==0,t,np.ones((2,6)))
  self.assertEqual(vv[0],1)

if __name__=='__main__': unittest.main()
