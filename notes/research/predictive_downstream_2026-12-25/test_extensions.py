import unittest
from itertools import product

import numpy as np

import episode
import forecast
from wf.research.ds_pa.dep_env import EnvState


class TestForks(unittest.TestCase):
    def setUp(self):
        self.spec = episode.build_specs(1,20261218)[0]
        self.start = EnvState(self.spec,list(self.spec.initial_inv))
        self.cap = episode.BUDGETS[self.spec.depth]

    def test_physical_bounds_contain_every_legal_completion(self):
        def walk(state):
            if state.won:
                return [(0,0)]
            menu = episode.topdown_chain_candidates(self.spec,state.history)
            q = len(menu) if len(menu)>1 else 0
            results = []
            for a in menu:
                after = state.copy()
                after.step(a)
                results.extend((1+s,q+k) for s,k in walk(after))
            return results
        truth = walk(self.start)
        a,b,c = episode.legal_extrema(self.start,{})
        self.assertEqual((a,b,c),(min(s for s,_ in truth),max(s for s,_ in truth),max(q for _,q in truth)))
        self.assertEqual(a,self.start.cost_to_go())

    def test_missing_score_keeps_full_bounds(self):
        menu = episode.topdown_chain_candidates(self.spec,self.start.history)
        self.assertGreater(len(menu),1)
        after = self.start.copy()
        expected = episode.legal_extrema(after,{})
        a,b,missing = episode.advance(after,'aware',{},dict(aware=0),self.cap,{})
        self.assertEqual((a,b),expected[:2])
        self.assertEqual(len(missing[2]),len(menu))
        self.assertEqual(missing[0],tuple(self.start.history))

    def test_fork_symmetry_and_identical_policy(self):
        thresholds = {'aware':0,'blind':0}
        paths, cache = {}, {}
        for line in thresholds:
            state, path = self.start.copy(), []
            while not state.won:
                menu = episode.topdown_chain_candidates(self.spec,state.history)
                index = (next((i for i,a in enumerate(menu) if state.is_feasible(a)),0)
                         if line=='blind' else 0)
                if len(menu)>1:
                    values = np.full(len(menu),-1.)
                    values[index] = 1.
                    cache[(tuple(state.history),line)] = tuple(values)
                action = menu[index]
                path.append((state.copy(),action,episode.cost(state,action)))
                state.step(action)
            paths[line] = path,0
        one = episode.compare(paths,'aware','blind',cache,thresholds,self.cap,{})
        two = episode.compare(paths,'blind','aware',cache,thresholds,self.cap,{})
        same = episode.compare(paths,'blind','blind',cache,thresholds,self.cap,{})
        self.assertEqual(one['spent'],-two['spent'])
        self.assertEqual(one['first'],-two['first'])
        self.assertEqual(one['interaction_lo'],two['interaction_lo'])
        self.assertEqual(one['continuation_lo']-one['spent'],two['initial_lo'])
        self.assertEqual(same['spent'],0)
        self.assertEqual(same['ref_path_known'],len(paths['blind'][0]))
        self.assertEqual(same['interaction_hi'],0)


class TestForecast(unittest.TestCase):
    def test_strict_threshold_first_choice_and_fallback(self):
        scores = np.asarray([[0,1,3,2,1],[0,-1,-2,-3,-4]])
        np.testing.assert_array_equal(forecast.select(scores,0),[1,0])

    def test_independent_equals_enumeration(self):
        a = np.asarray([[.2,.4,.8,.6,.1],[1,0,0,0,1],[0,0,0,0,0]])
        truth = np.zeros_like(a)
        for yes in product([False,True],repeat=5):
            mask = np.asarray(yes)
            j = int(np.argmax(mask))
            truth[:,j] += np.prod(np.where(mask,a,1-a),axis=1)
        np.testing.assert_allclose(forecast.independent_probabilities(a),truth)

    def test_coherent_partition(self):
        p = np.array([[.1,.2,.3,.15,.25],[0,0,0,0,1]])
        c = np.array([[0,0,1,1,0],[0,1,1,0,0]])
        j = np.array([0,1])
        event = forecast.event_distribution(p,c,j)
        np.testing.assert_allclose(event,[[.1,.45,.45,0],[0,0,0,1]])
        np.testing.assert_allclose(event[:,2]-event[:,3],(p*c).sum(1)-c[np.arange(2),j])

    def test_empty_head_and_ridge_constants(self):
        x = np.empty((0,2))
        np.testing.assert_allclose(forecast.categorical(x,np.array([],int),np.array([]),
                                                        np.zeros((2,2)),2),.5)
        np.testing.assert_allclose(forecast.ridge(np.ones((3,2)),np.full(3,.3),np.ones(3),
                                                np.full((2,2),100)),.3)


if __name__=='__main__':
    unittest.main()
