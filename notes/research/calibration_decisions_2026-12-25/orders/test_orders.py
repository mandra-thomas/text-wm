import unittest
import numpy as np
from evaluate import (choose,key, EnvState,decision,project,order,physical,weights,
                      diff,load,execute,ROOT,read,TAU,replay)
class OrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules,cls.panel=load()
    def setUp(self):
        self.sp,self.table,self.diag=self.panel[0]
        self.st=EnvState(self.sp,list(self.sp.initial_inv))
        self.pub=project(self.sp)
        self.acts=order(self.pub,[],'N')
    def test_ties_and_bypass(self):
        for p,t in TAU.items():
            keys=[key(self.st.messages_for(a,p)) for a in self.acts]
            table=dict.fromkeys(keys,t)
            self.assertEqual(choose(self.st,self.acts,p,table)[:2],(0,'fallback'))
            table[keys[1]]+=1/64; table[keys[-1]]+=1.0
            self.assertEqual(choose(self.st,self.acts,p,table)[:2],(1,'passed'))
            self.assertEqual(choose(self.st,self.acts[:1],p,{})[:2],(0,'single'))
    def test_missing_stops_even_after_pass(self):
        record=replay(self.sp,{},self.diag,'uniform',None,'shown',{})
        self.assertEqual((record['trace'],record['lo'],record['hi']),([],4,9))
        self.assertEqual(len(record['missing']),4)
        table={key(self.st.messages_for(self.acts[0],'aware')):10}
        self.assertEqual(choose(self.st,self.acts,'aware',table)[:2],(None,'missing'))
    def test_cannot_borrow_other_prompt_or_history(self):
        key0=key(self.st.messages_for(self.acts[0],'blind'))
        self.assertNotEqual(key0,key(self.st.messages_for(self.acts[0],'aware')))
        self.st.step(self.acts[0])
        self.assertNotEqual(key0,key(self.st.messages_for(self.acts[0],'blind')))
    def test_failure_trigger(self):
        def go(h): return decision(self.pub,h,'a','escalate',self.rules['escalate'])
        self.assertEqual(go([]),self.acts)
        history=[(self.acts[0],'Nothing happens.'),(self.acts[-1],'You gather 1 reed.')]
        self.assertEqual(go(history),order(self.pub,history,'N'))
        history+=[(self.acts[1],'Nothing happens.')]
        self.assertEqual(go(history),order(self.pub,history,'P'))
        self.assertNotEqual(go(history),order(self.pub,history,'N'))
    def test_same_draw_and_menu(self):
        for rule,param in self.rules.items():
            a=decision(self.pub,[],'test',rule,param)
            self.assertEqual(a,decision(self.pub,[],'test',rule,param))
            self.assertEqual(sorted(a),sorted(self.acts))
    def test_endpoint_subtraction(self):
        self.assertEqual(diff(np.array([[3,7]]),np.array([[2,4]])).tolist(),[[-1,5]])
    def test_paired_stratum_counts(self):
        w=weights(30)
        np.testing.assert_allclose(w.reshape(-1,6,30).sum(axis=2),1/6)
    def test_saved_counts(self):
        rows=read(ROOT/'episodes_games.json')
        for r,info in read(ROOT/'episodes.json').items():
            for a,v in info['counts'].items():
                self.assertEqual(v['complete'],sum(g['results'][r][a]['complete'] for g in rows))
                self.assertEqual(v['frontier'],sum(len(g['results'][r][a]['missing']) for g in rows))
                self.assertTrue(all(g['results'][r][a]['hi']<={2:14,3:22,4:32}[g['depth']] for g in rows))
if __name__=='__main__': unittest.main()
