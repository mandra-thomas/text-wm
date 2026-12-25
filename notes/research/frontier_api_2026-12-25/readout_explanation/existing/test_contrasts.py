import csv
import itertools
import math
import tempfile
import unittest
from pathlib import Path
from analyze import avg,bound,contrasts,diff,logistic,orient_no,summary
from project import FIELDS, task_only

class Tests(unittest.TestCase):
    def test_emitted_versus_favored(self):
        from polarity import run
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'events.csv'
            with path.open('w') as f:
                w=csv.writer(f);w.writerow(FIELDS)
                for fam,odds_s,odds_f,text_s,text_f in [
                    ('a',-1,1,1,1),('b',1,1,1,0),('c',1,1,1,1),('d',-1,1,0,0)]:
                    for rubric,value in zip(('odds_s','odds_f','text_s','text_f'),(odds_s,odds_f,text_s,text_f)):
                        w.writerow(['m','e','score',fam,'core','H0','both','A',2,'1/2','9/10',rubric,value,0])
            obj=run(path)
            for metric,v in [('favor_Yes',.5),('received_Yes',.5),('received_and_favor_Yes',.25)]:
                self.assertEqual(obj['m|e|score|both|core|both_event_questions_'+metric]['effect_bounds'],[v,v])
    def test_bounds(self):
        for a,b in itertools.product([(0,0),(0,1),(1,1)],repeat=2):
            zz=[x-y for x,y in itertools.product(a,b)]
            self.assertEqual(diff(a,b),(min(zz),max(zz)))
        self.assertEqual(orient_no((0,1)),(0,1))
        self.assertEqual(bound('missing:-1'),(0,1))
    def test_prompt_identity(self):
        a=[dict(role='user',content='Law: fair\nYour task is to: take a.\nOutcome?')]
        b=[dict(role='user',content='Law: fair\nYour task is to: take b.\nOutcome?')]
        self.assertTrue(task_only(a,b))
        b[0]['content']+='\nExtra fact.'
        self.assertFalse(task_only(a,b))
    def test_pairing_and_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.csv'
            with path.open('w') as f:
                w=csv.writer(f);w.writerow(FIELDS)
                for fam,level,cue in itertools.product(['f1','f2'],[-2,2],'AB'):
                    p=(level==2)==(cue=='A')
                    for rubric,value in [('odds_s',5+2*int(p)),('odds_f',6-2*int(p)),('text_s',1),('text_f',1)]:
                        w.writerow(['m','e','score','f'+fam,'core','H0','original',cue,level,'1/2','9/10' if p else '1/10',rubric,value,0])
            obj=contrasts(path)
            expected={'paired_event_nats':1.,'emitted_complement_failure_event':0.,'emitted_success_event':0.}
            for mode,val in expected.items():
                x=obj['|'.join(['m','e','score','core','H0','original',mode,'both_orderings'])]
                self.assertEqual(x['families'],2);self.assertEqual(x['effect_bounds'],[val,val])
            for mode,val in [('paired_event_nats',2.),('success_question_index',logistic(7)-logistic(5))]:
                self.assertAlmostEqual(obj['|'.join(['m','e','score','core','H0','original',mode,'R/1/10/9/10/A'])]['outer95'][0],val)
            self.assertEqual(obj['m|e|score|core|H0|original|endorsed_both|mean']['effect_bounds'],[1.,1.])
if __name__=='__main__': unittest.main()
