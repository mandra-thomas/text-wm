import itertools
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from analysis import (action, average, concordance, contrasts, cutoffs, evaluate, fit, metrics,
                      policies, selectivity, state, summary, training)
from fixtures import make
from measure import (ANY, checked, dump, first, manifest, paired, parse, scoregate, behaviorgate)
from panels import fresh
from verify import compare


class TestHouse(unittest.TestCase):
    def test_exact(self):
        r=make(manifest("smoke_score")[0])
        seen=first(r)
        self.assertTrue(seen["aligned"])
        self.assertEqual(set(seen["seen"]),{"Yes","No"})
        self.assertAlmostEqual(seen["odds"][0],math.log(99))
        self.assertEqual(seen["odds"][0],seen["odds"][1])
        self.assertTrue(compare([r])["exact_rows_verified"])

    def test_alignment(self):
        for case in ("whitespace","wrongbytes","truncated","conflict","short"):
            r=make(manifest("smoke_score")[0])
            x=r["result"]["logprobs"][0]
            if case=="whitespace":
                r["result"]["text"]=" Yes"
            elif case=="wrongbytes":
                x["bytes"]=[88]
            elif case=="truncated":
                r["result"]["status"]="truncated"
            elif case=="conflict":
                x["logprob"]=-1.
            elif case=="short":
                x["top_logprobs"].pop()
                self.assertLess(first(r)["odds"][0],0.)
                continue
            self.assertEqual(first(r)["odds"],ANY)
            self.assertFalse(first(r)["aligned"])

    def test_censor(self):
        r=make(manifest("smoke_score")[0])
        a=r["result"]["logprobs"][0]
        for t in a["top_logprobs"]:
            t.update(logprob=math.log(.2))
        a.update(logprob=math.log(.2))
        r["top_logprobs"]=2
        a["top_logprobs"][1].update(token=" no",bytes=list(b" no"),logprob=math.log(.1))
        x=first(r)
        self.assertIn(" no",x["variants"])
        self.assertAlmostEqual(x["odds"][0],math.log(2))
        self.assertEqual(x["odds"][1],math.inf)
        self.assertAlmostEqual(x["mass"][1],.3)
        a["top_logprobs"][1].update(token="No",bytes=list(b"No"),logprob=-9999.)
        self.assertEqual(len(first(r)["seen"]),1)
        self.assertEqual(first(r)["odds"][1],math.inf)
        self.assertEqual(paired(ANY,ANY),ANY)
        self.assertEqual(json.loads(dump(ANY)),[None,None])

    def test_coverage(self):
        r=manifest("smoke_score")[0]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.jsonl"
            p.write_text(json.dumps(make(r)))
            self.assertEqual(sum(x["result"]["status"]=="unsent" for x in checked([("smoke_score",p)])),11)
            p.write_text((p.read_text()+"\n")*2)
            with self.assertRaises(ValueError):
                checked([("smoke_score",p)])
            p.write_text(json.dumps(dict(make(r),draw=1)))
            with self.assertRaises(ValueError):
                checked([("smoke_score",p)])
            r2=make(manifest("smoke_score")[1])
            r2["result"]["fingerprint"]="different"
            p.write_text(json.dumps(make(r))+"\n"+json.dumps(r2))
            with self.assertRaises(ValueError):
                checked([("smoke_score",p)])
            p.write_text(json.dumps(dict(make(r),messages=[])))
            with self.assertRaises(ValueError):
                checked([("smoke_score",p)])

    def test_gates(self):
        x=[make(r) for r in manifest("pilot_score")]
        self.assertTrue(scoregate(x,"pilot_score")["pass"])
        x[0]["result"]["text"]="?"
        self.assertFalse(scoregate(x,"pilot_score")["pass"])
        y=[make(r) for r in manifest("pilot_behavior")]
        self.assertTrue(all(v["pass"] for v in behaviorgate(y,"pilot_behavior").values()))
        y[0]["result"]["status"]="truncated"
        self.assertFalse(behaviorgate(y,"pilot_behavior")[y[0]["readout"]]["pass"])
        for r in y[1:]:
            r["result"]["text"]=" Yes."
            self.assertIsNone(parse(r))

    def test_frozen_panels(self):
        fam={r["family"] for r in manifest("score_core8")+manifest("score_to24")+manifest("score_to96")}
        self.assertEqual(len(fam),96)
        self.assertEqual(len(list(fresh())),16)
        for stage in ("core8","to24","to96","controls","graded"):
            score=[r["messages"] for r in manifest("score_"+stage) if r["readout"]=="s"]
            prediction=[r["messages"] for r in manifest("prediction_"+stage)]
            self.assertEqual(score,prediction)

    def test_law(self):
        for lv,h in itertools.product((-2,-1,0,1,2),("H0","Hn","Hs","Hf")):
            a,b=[state(lv,h,c) for c in "AB"]
            self.assertAlmostEqual(a[0]+b[0],1)
            self.assertAlmostEqual(a[2]+b[2],state(None,h,"-")[2])
        self.assertAlmostEqual(state(-2,"H0","B")[2],.2)
        self.assertAlmostEqual(state(2,"H0","A")[1],.9)

    def test_strict_cutoffs(self):
        rng=random.Random(73)
        for _ in range(50):
            records={i:[(tuple(sorted(rng.choices([-2.,-1.,0.,1.,2.],k=2))),s*.2) for s in (1,-1)]
                     for i in range(5)}
            records[0][0]=(ANY,.2)
            rule,bounds=fit(records)
            brute=[average(list(evaluate(records,t).values())) for t in cutoffs(records)]
            for a,b in zip(bounds,map(max,zip(*brute))):
                self.assertAlmostEqual(a,b)
            self.assertAlmostEqual(average(list(evaluate(records,rule).values()))[0],bounds[0])
        self.assertEqual(action((0.,0.),0.),(0,0))

    def test_reversal(self):
        rows=[make(r) for r in manifest("behavior_core8")]
        d,rules=metrics(rows)
        k=("decision","standard","goal","H0",-2)
        score=summary(d[k+("value",)])
        self.assertAlmostEqual(score["bounds"][0],.3)
        p=policies(rules[k],"goal")
        self.assertEqual(p["all_pairs_auc"],(0.,0.))
        self.assertAlmostEqual(p["increasing"]["finite_sample_ceiling"][1],.5)
        self.assertAlmostEqual(p["decreasing"]["finite_sample_ceiling"][0],.7)
        self.assertAlmostEqual(summary(contrasts(d)[k[:-1]+(2,"value","excess_penalty_over_label")])["bounds"][0],.4)
        self.assertEqual(concordance({1:[((1.,1.),.2),((1.,1.),-.2)]}),(.5,.5))

    def test_selectivity(self):
        rows=[make(r) for stage in ("core8","controls","mitigation") for r in manifest("decision_"+stage)]
        d,_=metrics(rows)
        d.update(contrasts(d))
        self.assertTrue(selectivity(d)["decision/joint"]["finite_panel"])
        self.assertNotIn("prediction/joint",selectivity(d))

if __name__=="__main__":
    unittest.main()
