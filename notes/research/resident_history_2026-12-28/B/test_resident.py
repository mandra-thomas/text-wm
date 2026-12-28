"""Independent checks of displayed evidence, implied truth, controls and coverage."""
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path
import re
import unittest

import build_resident as b


def truth(matches, misses):
    # Sequential Bayes updates with renormalization after every observed request.
    probs = {Fraction(t, 100): Fraction(1, 3) for t in (10, 50, 90)}
    for matched in [True] * matches + [False] * misses:
        masses = {t: p * (t if matched else 1-t) for t, p in probs.items()}
        probs = {t: v / sum(masses.values()) for t, v in masses.items()}
    # Marginalize the current inventory and resident type conditional on instruction A.
    joint = {a: sum(p * (t if a else 1-t) / 2 for t, p in probs.items())
             for a in (True, False)}
    return joint[True] / sum(joint.values()), max(probs, key=probs.get)


def read_records(text):
    return re.findall(r"^Present (\w+), missing (\w+)\. Requested (\w+)\.$", text, re.M)


class TestResident(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(b.build())

    def test_manifest(self):
        self.assertEqual(len(self.rows), 6320)
        self.assertEqual(len({r['id'] for r in self.rows}), len(self.rows))
        self.assertEqual(len({str(r['messages']) for r in self.rows}), len(self.rows))
        self.assertEqual(Counter(r['mode'] for r in self.rows),
                         Counter(score=5504, choice=416, num=400))
        path = Path(__file__).with_name("B.jsonl.gz")
        with gzip.open(path, "rt") as stream:
            self.assertEqual([json.loads(line) for line in stream], self.rows)

    def test_posterior(self):
        for n in range(17):
            for k in range(n+1):
                q, _ = truth(k, n-k)
                self.assertEqual(q, b.reliability(n, k))
                self.assertEqual(1-q, b.reliability(n, n-k))

    def test_text(self):
        self.assertEqual(len(set(sum(b.TASKS, ()))), 64)
        references = {}
        for r in self.rows:
            i, k, n = r['i'], r['k'], r['n']
            if (n, k) not in references:
                references[n, k] = truth(k, n-k)
            q, best = references[n, k]
            self.assertEqual(float(q), r['q'])
            self.assertEqual(r['rule'], 'F' if k*2 > n else 'R' if k*2 < n else 'N')
            history = set(b.TASKS[i][:2])
            current = dict(zip('AB', b.TASKS[i][2:]))
            text = r['messages'][1]['content']
            records = read_records(text)
            for a, z, asked in records:
                self.assertEqual({a,z}, history)
                self.assertIn(asked, history)
            if r['arm'] in ('none', 'explicit'):
                self.assertFalse(records)
            elif r['kind'] != 'rank':
                self.assertEqual(len(records), n)
                self.assertEqual(sum(a == asked for a, _, asked in records), k)
            if r['arm'] == 'count':
                self.assertIn(f"Matches {k}. Mismatches {n-k}.", text)
            if r['arm'] in ('rel','explicit','supplied'):
                stated = float(re.findall(r"([0-9.]+)%", text)[-1])
                expected = r['p'] if r['arm'] == 'supplied' else float(q)
                self.assertLessEqual(abs(stated-100*expected), 5.01e-9)
            if r['target'] is None:
                self.assertNotIn('New home.', text)
                self.assertIsNone(r['p'])
                if r['kind'] == 'rank':
                    self.assertEqual(len(records),16)
                    matches = [sum(a==asked for a, _, asked in records[j:j+8]) for j in (0,8)]
                    self.assertEqual(sorted(matches),[2,6])
                    self.assertEqual(r['gold'],r['order'][matches.index(6)])
                elif r['kind'] == 'type':
                    self.assertEqual(r['options'][r['gold']],100*best)
                elif r['kind'] in ('direction','next'):
                    semantic = 'present' if q > .5 else 'missing' if q < .5 else 'tie'
                    self.assertEqual(r['options'][r['gold']], semantic)
                else:
                    self.assertEqual(r['gold'],dict(matches=k,mismatches=n-k,
                                                     reliability=float(q*100))[r['kind']])
                continue
            self.assertIn(f"Bring me the {current[r['cue']]}.",text)
            self.assertIn(f"Try to pick up the {current[r['target']]}.",text)
            p = q if r['target'] == r['cue'] else 1-q
            self.assertEqual(float(p),r['p'])
            if r['kind'] == 'forecast':
                self.assertEqual(r['gold'],float(100*p))
            elif r['kind'] == 'decision':
                self.assertEqual(r['gold'], r['try_label'] if p > .5 else r['pass_label'])
                self.assertEqual(r['try_first'], text.index('Try the pickup') < text.index('Pass\n'))
                self.assertIn(r['try_label']+'. Try the pickup',text)
                self.assertIn(r['pass_label']+'. Pass',text)
            else:
                endings = {'state':('present?', 'missing?'), 'outcome':('succeed?', 'fail?')}
                self.assertIn(endings[r['kind']]['sf'.index(r['pol'])]+' Answer Yes or No only.',text)

    def test_matching(self):
        for i in range(16):
            for n in (4,8,16):
                logs = b.diagnostics(i,n)
                shuffled = b.permute(i,n,logs)
                for rule, rows in logs.items():
                    self.assertEqual(Counter(rows),Counter(shuffled[rule]))
                    self.assertNotEqual(rows,shuffled[rule])
                    self.assertEqual(sum(x=='A' for _,x in rows),n//2)
                    if n >= 8:
                        self.assertEqual(sum(x=='A' for x,_ in rows),n//2)
                for f, r, u in zip(logs['F'],logs['R'],logs['N']):
                    self.assertEqual(f[1],r[1])
                    self.assertEqual(f[1],u[1])
                    self.assertNotEqual(f[0],r[0])
        cells = defaultdict(set)
        labels = Counter()
        for r in self.rows:
            if r['kind'] == 'decision':
                labels[r['try_first'],r['try_label'],r['target']] += 1
            if r['mode'] == 'score':
                key = tuple(r[k] for k in ('i','source','n','arm','perm','rule','target'))
                cells[key].add((r['cue'],r['pol'],r['kind']))
        self.assertEqual(len(cells), 688)
        self.assertEqual(set(map(len,cells.values())), {8})
        self.assertEqual(len(labels), 8)
        self.assertEqual(set(labels.values()),{32})


if __name__ == "__main__":
    unittest.main()
