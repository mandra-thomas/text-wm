"""Offline fixtures for answer and raw-byte identification."""
import unittest
import json
import sys
from pathlib import Path
import measurement as m

ROOT=Path(sys.argv.pop()).resolve() if len(sys.argv)>1 and Path(sys.argv[-1]).is_dir() else None


class Test(unittest.TestCase):
    def test_parser(self):
        for content,cut,expected in [('X',False,True),('Y',False,False),('X.',False,True),
                 ('Y.\nBecause ...',False,False),('X\npartial',True,True),('X',True,None),
                 ('Answer X',False,None),('X or Y',False,None),('X\nY',False,None),
                 ('X: Attempt',True,None),('X.',True,None),('Y\n',True,False),(' X .',False,None),
                 ('X\nY.',True,None),('Ｘ',False,None),('X\n\n',False,True)]:
            r=dict(readout='decision',attempt_label='X',result=dict(text=content,status='truncated' if cut else 'completed'))
            self.assertIs(m.parsed(r,'recoverable'),expected)
            strict=content.strip() if not cut else ''
            self.assertIs(m.parsed(r,'strict'),{'X':True,'Y':False}.get(strict))

    def test_bytes(self):
        def entry(text,raw):
            return dict(token=text,bytes=raw,logprob=-1)
        self.assertEqual(m.f.token(entry('\\xe2\\x9c',[226,156]),True)[0],bytes([226,156]))
        for text,raw in [('Yes',[226,156]),('No',[89,101,115]),('\\x59\\x65\\x73',[89,101,115]),
                         ('\\xff',[255]),('\\xe2\\x9c',[226,157]),('\\xc2\\xa2',[194,162])]:
            with self.assertRaises(ValueError):
                m.f.token(entry(text,raw),True)

    def test_disjoint(self):
        rows=m.f.load(m.HERE/'measurement_validation.jsonl',m.PIN)
        self.assertEqual(len(rows),312)
        self.assertEqual(len({(m.f.digest(r['messages']),r.get('max_output_tokens',32)) for r in rows}),312)
        self.assertEqual(len({r['family'] for r in rows}),16)
        self.assertEqual(sum(r['logprobs'] for r in rows),192)

    @unittest.skipIf(ROOT is None,'requires local evidence')
    def test_records(self):
        earlier=json.loads((m.HERE/'historical.json').read_bytes())
        for model in m.MODELS:
            record,prior=m.history(ROOT,model)
            self.assertEqual(record,earlier[model])
            self.assertEqual(record['escape_aware_smoke'],12)
            rows=m.f.load(m.HERE/'measurement_validation.jsonl',m.PIN)
            for r in rows:
                cap=r.get('max_output_tokens',32)
                r.update(request_key=m.f.digest([model,'none',0,r['messages'],cap,None]),result={'status':'unsent'})
            out=m.report(ROOT,model,rows)
            self.assertEqual(out['gate'],dict(score=False,behavior=False))
            self.assertEqual(out['fresh_scores']['paired']['n'],0)


if __name__=='__main__':
    unittest.main()
