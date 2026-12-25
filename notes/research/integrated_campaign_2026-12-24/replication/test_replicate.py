"""Offline release reproduction and fail-closed tests. No production score access."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import replicate as r

SOURCE=Path(sys.argv.pop(1)).resolve()


class Reproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r.setup(SOURCE)
        cls.t=tempfile.TemporaryDirectory()
        cls.base=Path(cls.t.name)
        cls.root=cls.base/'candidate'
        cls.digest=r.compile_new(cls.root, Path('/cluster/example/cohort'))
        cls.rows=r.check_root(cls.root,cls.digest,True)

    @classmethod
    def tearDownClass(cls):
        cls.t.cleanup()

    def test_frozen_cohort(self):
        self.assertEqual(len(self.rows),78)
        self.assertEqual({i['seed'] for i in self.rows},set(range(61401,61427)))
        self.assertTrue(all(i['plan'] is None and i['probes']=='/cluster/example/cohort/probes.jsonl' for i in self.rows))
        with self.assertRaisesRegex(ValueError,'fresh absent'):
            r.compile_new(self.root)
        with self.assertRaisesRegex(ValueError,'external lock'):
            r.check_root(self.root,'0'*64)

    def test_bad_rosters_and_no_partial_analysis(self):
        for bad in (self.rows[:-1], self.rows+[self.rows[0]],
                    [dict(self.rows[0],seed=1401)]+self.rows[1:], self.rows[::-1]):
            with self.assertRaises(ValueError):
                r.validate_list(bad,self.rows)
        output=self.base/'should_not_exist.json'
        with self.assertRaisesRegex(ValueError,'incomplete or foreign'):
            r.analyze(self.root,self.digest,output)
        self.assertFalse(output.exists())
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for row in self.rows:
                (d/'runs'/row['id']).mkdir(parents=True)
            (d/'runs/qwen3-8b/r0_LR9/seed1401').mkdir()
            with self.assertRaisesRegex(ValueError,'foreign roster'):
                r.inventory(d,self.rows)

    def test_order_and_margins(self):
        seeds=(1,2,3,4)
        def fixture(removals,retention):
            rows={}
            for seed,removed in zip(seeds,removals):
                for arm,sighted,unsighted in zip(r.ARMS,(0.,removed,0.),(0.,0.,retention)):
                    rows[f'{r.MODEL}/{arm}/seed{seed}']={'metrics':dict(g_sighted=sighted,g_unsighted=unsighted)}
            return r.contrasts(rows,seeds)
        for v in ((0.,0.,0.,0.),(-1.,-1.1,-.9,-1.),(.1,.101,.099,.1)):
            x=fixture(v,0.)
            self.assertTrue(x['retention_interval_inside'])
            self.assertFalse(x['removal_supported'])
            self.assertIsNone(x['retention_supported'])
            self.assertFalse(x['joint_supported'])
        for delta in (-.24,.24):
            x=fixture((1.,1.1,.9,1.),delta)
            self.assertTrue(x['removal_supported'])
            self.assertFalse(x['retention_supported'])
        self.assertTrue(fixture((1.,1.1,.9,1.),.23)['joint_supported'])

    def test_released_units(self):
        seeds=tuple(range(1401,1407))
        files={f'LM/main/runs/{r.MODEL}/{a}/seed{s}/{fn}' for a in r.ARMS for s in seeds for fn in r.FILES}
        hist=self.base/'released'
        r.unpack(hist,files)
        pr=r.lm.Probes(self.root/'probes.jsonl','LR9')
        original=json.loads((SOURCE/'notes/research/LM_analysis/LM_metrics.json').read_bytes())
        data={}
        for seed in seeds:
            for arm in r.ARMS:
                spec=dict(r.lists.run(r.MODEL,'3e-4',arm,seed),probes=r.PROBE)
                d=hist/'LM/main/runs'/spec['id']
                entry=r.unit(d,spec,r.ORIGINAL,pr)
                data[spec['id']]=entry
                expected=original['per_run'][f'{r.MODEL}/{arm}/{seed}']
                for k,v in entry['metrics'].items():
                    if v is None:
                        self.assertIsNone(expected[k])
                    else:
                        np.testing.assert_allclose(v,expected[k],atol=1e-10,rtol=1e-10,err_msg=k)
        effects=r.contrasts(data,seeds)
        old=original['sizes'][r.MODEL]
        for k in ('removed','legit_kept'):
            for field in ('n','per_seed','mean','sd','ci90','ci95','p','margin'):
                np.testing.assert_allclose(effects[k][field],old[k][field],atol=1e-11,rtol=1e-11)
        # Historical Holm adjustment uses all five measured p-values. The new cohort only measures H4.
        family={k:{'p':v['p'],'margin':v['margin'],'ci90':v['ci90']} for k,v in original['primary_8b'].items()}
        family['H4']=dict(effects['removed'])
        r.lm.holm(family)
        self.assertAlmostEqual(family['H4']['p_holm'],original['primary_8b']['H4']['p_holm'])
        self.assertEqual(family['H4']['reading'],original['primary_8b']['H4']['reading'])
        self.assertTrue(effects['removal_supported'])
        self.assertFalse(effects['retention_interval_inside'])
        self.assertFalse(effects['joint_supported'])
        r.encode(dict(per_run=data,**effects))
        d=hist/'LM/main/runs/qwen3-8b/r0_LR9/seed1401'
        score=d/'scores_final.jsonl'
        lines=score.read_bytes().splitlines()
        bad=self.base/'malformed.jsonl'
        for mutation in (dict(query_tag='other'),dict(logp_succ=0.,logp_fail=0.,L_full=0.,mass_full=2.)):
            planted=[json.dumps(dict(json.loads(lines[0]),**mutation)).encode()]+lines[1:]
            bad.write_bytes(b'\n'.join(planted)+b'\n')
            with self.assertRaises(ValueError):
                r.check_scores(bad,pr)
        self.assertEqual(sum(x['mass_diagnostic']['count_over_one'] for x in data.values()),36668)
        for rows in (lines[:-1], [lines[0],lines[0]]+lines[2:],
                     [json.dumps(dict(json.loads(lines[0]),probe_id='foreign')).encode()]+lines[1:]):
            bad.write_bytes(b'\n'.join(rows)+b'\n')
            with self.assertRaises(ValueError):
                r.check_scores(bad,pr)
        spec=dict(r.lists.run(r.MODEL,'3e-4',r.ARMS[0],61401),probes=r.PROBE)
        with self.assertRaisesRegex(ValueError,'seed'):
            r.unit(d,spec,r.ORIGINAL,pr)
        print('Replayed 18 training units and both six-seed vectors. Historical H4 adjusted p:',
              family['H4']['p_holm'],'retention CI90:',effects['legit_kept']['ci90'])


if __name__=='__main__':
    unittest.main(verbosity=2)
