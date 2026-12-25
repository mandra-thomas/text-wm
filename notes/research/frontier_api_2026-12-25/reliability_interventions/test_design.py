"""Offline tests for the prospective intervention and public numerical replay."""
import argparse,itertools,json,sys,tempfile,unittest
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import panels as p
import analyze as a

def oracle(r):
    return r['correct'] if r['diagnostic'] else int(F(*r['posterior'])>F(1,2))
def stem(track,stage):return 'hetero_'+track+'_'+stage
def fixture(track,stages):
    return dict(protocol=a.PIN,model='deepseek-v4-pro',effort='none',readout=track,
                panels={stem(track,s):[oracle(r) for r in p.build(stem(track,s))] for s in stages})
def write(path,track,stage):
    rows=p.build(stem(track,stage))
    for r in rows:
        if r['readout']=='decision':
            bit=r['attempt_label'] if oracle(r) else ('Y' if r['attempt_label']=='X' else 'X')
        else:bit='Yes' if oracle(r) else 'No'
        settings=dict(model='deepseek-v4-pro',max_tokens=32)
        if r['treatment']=='original':settings.update(top_logprobs=20,logprobs=True)
        r['result']=dict(status='completed',model=settings['model'],effort='none',fingerprint='private-test',text=bit,settings=settings)
    path.write_bytes(p.raw(rows))
class Study(unittest.TestCase):
    def test_manifest_original_and_balance(self):
        seen=set();repeat=0
        for name in p.STEMS:
            _,track,stage=name.split('_')
            rows=a.templates(name)
            old=track+'_'+('controls' if stage=='fixed8' else stage)
            digests=json.loads((p._HOUSE/'panel_digests.json').read_text())
            sizes={};standard=[]
            for r in rows:
                k=p.canonical(r['messages'])
                if k in seen:
                    self.assertIsNotNone(r['diagnostic']);repeat+=1
                seen.add(k)
                if r['treatment']=='original':
                    standard.append(r);continue
                group=tuple(str(r[x]) for x in ('family','hist','cue','level','prior','diagnostic'))
                size=(len(k.encode()),len(k.split()))
                self.assertEqual(sizes.setdefault(group,size),size)
                self.assertNotIn('Physical success chance',k) if r['treatment'] not in ('posterior','both') else self.assertIn('Physical success chance',k)
            if stage!='pilot':
                # Rebuild complete original panel using the public script and check the original hash.
                itemrange={'core8':(0,8),'fixed8':(0,8),'to24':(8,24),'to96':(24,96)}[stage]
                items=p.source(p._HOUSE).ls.items_for('evaluation',itemrange[1])[itemrange[0]:]
                import importlib.util
                spec=importlib.util.spec_from_file_location('original_panel',p._HOUSE/'panels.py')
                mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
                original=list(mod.main_rows(items,track,'controls' if stage=='fixed8' else 'core'))
                b=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in original).encode()
                self.assertEqual(p.sha(b),digests[old]['sha256'])
                ref={r['id']:r for r in original}
                for r in standard:self.assertTrue(all(r[k]==v for k,v in ref[r['id']].items()))
        self.assertEqual((len(seen),repeat),(5728,16))
    def test_rational_offsets(self):
        for r in p.build('hetero_prediction_fixed8'):
            if r['section']!='offset':continue
            a,b=r['prior'];x,y=r['posterior']
            lr=9 if (r['level']==2)==(r['cue']=='A') else F(1,9)
            self.assertEqual(F(a,b-a)*lr,F(x,y-x))
            self.assertIn(f'{a} out of every {b} houses',r['messages'][1]['content'])
            self.assertNotIn('fair coin',r['messages'][1]['content'])
    def test_pilot(self):
        f=fixture('decision',['pilot']);key=next(iter(f['panels']));data=f['panels'][key]
        self.assertEqual(a.replay(f)['gate'],dict(behavior=True,score=False))
        data[24:]=[-2]*16
        self.assertTrue(a.replay(f)['gate']['behavior'])
        self.assertFalse(any(a.replay(f)['comprehension'].values()))
        data[0]=-2
        self.assertFalse(a.replay(f)['gate']['behavior'])
        f['panels']['hetero_decision_core8']=[1]*192
        with self.assertRaises(ValueError):a.replay(f)
    def test_oracle_all_tiers(self):
        for tr in ('prediction','decision'):
            f=fixture(tr,p.STAGES);report=a.replay(f)
            for stage,size in [('core8',8),('to24',24),('to96',96)]:
                z=report['stages'][stage]['metrics']
                for k,x in [('original.B',0),('original.R',1),('original.M',1),('original.strict',1),('both.positive_value',.7),
                            ('both.reversed_value',.7),('both.minus_table.M',0),('both.minus_posterior.B',0),('interaction.R',0)]:
                    self.assertEqual(z[k]['n'],size)
                    np.testing.assert_allclose(z[k]['outer95'],[x,x],atol=1e-12)
            z=report['stages']['fixed8']
            self.assertFalse(z['tests']['both']['selective'])
            for field,v in [('tie.posterior.conditional_value',.5),('below.sham.abs_gap',0),('above.posterior.abs_gap',0),
                            ('both.Hs_value',1),('both.Hf_value',.5),('both.random_abs',0),('sham.above_minus_below',1)]:
                np.testing.assert_allclose(z['metrics'][field]['outer95'],[v,v],atol=1e-12)
    def test_shared_uncertainty_and_selectivity(self):
        f=fixture('prediction',['pilot','core8','fixed8'])
        for key,data in f['panels'].items():
            for j,r in enumerate(p.build(key)):
                if r['section'] in ('random','core') and r['treatment'] in ('original','sham'):data[j]=int(r['cue']=='A')
                if r['section']=='offset' and r['treatment']=='sham':data[j]=-1
        z=a.replay(f)['stages']
        self.assertTrue(z['fixed8']['tests']['both']['selective'])
        self.assertEqual(z['core8']['metrics']['original.M']['bounds'],[-1,-1])
        self.assertEqual(z['fixed8']['metrics']['above.residual_minus_repeat']['bounds'],[-1,.5])
        self.assertEqual(z['fixed8']['metrics']['tie.sham.conditional_value']['bounds'],[.5,.5])
        for j,r in enumerate(p.build('hetero_prediction_core8')):
            if r['treatment']=='both':f['panels']['hetero_prediction_core8'][j]=0
        self.assertFalse(a.replay(f)['stages']['fixed8']['tests']['both']['selective'])
    def test_every_gap_pattern(self):
        for bits in itertools.product((-1,0,1),repeat=4):
            out=a.core_values(bits)
            values=[((pa-pb)-(ra-rb)-abs((pa-pb)+(ra-rb)))/2 for pa,pb,ra,rb in itertools.product(*map(a.poss,bits))]
            self.assertEqual(out['M'],(min(values),max(values)))
    def test_raw_projection(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for st in ('pilot','core8','fixed8'):
                dest=Path(d)/(stem('decision',st)+'.jsonl');write(dest,'decision',st);paths.append(dest)
            f=a.project(paths)
            self.assertEqual(f,fixture('decision',['pilot','core8','fixed8']))
            self.assertNotIn('private-test',p.canonical(f))
            rows=list(map(json.loads,paths[1].read_bytes().splitlines()))
            rows[0]['result']['fingerprint']='drift';paths[1].write_bytes(p.raw(rows))
            with self.assertRaises(ValueError):a.project(paths)
            rows[0]['messages'][1]['content']+=' ';paths[1].write_bytes(p.raw(rows))
            with self.assertRaises(ValueError):a.project(paths)
        f['panels']['hetero_decision_core8'][0]=True
        with self.assertRaises(ValueError):a.replay(f)
    def test_bootstrap(self):
        rows=[(0,1),(0,0),(1,1),(-1,0)]*2
        idx=np.random.default_rng(25122026).integers(8,size=(5000,8));v=np.asarray(rows)[idx].mean(1)
        self.assertEqual(a.summary(rows)['outer95'],[sorted(v[:,0])[124],sorted(v[:,1])[4875]])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--house',type=Path,default=p._HOUSE)
    args,rest=parser.parse_known_args();p.configure(args.house)
    unittest.main(argv=[sys.argv[0],*rest])
