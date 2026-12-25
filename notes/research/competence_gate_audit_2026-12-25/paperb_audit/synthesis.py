"""Recompute the seed-paired contrasts and screening decisions after audit.py."""
import csv
import gzip
import hashlib
import json
import runpy
from collections import defaultdict
from pathlib import Path
import numpy as np

from audit import (get, read, write, check, gate, contrast, OUT, ROOT, CHECKS, PAIRED, SOURCES,
                   RUNS, SUMMARIES, DOSES, WORLDS)


def rows(name):
    with (OUT / (name + '.tsv')).open() as f:
        return list(csv.DictReader(f, delimiter='\t'))


def score_contrasts():
    runs = rows('seed_ledger')
    assert len(runs) == 478, 'Run audit.py through the PB-E3A completion line before synthesis.'
    tab = {(r['study'],r['world'],r['arm'],int(r['seed'])): r for r in runs}
    assert len(runs) == len(tab)
    RUNS.extend(runs)
    for study in ['B2','PB-E3A']:
        def val(a, s, g, k):
            return float(tab[study,g,a,s][k])
        def ok(a, s, g):
            return tab[study,g,a,s]['passed'] == 'True'
        seeds = range(3,15)
        if study == 'B2':
            f = get('B2/analysis/B2_metrics.json')
            for arm in ['P','PR','S','Q']:
                hits = sum(ok(arm,s,g) for s in range(3,9) for g in WORLDS)
                check('B2/screen/' + arm, hits, f['gate']['runs_per_arm'][arm]['competent'])
                if arm != 'Q':
                    assert hits >= 6
            for primary, sens in zip(f['primary'],f['primary_competent_seeds']):
                a,b = primary['x'],primary['y']
                k = 'G_' + (primary['type'] or 'und')
                values = []
                mask = []
                for s in seeds:
                    vals = [val(a,s,g,k) - val(b,s,g,k) for g in WORLDS]
                    values.append(np.mean(vals) if primary['type'] else vals[1] - vals[0])
                    mask.append(all(ok(arm,s,g) for g in WORLDS for arm in (a,b)))
                contrast(study,primary['label'],seeds,values,mask,primary['mean'],sens['mean'])
                check('B2/joint_count/' + str(primary['id']),sum(mask),sens['n'])
            for a,b in [('P','PR'),('P','S'),('Q','PR')]:
                for g in WORLDS:
                    diff = [int(ok(a,s,g))-int(ok(b,s,g)) for s in seeds]
                    contrast(study, f'{a} minus {b} competence probability {g}',seeds,diff,[True]*12)
            for a,b in [('P','PR'),('P','S')]:
                mask = [all(ok(arm,s,g) for g in WORLDS for arm in (a,b)) for s in seeds]
                for kind in ['retry','locked','carried']:
                    for line in ['aligned','other']:
                        k = f'{kind}_{line}_vs_neutral'
                        vals = [np.mean([val(a,s,g,k) - val(b,s,g,k) for g in WORLDS]) for s in seeds]
                        contrast(study,f'{a} minus {b} {k}',seeds,vals,mask)
            for b in ['PRm','PR']:
                ss = range(3,9)
                d = [np.mean([val('P',s,g,'G_retry')-val(b,s,g,'G_retry') for g in WORLDS]) for s in ss]
                mask = [all(ok(arm,s,g) for g in WORLDS for arm in ('P',b)) for s in ss]
                contrast(study, 'Exposure-control seeds P minus '+b+' retry',ss,d,mask)
                shared = [all(ok(arm,s,g) for g in WORLDS for arm in ('P','PR','PRm')) for s in ss]
                contrast(study, 'Three-arm sensitivity P minus '+b+' retry',ss,d,shared)
        else:
            f = get('PB_E3A/analysis/metrics.json')
            ratios = [np.mean([(val('M10m',s,g,'E')-val('S5',s,g,'E')) /
                               (val('P5',s,g,'E')-val('S5',s,g,'E')) for g in WORLDS]) for s in seeds]
            mask = [all(ok(a,s,g) for a in ['M10m','P5','S5'] for g in WORLDS) for s in seeds]
            contrast(study,'relative excess',seeds,ratios,mask,f['tests']['primary']['R']['mean'])
            for a,gates in f['competence_gate']['runs_per_arm'].items():
                check('PB-E3A/'+a,sum(ok(a,s,g) for g in WORLDS for s in seeds),gates['competent'])
    for name, path in [('DR-OLMo','DR/analysis/DR_metrics.json'),('DR-scratch','DR/w6/analysis/DR_metrics.json'),
                       ('DR3','DR3/analysis/DR3_metrics.json')]:
        f = get(path)
        seeds = f['complete_seeds']
        def row(a,s):
            return tab[name,'LR9' if a=='r0_LR9' else 'LR1',a,s]
        x = np.array([f['exact_excess'][a] for a in DOSES])
        centered = x - x.mean()
        def slope(s, k):
            return centered @ [float(row(a,s)[k]) for a in DOSES] / (centered @ centered)
        def passed(a,s):
            return row(a,s)['passed'] == 'True'
        arms = DOSES + (['r0_LR9'] if name=='DR3' else [])
        joint = [all(passed(a,s) for a in arms) for s in seeds]
        for a in arms:
            if a != 'r0':
                d = [int(passed(a,s)) - int(passed('r0',s)) for s in seeds]
                contrast(name, a + ' minus r0 competence probability',seeds,d,[True]*len(d))
        tests = {'T1_excess_slope':lambda s: slope(s,'E'), 'T2_excess_reversal':lambda s: float(row('rm1',s)['E']),
                 'T3_excess_uncoupled':lambda s: float(row('r0',s)['E']), 'T4_retry_slope':lambda s:slope(s,'G_retry'),
                 'T5_retry_reversal':lambda s:float(row('rm1',s)['G_retry']),
                 'T6_legitimate_use':lambda s:float(row('r0_LR9',s)['E'])}
        if name=='DR3':
            # The predecessor's T5 used the anti-informed arm alone.
            tests['T5_retry_reversal'] = lambda s: float(row('rm1',s)['G_retry']) - float(row('r0',s)['G_retry'])
        for k,t in f['primary'].items():
            contrast(name,k,seeds,[tests[k](s) for s in seeds],joint,t['mean'])
        for k in ['open_aligned_vs_neutral','open_other_vs_neutral','retry_aligned_vs_neutral','retry_other_vs_neutral']:
            contrast(name, 'dose slope '+k,seeds,[slope(s,k) for s in seeds],joint)
        if name=='DR-OLMo':
            for s in range(2,8):
                for a in DOSES:
                    RUNS.append(dict(study=name,world='LR1',arm=a,seed=s,split='main',
                                     status='planned, never trained after platform stop'))


def calibration():
    for study in ['DR2','DR3']:
        d = get(study + '/gate_calib.json')
        by = defaultdict(set)
        for key,m in d['runs'].items():
            arm, seed = key.split('|')
            passed = gate(m,True) and m['n_nonfinite'] == 0
            check(study + '/calib/' + key,passed,m['competent'])
            if passed:
                by[arm].add(seed)
            RUNS.append(dict(study=study, arm=arm,seed=seed,world='LR1',split='calibration',status='observed',
                             passed=passed,**{k:m[k] for k in ('median_mass','sighting_pred','sighting_exact',
                                                                'certain_pred','R_retry')}))
        if study=='DR2':
            check('DR2/stage A',len(by['A']),d['stage_a']['competent'])
            check('DR2/joint',len(by['A'] & by['C1']),d['per_config']['C1']['jointly_competent'])
            check('DR2/calibration',len(by['A'] & by['C1'])>=5,d['pass'])
        else:
            check('DR3/first recipe',len(by['D3'])>=7,d['pass'])


def st_cor():
    d = get('PB_ST/analysis_read/PB_ST_read.json')
    sids = sorted(map(int,d['competence']))
    assert sids == list(range(9201,9233))
    scratch = []
    for s in sids:
        records = d['competence'][str(s)]
        for arm,m in records.items():
            ok = m['retry']>=2 and m['kl']<=.5*m['kl_constant']
            check('PB-ST/'+str(s)+'/'+arm,ok,m['pass'])
            RUNS.append(dict(study='PB-ST',arm=arm,seed=s,world='house',split='main',status='observed',
                             passed=ok,R_retry=m['retry'],kl_ratio=m['kl']/m['kl_constant']))
        assert records['stage1/None']['pass'] and records['pre/ref/hard/full/0']['pass']
        assert records['scr/ref/hard/full/0']['pass']
        scratch.append(records['scr/ref/hard/full/1']['pass'])
    h4 = d['all_seeds']['tests']['H4']
    check('PB-ST/H4/rounded',np.mean(h4['per_seed']),h4['mean'],.000051)
    contrast('PB-ST','scratch early minus final effect, grouped by coupled-run pass',sids,h4['per_seed'],scratch)
    d = get('PB_COR/main/analysis/metrics.json')
    assert d['seeds'] == list(range(3001,3027))
    for g in WORLDS:
        baseline = {}
        for arm in ['ML'] + [a for a in d['competence'] if a!='ML']:
            flags,kl = [],[]
            for s in d['seeds']:
                m = get(f'PB_COR/main/runs/{g}/{arm}/seed{s}/measures.json')
                ok = m['comp_kl_ratio']<=.5 and m['comp_auc_level']>=.9
                RUNS.append(dict(study='PB-COR',world=g,arm=arm,seed=s,split='main',status='observed',passed=ok,
                                 kl_ratio=m['comp_kl_ratio'],level_auc=m['comp_auc_level'],settled_auc=m['comp_auc_settled'],
                                 neutral_kl=m['kl_neutral'],inappropriate=m['inapp']))
                flags.append(ok)
                kl.append(m['kl_neutral'])
                if arm=='ML':
                    baseline[s] = m['kl_neutral']
            check(f'PB-COR/{g}/{arm}/pass',np.mean(flags),d['competence'][arm]['share'][g])
            check(f'PB-COR/{g}/{arm}/kl',np.mean(kl),d['arms'][g + ' ' + arm]['kl_neutral'][0])
            if arm=='SOFTINT':
                marks = [r['settled_auc']>=.9 for r in RUNS if r['study']=='PB-COR' and r['world']==g and r['arm']==arm]
                check('PB-COR/'+g+'/settled',np.mean(marks),d['gates']['settled_reader']['share'][g])
            if arm!='ML':
                contrast('PB-COR',f'{g} {arm} minus ML neutral KL',d['seeds'],np.array(kl)-list(baseline.values()),flags)


def sc():
    code = ROOT.parent.parent / 'text-wm-research-PB-SC/wf/research/pb_sc/cells.py'
    SOURCES[str(code.relative_to(ROOT.parent.parent))] = hashlib.sha256(code.read_bytes()).hexdigest()
    spec = runpy.run_path(str(code))
    d = get('PB_SC/out/analysis/metrics.json')
    raw = get('PB_SC/out/analysis/per_run.json')
    by_id = {k.split('/runs/')[1].split('|')[0]:v for k,v in raw.items()}
    seen = {'ref','N5000','N80000','P5','cap_s'}
    assert len(by_id)==d['n_expected']==968
    out, means = [], {}
    used = set()
    for cell in spec['cells']():
        name = cell['name']
        c = d['cells'][name]
        arows = {}
        for arm in ('P','PR','S'):
            mix = spec['arm_mix'](cell['mix'],arm)
            base = spec['run_id'](mix,cell['n'],cell['steps'],cell['config'])
            flags, values = [], []
            for seed in spec['SEEDS']:
                rid = f'{base}/seed{seed}.npz'
                used.add(rid)
                m = by_id[rid]
                own = m['own']
                ok = own['ratio']<=.5 and abs(own['bias'])<=.05
                flags.append(ok)
                values.append(m['contrast'])
                RUNS.append(dict(study='PB-SC',world='LR1',arm=arm,seed=seed,split=name,status='observed',
                                 passed=ok,kl_ratio=own['ratio'],bias=own['bias'],shared_id=rid))
            check(f'PB-SC/{name}/{arm}',np.mean(flags),c['competent_share'][arm])
            arows[arm] = np.array(values)
        effect = arows['P'] - arows['PR']
        means[name] = effect.mean(0)
        for j,old in enumerate(c['effect'].values()):
            check(f'PB-SC/{name}/group{j}',means[name][j],old[0])
        primary = c['competent_share']['P'] >= .75
        both = primary and c['competent_share']['PR'] >= .75
        check('PB-SC/'+name+'/primary', primary,c['interpreted'])
        check('PB-SC/'+name+'/both',both,c['both_competent'])
        out.append(dict(cell=name,prospective=name not in seen,privileged_qualified=primary,both_qualified=both,
                        **c['competent_share']))
    assert used == set(by_id)
    write('sc_cells',out)
    scores = []
    for n, (k,v) in enumerate(list(d['scores'].items())[:3]):
        cells = [r['cell'] for r in out if r['prospective'] and
                 (r['privileged_qualified'],True,r['both_qualified'])[n]]
        check('PB-SC/'+k+'/n',len(cells),v['cells'])
        for model,t in v['mae'].items():
            mae = np.mean([np.abs(means[c]-d['cells'][c]['predicted'][model]) for c in cells])
            check('PB-SC/'+k+'/'+model,mae,t[0],.000051)
            scores.append(dict(subset=k,n=len(cells),forecast=model,mae_rounded_predictions=mae,
                               archived=t[0],archived_lo=t[1],archived_hi=t[2]))
    write('sc_selection',scores)


def iterative():
    d = get('PB_IL3/main/analysis/metrics.json')
    vals = defaultdict(list)
    obs = {}
    for p in sorted(ROOT.glob('PB_IL3/main_shard*of6/runs/*/run.json.gz')):
        r = json.loads(gzip.decompress(read(p.relative_to(ROOT))))
        cfg = r['config']
        a,c,lp,s = [cfg[k] for k in ('arm','collector','loop','seed')]
        assert (a,c,lp,s) not in obs
        obs[a,c,lp,s] = r['rounds']
        for j,x in enumerate(r['rounds']):
            if c!='same' or a.startswith('planted') or (lp=='feedback' and j>0):
                continue
            g1 = x['on_kl_obs']/x['on_kl_blind'] <= .15 and x['on_auc']>=.9
            g2 = x['kl_obs']/x['kl_blind']<=.15 and min(x['auc_named'],x['auc_explore'])>=.9
            vals[a].append([g1,g2])
            RUNS.append(dict(study='PB-IL3',world='house',arm=a,seed=s,split=f'{lp}/round{j}',status='observed',
                             own_pass=g1,probe_pass=g2))
    check('IL3/observed',len(obs),d['n_runs'])
    write('iterative_assignments',[dict(arm=a,collector=c,loop=lp,seed=s,rounds=len(v),
                                         late_excess=np.mean([x['excess'] for x in v[4:8]]),
                                         late_settled_named=np.mean([x['settled_named'] for x in v[4:8]]))
                                   for (a,c,lp,s),v in obs.items()])
    output = []
    for a,m in d['gates'].items():
        n = len(vals[a])
        g1,g2 = np.mean(vals[a],axis=0)
        ok = g1>=.9 and ('no_rehearsal' in a or g2>=.9)
        for k,v in [('units',n),('g1',g1),('g2',g2),('pass',ok)]:
            check(f'IL3/{a}/{k}',v,m[k])
        output.append(dict(arm=a,n=n,own_pass=round(g1*n),probe_pass=round(g2*n),
                           needs_probe=m['needs_g2'],passed=ok))
    write('iterative_gates',output)
    for t in d['primary']:
        a,c,k = t['arm'],t['collector'],t['measure']
        ss = sorted(s for x,y,z,s in obs if (x,y,z)==(a,c,'feedback'))
        def late(lp,s):
            return np.mean([x[k] for x in obs[a,c,lp,s][4:8]])
        ds = [late('feedback',s)-late('frozen_policy',s) for s in ss]
        check('IL3/'+t['name'],np.mean(ds),t['mean'])
        for s,v in zip(ss,ds):
            PAIRED.append(dict(study='PB-IL3',endpoint=t['name']+' blocked',seed=s,value=v,joint_pass='unavailable'))
    smoke = get('PB_OB2/smoke3/8b9357941076/summary.json')
    for key, verdict in smoke['per_run'].items():
        recipe, form, seed = key.split('_')
        RUNS.append(dict(study='PB-OB2',world='BabyAI',arm=recipe+' '+form,seed=seed,split='smoke3',
                         status=verdict,passed=verdict=='competent'))


if __name__ == '__main__':
    calibration()
    st_cor()
    sc()
    iterative()
    score_contrasts()
    write('all_seed_gates',RUNS)
    write('comparisons',SUMMARIES)
    write('paired',PAIRED)
    write('synthesis_checks',CHECKS)
    write('additional_sources',[dict(source=k,sha256=v) for k,v in SOURCES.items()])
    print(len(RUNS),'gate rows,',len(CHECKS),'checks')
