"""Auxiliary joint eight-seed resampling, with and without refitting the condition gates."""
import runpy
import numpy as np
from audit import get, write, ROOT

spec = runpy.run_path(str(ROOT.parent.parent / 'text-wm-research-PB-SC/wf/research/pb_sc/cells.py'))
raw = get('PB_SC/out/analysis/per_run.json')
runs = {k.split('/runs/')[1].split('|')[0]:v for k,v in raw.items()}
archive = get('PB_SC/out/analysis/metrics.json')['cells']
old = {'ref','N5000','N80000','P5','cap_s'}
conditions = [c for c in spec['cells']() if c['name'] not in old]
seeds = list(spec['SEEDS'])
arms = ['P','PR']
competence = []
paired_outcome = []
for cell in conditions:
    by_arm = []
    flags = []
    for arm in arms:
        mix = spec['arm_mix'](cell['mix'],arm)
        base = spec['run_id'](mix,cell['n'],cell['steps'],cell['config'])
        a = [runs[f'{base}/seed{s}.npz'] for s in seeds]
        by_arm.append(np.array([r['contrast'] for r in a]))
        flags.append([r['own']['ratio']<=.5 and abs(r['own']['bias'])<=.05 for r in a])
    competence.append(flags)
    paired_outcome.append(by_arm[0]-by_arm[1])

competence = np.array(competence)
paired_outcome = np.array(paired_outcome)
rng = np.random.default_rng(20261225)
weights = np.vstack([np.ones(8),rng.multinomial(8,[.125]*8,10000)]) / 8
eligible = (weights @ competence.reshape(-1,8).T).reshape(-1,len(conditions),2) >= .75
primary = eligible[:,:,0]
both = eligible.all(axis=2)
assert primary[0].sum()==37 and both[0].sum()==14
effects = (weights @ paired_outcome.transpose(1,0,2).reshape(8,-1)).reshape(-1,len(conditions),6)
summary = []
instability = []
for j,c in enumerate(conditions):
    instability.append(dict(condition=c['name'],primary=primary[0,j],both=both[0,j],
                             primary_resample_share=primary[1:,j].mean(),both_resample_share=both[1:,j].mean()))
write('sc_stability',instability)

for forecast in ['A','B','C','exact','shrink','zero','carry']:
    predicted = np.asarray([archive[c['name']]['predicted'][forecast] for c in conditions])
    error = np.abs(effects-predicted).mean(axis=2)
    for mode in ['fixed','refit']:
        p,b = (primary,both) if mode=='refit' else (primary[:1],both[:1])
        def sel(g):
            assert (g.sum(axis=1)>0).all()
            return (error*g).sum(axis=1)/g.sum(axis=1)
        for label, vals in [('both',sel(b)),('primary',sel(p)),('replay-failed among primary',sel(p & ~b)),
                            ('both minus primary',sel(b)-sel(p)),('both minus replay-failed',sel(b)-sel(p & ~b))]:
            lower,upper = np.quantile(vals[1:],[.025,.975])
            summary.append(dict(forecast=forecast,selection=mode,subset=label,mae_or_difference=vals[0],
                                lo95=lower,hi95=upper))
write('sc_bootstrap',summary)
print('Nominal diagnostic, bounds for number admitted by both:',np.quantile(both[1:].sum(1),[.025,.975]))
print('Conditions switching at least once:',sum((both[1:]!=both[0]).any(0)))
