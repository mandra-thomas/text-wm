"""Formatting corrections to immutable retrospective forecasts. Append a true depth comparator."""
from forecast import *
def read(p):return list(csv.DictReader((out/p).open()))
summary=read('forecast_results.csv')
for r in summary:
    if r['method']!='transport':
        for k in ['forecast_harm','forecast_help','cover','width']:r[k]=''
    if r['method']=='depth':r['method']='structure_effect'
def new_rows():
    pred=read('predictions.csv')
    for r in summary:
        if r['method']!='zero':continue
        m,a,p=r['model'],r['arm'],r['policy']
        def value(t,g,arm):
            row=D[t,g,arm];return cost(row,vec(row),p,row['cut20' if p=='cut20' else 'cut'])
        avg={d:np.mean([value(t,g,'A')-value(t,g,a) for t in models if family(m)!=family(t)
                    for g in train if D[t,g,a]['depth']==d]) for d in [2,3,4]}
        base=np.array([avg[D[m,g,a]['depth']] for g in test])
        truth=np.array([value(m,g,'A')-value(m,g,a) for g in test])
        shift=np.array([float(z['transport']) for z in pred if (m,a,p)==(z['model'],z['arm'],z['policy'])])
        rng=np.random.default_rng(251225)
        ids=np.concatenate([rng.integers(i,i+15,(10000,15)) for i in range(0,90,15)],axis=1)
        loss=(base-truth)**2
        delta=(shift-truth)**2-loss
        lo,hi=np.quantile(delta[ids].mean(1),[.025,.975])
        yield dict(r,method='depth_only_added_after_review',pred=base.mean(),mse=loss.mean(),
                transfer_minus_method=delta.mean(),lo=lo,hi=hi,calibration_bias=(base-truth).mean())
write('opening_comparison.csv',summary+list(new_rows()))
rows=read('episode_results.csv')
write('episode_forecasts.csv',[r for r in rows if r['method']!='conditional_opening'])
write('observed_opening_comparator.csv',[r for r in rows if r['method']=='conditional_opening'])
