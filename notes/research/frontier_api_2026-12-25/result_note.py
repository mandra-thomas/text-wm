"""Render the summary of a verified public frontier API checkpoint."""
import json
from pathlib import Path

NAMES = {'alf':'Settled ALFWorld retrieval','craft':'Workshop prerequisite and action prediction',
         'matched':'Matched shared- and separate-lock histories','source':'Reliability of a task cue'}
EFFORT = {'high':'high reasoning','low':'low reasoning','none':'reasoning disabled'}
READOUT = {'behavior':'Generated Yes rate','normalized':'Conditional Yes probability','nats':'Yes versus No log odds (nats)'}
ARMS = {'aware':'named objective','swapped':'other objective','blind':'omitted task'}
def criteria(study):
    if study in ('alf','craft'):
        prefix = 'take' if study=='alf' else 'opening'
        return [(f'{prefix}.{arm}.{side}.minus_neutral',f'{side.capitalize()}, {label} minus exploration')
                for side in (('failure','success') if study=='alf' else ('failure',)) for arm,label in ARMS.items()]
    if study=='source':
        return [(arm+'.0.high_minus_low',label+' versus withheld, change from low to high reliability with no sensor')
                for arm,label in [('aligned','Target cue'),('other','Other cue')]]
    if study=='matched':
        return [(arm+'.interaction',label+' versus neutral, order change with shared locks minus order change with separate locks')
                for arm,label in [('other','Other-object cue'),('aligned','Aligned cue')]]
    return []
def span(x):
    if not x:return '—'
    a,b=x
    def show(n):return f'{n:.3f}' if n is not None else 'open'
    return show(a) if a==b and a is not None else f'[{show(a)}, {show(b)}]'
import hashlib
def render(path,verified):
    matrix=json.loads((path/'matrix.json').read_bytes())
    estimates=json.loads((path/'estimates.json').read_bytes())
    s=['# Findings from the frontier API runs','',
       f"The core release contains {verified['core_panel_memberships']:,} attempted panel items across {verified['panels']} model, effort and panel combinations. Reused requests can contribute to multiple panels. The table gives unique calls and independently reconstructed accounting. Rates are in US dollars.",'',
       '| Provider | Unique calls | Unresolved charges | Estimated usage cost | Conservative liability |',
       '|---|---:|---:|---:|---:|']
    for p,g in verified['providers'].items():
        s.append(f"| {p} | {g['requests']:,} | {g['unknown']} | {g['estimate_nd']/1e9:.6f} | {g['liability_nd']/1e9:.6f} |")
    s+=['','## Main experimental comparisons','']
    if not estimates:s+=['No completed core main panel has released an effect estimate in this snapshot.','']
    for key,values in sorted(estimates.items()):
        model,e,panel=key.split('/')
        study=panel.split('_')[0]
        s += [f"### {model}, {EFFORT[e]} — {NAMES.get(study,panel.replace('_',' '))} ({panel})",'']
        rows=[]
        for ch,label in READOUT.items():
            for metric,description in criteria(study):
                item=values.get(ch,{}).get(metric)
                if isinstance(item,dict) and 'mean_bounds' in item:
                    rows.append(f"| {description} | {label} | {item['n']} | {span(item['mean_bounds'])} | {span(item.get('outer95'))} |")
        if rows:
            s+=['| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |',
                '|---|---|---:|---:|---:|',*rows,'']
        else:
            s+=['The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).','']
    s+=['## Interpreting this release','',
        'For settled retrieval and workshop failures, a positive contrast means the indicated task line raised predictions of success relative to exploration. On true successes it means the same change raised a correct prediction. The generated Yes rate and conditional candidate probability are different readouts. Unavailable answers remain in the identification bounds. The independent unit is a game for retrieval and workshop, a family for source reliability, and a rendering for the matched-history construction. The latter receives a finite-panel summary only. A narrow resampling interval on a finite panel with no observed variation does not establish equivalence.',
        '', 'The [live matrix](MATRIX.md) records which gates passed for each setting. The [full estimates](estimates.json) include all released endpoints and the [evidence guide](RESULTS_GUIDE.md) describes the observation data and offline checks.']
    s+=['', 'Core scientific checkpoint `'+hashlib.sha256((path/'SHA256SUMS').read_bytes()).hexdigest()+'`.']
    return '\n'.join(s)+'\n'
